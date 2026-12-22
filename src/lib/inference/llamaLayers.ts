// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  cpuExecution,
  cpuExecutionProfile,
  type CpuDispatch,
  type CpuExecutionProfile,
} from './llamaCpu';
import { cudaPromptProfile } from './llamaCudaGraph';
import {
  ELEMENT_BYTES,
  kvElementsPerTokenPerLayer,
  type KvPrecisionId,
  type DenseArchitecture,
  uniformAttention,
} from './cache';
import { tensorPaddingBytes, usesPaddedBuffers } from './llamaAllocation';
import { evaluateHostMemory } from './hostMemory';
import { LLAMA_MAX_SLOTS } from './llamaContext';
import {
  GIB,
  evaluateResidentMemory,
  largestFittingContext,
  type DeviceBudget,
} from './residentMemory';
import type { WeightBuckets } from './weights';
import {
  llamaCacheLength,
  llamaKvConversionPerCell,
  planLlamaWorkspace,
  type LlamaGpu,
} from './llamaWorkspace';

export function llamaPlanIssue(model: DenseArchitecture, precision?: KvPrecisionId) {
  if (!uniformAttention(model)) return null;
  // ggml.c:3428–3433,5568. K must broadcast to all query heads.
  if (model.attentionType === 'gqa' && model.numHeads % model.numKvHeads !== 0) {
    return 'llama.cpp grouped-query attention requires the query head count to be a multiple of the KV head count.';
  }
  // llama-graph.cpp:2197,3245–3247,3279 and ggml.c:5570. The
  // permuted FP32 query has a head stride of 4 * headDim bytes.
  if (model.headDim % 4 !== 0) {
    return 'llama.cpp Flash Attention requires a 16-byte aligned query stride. Use a head width divisible by four.';
  }
  if (
    // llama-context.cpp:659–664 iterates the entire vocabulary with signed int IDs.
    model.vocabSize > 0x7fff_ffff ||
    // Keep dense row widths within the upstream 32-bit dimension range
    // and the combined graph payload exact even with four input slots.
    ![
      model.vocabSize,
      model.intermediateSize,
      model.numHeads * model.headDim,
      model.hiddenDim,
    ].every((width) => width > 0 && Number.isInteger(width) && width <= 0xffff_ffff)
  ) {
    return 'Invalid dimensions for llama.cpp graph or output buffers.';
  }
  if ((precision === 'q4' || precision === 'q8') && model.headDim % 32 !== 0) {
    return 'llama.cpp Q4_0 and Q8_0 cache blocks require a head dimension divisible by 32.';
  }
  return null;
}

// src/llama-kv-cache.cpp init_rotation allocates two F32 matrices on
// each cache device per layer, plus one host table per power of two.
// This models the default rotation setting for equal K and V widths.
export function llamaCacheLayout(model: DenseArchitecture, precision: KvPrecisionId) {
  const width = model.headDim;
  let rotationPerLayer = 0;
  let hostTables = 0;
  if ((precision === 'q4' || precision === 'q8') && width > 0 && width % 64 === 0) {
    let k = 64;
    while (width % (2 * k) === 0) k *= 2;
    rotationPerLayer = 4 * (k * k + 64 * 64);
    for (let size = 64; size <= width; size *= 2) hostTables += 4 * size * size;
  }
  const elements = kvElementsPerTokenPerLayer(model);
  const tokenPerLayer = elements * ELEMENT_BYTES[precision];
  // Separate K and V allocations per layer, with ne[0] = KV heads × width.
  // With 256-position pages each payload is already a multiple of 128 bytes.
  const paddingPerLayer =
    precision === 'q4' || precision === 'q8'
      ? 2 * tensorPaddingBytes(0, elements / 2, ELEMENT_BYTES[precision])
      : 0;
  const perLayerAt = (n: number, padded = false) =>
    llamaCacheLength(n) * tokenPerLayer + rotationPerLayer + (padded ? paddingPerLayer : 0);
  return { perLayerAt, hostTables, rotationPerLayer, tokenPerLayer, paddingPerLayer };
}

// src/llama-model.cpp assigns the input to CPU and the output to the
// final device. A tied matrix needs a second copy across distinct buffers.
export function llamaWeightLayout(weights: WeightBuckets, tied: boolean) {
  const total = Math.round(weights.totalWeightsGB * GIB);
  const repeating = Math.round(weights.transformerLayersGB * GIB);
  const shared = weights.gguf?.sharedBytes ?? 0;
  const nonBlock = total - repeating - shared;
  const input = Math.min(nonBlock, Math.round(weights.inputEmbeddingGB * GIB));
  // Nominal bits per weight do not identify the tensor encodings needed for padding.
  const extra = weights.gguf?.devicePadding;
  const padding = (first: number, end: number, hasOutput: boolean) =>
    extra
      ? extra.blockOffsets[end] -
        extra.blockOffsets[first] +
        (end > first ? extra.sharedBytes : 0) +
        (hasOutput ? extra.outputBytes : 0)
      : 0;
  const prefix = (layers: number, blocks: number) =>
    weights.gguf?.blockOffsets[blocks] ?? Math.round(repeating * (blocks / layers));
  return {
    total,
    repeating,
    input,
    shared,
    output: tied ? nonBlock : nonBlock - input,
    padding,
    prefix,
  };
}

// Per-user lengths are padded before multiplication. The base K and V
// tensors include every stream, while rotations and tail padding occur once.
export function validLlamaSlots(slots: number, length: number) {
  return (
    slots === 1 ||
    (Number.isInteger(slots) &&
      slots > 1 &&
      slots <= LLAMA_MAX_SLOTS &&
      Number.isSafeInteger(length) &&
      length >= 256 &&
      llamaCacheLength(length) * slots <= 0x7fff_ffff)
  );
}

/** The CPU-only path uses the same page, rotation and host-workspace
 * policies as zero GPU layers. Reuse it for hints and context curves. */
export function cpuLlamaLayout(
  model: DenseArchitecture,
  weights: WeightBuckets,
  precision: KvPrecisionId,
  dispatch?: CpuDispatch,
  batchSize = 1,
) {
  if (
    !validLlamaSlots(batchSize, 256) ||
    (batchSize > 1 && dispatch !== undefined) ||
    !uniformAttention(model) ||
    weights.sparseTableGB ||
    llamaPlanIssue(model, precision) ||
    !Number.isSafeInteger(Math.round(weights.totalWeightsGB * GIB)) ||
    !(weights.transformerLayersGB > 0 && weights.totalWeightsGB >= weights.transformerLayersGB)
  )
    return null;
  const profile = cpuExecutionProfile(model, weights, precision, model.layers);
  // Refuse unsupported explicit settings before any forward or inverse probe.
  const configured = dispatch && profile ? cpuExecution(profile, 256, dispatch) : null;
  if (dispatch !== undefined && !configured) return null;
  const cache = llamaCacheLayout(model, precision);
  const cacheAt = (n: number) =>
    cache.hostTables + model.layers * cache.perLayerAt(llamaCacheLength(n) * batchSize);
  const workAt = (n: number) =>
    planLlamaWorkspace(model, n, 0.25, [], true, profile, dispatch, batchSize);
  // A repacked duplicate head is persistent weight storage, outside the reusable workspace.
  const weightsBytes =
    Math.round(weights.totalWeightsGB * GIB) + (configured?.extraWeightBytes ?? 0);
  const requiredAt = (n: number) => weightsBytes + cacheAt(n) + workAt(n).host.totalBytes;
  return { profile, cacheAt, workAt, weightsBytes, requiredAt };
}

export function planCpuLlama(
  model: DenseArchitecture,
  weights: WeightBuckets,
  precision: KvPrecisionId,
  contextLength: number,
  usableGiB: number,
  dispatch?: CpuDispatch,
  batchSize = 1,
) {
  if (
    !validLlamaSlots(batchSize, contextLength) ||
    !Number.isFinite(usableGiB) ||
    usableGiB <= 0 ||
    !Number.isSafeInteger(contextLength) ||
    contextLength < 256
  )
    return null;
  const layout = cpuLlamaLayout(model, weights, precision, dispatch, batchSize);
  if (!layout) return null;
  const workspace = layout.workAt(contextLength);
  const host = evaluateHostMemory(
    usableGiB,
    layout.weightsBytes / GIB,
    layout.cacheAt(contextLength) / GIB,
    workspace.host.totalBytes / GIB,
  );
  const maxContext = largestFittingContext(
    2_097_152,
    (n) => layout.requiredAt(n) <= host.usableBytes!,
  );
  return { host, workspace, profile: layout.profile, maxContext };
}
export type CpuLlamaPlan = NonNullable<ReturnType<typeof planCpuLlama>>;

interface SingleRequest {
  readonly model: DenseArchitecture;
  readonly weights: WeightBuckets;
  readonly budget: DeviceBudget;
  readonly hostGiB: number | null;
  readonly contextLength: number;
  readonly batchSize?: number;
  readonly precision: KvPrecisionId;
  readonly baseGiB: number;
  readonly gpu: LlamaGpu;
  readonly hostLayers: number | 'auto';
}

// All CPU blocks means CPU-only. Otherwise the output is a further GPU
// unit in addition to the repeating transformer blocks.
export function llamaGpuLayerFlag(layers: number, cpu: number) {
  return cpu === 0 ? 999 : cpu === layers ? 0 : layers - cpu + 1;
}

/** Fixed one-card placement. Only the prefix of CPU transformer blocks moves
 * with the slider. Their cache stays local. No simulated GPU-to-host paging.
 * Reserve the full estimated GPU workspace while any layers run there.
 * Host staging and scratch beyond the graph estimate remain unknown. */
export function planSingleLlama(req: SingleRequest) {
  const { model, weights, budget, contextLength, baseGiB, batchSize = 1 } = req;
  if (
    budget.pool !== 'discrete' ||
    !validLlamaSlots(batchSize, contextLength) ||
    !uniformAttention(model) ||
    weights.sparseTableGB ||
    llamaPlanIssue(model, req.precision)
  )
    return null;
  const w = llamaWeightLayout(weights, model.tieWordEmbeddings);
  if (!Number.isSafeInteger(w.total) || w.repeating <= 0 || w.repeating > w.total) return null;
  const cache = llamaCacheLayout(model, req.precision);
  const padded = usesPaddedBuffers(req.gpu);
  const cellsAt = (n: number) => llamaCacheLength(n) * batchSize;
  const conversionBytesPerCell = llamaKvConversionPerCell(model, req.precision, req.gpu);
  const cuda = cudaPromptProfile(model, weights, req.precision, req.gpu);
  const blocks = model.layers;
  const prefix = (k: number) =>
    weights.gguf?.blockOffsets[k] ?? Math.round((w.repeating * k) / blocks);
  const gpuWeights = (k: number) =>
    k === blocks
      ? 0
      : w.shared + w.output + w.repeating - prefix(k) + (padded ? w.padding(k, blocks, true) : 0);
  const workspaceAt = (k: number, n: number, cpuProfile: CpuExecutionProfile = null) =>
    planLlamaWorkspace(
      model,
      n,
      baseGiB,
      k === blocks ? [] : [{ layerCount: blocks - k, conversionBytesPerCell, cuda }],
      true,
      cpuProfile,
      undefined,
      batchSize,
    );
  const gpuRequired = (k: number, n: number, work = workspaceAt(k, n)) =>
    k === blocks
      ? 0
      : gpuWeights(k) + (blocks - k) * cache.perLayerAt(cellsAt(n), padded) + work.deviceBytes;
  // Check exact bytes instead of rounding the overflow into a layer count.
  // Each additional CPU block removes its own KV as well as its weights.
  let low = 0,
    high = blocks;
  while (low < high) {
    const k = Math.floor((low + high) / 2);
    if (gpuRequired(k, contextLength) <= budget.usableBytes) high = k;
    else low = k + 1;
  }
  const minimumHostLayers = low;
  const cpu =
    req.hostLayers === 'auto'
      ? minimumHostLayers
      : Math.min(blocks, Math.max(0, Math.trunc(req.hostLayers)));
  const gpu = blocks - cpu;
  const hostWeights = gpu === 0 ? w.total : w.input + prefix(cpu) + (cpu > 0 ? w.shared : 0);
  const hostCache = (n: number) => cache.hostTables + cpu * cache.perLayerAt(cellsAt(n));
  const cpuProfile = cpuExecutionProfile(model, weights, req.precision, cpu);
  const workspace = workspaceAt(cpu, contextLength, cpuProfile);
  const host = evaluateHostMemory(
    req.hostGiB,
    hostWeights / GIB,
    hostCache(contextLength) / GIB,
    workspace.host.totalBytes / GIB,
  );
  const memory = evaluateResidentMemory(
    budget,
    {
      weightsBytes: gpuWeights(cpu),
      cacheBytes: gpu * cache.perLayerAt(cellsAt(contextLength), padded),
      workspaceBytes: workspace.deviceBytes,
    },
    host.requiredBytes,
  );
  const maxContext = largestFittingContext(2_097_152, (n) => {
    const work = workspaceAt(cpu, n, cpuProfile);
    return (
      gpuRequired(cpu, n, work) <= budget.usableBytes &&
      (host.usableBytes === null ||
        hostWeights + hostCache(n) + work.host.totalBytes <= host.usableBytes)
    );
  });
  const status: 'oom' | 'fit' | 'tight' =
    host.status === 'oom' || memory.status === 'oom'
      ? 'oom'
      : host.status === 'tight' || memory.status === 'tight'
        ? 'tight'
        : 'fit';
  return {
    memory,
    host,
    workspace,
    status,
    maxContext,
    minimumHostLayers,
    hostLayers: cpu,
    gpuLayers: gpu,
    inputBytes: w.input,
    // A generic device link cannot reproduce a backend-specific allocation.
    // The raw limit also probes 512-row batches when this request is shorter.
    devicePaddingBytes:
      padded && gpu > 0 ? w.padding(cpu, blocks, true) + gpu * cache.paddingPerLayer : 0,
    allocatedTokens: llamaCacheLength(contextLength),
    blockCacheBytes: cpu * cache.perLayerAt(cellsAt(contextLength)) + memory.allocations.cacheBytes,
    gpuLayerFlag: llamaGpuLayerFlag(blocks, cpu),
  };
}

export type SingleLlamaPlan = NonNullable<ReturnType<typeof planSingleLlama>>;
