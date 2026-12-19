// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  ELEMENT_BYTES,
  kvElementsPerTokenPerLayer,
  type KvPrecisionId,
  type DenseArchitecture,
  uniformAttention,
} from './cache';
import { evaluateHostMemory } from './hostMemory';
import {
  GIB,
  evaluateResidentMemory,
  largestFittingContext,
  type DeviceBudget,
} from './residentMemory';
import type { WeightBuckets } from './weights';
import { estimateWorkspaceBytes } from './workspace';

// llama.cpp 7b923e60af99239b876f33c192b736623ab573cf, single sequence.
// src/llama-context.cpp caps n_ubatch *before* padding n_ctx. Physical
// microbatch, cache positions and the number of requests are distinct.
export const LLAMA_BATCH = 2048;
export const LLAMA_UBATCH = 512;
export const llamaCacheLength = (n: number) => Math.ceil(n / 256) * 256;

export function llamaCacheIssue(model: DenseArchitecture, precision?: KvPrecisionId) {
  if (
    uniformAttention(model) &&
    (precision === 'q4' || precision === 'q8') &&
    model.headDim % 32 !== 0
  ) {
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
  const tokenPerLayer = kvElementsPerTokenPerLayer(model) * ELEMENT_BYTES[precision];
  const perLayerAt = (n: number) => llamaCacheLength(n) * tokenPerLayer + rotationPerLayer;
  return { perLayerAt, hostTables, rotationPerLayer, tokenPerLayer };
}

// src/llama-model.cpp assigns the input to CPU and the output to the
// final device. A tied matrix needs a second copy across distinct buffers.
export function llamaWeightLayout(weights: WeightBuckets, tied: boolean) {
  const total = Math.round(weights.totalWeightsGB * GIB);
  const repeating = Math.round(weights.transformerLayersGB * GIB);
  const shared = weights.gguf?.sharedBytes ?? 0;
  const nonBlock = total - repeating - shared;
  const input = Math.min(nonBlock, Math.round(weights.inputEmbeddingGB * GIB));
  return { total, repeating, input, shared, output: tied ? nonBlock : nonBlock - input };
}

export function llamaWorkspaceBytes(
  model: DenseArchitecture,
  length: number,
  executors: number,
  baseGiB: number,
) {
  return estimateWorkspaceBytes({
    layers: model.layers,
    hiddenDim: model.hiddenDim,
    contextLength: Math.min(length, LLAMA_UBATCH),
    batchSize: 1,
    executors,
    baseBytes: baseGiB * GIB,
    serving: false,
  });
}

interface SingleRequest {
  readonly model: DenseArchitecture;
  readonly weights: WeightBuckets;
  readonly budget: DeviceBudget;
  readonly hostGiB: number | null;
  readonly contextLength: number;
  readonly precision: KvPrecisionId;
  readonly baseGiB: number;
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
 * Host staging and extra CPU scratch in a mixed graph remain unknown. */
export function planSingleLlama(req: SingleRequest) {
  const { model, weights, budget, contextLength, baseGiB } = req;
  if (
    budget.pool !== 'discrete' ||
    !uniformAttention(model) ||
    weights.sparseTableGB ||
    llamaCacheIssue(model, req.precision)
  )
    return null;
  const w = llamaWeightLayout(weights, model.tieWordEmbeddings);
  if (!Number.isSafeInteger(w.total) || w.repeating <= 0 || w.repeating > w.total) return null;
  const cache = llamaCacheLayout(model, req.precision);
  const blocks = model.layers;
  const prefix = (k: number) =>
    weights.gguf?.blockOffsets[k] ?? Math.round((w.repeating * k) / blocks);
  const gpuWeights = (k: number) =>
    k === blocks ? 0 : w.shared + w.output + w.repeating - prefix(k);
  const gpuRequired = (k: number, n: number) =>
    k === blocks
      ? 0
      : gpuWeights(k) +
        (blocks - k) * cache.perLayerAt(n) +
        llamaWorkspaceBytes(model, n, 1, baseGiB);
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
  const hostCache = (n: number) => cache.hostTables + cpu * cache.perLayerAt(n);
  const hostWorkspace = (n: number) => (gpu === 0 ? llamaWorkspaceBytes(model, n, 1, 0.25) : 0);
  const host = evaluateHostMemory(
    req.hostGiB,
    hostWeights / GIB,
    hostCache(contextLength) / GIB,
    hostWorkspace(contextLength) / GIB,
  );
  const memory = evaluateResidentMemory(
    budget,
    {
      weightsBytes: gpuWeights(cpu),
      cacheBytes: gpu * cache.perLayerAt(contextLength),
      workspaceBytes: gpu === 0 ? 0 : llamaWorkspaceBytes(model, contextLength, 1, baseGiB),
    },
    host.requiredBytes,
  );
  const maxContext = largestFittingContext(
    2_097_152,
    (n) =>
      gpuRequired(cpu, n) <= budget.usableBytes &&
      (host.usableBytes === null ||
        hostWeights + hostCache(n) + hostWorkspace(n) <= host.usableBytes),
  );
  const status: 'oom' | 'fit' | 'tight' =
    host.status === 'oom' || memory.status === 'oom'
      ? 'oom'
      : host.status === 'tight' || memory.status === 'tight'
        ? 'tight'
        : 'fit';
  return {
    memory,
    host,
    status,
    maxContext,
    minimumHostLayers,
    hostLayers: cpu,
    gpuLayers: gpu,
    inputBytes: w.input,
    allocatedTokens: llamaCacheLength(contextLength),
    blockCacheBytes: blocks * cache.perLayerAt(contextLength),
    gpuLayerFlag: llamaGpuLayerFlag(blocks, cpu),
  };
}

export type SingleLlamaPlan = NonNullable<ReturnType<typeof planSingleLlama>>;
