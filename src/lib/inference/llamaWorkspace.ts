// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { kvElementsPerTokenPerLayer, type DenseArchitecture, type KvPrecisionId } from './cache';
import { GIB } from './residentMemory';
import { estimateWorkspaceBytes } from './workspace';

// ggml-org/llama.cpp 7b923e60af99239b876f33c192b736623ab573cf.
// Local llama-cli, one sequence, causal text generation, -fa on, no draft.
// src/llama-context.cpp:363-369,441-454 caps both batches before padding.
export const LLAMA_BATCH = 2048;
export const LLAMA_UBATCH = 512;
export const llamaCacheLength = (n: number) => Math.ceil(n / 256) * 256;

// Preserve the inherited allowance for unmodeled scratch. A live graph
// can exceed the allowance. Never add the same graph to the allowance.
export function llamaWorkspaceAllowance(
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

function executor(
  runtimeReserveBytes: number,
  allowance: number,
  graphFloorBytes: number,
  output = 0,
) {
  const graphEstimateBytes = Math.max(graphFloorBytes, allowance - runtimeReserveBytes);
  return {
    runtimeReserveBytes,
    graphFloorBytes,
    graphEstimateBytes,
    totalBytes: runtimeReserveBytes + graphEstimateBytes + output,
  };
}

export interface LlamaGpu {
  readonly id: string;
  readonly vendor: string;
  readonly computeCapability?: string;
}

// Native CUDA tensor-core prefill, ordinary equal-width K/V and no indexed
// bias. At the CLI's 256+ prompt rows, Volta and later select MMA_F16.
// ggml-cuda.cu:1430-1436, fattn.cu:845-854,949-999,1051-1088 and
// fattn-common.cuh:84-114 append one FP16 copy of each non-F16 cache to
// the attention result. CPU, other kernels and unknown devices are unpriced.
export function llamaKvConversionPerCell(
  model: DenseArchitecture,
  precision: KvPrecisionId,
  gpu?: LlamaGpu,
) {
  if (
    gpu?.vendor !== 'nvidia' ||
    gpu.id === 'custom' ||
    !/^sm_\d+$/.test(gpu.computeCapability ?? '') ||
    Number(gpu.computeCapability?.slice(3)) < 70 ||
    (precision !== 'q4' && precision !== 'q8') ||
    ![64, 96, 128, 256].includes(model.headDim)
  )
    return 0;
  return 2 * kvElementsPerTokenPerLayer(model);
}

interface WorkspaceShard {
  readonly layerCount: number;
  readonly conversionBytesPerCell: number;
}

/** Conditional live tensor payloads in bytes. Assumes ordinary dense gated
 * Llama/Qwen blocks, FP32 activations and local attention on each executor.
 * A proxy for other dense profiles or backends. Fusion, allocator rounding,
 * staging and driver allocations preclude a process peak guarantee.
 * shards lists repeating blocks in execution order, including a possible
 * output-only last GPU. An empty list means the fixed -ngl 0 fallback. */
export function planLlamaWorkspace(
  model: DenseArchitecture,
  length: number,
  baseGiB: number,
  shards: readonly WorkspaceShard[],
) {
  const { hiddenDim: h, intermediateSize: f, vocabSize: vocab } = model;
  const batchTokens = Math.min(length, LLAMA_BATCH);
  const u = Math.min(batchTokens, LLAMA_UBATCH);
  const cells = llamaCacheLength(length);
  const maskBytes = 2 * cells * u;

  // server-context.cpp:50-69,1250-1253 and common/speculative.cpp:3349-3358
  // cap prompt outputs at one for this CLI. src/llama-context.cpp:2870-2955
  // reserves a separate host logit row even if the projection is on GPU.
  // Scope is backend buffers. CPU metadata (including the n_batch output
  // index vector in llama-context.cpp:2918-2921) stays outside this ledger.
  const hostOutputBytes = 4 * vocab;
  const projectionBytes = 4 * (h + vocab);
  // FP16 mask, FP32 input embeddings, token and position (I32), K and V
  // indices (I64), one output index (I32). Inputs live together on the host.
  // llama-graph.cpp:33-50,2878-2885,3080-3085, llama-kv-cache.cpp:1588-1613,
  // ggml-backend.cpp:1410-1415, ggml-alloc.c:785-823.
  const hostInputBytes = maskBytes + u * (4 * h + 2 * 4 + 2 * 8) + 4;

  // ggml-alloc.c:22-49,780-884, llama-graph.cpp:2227-2284,3245-3288
  // and models/llama.cpp:126-182. Residual + query + FA result, or residual
  // + both projections + SwiGLU. Only the final FFN gathers a single row.
  // The final projection can reuse attention storage. Take the largest phase.
  const attentionBytes = maskBytes + 4 * u * (h + 2 * model.numHeads * model.headDim);
  const ffnRowBytes = 4 * Math.max(h + 3 * f, 2 * h + 2 * f);
  const feedForwardBytes = maskBytes + u * ffnRowBytes;
  const floor = (blocks: number, output: boolean, finalBlock: boolean, conversion: number) =>
    Math.max(
      blocks ? attentionBytes + conversion : 0,
      blocks > Number(finalBlock) ? feedForwardBytes : blocks ? ffnRowBytes : 0,
      output ? projectionBytes : 0,
    );

  const count = shards.length;
  // The host prefix runs first. A GPU before an output-only card can own
  // the final repeating block even when only a suffix is on the GPUs.
  const gpuBlocks = shards.reduce((sum, shard) => sum + shard.layerCount, 0);
  const base = baseGiB * GIB;
  const allowance = llamaWorkspaceAllowance(model, length, count, baseGiB);
  const variable = allowance - count * base;
  let end = 0;
  let previous = 0;
  const devices = shards.map(({ layerCount: blocks, conversionBytesPerCell }, i) => {
    // The single-card policy retains the whole scratch budget on partial
    // offload. Split plans round at cumulative boundaries to conserve bytes.
    end += blocks;
    const cumulative =
      i === count - 1 ? allowance : Math.round(base * (i + 1) + (variable * end) / gpuBlocks);
    const local = cumulative - previous;
    previous = cumulative;
    const runtime = Math.round(base * (i + 1)) - Math.round(base * i);
    // An output-only last GPU leaves the final transformer block on its predecessor.
    const output = i === count - 1;
    const kvConversionBytes = blocks ? cells * conversionBytesPerCell : 0;
    const graph = floor(blocks, output, end === gpuBlocks, kvConversionBytes);
    return {
      layerCount: blocks,
      conversionBytesPerCell,
      kvConversionBytes,
      ...executor(runtime, local, graph),
    };
  });
  const host = executor(
    count ? 0 : Math.round(0.25 * GIB),
    count ? 0 : llamaWorkspaceAllowance(model, length, 1, 0.25),
    Math.max(hostInputBytes, floor(model.layers - end, count === 0, count === 0, 0)),
    hostOutputBytes,
  );
  return {
    batchTokens,
    microbatchTokens: u,
    maskBytes,
    attentionBytes,
    feedForwardBytes,
    projectionBytes,
    hostInputBytes,
    hostOutputBytes,
    host,
    devices,
    deviceBytes: devices.reduce((total, d) => total + d.totalBytes, 0),
  };
}
export type LlamaWorkspace = ReturnType<typeof planLlamaWorkspace>;
