// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { kvElementsPerTokenPerLayer, type DenseArchitecture, type KvPrecisionId } from './cache';
import { llamaCudaAttentionIssue } from './llamaCudaAttention';
import { CUDA_PROMPT_ROWS, cudaPromptReservation, type CudaPromptProfile } from './llamaCudaGraph';
import { cpuExecution, type CpuDispatch, type CpuExecutionProfile } from './llamaCpu';
import { hostPromptReservation, llamaPromptGraph } from './llamaGraph';
import { GIB } from './residentMemory';
import { estimateWorkspaceBytes } from './workspace';
import { LLAMA_UBATCH, llamaCacheLength, llamaServerContext } from './llamaContext';
import { llamaOutputBuffers, llamaTextOutput } from './llamaOutput';

export { LLAMA_BATCH, LLAMA_UBATCH, llamaCacheLength } from './llamaContext';
export { llamaTextOutput } from './llamaOutput';

// Local llama-cli, one sequence, causal text generation, -fa on, no draft.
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
  graphReservationBytes: number | null,
  output = 0,
  executionBytes = 0,
) {
  const graphEstimateBytes = Math.max(
    graphFloorBytes,
    graphReservationBytes ?? 0,
    allowance - runtimeReserveBytes - executionBytes,
  );
  return {
    runtimeReserveBytes,
    graphFloorBytes,
    graphReservationBytes,
    graphEstimateBytes,
    totalBytes: runtimeReserveBytes + graphEstimateBytes + executionBytes + output,
  };
}

export interface LlamaGpu {
  readonly id: string;
  readonly vendor: string;
  readonly computeCapability?: string;
}

// Native CUDA tensor-core prefill, ordinary equal-width K/V and no indexed
// bias. At the CLI's 256+ prompt rows, Volta and later select MMA_F16.
// ggml-cuda.cu:1430-1436, fattn.cu:845-892,949-999,1051-1088 and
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
    ![64, 96, 128, 256, 512].includes(model.headDim) ||
    (model.headDim === 512 && llamaCudaAttentionIssue(model, gpu) !== null)
  )
    return 0;
  return 2 * kvElementsPerTokenPerLayer(model);
}

export interface WorkspaceShard {
  readonly layerCount: number;
  readonly conversionBytesPerCell: number;
  readonly cuda?: CudaPromptProfile;
}

/** Conditional live tensor payloads in bytes. Assumes ordinary dense gated
 * Llama/Qwen blocks, FP32 activations and local attention on each executor.
 * A proxy for other dense profiles or backends. Fusion, allocator rounding,
 * staging and driver allocations preclude a process peak guarantee.
 * shards lists repeating blocks in execution order, including a possible
 * output-only last GPU. An empty list means the fixed -ngl 0 fallback.
 * For a fixed CPU prefix and device order, deviceAt can price any legal
 * contiguous shard without constructing the rest of that placement. */
export function llamaWorkspaceSizing(
  model: DenseArchitecture,
  length: number,
  baseGiB: number,
  shards: readonly WorkspaceShard[],
  pipelineAvailable = true,
  cpu: CpuExecutionProfile = null,
  dispatch?: CpuDispatch,
  batchSize = 1,
) {
  const server = batchSize > 1 ? llamaServerContext(length, batchSize) : null;
  const { batchTokens, hostOutputBytes, hostIdBytes } = server
    ? llamaOutputBuffers(model.vocabSize, server)!
    : llamaTextOutput(model.vocabSize, length);
  // Separate streams use a per-stream mask width across the whole prompt.
  // Converting a quantized cache to F16 can touch all streams at once.
  const u = server?.prefill.tokens ?? Math.min(batchTokens, LLAMA_UBATCH);
  const cells = server?.cellsPerStream ?? llamaCacheLength(length);
  const conversionCells = server?.totalCells ?? cells;
  const count = shards.length;
  const gpuBlocks = shards.reduce((sum, shard) => sum + shard.layerCount, 0);
  const hostLayers = model.layers - gpuBlocks;

  // llama-context.cpp:606–640,1023–1041, ggml/CMakeLists.txt:188. Price
  // the initial request for a standard discrete build with async events,
  // KV on the layer device, no overrides or extra accelerator backends.
  // A failed prompt reserve can retry serially. Never assume a retry fits.
  const parallel = pipelineAvailable && count > 1 && hostLayers === 0;
  const graph = llamaPromptGraph(
    model,
    cells,
    u,
    hostLayers,
    parallel ? 4 : 1,
    server?.prefill.outputs,
  );

  // The whole placement must match the replay. A CPU prefix disables
  // pipelining. A serial retry of a full two-card plan is a separate graph.
  const cpuPrefix = hostLayers > 0;
  const cudaLayout =
    (count === 1 || (count === 2 && (parallel || cpuPrefix))) &&
    shards[0].layerCount > 0 &&
    shards.every((s) => s.cuda);
  const { maskBytes, schedulerCopies } = graph.detail;
  // The calibrated single-slot traces cannot stand in for server graphs.
  // Keep the parallel inverse on monotone live payloads and allowances.
  const reserveCuda = !server && cudaLayout && u === CUDA_PROMPT_ROWS;
  const reserveHost = !server && u >= 256 && (cudaLayout || (!count && cpu !== null));
  const hostReservation = reserveHost
    ? hostPromptReservation(model, maskBytes, u, cpuPrefix, schedulerCopies)
    : null;
  // No CLI thread counts or CPU dispatch are guaranteed by a GPU choice.
  // Keep execution separate from the graph and inside any larger allowance.
  const execution = reserveHost && cpuPrefix && cpu ? cpuExecution(cpu, u, dispatch) : null;
  const executionBytes = execution?.executionBytes ?? (cpuPrefix ? null : 0);
  const base = baseGiB * GIB;
  const allowance = llamaWorkspaceAllowance(model, u, count, baseGiB);
  const variable = allowance - count * base;
  // Round cumulative boundaries before subtracting. A single GPU retains
  // the entire allowance even when some blocks run on the host.
  function cumulative(boundary: number, layer: number) {
    if (boundary === 0) return 0;
    if (boundary === count) return allowance;
    return Math.round(base * boundary + (variable * (layer - hostLayers)) / gpuBlocks);
  }
  function deviceAt(i: number, firstLayer: number, blocks: number) {
    const { conversionBytesPerCell, cuda } = shards[i];
    const local = cumulative(i + 1, firstLayer + blocks) - cumulative(i, firstLayer);
    const runtime = Math.round(base * (i + 1)) - Math.round(base * i);
    // An output-only last GPU leaves the final transformer block on its predecessor.
    const output = i === count - 1;
    const kvConversionBytes = blocks ? conversionCells * conversionBytesPerCell : 0;
    const floor = graph.deviceFloor(blocks, firstLayer, output, kvConversionBytes);
    const graphReservationBytes =
      reserveCuda && cuda
        ? cudaPromptReservation(model, {
            blocks,
            first: i === 0,
            lastBlock: firstLayer + blocks === model.layers,
            cpuPrefix,
            copies: schedulerCopies,
            conversion: kvConversionBytes,
            mask: maskBytes,
            profile: cuda,
          })
        : null;
    return {
      // Context charts replay these shards at other prompt widths.
      layerCount: blocks,
      cuda,
      conversionBytesPerCell,
      kvConversionBytes,
      ...executor(runtime, local, floor, graphReservationBytes),
    };
  }
  const host = {
    execution,
    executionBytes,
    ...executor(
      count ? 0 : Math.round(0.25 * GIB),
      count ? 0 : llamaWorkspaceAllowance(model, u, 1, 0.25),
      graph.hostFloorBytes,
      hostReservation,
      hostOutputBytes + hostIdBytes,
      executionBytes ?? 0,
    ),
  };
  return {
    batchTokens,
    // The reserve graph can round up to equal slot runs beyond the configured microbatch.
    microbatchTokens: server?.microbatchTokens ?? u,
    ...graph.detail,
    hostOutputBytes,
    hostIdBytes,
    host,
    hostLayers,
    deviceAt,
  };
}

export function planLlamaWorkspace(
  model: DenseArchitecture,
  length: number,
  baseGiB: number,
  shards: readonly WorkspaceShard[],
  pipelineAvailable = true,
  cpu: CpuExecutionProfile = null,
  dispatch?: CpuDispatch,
  batchSize = 1,
) {
  const { hostLayers, deviceAt, ...detail } = llamaWorkspaceSizing(
    model,
    length,
    baseGiB,
    shards,
    pipelineAvailable,
    cpu,
    dispatch,
    batchSize,
  );
  let first = hostLayers;
  const devices = shards.map(({ layerCount }, i) => {
    const device = deviceAt(i, first, layerCount);
    first += layerCount;
    return device;
  });
  return {
    ...detail,
    devices,
    deviceBytes: devices.reduce((total, d) => total + d.totalBytes, 0),
  };
}
export type LlamaWorkspace = ReturnType<typeof planLlamaWorkspace>;
