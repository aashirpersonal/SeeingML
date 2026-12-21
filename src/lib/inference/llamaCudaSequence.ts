// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { uniformAttention, type DenseArchitecture } from './cache';
import type { GgufInventory } from './ggufModel';
import { GGUF_PROJECTIONS } from './ggufPrompt';
import { cudaAttentionLaunch, type CudaAttentionInput } from './llamaCudaAttention';
import { cudaLaunchEvents } from './llamaCudaExecution';
import { cudaQuantProjection, type CudaQuantInput, type CudaQuantLaunch } from './llamaCudaMatrix';
import type { CudaPoolEvent } from './llamaCudaPool';
import { supportsLlamaPrompt } from './llamaGraph';
import { llamaCudaSchedule, type CudaCliStartup } from './llamaCudaSchedule';

export type CudaSequenceModel = DenseArchitecture & {
  readonly gguf?: Pick<GgufInventory, 'prompt' | 'cpuMatrices'>;
  readonly maxContext: number;
};

export interface CudaSequenceRequest {
  readonly contextLength: number;
  readonly promptTokens: number;
  /** One prompt call returning the last token, or separate calls each
   * requesting the last token of their chunk. Decode always returns one. */
  readonly outputSelection: 'last' | 'per-chunk';
  readonly precision: CudaAttentionInput['precision'];
  readonly device: Pick<CudaQuantInput, 'cc' | 'compiled' | 'smCount' | 'sharedMemoryBytes'>;
  /** Occupancy for each successive attention shape, including decode. */
  readonly activeBlocksPerSm: readonly number[];
  /** All otherwise eligible weighted norms have conversion scratch on stream zero. */
  readonly normScratch: boolean;
  /** Adjacency, layout, dependency and alias checks passed for matching pairs. */
  readonly gateEligible: boolean;
}

type Projection = (typeof GGUF_PROJECTIONS)[number] | 'output';
export interface CudaPhaseLaunch {
  readonly phase: number;
  readonly layer: number | null;
  readonly role: Projection | 'attention';
  readonly rows: number;
  readonly ggmlType: number | null;
  readonly scratchHit: boolean;
  readonly gateEligible: boolean;
  readonly path: CudaQuantLaunch['path'] | 'mma' | 'vec';
  /** Gate/up fusion only. A fused launch is recorded once, under ffn_gate. */
  readonly fusion: boolean;
  readonly buffers: readonly number[];
}

interface Phase {
  readonly rows: number;
  readonly cells: number;
  readonly outputs: number;
  readonly firstLaunch: number;
  readonly launchCount: number;
  readonly firstEvent: number;
  readonly eventCount: number;
}

/** ggml-org/llama.cpp 7b923e60. Conditional pool requests for the quantized
 * projections and Flash Attention of one cold, dense Llama prompt followed
 * by one decode. One native NVIDIA device, CPU embedding lookup, all blocks
 * and output on stream zero. Separate KV, no indexing, graph reordering,
 * replay, adapters or speculation. Use a fixed placement with one reserved
 * output. Graph storage (including KV conversions) never enters this trace.
 * This is neither a complete device peak nor a maximum-context predicate. */
export function traceLlamaCudaSequence(model: CudaSequenceModel, request: CudaSequenceRequest) {
  const { phases, launches, events } = expandLlamaCudaCalls(model, request);
  return { phases, launches, events };
}

/** Expand potential host work before CUDA graph replay. Occupancy is
 * checked across all calls on the device, including startup and replay. */
export function expandLlamaCudaCalls(
  model: CudaSequenceModel,
  request: CudaSequenceRequest,
  cli?: CudaCliStartup,
) {
  const { numHeads, numKvHeads } = model;
  const { device, promptTokens, contextLength, precision, outputSelection, activeBlocksPerSm } =
    request;
  const { dispatch, headDim } = llamaCudaDispatch(model, request);
  const calls = llamaCudaSchedule(
    promptTokens,
    contextLength,
    model.maxContext,
    outputSelection,
    cli,
  );
  if (!Array.isArray(activeBlocksPerSm) || activeBlocksPerSm.length !== calls.length)
    throw new RangeError('Invalid CUDA sequence or missing phase evidence');

  const phases: Phase[] = [];
  const launches: CudaPhaseLaunch[] = [];
  const events: CudaPoolEvent[] = [];
  function emit(launch: CudaPhaseLaunch) {
    launches.push(launch);
    events.push(...cudaLaunchEvents(launch, { stream: 0 }));
  }

  for (const [phase, { rows, cells, outputs }] of calls.entries()) {
    const firstLaunch = launches.length;
    const firstEvent = events.length;
    const attention = cudaAttentionLaunch({
      cc: device.cc,
      smCount: device.smCount,
      sharedMemoryBytes: device.sharedMemoryBytes,
      activeBlocksPerSm: activeBlocksPerSm[phase],
      headDim,
      numHeads,
      numKvHeads,
      rows,
      cells,
      precision,
    });

    dispatch(phase, rows, outputs, attention, activeBlocksPerSm[phase], emit);
    phases.push({
      rows,
      cells,
      outputs,
      firstLaunch,
      launchCount: launches.length - firstLaunch,
      firstEvent,
      eventCount: events.length - firstEvent,
    });
  }
  return { calls, phases, launches, events };
}

/** Projection order for one fixed device and model. The caller selects
 * attention for the resolved KV geometry and supplies its occupancy.
 * Only execute this visitor on host dispatches, including capture. */
export function llamaCudaDispatch(
  model: CudaSequenceModel,
  request: Pick<CudaSequenceRequest, 'device' | 'precision' | 'normScratch' | 'gateEligible'>,
  hostLayers = 0,
) {
  const { gguf, headDim, numKvHeads, hiddenDim: h, intermediateSize: f } = model;
  const matrices = gguf?.cpuMatrices;
  const { device, precision } = request;
  if (
    !Number.isInteger(hostLayers) ||
    hostLayers < 0 ||
    hostLayers > model.layers ||
    !matrices ||
    gguf?.prompt?.architecture !== 'llama' ||
    gguf.prompt.normScratch !== true ||
    !uniformAttention(model) ||
    !supportsLlamaPrompt(model, { gguf }, precision) ||
    (headDim !== 64 && headDim !== 128) ||
    !Array.isArray(matrices.blocks) ||
    matrices.blocks.length !== model.layers ||
    model.layers > 256 ||
    !device ||
    device.compiled !== device.cc
  )
    throw new RangeError('Expected a dense quantized Llama GGUF and native CUDA target');

  if (typeof request.normScratch !== 'boolean' || typeof request.gateEligible !== 'boolean')
    throw new RangeError('Invalid CUDA launch evidence');
  const kv = numKvHeads * headDim;
  const occupancy = new Map<string, number>();
  const dispatch = (
    phase: number,
    rows: number,
    outputs: number,
    attention: ReturnType<typeof cudaAttentionLaunch> | null,
    activeBlocksPerSm: number | undefined,
    emit: (launch: CudaPhaseLaunch) => void,
  ) => {
    if (!Number.isInteger(outputs) || outputs < 0 || outputs > rows)
      throw new RangeError('Invalid CUDA output row count');
    // fattn-common.cuh:945–947. The device and precision are fixed here.
    // The same kernel tile has the same threads and dynamic shared memory,
    // even when the number of tiles or the live KV span differs.
    // A device owning just the output runs no attention kernel.
    if (hostLayers < model.layers) {
      if (!attention || activeBlocksPerSm === undefined)
        throw new RangeError('Missing device attention');
      const tile = [attention.kernel, attention.ncols1, attention.ncols2].join('/');
      if (occupancy.has(tile) && occupancy.get(tile) !== activeBlocksPerSm)
        throw new RangeError('Inconsistent occupancy for the same CUDA attention kernel');
      occupancy.set(tile, activeBlocksPerSm);
    }

    function project(
      layer: number | null,
      role: Projection,
      ggmlType: number,
      count: number,
      outputWidth: number,
      gateEligible = false,
    ) {
      // Only Q,V,K, gate/up and the output head read a converted norm.
      const normReady =
        request.normScratch && count <= 8 && role !== 'attn_output' && role !== 'ffn_down';
      const { path, fusion, buffers, scratchHit } = cudaQuantProjection(
        {
          ...device,
          ggmlType,
          rows: count,
          inputWidth: role === 'ffn_down' ? f : h,
          outputWidth,
          gateEligible,
        },
        normReady,
      );
      emit({
        phase,
        layer,
        role,
        rows: count,
        ggmlType,
        scratchHit,
        gateEligible,
        path,
        fusion,
        buffers,
      });
      return fusion;
    }

    // Keep absolute indices. K-family mixtures can change with layer.
    for (let layer = hostLayers; layer < model.layers; layer++) {
      if (!attention) throw new RangeError('Missing device attention');
      const block = matrices.blocks[layer];
      if (!Array.isArray(block) || block.length !== GGUF_PROJECTIONS.length)
        throw new RangeError('Incomplete GGUF projection directory');
      const [q, k, v, o, gate, up, down] = block;
      // llama-graph.cpp:3565–3567 expands V before K.
      project(layer, 'attn_q', q, rows, h);
      project(layer, 'attn_v', v, rows, kv);
      project(layer, 'attn_k', k, rows, kv);
      emit({
        phase,
        layer,
        role: 'attention',
        rows,
        ggmlType: null,
        scratchHit: false,
        gateEligible: false,
        path: attention.kernel,
        fusion: false,
        buffers: attention.buffers,
      });
      project(layer, 'attn_output', o, rows, h);
      // models/llama.cpp:162–165 gathers after O in the last block.
      // ggml-cuda.cu:2803–2807 skips empty nodes, even with COMPUTE set.
      const count = layer === model.layers - 1 ? outputs : rows;
      if (!count) continue;
      const fused = project(layer, 'ffn_gate', gate, count, f, request.gateEligible && gate === up);
      if (!fused) project(layer, 'ffn_up', up, count, f);
      project(layer, 'ffn_down', down, count, h);
    }
    if (outputs) project(null, 'output', matrices.output, outputs, model.vocabSize);
  };
  return { dispatch, headDim } as const;
}
