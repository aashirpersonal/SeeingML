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
import { LLAMA_BATCH, LLAMA_UBATCH, llamaCacheLength } from './llamaWorkspace';

type Model = DenseArchitecture & {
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
interface Launch {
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
export function traceLlamaCudaSequence(model: Model, request: CudaSequenceRequest) {
  const { gguf, headDim, numHeads, numKvHeads, hiddenDim: h, intermediateSize: f } = model;
  const matrices = gguf?.cpuMatrices;
  const { device, promptTokens, contextLength, precision, outputSelection, activeBlocksPerSm } =
    request;
  if (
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

  const chunks = Math.ceil(promptTokens / LLAMA_UBATCH);
  if (
    !Number.isSafeInteger(promptTokens) ||
    promptTokens < 1 ||
    promptTokens > LLAMA_BATCH ||
    !Number.isSafeInteger(contextLength) ||
    !Number.isSafeInteger(model.maxContext) ||
    contextLength > model.maxContext ||
    contextLength < LLAMA_UBATCH ||
    contextLength <= promptTokens ||
    !['last', 'per-chunk'].includes(outputSelection) ||
    typeof request.normScratch !== 'boolean' ||
    typeof request.gateEligible !== 'boolean' ||
    !Array.isArray(activeBlocksPerSm) ||
    activeBlocksPerSm.length !== chunks + 1
  )
    throw new RangeError('Invalid CUDA sequence or missing phase evidence');

  const phases: Phase[] = [];
  const launches: Launch[] = [];
  const events: CudaPoolEvent[] = [];
  const kv = numKvHeads * headDim;
  function emit(launch: Launch) {
    launches.push(launch);
    events.push(...cudaLaunchEvents(launch, { stream: 0 }));
  }

  const occupancy = new Map<string, number>();
  let consumed = 0;
  for (let phase = 0; phase <= chunks; phase++) {
    const firstLaunch = launches.length;
    const firstEvent = events.length;
    const rows = phase === chunks ? 1 : Math.min(LLAMA_UBATCH, promptTokens - consumed);
    consumed += rows;
    // llama-kv-cache.cpp:1316–1331. Only the live prefix is visible.
    const cells = llamaCacheLength(consumed);
    const outputs = outputSelection === 'per-chunk' || consumed >= promptTokens ? 1 : 0;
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

    // fattn-common.cuh:945–947. The device and precision are fixed here.
    // The same kernel tile has the same threads and dynamic shared memory,
    // even when the number of tiles or the live KV span differs.
    const tile = [attention.kernel, attention.ncols1, attention.ncols2].join('/');
    if (occupancy.has(tile) && occupancy.get(tile) !== activeBlocksPerSm[phase])
      throw new RangeError('Inconsistent occupancy for the same CUDA attention kernel');
    occupancy.set(tile, activeBlocksPerSm[phase]);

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

    for (let layer = 0; layer < model.layers; layer++) {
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
  return { phases, launches, events };
}
