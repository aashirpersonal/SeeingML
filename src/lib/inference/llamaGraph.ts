// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture, KvPrecisionId } from './cache';
import type { GgufInventory } from './ggufModel';

/** Geometry verified for the standard three-branch text graph at 7b923e60.
 * Host planning is independent of GPU capability for CPU-only launches. */
export function supportsLlamaPrompt(
  model: DenseArchitecture,
  weights: { readonly gguf?: Pick<GgufInventory, 'prompt'> },
  precision: KvPrecisionId,
) {
  if (
    !(weights.gguf ? weights.gguf.prompt : model.llamaGraph) ||
    model.layers < 4 ||
    !['fp16', 'q4', 'q8'].includes(precision)
  )
    return false;
  // Outside the replayed geometry the lifetime floor remains useful.
  // Wider queries, small FFNs and narrow KV can change free-list reuse.
  const { hiddenDim: h, intermediateSize: f, headDim, numHeads, numKvHeads } = model;
  if (
    model.attentionType !== 'gqa' ||
    ![64, 128].includes(headDim) ||
    numHeads * headDim !== h ||
    numHeads % numKvHeads !== 0 ||
    numHeads < 2 * numKvHeads ||
    numHeads > 16 * numKvHeads ||
    h < 512 ||
    h > 16384 ||
    h % 128 !== 0 ||
    f < 3 * h ||
    f > 8 * h ||
    f % 128 !== 0 ||
    model.vocabSize > 256000
  )
    return false;
  return true;
}

// CPU/CUDA_Host align each index tensor independently. The two lookup
// destinations coexist with the original embedding inputs. A CPU block
// also needs a residual and three wide FFN destinations. The 256–512
// row prompt dominates the one-row decode within this geometry.
export function hostPromptReservation(
  model: DenseArchitecture,
  mask: number,
  rows: number,
  cpuBlocks: boolean,
  copies: 1 | 4,
) {
  const align = (n: number) => 32 * Math.ceil(n / 32);
  const inputs = mask + 3 * (align(4 * rows) + align(8 * rows)) + 32;
  const hidden = 4 * rows * model.hiddenDim;
  if (cpuBlocks) return inputs + 5 * hidden + 12 * rows * model.intermediateSize;
  return copies * (inputs + 2 * hidden) + 2 * hidden;
}

/** Simultaneous payloads for the dense, causal Llama/Qwen prompt graph at
 * ggml-org/llama.cpp 7b923e60af99239b876f33c192b736623ab573cf. Assume
 * discrete buffers, host token lookup, local RoPE / FA and independent slots.
 * The last block gathers one row per output before its feed-forward stage.
 * This is a proxy for other dense graphs. Excludes alignment, allocator
 * holes, optional fusion dependencies and allocations outside the graph. */
export function llamaPromptGraph(
  model: DenseArchitecture,
  cells: number,
  rows: number,
  hostLayers: number,
  schedulerCopies: 1 | 4,
  outputs = 1,
) {
  const { hiddenDim: h, intermediateSize: f, vocabSize: vocab } = model;
  const hidden = 4 * rows * h;
  const queryAndResult = 8 * rows * model.numHeads * model.headDim;
  const maskBytes = 2 * cells * rows;
  // One FP16 mask, position (I32), K and V indices (I64) per block device.
  // One I32 selector per output on the device running the last block.
  const shared = maskBytes + rows * (4 + 8 + 8);
  const selector = 4 * outputs;
  const projectionBytes = 4 * outputs * (h + vocab);
  const attentionBytes = maskBytes + hidden + queryAndResult;
  const ffnRow = 4 * Math.max(h + 3 * f, 2 * h + 2 * f);
  const feedForwardBytes = shared + rows * ffnRow;

  // llama-graph.cpp:188–197,2854–2980, ggml.c:7623–7634. Text-only
  // reservation still builds the vector and mixed embedding branches.
  // Two token vectors (I32), two FP32 inputs and mixed row slots (I64).
  // Both GET_ROWS results coexist. A serial graph may release one ID
  // vector first. The unused raw embedding and mixed DUP stay allocated.
  const hostInputBytes = shared + selector + 2 * hidden + rows * (4 + 4 + 8);
  const lookups =
    schedulerCopies * hostInputBytes + 2 * hidden - (schedulerCopies === 1 ? 4 * rows : 0);
  const cpuOnly = hostLayers === model.layers;
  const hostFloorBytes =
    hostLayers === 0
      ? lookups
      : Math.max(
          lookups,
          2 * hidden +
            Math.max(
              attentionBytes,
              cpuOnly && hostLayers === 1 ? outputs * ffnRow : feedForwardBytes + selector,
              cpuOnly ? projectionBytes : 0,
            ),
        );

  // models/llama.cpp:126–182,210–227. Only the last block gathers before
  // its FFN. Attention, FFN and output projection can reuse storage.
  function deviceFloor(
    blocks: number,
    firstLayer: number,
    output: boolean,
    conversionBytes: number,
  ) {
    const first = firstLayer === 0;
    const last = firstLayer + blocks === model.layers;
    const head = output ? projectionBytes : 0;
    const ffn = (last && blocks === 1 ? outputs : rows) * ffnRow;
    const mixedDup = first ? hidden : 0;
    if (schedulerCopies === 1) {
      if (!blocks) return head;
      // Only a later local block keeps the shared inputs live through
      // the first FFN. At the last attention the mask alone suffices.
      // Omit joint split-entry staging. A backend can subdivide a shard.
      return (
        mixedDup + Math.max(attentionBytes + conversionBytes, (blocks > 1 ? shared : 0) + ffn, head)
      );
    }

    // ggml-backend.cpp:1859–1958,2122–2158, ggml-alloc.c:688–884.
    // One protected set per distinct crossing and receiver. A dedicated
    // head gets just the gathered hidden rows, followed by its weighted norm.
    if (!blocks) return output ? schedulerCopies * 4 * h * outputs + head : 0;
    const mixedInputs = first ? 2 * hidden + 8 * rows : 0;
    const slot = shared + hidden + mixedInputs + (last ? selector : 0);
    // The first residual is already in the incoming slot. A later block
    // has its own residual. The FP16 KV conversion belongs to FA only.
    const attention = queryAndResult + (blocks > 1 ? hidden : 0) + conversionBytes;
    return schedulerCopies * slot + mixedDup + Math.max(attention, ffn, head);
  }

  return {
    hostFloorBytes,
    deviceFloor,
    detail: {
      schedulerCopies,
      maskBytes,
      attentionBytes,
      feedForwardBytes,
      projectionBytes,
      hostInputBytes,
    },
  };
}
