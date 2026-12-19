// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture } from './cache';

/** Simultaneous payloads for the dense, causal Llama/Qwen prompt graph at
 * ggml-org/llama.cpp 7b923e60af99239b876f33c192b736623ab573cf. Assume
 * discrete buffers, host token lookup, local RoPE / FA and one output row.
 * This is a proxy for other dense graphs. Excludes alignment, allocator
 * holes, optional fusion dependencies and allocations outside the graph. */
export function llamaPromptGraph(
  model: DenseArchitecture,
  cells: number,
  rows: number,
  hostLayers: number,
  schedulerCopies: 1 | 4,
) {
  const { hiddenDim: h, intermediateSize: f, vocabSize: vocab } = model;
  const hidden = 4 * rows * h;
  const queryAndResult = 8 * rows * model.numHeads * model.headDim;
  const maskBytes = 2 * cells * rows;
  // One FP16 mask, position (I32), K and V indices (I64) per block device.
  // One I32 output selector on the device running the last block.
  const shared = maskBytes + rows * (4 + 8 + 8);
  const selector = 4;
  const projectionBytes = 4 * (h + vocab);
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
              cpuOnly && hostLayers === 1 ? ffnRow : feedForwardBytes + selector,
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
    const ffn = (last && blocks === 1 ? 1 : rows) * ffnRow;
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
    // head gets just the gathered hidden row, followed by its weighted norm.
    if (!blocks) return output ? schedulerCopies * 4 * h + head : 0;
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
