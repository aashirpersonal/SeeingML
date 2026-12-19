// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture, KvPrecisionId } from './cache';
import type { LlamaGpu } from './llamaWorkspace';
import type { WeightBuckets } from './weights';

// Tested geometry of the reservation model. This is narrower than the
// set of valid configurations supported by the runtime.
export const CUDA_PROMPT_ROWS = 512;
export const CUDA_MIN_GRAPH_BLOCKS = 4;

/** Default CUDA graph at ggml-org/llama.cpp 7b923e60. Imports require
 * actual separate projection tensors. Catalog entries describe a nominal
 * recipe. Neither implies that a particular fused kernel executes. */
export function cudaPromptProfile(
  model: DenseArchitecture,
  weights: WeightBuckets,
  precision: KvPrecisionId,
  gpu?: LlamaGpu,
) {
  const scratch = weights.gguf
    ? weights.gguf.prompt?.normScratch
    : model.llamaGraph
      ? weights.nominalNormScratch
      : undefined;
  if (
    scratch === undefined ||
    model.layers < CUDA_MIN_GRAPH_BLOCKS ||
    !gpu ||
    gpu.vendor !== 'nvidia' ||
    gpu.id === 'custom' ||
    !/^sm_\d+$/.test(gpu.computeCapability ?? '') ||
    Number(gpu.computeCapability?.slice(3)) < 75 ||
    !['fp16', 'q4', 'q8'].includes(precision)
  )
    return null;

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
    return null;
  return { normScratch: scratch };
}

export type CudaPromptProfile = ReturnType<typeof cudaPromptProfile>;

/** Closed form of the replayed allocation order, in bytes. Assumes
 * 512 prompt rows, a single returned row, no graph reordering, Q,V,K
 * expansion, local FA and default rotations. Excludes CUDA pools and driver
 * memory. This is a reservation estimate, distinct from peak live data.
 *
 * ggml-alloc.c:206-252,688-884 allocates before releasing the last input.
 * A later wide tensor can skip a freed region smaller than its destination.
 * ggml-cuda/fusion.cu:2635-2646,2776-2837 extends gate/up lifetimes and
 * reserves Q8_1 scratch. Gate retention changes live bytes but does not
 * change these high-water estimates within the supported profile. */
export function cudaPromptReservation(
  model: DenseArchitecture,
  maskBytes: number,
  conversionBytes: number,
  cards: number,
  index: number,
  profile: NonNullable<CudaPromptProfile>,
) {
  const rows = CUDA_PROMPT_ROWS;
  const hidden = 4 * rows * model.hiddenDim;
  const ffn = 4 * rows * model.intermediateSize;
  const rotated = conversionBytes > 0;
  const scratch = profile.normScratch;
  const selector = index === cards - 1 ? 128 : 0;
  const shared = maskBytes + rows * (4 + 8 + 8) + selector;
  const mixed = 2 * hidden + 8 * rows;

  if (cards === 1) {
    // All crossings arrive together. Mixed DUP is above the incoming
    // residual, mixed rows, lookup and indices. A rotated query with
    // scratch pushes the next large allocation up by one hidden tensor.
    const inputEnd = shared + mixed + hidden + hidden;
    const extra = rotated && scratch ? hidden : 0;
    return inputEnd + extra + Math.max(3 * ffn, 2 * hidden + conversionBytes);
  }

  // Pipeline crossing slots cannot be recycled. The first card alone
  // receives the two mixed inputs and retains the mixed DUP. The FFN's
  // three wide destinations follow three hidden-width allocations.
  const first = index === 0;
  const inputEnd = 4 * (shared + hidden + (first ? mixed : 0)) + (first ? hidden : 0);
  const normBytes = scratch ? 9 * Math.ceil(model.hiddenDim / 512) * 512 : 0;
  const feedForward = 3 * hidden + 3 * ffn + (rotated ? normBytes : 0);
  const attention = (scratch ? 6 : 5) * hidden + conversionBytes;
  return inputEnd + Math.max(feedForward, attention);
}
