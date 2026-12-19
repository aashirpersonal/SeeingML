// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture, KvPrecisionId } from './cache';
import type { LlamaGpu } from './llamaWorkspace';
import type { WeightBuckets } from './weights';

// Tested geometry of the reservation model. This is narrower than the
// set of valid configurations supported by the runtime.
export const CUDA_PROMPT_ROWS = 512;
const CUDA_MIN_GRAPH_BLOCKS = 4;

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

interface Shard {
  readonly blocks: number;
  readonly first: boolean;
  readonly lastBlock: boolean;
  readonly cpuPrefix: boolean;
  readonly copies: 1 | 4;
  readonly conversion: number;
  readonly mask: number;
  readonly profile: NonNullable<CudaPromptProfile>;
}

// The CPU buffer rounds the four-byte selector up to 32. In serial
// execution both lookups can coexist with the two embedding inputs.
// A CPU prefix also holds the residual and all three wide FFN results.
// CPU worker storage and the output logits are outside this graph.
export function cudaHostPromptReservation(
  model: DenseArchitecture,
  mask: number,
  cpuPrefix: boolean,
  copies: 1 | 4,
) {
  const hidden = 4 * CUDA_PROMPT_ROWS * model.hiddenDim;
  const inputs = mask + CUDA_PROMPT_ROWS * (4 + 8 + 8 + 4 + 4 + 8) + 32;
  if (cpuPrefix) return inputs + 5 * hidden + 3 * 4 * CUDA_PROMPT_ROWS * model.intermediateSize;
  return copies * (inputs + 2 * hidden) + 2 * hidden;
}

/** Replayed allocation order at 7b923e60, in bytes. Assumes 512 prompt
 * rows, one returned row, no graph reordering, Q,V,K expansion, local FA
 * and default rotations. Excludes pools, CPU worker and driver memory.
 *
 * ggml-alloc.c:206-252,688-884 allocates before releasing the last input.
 * A wide tensor can skip a freed region smaller than its destination.
 * ggml-cuda/fusion.cu:2635-2646,2776-2837 extends gate/up lifetimes and
 * reserves Q8_1 scratch. Gate retention affects live bytes but leaves
 * these high-water estimates unchanged within the supported profile. */
export function cudaPromptReservation(model: DenseArchitecture, shard: Shard) {
  const { blocks, first, lastBlock, cpuPrefix, copies, conversion, mask, profile } = shard;
  if (blocks === 0) {
    // A dedicated head receives the normalized gathered row. Only a
    // single-copy MUL can reuse that row. Logits align to 128 bytes.
    const rows = copies === 1 ? 1 : copies + 1;
    return rows * 4 * model.hiddenDim + Math.ceil((4 * model.vocabSize) / 128) * 128;
  }
  const rows = CUDA_PROMPT_ROWS;
  const hidden = 4 * rows * model.hiddenDim;
  const kv = 4 * rows * model.numKvHeads * model.headDim;
  const wide = 3 * 4 * rows * model.intermediateSize;
  const shared = mask + rows * (4 + 8 + 8) + (lastBlock ? 128 : 0);
  const scratch = profile.normScratch ? 9 * Math.ceil(model.hiddenDim / 512) * 512 : 0;
  const rotated = conversion > 0;
  const fitsHole = rotated && conversion <= hidden;
  const repeatedAttention = (scratch ? 6 : 5) * hidden + conversion;

  if (cpuPrefix) {
    // llama-context.cpp:3513-3528. No block norm pin at this width.
    // The CPU sends two residual inputs. At the next GPU boundary the
    // preceding GPU has already computed RMS, removing one scratch pair.
    if (blocks === 1) {
      let attention = 3 * hidden + 2 * kv;
      if (first && scratch) {
        // With two query heads per KV head the second projection
        // cannot share the same gap after the norm scratch is placed.
        attention = 4 * hidden + (2 * kv === hidden ? kv : 0);
        if (rotated) attention = fitsHole ? 5 * hidden : 6 * hidden + conversion;
      } else if (rotated) {
        attention = 5 * hidden + conversion;
      }
      // One block releases its mask before the FFN. Only the final
      // block gathers down to one row before computing the FFN.
      return Math.max(shared + attention, lastBlock ? 0 : 3 * hidden + wide);
    }
    // By the third local block a large rotation has displaced the
    // first card's wide destinations by one additional hidden tensor.
    const shifted = first && blocks >= 3 && scratch > 0 && conversion > hidden;
    const ffn = (shifted ? 4 : 3) * hidden + wide;
    return shared + Math.max(ffn, repeatedAttention + (shifted ? scratch : 0));
  }

  const mixed = 2 * hidden + 8 * rows;
  if (copies === 1) {
    // Single GPU. The mixed DUP stays above the incoming residual.
    const inputEnd = shared + mixed + 2 * hidden;
    const extra = rotated && scratch ? hidden : 0;
    return inputEnd + extra + Math.max(wide, 2 * hidden + conversion);
  }

  // Pipeline slots cannot be recycled. The first GPU alone receives
  // the two mixed inputs and retains the mixed DUP.
  const inputEnd = copies * (shared + hidden + (first ? mixed : 0)) + (first ? hidden : 0);
  const fullFfns = blocks - Number(lastBlock);
  if (fullFfns === 0) {
    let attention = 2 * hidden + 2 * kv;
    if (rotated) attention = fitsHole ? 3 * hidden : 4 * hidden + conversion;
    return inputEnd + scratch + attention;
  }
  // A short shard can finish before the free list reaches its repeated
  // layout. With two wide FFNs, only a small rotation retains the gap.
  let ffnOffset = 3 * hidden;
  if (fullFfns === 1) {
    if (!scratch || fitsHole) ffnOffset = 2 * hidden + scratch;
  } else if (fitsHole || (rotated && fullFfns >= 3)) {
    ffnOffset += scratch;
  }
  const attention = blocks === 1 ? 4 * hidden + scratch + conversion : repeatedAttention;
  return inputEnd + Math.max(ffnOffset + wide, attention);
}
