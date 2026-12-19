// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { uniformAttention, type DenseArchitecture } from './cache';
import { cudaDenseUsesVector } from './llamaCudaKv';
import type { LlamaGpu } from './llamaWorkspace';

// 7b923e60, ggml-cuda/fattn.cu:845–892. This only rules out impossible
// equal-width pairs. A supported width alone cannot prove kernel availability.
export function llamaCudaAttentionIssue(model: DenseArchitecture, gpu: LlamaGpu) {
  if (gpu.vendor !== 'nvidia' || gpu.id === 'custom' || !uniformAttention(model)) return null;
  if ([40, 64, 72, 80, 96, 112, 128, 256].includes(model.headDim)) return null;
  const group =
    model.attentionType === 'mha'
      ? 1
      : model.attentionType === 'mqa'
        ? model.numHeads
        : model.numHeads / model.numKvHeads;
  // Volta chooses the largest power-of-two divisor. The 512-wide
  // kernel has no single-column variant (fattn.cu:462–502).
  if (
    model.headDim === 512 &&
    Number.isInteger(group) &&
    group >= 2 &&
    (gpu.computeCapability !== 'sm_70' || group % 2 === 0)
  )
    return null;
  return `CUDA Flash Attention cannot run equal K and V head widths of ${model.headDim} in this llama.cpp build. Try CPU-only execution.`;
}

export interface CudaAttentionInput {
  /** Native NVIDIA target, e.g. 86 for SM 8.6. */
  readonly cc: number;
  readonly smCount: number;
  /** Opt-in per-block limit, when checking a concrete device profile. */
  readonly sharedMemoryBytes?: number;
  /** Occupancy of the selected kernel at its actual dynamic shared-memory size. */
  readonly activeBlocksPerSm: number;
  readonly headDim: 64 | 128;
  readonly numHeads: number;
  readonly numKvHeads: number;
  readonly rows: number;
  /** Live, padded KV span for this launch. */
  readonly cells: number;
  readonly precision: 'fp16' | 'q4' | 'q8';
}

// Preserve the integer score and first winner on ties. Stop only at
// the *next* wave after reaching 95 percent, even if a split is good now.
function vectorSplits(tiles: number, limit: number, active: number, capacity: number) {
  let best = 0,
    bestWaves = 0,
    blocks = Math.min(active, limit);
  for (let p = blocks; p <= limit; p++) {
    const waves = Math.ceil((tiles * p) / capacity);
    if (best >= 95 && waves > bestWaves) break;
    const score = Math.floor((100 * tiles * p) / (waves * capacity));
    if (score > best) {
      bestWaves = waves;
      best = score;
      blocks = p;
    }
  }
  return blocks;
}

/** 7b923e60, ggml-cuda/fattn.cu:821–983, fattn-common.cuh:910–1034.
 * One dense sequence with shared aligned causal mask, equal K/V, default
 * compiled pairs, no bias, sparse gather or indexed rows. Each call
 * describes one launch. Only buffers go to the pool, in allocation order.
 * graphKvBytes is already part of graph storage. */
export function cudaAttentionLaunch(input: CudaAttentionInput) {
  const { cc, smCount, activeBlocksPerSm, headDim, numHeads, numKvHeads, rows, cells, precision } =
    input;
  const ratio = numHeads / numKvHeads;
  if (
    ![75, 80, 86, 87, 89, 90, 100, 110, 120, 121].includes(cc) ||
    ![smCount, activeBlocksPerSm, numHeads, numKvHeads, rows, cells, ratio].every(
      (n) => Number.isInteger(n) && n > 0,
    ) ||
    smCount > 1024 ||
    (input.sharedMemoryBytes !== undefined &&
      (!Number.isSafeInteger(input.sharedMemoryBytes) || input.sharedMemoryBytes < 48 * 1024)) ||
    activeBlocksPerSm > 32 ||
    numHeads > 512 ||
    ratio < 2 ||
    ratio > 16 ||
    (headDim !== 64 && headDim !== 128) ||
    rows > 512 ||
    cells < rows ||
    cells > 2097152 ||
    cells % 256 !== 0 ||
    !['fp16', 'q4', 'q8'].includes(precision)
  )
    throw new RangeError('Unsupported CUDA attention launch');

  const capacity = smCount * activeBlocksPerSm;
  const quantized = precision !== 'fp16';
  const vector = cudaDenseUsesVector(cc, quantized, ratio, cells, rows, 1);
  if (vector) {
    const tilesKV = cells / headDim;
    const blocks = vectorSplits(numHeads, tilesKV, activeBlocksPerSm, capacity);
    const count = blocks * numHeads * rows;
    return {
      kernel: 'vec' as const,
      ncols1: rows,
      ncols2: 1,
      nbatchFA: headDim,
      tilesDst: numHeads,
      tilesKV,
      blocks,
      graphKvBytes: 0,
      buffers: blocks === 1 ? [] : [4 * count * headDim, 8 * count],
    };
  }

  const ncols2 = Math.min(8, 2 ** Math.ceil(Math.log2(ratio)));
  const ncols = Math.min(
    cc === 75 ? 32 : 64,
    Math.max(8, 2 ** Math.ceil(Math.log2(rows * ncols2))),
  );
  const ncols1 = ncols / ncols2;
  // fattn-mma-f16.cuh:403–405,2093–2122. Within this profile only
  // the 8-column, D128, two-stage kernel can exceed the 48 KiB floor.
  // K and V share two stages, plus ncols1 rows of the padded half2 mask.
  if (
    input.sharedMemoryBytes !== undefined &&
    cc >= 80 &&
    headDim === 128 &&
    ncols === 8 &&
    input.sharedMemoryBytes < 65536 + 272 * ncols1
  )
    throw new RangeError('Insufficient per-block shared memory for CUDA attention');
  const nbatchFA = ncols === 8 ? 128 : 64;
  const tilesKV = Math.ceil(cells / nbatchFA);
  const tilesDst = Math.ceil(rows / ncols1) * Math.ceil(ratio / ncols2) * numKvHeads;
  const waves = Math.ceil(tilesDst / capacity);
  let blocks = tilesDst;
  if (cc >= 89 || Math.floor((100 * tilesDst) / (capacity * waves)) < 75) {
    const raw = Math.min(capacity, tilesKV * tilesDst);
    const rounded = raw - (raw % tilesDst);
    const loss = Math.floor((100 * (raw - rounded)) / raw);
    blocks = loss <= 5 ? rounded : raw;
  }
  // More blocks than tiles can still require a uniform split reduction.
  const fixup = tilesDst % blocks !== 0;
  return {
    kernel: 'mma' as const,
    ncols1,
    ncols2,
    nbatchFA,
    tilesDst,
    tilesKV,
    blocks,
    graphKvBytes: quantized ? 4 * headDim * numKvHeads * cells : 0,
    buffers: fixup ? [8 * blocks * ncols * (2 + headDim / 2)] : [],
  };
}
