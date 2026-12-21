// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { uniformAttention, type DenseArchitecture } from './cache';
import { cudaD128MmaSharedBytes } from './llamaCudaOccupancy';
import { cudaKvAttention } from './llamaCudaKv';
import type { LlamaKvInputs } from './llamaKvRows';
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
    if (100 * tiles * p > 0x7fff_ffff) throw new RangeError('CUDA vector wave score overflow');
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
  const { rows, cells } = input;
  if (rows > 512 || cells < rows) throw new RangeError('Unsupported CUDA attention launch');
  const shape = {
    tokens: rows,
    rows: 0,
    span: cells,
    maskType: 'f16' as const,
    maskShape: [cells, rows, 1, 1] as const,
  };
  return cudaKvAttentionLaunch({ ...input, quantPair: true }, shape);
}

type KvLaunch = Omit<CudaAttentionInput, 'rows' | 'cells'> & {
  /** Whether the quantized K/V pair was compiled for the vector kernel. */
  readonly quantPair: boolean;
};
type KvShape = Pick<LlamaKvInputs, 'tokens' | 'span' | 'rows' | 'maskShape' | 'maskType'>;

/** One NVIDIA launch compiled for the device's own SM, aligned F16
 * causal mask with exactly one row per query. Shape describes a live
 * microbatch. Pool requests overlap, in order, and release in reverse.
 * Conversion is part of the FA graph allocation and stays out of buffers. */
export function cudaKvAttentionLaunch(input: KvLaunch, shape: KvShape) {
  const { cc, smCount, activeBlocksPerSm, headDim, numHeads, numKvHeads, precision, quantPair } =
    input;
  const {
    maskShape: [cells, rows, , groups],
    tokens,
    span,
  } = shape;
  const ratio = numHeads / numKvHeads;
  const attention = cudaKvAttention(
    input,
    precision,
    { cc, compiled: cc, flash: true, quantPair },
    span,
    shape,
  );
  if (
    !attention ||
    cc < 75 ||
    !Number.isInteger(smCount) ||
    smCount < 1 ||
    smCount > 1024 ||
    !Number.isInteger(activeBlocksPerSm) ||
    activeBlocksPerSm < 1 ||
    activeBlocksPerSm > 32 ||
    (input.sharedMemoryBytes !== undefined &&
      (!Number.isSafeInteger(input.sharedMemoryBytes) || input.sharedMemoryBytes < 48 * 1024)) ||
    tokens > 2048 ||
    rows > cells ||
    span > 2097152 ||
    (shape.rows > 0 && tokens > span)
  )
    throw new RangeError('Unsupported CUDA attention launch');

  const capacity = smCount * activeBlocksPerSm;
  const graphKvBytes = attention.conversionBytes;
  // fattn-common.cuh:915–932. A partial final query tile leaves
  // too few complete mask rows for the scan kernel.
  function maskScan(columns: number) {
    return (rows >= 1024 || groups > 1 || shape.rows > 0) && rows % columns === 0
      ? [4 * groups * (rows / columns)]
      : [];
  }
  if (attention.kernel === 'vec') {
    const tilesKV = cells / headDim;
    const tilesDst = numHeads * groups;
    if (tilesDst > 65535) throw new RangeError('CUDA vector launch exceeds grid.z');
    const blocks = vectorSplits(tilesDst, tilesKV, activeBlocksPerSm, capacity);
    const count = blocks * tilesDst * rows;
    const buffers = maskScan(rows);
    if (blocks > 1) buffers.push(4 * count * headDim, 8 * count);
    return {
      kernel: 'vec' as const,
      ncols1: rows,
      ncols2: 1,
      nbatchFA: headDim,
      tilesDst,
      tilesKV,
      blocks,
      graphKvBytes,
      buffers,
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
    input.sharedMemoryBytes < cudaD128MmaSharedBytes(ncols1, ncols2)
  )
    throw new RangeError('Insufficient per-block shared memory for CUDA attention');
  const nbatchFA = ncols === 8 ? 128 : 64;
  const tilesKV = Math.ceil(cells / nbatchFA);
  const tilesDst = Math.ceil(rows / ncols1) * Math.ceil(ratio / ncols2) * numKvHeads * groups;
  if (tilesKV * tilesDst > 0x7fff_ffff || tilesDst * 100 > 0x7fff_ffff)
    throw new RangeError('CUDA attention tile count overflow');
  const buffers = maskScan(ncols1);
  const waves = Math.ceil(tilesDst / capacity);
  let blocks = tilesDst;
  // GB10 with async KV preload and a scanned mask prefers whole tiles
  // at 75% efficiency or higher (fattn-common.cuh:956–971).
  const preferWhole = cc === 121 && buffers.length > 0;
  if ((cc >= 89 && !preferWhole) || Math.floor((100 * tilesDst) / (capacity * waves)) < 75) {
    const raw = Math.min(capacity, tilesKV * tilesDst);
    const rounded = raw - (raw % tilesDst);
    const loss = Math.floor((100 * (raw - rounded)) / raw);
    blocks = loss <= 5 ? rounded : raw;
  }
  // More blocks than tiles can still require a uniform split reduction.
  if (tilesDst % blocks !== 0) buffers.push(8 * blocks * ncols * (2 + headDim / 2));
  return {
    kernel: 'mma' as const,
    ncols1,
    ncols2,
    nbatchFA,
    tilesDst,
    tilesKV,
    blocks,
    graphKvBytes,
    buffers,
  };
}
