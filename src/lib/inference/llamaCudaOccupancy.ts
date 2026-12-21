// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

interface AttentionTile {
  readonly kernel: 'mma' | 'vec';
  readonly ncols1: number;
  readonly ncols2: number;
}

// 7b923e60, fattn-mma-f16.cuh:74–77,403–405,2093–2122. Dense D128
// GQA with two KV stages. The mask rows include four padded half2 values.
export function cudaD128MmaSharedBytes(ncols1: number, ncols2: number) {
  const batch = ncols1 * ncols2 === 8 ? 128 : 64;
  return 4 * (batch * (64 + 64) + ncols1 * (batch / 2 + 4));
}

/** Necessary upper bound for dense D128 launches on the verified targets.
 * A compiled kernel can occupy fewer blocks due to registers, static storage
 * and allocation granularity. Null leaves other architectures unclassified. */
export function cudaD128BlockLimit(cc: number, { kernel, ncols1, ncols2 }: AttentionTile) {
  if (cc !== 86 && cc !== 89) return null;
  // NVIDIA Ampere and Ada tuning guides, sections 1.4.1 and 1.4.2.
  // Both have 48 resident warps and 100 KiB shared per SM. CUDA reserves
  // 1 KiB per block. The vector path uses four warps per block.
  if (kernel === 'vec') return 48 / 4;
  const dynamicBytes = cudaD128MmaSharedBytes(ncols1, ncols2);
  return Math.floor((100 * 1024) / (dynamicBytes + 1024));
}
