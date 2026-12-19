// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// llama.cpp 7b923e60. These describe the selected CPU binary and enabled
// operators. A CPU family name cannot establish these capabilities.
const kernels = [
  'plain',
  'avx-tiled',
  'avx2-repack',
  'avx512-repack', // includes AVX2, excludes AMX
  'neon-basic', // non-Apple AArch64 without dot product or i8mm
  'neon-i8mm', // i8mm without dot product
  'neon-repack', // dot product with or without i8mm
] as const;

export type CpuKernel = (typeof kernels)[number];

export function isCpuKernel(kernel: CpuKernel) {
  return kernels.includes(kernel);
}

export function usesCpuRepack(kernel: CpuKernel) {
  return kernel !== 'plain' && kernel !== 'avx-tiled';
}

export function usesCpuTiles(kernel: CpuKernel) {
  return kernel === 'avx-tiled' || kernel === 'avx2-repack' || kernel === 'avx512-repack';
}

/** ggml-cpu/repack.cpp:4929–5164,5213–5225. Only dense 2D MUL_MAT
 * with host F32 activations and F32 result. Output is ne[1]. SVE can
 * change tile geometry without changing eligibility in the NEON profiles.
 * Call after GGUF validation. GET_ROWS, vectors and norms never use this. */
export function repacksCpuMatrix(type: number, output: number, kernel: CpuKernel) {
  if (!Number.isSafeInteger(output) || output <= 0 || output % 4 !== 0) return false;
  if (kernel === 'avx2-repack' || kernel === 'avx512-repack') {
    return (
      output % 8 === 0 &&
      ([2, 12, 20].includes(type) || (type === 10 && kernel === 'avx512-repack'))
    );
  }
  if (kernel === 'neon-basic') return type === 2 || type === 8;
  if (kernel !== 'neon-repack' && kernel !== 'neon-i8mm') return false;
  if (type === 2 || type === 8) return true;
  if (type === 20) return kernel === 'neon-repack';
  return output % 8 === 0 && [12, 13, 14].includes(type);
}
