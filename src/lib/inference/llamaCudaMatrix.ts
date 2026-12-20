// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

/** One dense quantized weight projection in ggml-org/llama.cpp 7b923e60.
 * The caller supplies the actual dispatch conditions for aligned contiguous
 * weights and F32 activations, one channel/sample, default NVIDIA kernels,
 * no splits within the matrix, adapters, tensor scales or forced BLAS.
 * Scoped to 1–512 rows and up to 1,024 SMs like cudaAttentionLaunch. */
export interface CudaQuantInput {
  /** CUDA device and highest compatible compiled target in SM notation, e.g. 86. */
  readonly cc: number;
  readonly compiled: number;
  readonly smCount: number;
  /** Opt-in shared memory per block (smpbo), in bytes. */
  readonly sharedMemoryBytes: number;
  /** Width of one weight row, number of weight rows and activation row count. */
  readonly inputWidth: number;
  readonly outputWidth: number;
  readonly rows: number;
  /** Tensor type from the GGUF directory, independent of the file recipe. */
  readonly ggmlType: number;
  /** Confirmed MMVQ Q8_1 lookup hit on stream zero in this execution. */
  readonly scratchHit: boolean;
  /** Adjacent, identical-layout gate/up weights of the same type sharing
   * one input and precision. Unswapped SwiGLU, no biases, graph fusion enabled
   * and all dependency and memory overlap checks passed. */
  readonly gateEligible: boolean;
}

export interface CudaQuantLaunch {
  readonly path: 'mmvq' | 'few' | 'mmq';
  /** True means this one launch replaces both gate and up projections. */
  readonly fusion: boolean;
  /** MMQ tile width, zero for other kernels. */
  readonly J: number;
  /** Simultaneous raw pool requests in allocation order. Free in reverse order. */
  readonly buffers: readonly number[];
}

// All line numbers below refer to ggml/src/ggml-cuda at the revision above.
// mmq.cu:406–461 intersected with the quantized types in ggufReader.ts.
// Keep partial coverage such as IQ1_M (MMVQ only) outside this profile.
const types32 = new Set([2, 3, 6, 7, 8, 20]);
const types256 = new Set([10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23]);
const architectures = new Set([75, 80, 86, 87, 89, 90, 100, 110, 120, 121]);
const maxInt = 2 ** 31 - 1;

export function cudaProjectionBlock(type: number) {
  return types32.has(type) ? 32 : types256.has(type) ? 256 : 0;
}
export function cudaProjectionTarget(cc: number) {
  return architectures.has(cc);
}

function validate(x: CudaQuantInput) {
  const { inputWidth, outputWidth, rows, ggmlType, cc, compiled, smCount, sharedMemoryBytes } = x;
  if (!architectures.has(cc) || !architectures.has(compiled) || compiled > cc)
    throw new RangeError('Unsupported CUDA architecture or compiled target');
  if (
    ![inputWidth, outputWidth, rows, smCount, sharedMemoryBytes].every(
      (n) => Number.isInteger(n) && n > 0 && n <= maxInt,
    ) ||
    // Widths cover the dense projection and vocabulary limits of ggufModel.ts.
    rows > 512 ||
    smCount > 1024 ||
    inputWidth > 262144 ||
    outputWidth > 2097152 ||
    sharedMemoryBytes < 48 * 1024 ||
    typeof x.scratchHit !== 'boolean' ||
    typeof x.gateEligible !== 'boolean'
  )
    throw new RangeError('Invalid CUDA projection dimensions, device limits or launch flags');
  const block = cudaProjectionBlock(ggmlType);
  if (!block || inputWidth % block !== 0)
    throw new RangeError('Unsupported GGML matrix type or partial quantization block');
  return block;
}

// mmq-few.cu:26–98,1349–1358,1617–1730. One group spans eight columns.
// In the two-group case a tall tile can use one 256-element unit per
// ring stage, allowing a width that would otherwise fail the 512 check.
const fewMinimum = new Map([
  [8, 5], // Q8_0
  [11, 3], // Q3_K
  [12, 4], // Q4_K
  [13, 3], // Q5_K
  [14, 4], // Q6_K
  [20, 4], // IQ4_NL
  [21, 5], // IQ3_S
  [23, 6], // IQ4_XS
]);

function fewGroups(x: CudaQuantInput) {
  const { cc, compiled, ggmlType: type, inputWidth, outputWidth, rows, smCount } = x;
  const minimum = fewMinimum.get(type);
  if (!minimum || compiled < 80 || inputWidth < 2048 || rows > 24) return 0;
  if (cc === 121) {
    if (compiled !== 121 || rows < (type === 20 || type === 23 ? 8 : 2)) return 0;
  } else if (rows < minimum) return 0;
  const groups = Math.ceil(rows / 8);
  const tall = groups === 2 && outputWidth >= 32 * smCount && type !== 8 && type !== 14;
  const stage = type === 14 || groups === 3 || tall ? 256 : 512;
  return inputWidth % stage === 0 ? groups : 0;
}

// mmvq.cu:348–398 and mmvq.cuh:4. These thresholds use device CC.
function vectorRows(type: number, cc: number) {
  if (cc === 87 && type >= 10 && type <= 14) return 1;
  if (cc === 89 && type === 10) return 4;
  if (cc === 89 && type === 11) return 6;
  if (cc === 120 && type >= 10 && type <= 12) return 5;
  if (cc === 120 && type === 13) return 6;
  if (cc === 120 && type === 14) return 7;
  if (cc === 121 && type === 10) return 6;
  return 8;
}

function padding(J: number) {
  return Math.ceil((144 * J) / 1024) * 1024;
}

// mm.cuh:41–49, mmq-config.cuh:43–60,143–181,336–360, mmq.cu:143–170.
// mmq-config-ampere.cuh and the non-FP4 Blackwell path use I=128, K=256,
// 256 threads and stream-K. Ties keep the smallest eligible J.
const regularJ = [8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128];
const fallbackJ = [8, 16, 32, 64, 128];
const fusedTypes = new Set([8, 12, 13, 14, 23]);

function tileWidth(x: CudaQuantInput) {
  const { rows, ggmlType: type, outputWidth, sharedMemoryBytes } = x;
  const stride = type === 10 ? 100 : [11, 17, 22].includes(type) ? 84 : 76;
  let best = 0;
  let tiles = Infinity;
  for (const J of outputWidth % 128 ? fallbackJ : regularJ) {
    const shared = 4 * (128 * stride + J) + padding(J);
    const count = Math.ceil(rows / J);
    if (shared <= sharedMemoryBytes && count < tiles) {
      tiles = count;
      best = J;
    }
  }
  if (!best) throw new RangeError('No MMQ tile fits the declared shared memory');
  return best;
}

function efficient(tiles: number, smCount: number) {
  const slots = Math.ceil(tiles / smCount) * smCount;
  return tiles * 100 >= slots * 90;
}

/** mm.cu:467–511 dispatches few-row MMQ ahead of MMVQ and regular MMQ.
 * Excludes graph reservations, allocator rounding, cuBLAS and driver memory. */
export function cudaQuantLaunch(input: CudaQuantInput): CudaQuantLaunch {
  return launch(input, false);
}

/** A converted norm may be available before we know which kernel wins.
 * Only a vector kernel can consume it. Keep observed hits strict above. */
export function cudaQuantProjection(input: Omit<CudaQuantInput, 'scratchHit'>, normReady: boolean) {
  if (typeof normReady !== 'boolean' || (normReady && (input.inputWidth > 16384 || input.rows > 8)))
    throw new RangeError('Invalid CUDA norm scratch availability');
  const result = launch({ ...input, scratchHit: false }, normReady);
  return { ...result, scratchHit: normReady && result.path === 'mmvq' };
}

function launch(input: CudaQuantInput, normReady: boolean): CudaQuantLaunch {
  const block = validate(input);
  const { inputWidth, outputWidth, rows, ggmlType, smCount, scratchHit, gateEligible } = input;
  const groups = fewGroups(input);
  const vector = !groups && rows <= vectorRows(ggmlType, input.cc);
  // fusion.cu:2720–2748,2776–2837 and norm.cu:999–1028. A scratch
  // reservation alone cannot establish a hit. Only MMVQ consults it.
  if (scratchHit && (!vector || inputWidth > 16384))
    throw new RangeError('Q8_1 scratch hit is impossible on this launch');

  if (groups) {
    // mmq-few.cu:26–96,1331–1339. Only Q8_0 with one or two groups
    // exceeds the 48 KiB floor. Four warps, two stages, 16 rows, two
    // units per stage, eight 34-byte blocks per unit. This is on-chip.
    if (ggmlType === 8 && groups <= 2 && input.sharedMemoryBytes < 69632)
      throw new RangeError('Insufficient per-block shared memory for few-row Q8_0');
    // quantize.cuh:26–31 and mmq-few.cu:1527–1579, 144 int4 per 256 values.
    const bytes = (inputWidth / 256) * groups * 144 * 16;
    return { path: 'few', fusion: false, J: 0, buffers: [bytes] };
  }

  // mmvq.cu:1763–1774 and mmq.cu:236–284. Both layouts use 36 B per
  // 32 values. Only regular MMQ adds a full tile of final read padding.
  const payload = Math.ceil(inputWidth / 512) * 512 * (36 / 32) * rows;
  if (vector) {
    // fusion.cu:156–188,1115–1126,2370–2412. MMVQ can also fuse types
    // without an MMQ gate kernel, such as Q5_0.
    return {
      path: 'mmvq',
      fusion: gateEligible && rows === 1,
      J: 0,
      buffers: scratchHit || normReady ? [] : [payload],
    };
  }

  const J = tileWidth(input);
  const buffers = [payload + padding(J)];
  const columns = Math.ceil(rows / J);
  // fusion.cu:244–312 and mmq.cu:540–559. A fused tile outputs 64 rows
  // and returns before stream-K allocation.
  const fusion =
    gateEligible &&
    fusedTypes.has(ggmlType) &&
    outputWidth % 128 === 0 &&
    efficient(columns * (outputWidth / 64), smCount);
  if (fusion) return { path: 'mmq', fusion, J, buffers };

  // mmq.cuh:1041–1133. The conversion stays allocated until after fixup.
  const tiles = columns * Math.ceil(outputWidth / 128);
  if (tiles * (inputWidth / block) >= 2 ** 30)
    throw new RangeError('MMQ launch exceeds the stream-K counter range');
  if (!efficient(tiles, smCount)) {
    const blocks = Math.min(smCount, tiles * Math.ceil(inputWidth / 256));
    if (tiles % blocks !== 0) buffers.push(blocks * J * 128 * 4);
  }
  return { path: 'mmq', fusion, J, buffers };
}
