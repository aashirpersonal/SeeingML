// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

type InputType = 'f32' | 'f16' | 'bf16';

/** ggml-org/llama.cpp 7b923e60. Only for a confirmed cuBLAS route after
 * ggml-cuda/mm.cu:436–520. Contiguous 2D NVIDIA projections with F32
 * activations and output. Shapes alone do not establish dispatch. */
export interface CudaBlasInput {
  readonly cc: number; // sm_86 → 86
  readonly inputWidth: number;
  readonly outputWidth: number;
  readonly rows: number;
  readonly weight: InputType | 'q4_k' | 'iq1_m';
  /** Compile-time CUBLAS_VER_MAJOR and CUBLAS_VER_MINOR. */
  readonly cublasVersion: readonly [number, number];
  /** Runtime device flag from ggml-cuda.cu:372–393,465–470. */
  readonly preferFp32Acc?: boolean;
  readonly precision?: 'default' | 'f32' | 'bf16';
  /** Resolved GGML_CUDA_CUBLAS_COMPUTE_TYPE. */
  readonly override?: 'auto' | InputType;
  /** Single F32 weight scale passed as alpha when supported. */
  readonly scalarScale?: boolean;
}

export interface CudaBlasLaunch {
  /** Pool requests in allocation order. Release each in reverse order. */
  readonly buffers: readonly number[];
  /** Access this stream's handle after this many pool requests. */
  readonly handle: { readonly after: number; readonly workspaceBytes: number };
}

const mib = 2 ** 20;

function validate(input: CudaBlasInput) {
  const { cc, inputWidth: k, outputWidth: n, rows, weight, cublasVersion } = input;
  if (
    ![70, 75, 80, 86, 87, 89, 90, 100, 110, 120, 121].includes(cc) ||
    !Array.isArray(cublasVersion) ||
    cublasVersion.length !== 2 ||
    !Number.isSafeInteger(cublasVersion[0]) ||
    !Number.isSafeInteger(cublasVersion[1]) ||
    cublasVersion[0] < 11 ||
    cublasVersion[1] < 0
  )
    throw new RangeError('Unsupported CUDA architecture or cuBLAS headers');
  if (
    ![k, n, rows].every((x) => Number.isSafeInteger(x) && x > 0 && x <= 0x7fffffff) ||
    n === 1 ||
    rows <= 16 ||
    !Number.isSafeInteger(4 * (k * n + k * rows + n * rows) + 4)
  )
    throw new RangeError('Unsupported dense cuBLAS shape');

  const quantized = weight === 'q4_k' || weight === 'iq1_m';
  const prefer = input.preferFp32Acc;
  if (
    !['f16', 'bf16', 'f32', 'q4_k', 'iq1_m'].includes(weight) ||
    (quantized && k % 256 !== 0) ||
    (quantized && cc >= 80 && cc !== 121 && prefer === undefined) ||
    (prefer !== undefined &&
      (typeof prefer !== 'boolean' || (cc < 80 && prefer) || (cc === 121 && !prefer))) ||
    (input.precision !== undefined && !['default', 'f32', 'bf16'].includes(input.precision)) ||
    (input.override !== undefined && !['auto', 'f32', 'f16', 'bf16'].includes(input.override)) ||
    (input.override === 'bf16' && cc < 80) ||
    (input.scalarScale !== undefined && typeof input.scalarScale !== 'boolean')
  )
    throw new RangeError('Unsupported cuBLAS type or precision settings');
}

// mm.cu:338–380 and common-arch.cuh:55–72. At >16 rows on these devices,
// BF16 weights without fast BF16 convert to F32. The environment wins last.
function gemmInputType(input: CudaBlasInput): InputType {
  const { cc, weight, precision, override } = input;
  if (override && override !== 'auto') return override;
  if (precision === 'f32' || weight === 'f32') return 'f32';
  if (precision === 'bf16' || weight === 'bf16') return cc >= 80 ? 'bf16' : 'f32';
  if (weight !== 'f16' && (cc === 121 || input.preferFp32Acc)) return 'bf16';
  return 'f16';
}

/** Each yield is one GEMM. Finish releasing its buffers before advancing.
 * All yields for a projection reuse the same context, device and stream. */
export function* cudaBlasLaunches(input: CudaBlasInput): Generator<CudaBlasLaunch> {
  validate(input);
  const { cc, inputWidth: k, outputWidth: n, rows, weight, cublasVersion } = input;
  const [major, minor] = cublasVersion;
  // common-context.cuh:254–274. Explicit cudaMalloc on first use only.
  // Version 11.0/11.1 leaves any library-managed workspace unpriced.
  const workspaceBytes = major === 11 && minor < 2 ? 0 : (cc >= 90 ? 32 : 4) * mib;
  const type = gemmInputType(input);
  const temporaryResult = type === 'f16' && cc !== 70;
  // mm.cu:393–420. Only half and bfloat weights converted to float are
  // chunked. Quantized conversions can exceed 512 MiB in one request.
  const chunk =
    type === 'f32' && (weight === 'f16' || weight === 'bf16')
      ? Math.max(1, Math.floor((512 * mib) / (4 * k)))
      : n;
  for (let start = 0; start < n; start += chunk) {
    const width = Math.min(chunk, n - start);
    const buffers: number[] = [];
    // mm.cu:84–94,311–335,382–391. The outer result spans the inner call.
    if (temporaryResult) buffers.push(2 * width * rows);
    const handle = { after: buffers.length, workspaceBytes };
    // mm.cu:113,130–219,231–246. Handle lookup precedes W, X and beta.
    if (weight !== type) buffers.push((type === 'f32' ? 4 : 2) * k * width);
    if (type !== 'f32') buffers.push(2 * k * rows);
    if (input.scalarScale && !temporaryResult) buffers.push(4);
    yield { buffers, handle };
  }
}

/** For a projection known to fit one GEMM. Reject a truncated chunk trace. */
export function cudaBlasLaunch(input: CudaBlasInput): CudaBlasLaunch {
  const launches = cudaBlasLaunches(input);
  const first = launches.next();
  if (first.done || !launches.next().done)
    throw new RangeError('Use cudaBlasLaunches for a chunked cuBLAS projection');
  return first.value;
}
