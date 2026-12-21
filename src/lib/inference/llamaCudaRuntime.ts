// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// ggml-org/llama.cpp 7b923e60. Snapshot the effective settings at
// initialization. A missing field in a complete snapshot means unset.
// An unavailable snapshot must be handled separately by the caller.
export interface CudaEnvironment {
  readonly GGML_OP_OFFLOAD_MIN_BATCH?: string;
  readonly GGML_CUDA_POOL_DEBUG?: string;
  readonly GGML_CUDA_ENABLE_UNIFIED_MEMORY?: string;
  readonly GGML_CUDA_NO_PINNED?: string;
  readonly GGML_CUDA_DISABLE_GRAPHS?: string;
  readonly GGML_CUDA_GRAPH_OPT?: string;
  readonly GGML_CUDA_DISABLE_FUSION?: string;
  readonly GGML_CUDA_CONVERT_SCRATCH?: string;
  readonly LLAMA_KV_ROWS_DISABLE?: string;
  readonly LLAMA_ATTN_ROT_DISABLE?: string;
  readonly LLAMA_GRAPH_REUSE_DISABLE?: string;
}

// ggml-cuda.cu:147–169. C atoi accepts an optional sign and decimal
// prefix after ASCII whitespace. Refuse overflow instead of emulating
// platform-dependent behavior outside the signed integer range.
function numeric(value: string | undefined) {
  if (value === undefined) return 0;
  if (typeof value !== 'string' || value.includes('\0'))
    throw new RangeError('Invalid CUDA setting');
  const prefix = /^[\t-\r ]*([+-]?[0-9]+)/.exec(value);
  const n = Number(prefix?.[1] ?? 0);
  if (n < -2147483648 || n > 2147483647) throw new RangeError('CUDA setting exceeds int range');
  return n;
}

// ggml-cuda.cu:215–218,4108–4126. Read once at backend initialization.
// Even an empty value overrides the default and can move GET_ROWS.
export function cudaOperationThreshold(env: CudaEnvironment) {
  const value = env.GGML_OP_OFFLOAD_MIN_BATCH;
  return value === undefined ? 32 : numeric(value);
}

// common-arch.cuh:5–42. This is a host dispatch bound. Even with a
// known macro it cannot prove that a runnable native image is present.
export function cudaHostTarget(cc: number, archs: 'absent' | readonly number[]) {
  const valid = (v: number) => Number.isInteger(v) && v > 0 && v <= 0x7fffffff / 10;
  if (!valid(cc)) throw new RangeError('Invalid CUDA capability');
  if (archs === 'absent') return cc;
  if (!Array.isArray(archs) || !archs.length) throw new RangeError('Missing CUDA targets');
  let best = -1;
  for (const target of archs) {
    if (!valid(target)) throw new RangeError('Invalid CUDA target');
    if (target <= cc && target > best) best = target;
  }
  return best;
}

/** ggml-cuda.cu:398–415,878–890. Debug takes precedence over VMM.
 * Device support and granularity need only be supplied when used. */
export function cudaPoolMode(env: CudaEnvironment, noVmm?: boolean, deviceVmm?: boolean) {
  if (numeric(env.GGML_CUDA_POOL_DEBUG) !== 0) return 'debug';
  if (noVmm === true || deviceVmm === false) return 'legacy';
  if (noVmm === false && deviceVmm === true) return 'vmm';
  return null;
}

export function cudaHostOptions(env: CudaEnvironment) {
  return {
    managed: numeric(env.GGML_CUDA_ENABLE_UNIFIED_MEMORY) !== 0,
    noPinned: numeric(env.GGML_CUDA_NO_PINNED) !== 0,
  };
}

export function cudaGraphsEnabled(built: boolean, cc: number, env: CudaEnvironment) {
  return (
    built &&
    cc >= 70 &&
    env.GGML_CUDA_DISABLE_GRAPHS === undefined &&
    numeric(env.GGML_CUDA_POOL_DEBUG) === 0
  );
}

// ggml-cuda.cu:3003–3040. Enabling graph optimization removes
// conversion scratch even on a build without CUDA graph capture.
export function cudaDispatchOptions(env: CudaEnvironment, graphs: boolean, forceCublas: boolean) {
  const fusion = numeric(env.GGML_CUDA_DISABLE_FUSION) === 0;
  const optimize = numeric(env.GGML_CUDA_GRAPH_OPT) === 1;
  const convert = env.GGML_CUDA_CONVERT_SCRATCH;
  const scratch = fusion && !optimize && (convert === undefined || numeric(convert) !== 0);
  const { managed } = cudaHostOptions(env);
  const mmq = !forceCublas;
  return {
    fusion,
    optimize,
    scratch,
    reorderScan: optimize && graphs,
    managed,
    mmq,
    eligible: scratch && !managed && mmq,
  };
}

// llama-context.cpp:423–429 and llama-kv-cache.cpp:301–344.
// For D64 and D128 with quantized K/V both rotations are required by
// the modeled topology. The model setting can independently disable them.
export function llamaExecutionFlags(env: CudaEnvironment) {
  return {
    reuse: numeric(env.LLAMA_GRAPH_REUSE_DISABLE) === 0,
    rotation: numeric(env.LLAMA_ATTN_ROT_DISABLE) === 0,
  };
}

/** llama-kv-cache.cpp:301–344. Ordinary separate K and V. The key
 * rotation takes the largest power of two dividing the uniform head
 * width. The value rotation stays at 64. */
export function llamaRotationWidths(
  keyWidth: number,
  valueWidth: number,
  keyQuantized: boolean,
  valueQuantized: boolean,
  modelRotation: boolean,
  env: CudaEnvironment,
) {
  if (![keyWidth, valueWidth].every((n) => Number.isSafeInteger(n) && n > 0))
    throw new RangeError('Invalid rotation geometry');
  const enabled = modelRotation && llamaExecutionFlags(env).rotation;
  let key = 0;
  if (enabled && keyQuantized && keyWidth % 64 === 0) {
    key = 64;
    while (keyWidth % (2 * key) === 0) key *= 2;
  }
  return { key, value: enabled && valueQuantized && valueWidth % 64 === 0 ? 64 : 0 };
}
