// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

export const GIB = 2 ** 30;

// Device policy sets the available pool. Runtime flags are applied separately.
// Neither is an allocation. Convert catalog GiB once when resolving the policy.
export interface DeviceBudget {
  readonly pool: 'discrete' | 'unified';
  readonly limit: 'available' | 'executor' | 'static' | 'kv';
  readonly physicalBytes: number;
  readonly reservedBytes: number;
  readonly fraction: number;
  readonly usableBytes: number;
}

export function deviceBudget(rawGiB: number, reserveGiB: number, fraction: number): DeviceBudget {
  const physicalBytes = Math.round(rawGiB * GIB);
  const reservedBytes = Math.round(reserveGiB * GIB);
  if (
    !Number.isSafeInteger(physicalBytes) ||
    !Number.isSafeInteger(reservedBytes) ||
    physicalBytes <= 0 ||
    reservedBytes < 0 ||
    reservedBytes > physicalBytes ||
    !(fraction > 0 && fraction <= 1)
  ) {
    throw new RangeError('Invalid device memory budget');
  }
  const usableBytes = Math.floor((physicalBytes - reservedBytes) * fraction);
  return {
    pool: 'discrete',
    physicalBytes,
    reservedBytes,
    fraction,
    usableBytes,
    limit: 'available',
  };
}

/** A shared pool is limited once, even when the CPU runs some layers.
 * The share is a planning assumption, not a measured OS allocation. */
export function unifiedBudget(rawGiB: number, poolFraction: number): DeviceBudget {
  const pool = deviceBudget(rawGiB, 0, poolFraction);
  return {
    ...pool,
    pool: 'unified',
    reservedBytes: pool.physicalBytes - pool.usableBytes,
    fraction: 1,
  };
}

export function unifiedShare(
  profile: { defaultUsableRatio?: number; maxUsableRatio?: number },
  raised: boolean,
): number {
  return raised ? (profile.maxUsableRatio ?? 0.88) : (profile.defaultUsableRatio ?? 0.75);
}

/** Keep familiar two-decimal flags where exact. A finer manual limit
 * must survive command generation without changing the device ceiling. */
export function runtimeFractionFlag(utilization: number): string {
  const value = Math.min(0.98, Math.max(0.7, utilization));
  const short = value.toFixed(2);
  return Number(short) === value ? short : String(value);
}

/** The runtime flags bound different allocations. Preserve the physical ceiling in
 * all cases. Static and free-memory limits depend on the candidate workspace. */
export function runtimeBudget(
  pool: DeviceBudget,
  runtime: string,
  utilization = 0.9,
): DeviceBudget {
  const fraction = Math.min(0.98, Math.max(0.7, utilization));
  if (runtime === 'vllm') {
    return {
      ...pool,
      fraction,
      limit: 'executor',
      usableBytes: Math.min(pool.usableBytes, Math.floor(pool.physicalBytes * fraction)),
    };
  }
  if (runtime === 'sglang') return { ...pool, fraction, limit: 'static' };
  if (runtime === 'trtllm') return { ...pool, fraction, limit: 'kv' };
  return pool;
}

function ceilingBytes(budget: DeviceBudget, weights: number, workspace: number): number {
  const available = budget.physicalBytes - budget.reservedBytes;
  if (budget.limit === 'static') {
    // SGLang --mem-fraction-static covers weights and the KV pool.
    return Math.min(available, Math.floor(budget.physicalBytes * budget.fraction) + workspace);
  }
  if (budget.limit === 'kv') {
    // TensorRT-LLM limits KV as a fraction of free memory after loading.
    // Use modeled non-cache allocations as the estimate of occupied memory.
    const occupied = weights + workspace;
    return occupied >= available
      ? available
      : occupied + Math.floor((available - occupied) * budget.fraction);
  }
  return budget.usableBytes;
}

export interface ResidentAllocations {
  readonly weightsBytes: number;
  /** Includes recurrent state, when present, and the resolved cache allocation overhead. */
  readonly cacheBytes: number;
  readonly workspaceBytes: number;
}

// One device. Pass separately accounted host allocations for split execution.
// Host startup staging and process RSS remain unknown.
export function evaluateResidentMemory(
  budget: DeviceBudget,
  allocations: ResidentAllocations,
  hostOffloadBytes = 0,
) {
  const { weightsBytes, cacheBytes, workspaceBytes } = allocations;
  const requiredBytes = weightsBytes + cacheBytes + workspaceBytes;
  if (
    ![weightsBytes, cacheBytes, workspaceBytes, requiredBytes].every(
      (n) => Number.isSafeInteger(n) && n >= 0,
    )
  )
    throw new RangeError('Expected nonnegative whole-byte allocations');
  const usableBytes = ceilingBytes(budget, weightsBytes, workspaceBytes);
  const marginBytes = usableBytes - requiredBytes;
  // A CPU-only placement puts no pressure on an exhausted device.
  const status =
    marginBytes < 0
      ? 'oom'
      : requiredBytes > 0 && requiredBytes >= 0.86 * usableBytes
        ? 'tight'
        : 'fit';
  return {
    budget: usableBytes === budget.usableBytes ? budget : { ...budget, usableBytes },
    allocations,
    requiredBytes,
    marginBytes,
    status,
    hostOffloadBytes,
    hostStagingBytes: null,
    evidence: 'estimated',
  } as const;
}

export type ResidentMemory = ReturnType<typeof evaluateResidentMemory>;

/** Bridge for unrounded legacy GiB terms, before any presentation formatting. */
export function residentMemoryFromGiB(
  budget: DeviceBudget,
  weights: number,
  cache: number,
  workspace: number,
): ResidentMemory | null {
  const weightsBytes = Math.round(weights * GIB);
  const cacheBytes = Math.round(cache * GIB);
  const workspaceBytes = Math.round(workspace * GIB);
  // An imported model can provide untrusted metadata outside this contract.
  if (
    !Number.isSafeInteger(weightsBytes + cacheBytes + workspaceBytes) ||
    Math.min(weightsBytes, cacheBytes, workspaceBytes) < 0
  )
    return null;
  return evaluateResidentMemory(budget, { weightsBytes, cacheBytes, workspaceBytes });
}

/** Monotonic search for a fixed placement. Increasing the context changes both
 * cache and prefill scratch, even when the requested starting prompt was short. */
export function residentContextLimit(
  memory: ResidentMemory,
  ceiling: number,
  cacheGiBAt: (tokens: number) => number,
  workspaceGiBAt: (tokens: number) => number,
): number {
  const weights = memory.allocations.weightsBytes;
  return largestFittingContext(ceiling, (tokens) => {
    const workspace = Math.round(workspaceGiBAt(tokens) * GIB);
    const needed = weights + Math.round(cacheGiBAt(tokens) * GIB) + workspace;
    return needed <= ceilingBytes(memory.budget, weights, workspace);
  });
}

export function largestFittingContext(ceiling: number, fits: (tokens: number) => boolean) {
  // 255 is the failure sentinel. Never probe a sub-page request, even
  // when the weights alone exceed capacity and every usable length fails.
  let low = 255;
  let high = Math.min(Math.floor(ceiling), 2_097_152);
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (fits(mid)) low = mid;
    else high = mid - 1;
  }
  // Both tools require at least 256 tokens for a usable recipe.
  return low >= 256 ? low : 0;
}
