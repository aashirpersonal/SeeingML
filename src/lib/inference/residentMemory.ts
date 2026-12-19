// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

export const GIB = 2 ** 30;

// A reserve is unavailable to the process. A serving cap applies to what remains.
// Neither is an allocation. Convert catalog GiB once when resolving the policy.
export function deviceBudget(rawGiB: number, reserveGiB: number, fraction: number) {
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
  return { physicalBytes, reservedBytes, fraction, usableBytes };
}

export type DeviceBudget = ReturnType<typeof deviceBudget>;

export interface ResidentAllocations {
  readonly weightsBytes: number;
  /** Includes recurrent state, when present, and the resolved cache allocation overhead. */
  readonly cacheBytes: number;
  readonly workspaceBytes: number;
}

// v1 is deliberately scoped to one discrete GPU with all tensors and cache resident.
// No additional host offload is required. Host staging and process RSS remain unknown.
export function evaluateResidentMemory(budget: DeviceBudget, allocations: ResidentAllocations) {
  const { weightsBytes, cacheBytes, workspaceBytes } = allocations;
  const requiredBytes = weightsBytes + cacheBytes + workspaceBytes;
  if (
    ![weightsBytes, cacheBytes, workspaceBytes, requiredBytes].every(
      (n) => Number.isSafeInteger(n) && n >= 0,
    )
  )
    throw new RangeError('Expected nonnegative whole-byte allocations');
  const marginBytes = budget.usableBytes - requiredBytes;
  const status =
    marginBytes < 0 ? 'oom' : requiredBytes >= 0.86 * budget.usableBytes ? 'tight' : 'fit';
  return {
    budget,
    allocations,
    requiredBytes,
    marginBytes,
    status,
    hostOffloadBytes: 0,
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
  const remaining = memory.budget.usableBytes - memory.allocations.weightsBytes;
  let low = 0;
  let high = Math.min(Math.floor(ceiling), 2_097_152);
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    const needed = Math.round(cacheGiBAt(mid) * GIB) + Math.round(workspaceGiBAt(mid) * GIB);
    if (needed <= remaining) low = mid;
    else high = mid - 1;
  }
  // Both tools require at least 256 tokens for a usable recipe.
  return low >= 256 ? low : 0;
}
