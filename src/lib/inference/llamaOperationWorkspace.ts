// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

export type OperationBindingPolicy = 'stable-bindings' | 'relocate-on-growth' | 'observed-bindings';

/** Every device graph buffer allocation, including the initial reserve.
 * stage indexes the complete submission plan from zero. handle is an
 * equality label within this process. baseBytes is the signed displacement
 * from one fixed origin, so overlapping or returning bases compare exactly.
 * We never need absolute device pointers. */
export interface OperationWorkspaceGrowth {
  readonly stage: number;
  readonly bytes: number;
  readonly handle: number;
  readonly baseBytes: number;
}

export type WorkspaceIdentity = Pick<OperationWorkspaceGrowth, 'handle' | 'baseBytes'> & {
  readonly region: number;
};

export function operationBindingPolicy(value: unknown): value is OperationBindingPolicy {
  return (
    value === 'stable-bindings' || value === 'relocate-on-growth' || value === 'observed-bindings'
  );
}

// ggml-alloc.c:977–1018. A replan can keep both buffers, replace either
// one, or replace both. CUDA compares the device buffer handle separately
// from each tensor's effective data pointer (ggml-cuda.cu:2526–2543).
export function operationWorkspace(
  policy: OperationBindingPolicy,
  count: number,
  growth?: readonly OperationWorkspaceGrowth[],
) {
  if (!operationBindingPolicy(policy)) return null;
  const observed = policy === 'observed-bindings';
  if (observed ? !Array.isArray(growth) : growth !== undefined) return null;
  const size = growth?.length ?? 0;
  if (observed && (size < 1 || size > count)) return null;
  const seen = new Set<OperationWorkspaceGrowth>();
  let bytes = 0,
    cursor = 0;
  let active: WorkspaceIdentity = { handle: 0, baseBytes: 0, region: 0 };
  function place(stage: number, next: number) {
    if (next > bytes) {
      if (growth) {
        const row = cursor < size ? growth[cursor] : undefined;
        if (!row || seen.has(row)) throw new RangeError('Missing or repeated device allocation');
        seen.add(row);
        const { stage: at, bytes: retained, handle, baseBytes } = row;
        if (
          at !== stage ||
          retained !== next ||
          !Number.isSafeInteger(handle) ||
          handle < 0 ||
          !Number.isSafeInteger(baseBytes) ||
          !Number.isSafeInteger(baseBytes + next)
        )
          throw new RangeError('Inconsistent device allocation');
        active = { handle, baseBytes, region: 0 };
        cursor++;
      } else if (policy === 'relocate-on-growth') {
        // A fresh handle distinguishes every workspace-backed split.
        // The disjoint data region is represented by this same ordinal.
        active = { handle: active.handle + 1, baseBytes: 0, region: active.region + 1 };
      }
      bytes = next;
    }
    return active;
  }
  return { place, complete: () => !growth || (cursor === size && growth.length === size) };
}
