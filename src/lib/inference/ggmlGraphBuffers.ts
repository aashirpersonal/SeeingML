// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// ggml-org/llama.cpp 7b923e60, ggml-alloc.c:94,400–445,966–1039.
export interface GraphBufferRequest {
  /** Ordered positive chunk sizes in bytes, once per distinct allocator.
   * Inputs are already aligned by the backend. An empty list has no payload. */
  readonly retained: readonly number[];
  readonly required: readonly number[];
  /** Independent ceiling for this buffer, after releasing the old allocation. */
  readonly budgetBytes?: number;
}

interface GraphBufferEvent {
  readonly buffer: number;
  readonly kind: 'free' | 'allocate' | 'failed';
  readonly bytes: number;
}

function validChunks(chunks: readonly number[]) {
  if (chunks.length > 16) return false;
  let total = 0;
  for (const size of chunks) {
    if (!Number.isSafeInteger(size) || size <= 0) return false;
    total += size;
  }
  return Number.isSafeInteger(total);
}

function validBudget(n: number | undefined) {
  return n === undefined || (Number.isSafeInteger(n) && n >= 0);
}

/** One GGML reservation, with explicit per-buffer capacity. Shared here
 * means allocators sharing a buffer pool, independent of KV sharing.
 * A failure leaves the failed buffer empty and preserves earlier changes.
 * A null failedBuffer means no allocation attempt failed. Measurement
 * performs no allocation. No platform or graph validity guarantee. */
export function reserveGraphBuffers(
  requests: readonly GraphBufferRequest[],
  sharedPool: boolean,
  operation: 'reserve' | 'measure' = 'reserve',
) {
  if (
    !requests.length ||
    typeof sharedPool !== 'boolean' ||
    (operation !== 'reserve' && operation !== 'measure')
  )
    return null;
  for (const { retained, required, budgetBytes } of requests) {
    if (!validChunks(retained) || !validChunks(required) || !validBudget(budgetBytes)) return null;
  }

  const after = requests.map((request) => [...request.retained]);
  const events: GraphBufferEvent[] = [];
  const release = (buffer: number) => {
    for (const bytes of after[buffer]) events.push({ buffer, kind: 'free', bytes });
    after[buffer] = [];
  };
  for (const [buffer, { retained, required, budgetBytes }] of requests.entries()) {
    if (!required.some((bytes, i) => bytes > (retained[i] ?? 0))) continue;
    // A measurement can drop an undersized private buffer. It must leave
    // the other allocators' live shared buffers alone.
    if (operation === 'measure' && sharedPool) continue;
    release(buffer);
    if (operation === 'measure') continue;
    const chunks = sharedPool ? Math.max(required.length, retained.length) : required.length;
    let used = 0;
    for (let i = 0; i < chunks; i++) {
      const bytes = sharedPool ? Math.max(required[i] ?? 0, retained[i] ?? 0) : required[i];
      used += bytes;
      if (!Number.isSafeInteger(used)) return null;
      if (budgetBytes !== undefined && used > budgetBytes) {
        events.push({ buffer, kind: 'failed', bytes });
        release(buffer);
        return { after, events, failedBuffer: buffer };
      }
      after[buffer].push(bytes);
      events.push({ buffer, kind: 'allocate', bytes });
    }
  }
  return { after, events, failedBuffer: null };
}

/** One required layout change inside sched_alloc_splits, fixed backend IDs.
 * Requires a distinct buffer type per backend, in scheduler order.
 * ggml-alloc.c:1135–1150 and ggml-backend.cpp:2191–2249. A single buffer
 * attempts automatic growth first. The synchronized retry sees any storage
 * lost by that attempt. Multiple buffers go directly to synchronization. */
export function replanGraphBuffers(
  requests: readonly GraphBufferRequest[],
  sharedPool: boolean,
  budgetsAfterSync?: readonly number[],
) {
  if (requests.some((r) => !validBudget(r.budgetBytes))) return null;
  if (
    budgetsAfterSync &&
    (budgetsAfterSync.length !== requests.length ||
      budgetsAfterSync.some((n) => !Number.isSafeInteger(n) || n < 0))
  )
    return null;
  let current = requests;
  const events: GraphBufferEvent[] = [];
  if (requests.length === 1) {
    const first = reserveGraphBuffers(requests, sharedPool);
    if (!first) return null;
    if (first.failedBuffer === null) return { ...first, synchronized: false };
    events.push(...first.events);
    current = [{ ...requests[0], retained: first.after[0] }];
  }
  const result = reserveGraphBuffers(
    current.map((r, i) => ({
      ...r,
      budgetBytes: budgetsAfterSync?.[i] ?? r.budgetBytes,
    })),
    sharedPool,
  );
  if (!result) return null;
  return { ...result, events: events.concat(result.events), synchronized: true };
}
