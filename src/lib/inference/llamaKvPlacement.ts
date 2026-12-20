// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// Non-SWA KV cells. Ranges are half-open and sorted by physical address.
type Range = readonly [start: number, end: number];

export interface LlamaKvStream {
  readonly head: number;
  readonly occupied: readonly Range[];
}

export function occupiedCells(stream: LlamaKvStream, capacity: number) {
  if (!Number.isInteger(capacity) || capacity <= 0 || capacity > 0x7fff_ffff) return null;
  if (!Number.isInteger(stream.head) || stream.head < 0 || stream.head > capacity) return null;
  let last = 0,
    used = 0;
  for (const [start, end] of stream.occupied) {
    if (
      !Number.isInteger(start) ||
      !Number.isInteger(end) ||
      start < last ||
      start >= end ||
      end > capacity
    )
      return null;
    used += end - start;
    last = end;
  }
  return used;
}

/** llama-kv-cache.cpp:1038–1145,1236–1241 at 7b923e60. Non-contiguous
 * find_slot scans free cells from the current head with one wrap. Visit
 * whole free ranges at once, without allocating an array per context cell. */
export function planKvWrites(stream: LlamaKvStream, capacity: number, tokens: number) {
  const used = occupiedCells(stream, capacity);
  if (used === null || !Number.isInteger(tokens) || tokens <= 0 || tokens > capacity - used)
    return null;
  // The reset heuristic runs again for every microbatch, including a short tail.
  const head = stream.head > used + 2 * tokens ? 0 : stream.head;
  const added: Range[] = [];
  let remaining = tokens;
  function visit(begin: number, limit: number) {
    let pos = begin;
    function take(until: number) {
      const end = Math.min(until, limit, pos + remaining);
      if (end <= pos) return;
      added.push([pos, end]);
      remaining -= end - pos;
    }
    for (const [a, b] of stream.occupied) {
      if (!remaining || pos >= limit) return;
      if (b <= pos) continue;
      take(a);
      pos = b;
    }
    take(limit);
  }
  visit(head, capacity);
  if (remaining) visit(0, head);
  if (remaining) return null;
  const nextHead = added[added.length - 1][1];
  const occupied: Range[] = [];
  for (const range of [...stream.occupied, ...added].sort((a, b) => a[0] - b[0])) {
    const prev = occupied[occupied.length - 1];
    if (prev && prev[1] === range[0]) occupied[occupied.length - 1] = [prev[0], range[1]];
    else occupied.push(range);
  }
  return {
    ranges: added,
    stream: { head: nextHead, occupied },
    first: added[0][0],
    last: nextHead - 1,
  };
}

export function placeKvCells(stream: LlamaKvStream, capacity: number, tokens: number) {
  const plan = planKvWrites(stream, capacity, tokens);
  return plan && { stream: plan.stream, first: plan.first, last: plan.last };
}
