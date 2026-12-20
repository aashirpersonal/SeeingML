// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { type LlamaContext } from './llamaContext';
import { occupiedCells, planKvWrites, type LlamaKvStream } from './llamaKvPlacement';
import { llamaLiveKvInputs, validKvMode, type LlamaKvMode } from './llamaKvRows';

export interface LlamaBatchToken {
  readonly sequences: readonly number[];
  readonly output: boolean;
}

type BatchMode = LlamaKvMode &
  Pick<LlamaContext, 'batchTokens' | 'microbatchTokens' | 'maxOutputs'>;

/** Occupancy of an append-only cache, starting at position zero. No
 * removals, sequence copies, sliding windows, or context shifts. */
export interface LlamaAppendState {
  readonly streams: readonly LlamaKvStream[];
  readonly counts: readonly number[];
}

// Find the next occurrence strictly after the token that admitted the
// preceding sequence. The token actually consumed may be earlier.
function nextIndex(queue: number[], first: number, after: number) {
  let end = queue.length;
  while (first < end) {
    const mid = Math.floor((first + end) / 2);
    if (queue[mid] <= after) first = mid + 1;
    else end = mid;
  }
  return queue[first];
}

// llama-batch.cpp:689–821. split_equal discovers consecutive sequence
// IDs in input order, then drains equal prefixes of their token queues.
function split(tokens: readonly LlamaBatchToken[], slots: number, single: boolean, limit: number) {
  const groups: number[][] = [];
  if (single) {
    for (let i = 0; i < tokens.length; i += limit)
      groups.push(Array.from({ length: Math.min(limit, tokens.length - i) }, (_, j) => i + j));
    return groups;
  }
  const queues = Array.from({ length: slots }, (): number[] => []);
  for (const [i, t] of tokens.entries()) queues[t.sequences[0]].push(i);
  const offsets = new Array<number>(slots).fill(0);
  let remaining = tokens.length;
  while (remaining) {
    let start = 0;
    let earliest = tokens.length;
    for (let id = 0; id < slots; id++) {
      const index = queues[id][offsets[id]];
      if (index < earliest) {
        earliest = index;
        start = id;
      }
    }
    let last = earliest;
    let count = 1;
    let depth = queues[start].length - offsets[start];
    // The source stops *after* the participant count exceeds the limit.
    while (count <= limit && start + count < slots) {
      const id = start + count;
      const hit = nextIndex(queues[id], offsets[id], last);
      if (hit === undefined) break;
      last = hit;
      depth = Math.min(depth, queues[id].length - offsets[id]);
      count++;
    }
    depth = Math.min(depth, Math.max(1, Math.floor(limit / count)));
    const group: number[] = [];
    for (let id = start; id < start + count; id++)
      for (let j = 0; j < depth; j++) group.push(queues[id][offsets[id]++]);
    remaining -= group.length;
    groups.push(group);
  }
  return groups;
}

/** One low-level causal text batch with explicit outputs and contiguous
 * positions. The caller can feed the returned state to the next batch.
 * A failed prepare commits no cells. This excludes server retries, backend
 * sampling, embeddings, and failures after the graph starts executing. */
export function llamaAppendBatch(
  mode: BatchMode,
  tokens: readonly LlamaBatchToken[],
  previous?: LlamaAppendState,
) {
  const { slots, unified, cellsPerStream, batchTokens, microbatchTokens, maxOutputs } = mode;
  const invalid = { status: 'invalid' } as const;

  if (
    !validKvMode(mode) ||
    ![batchTokens, microbatchTokens, maxOutputs].every(
      (n) => Number.isInteger(n) && n > 0 && n <= 0x7fff_ffff,
    ) ||
    batchTokens > cellsPerStream * (unified ? 1 : slots) ||
    microbatchTokens > batchTokens ||
    maxOutputs < slots ||
    !tokens.length ||
    tokens.length > batchTokens
  )
    return invalid;
  const single = unified || slots === 1;
  const counts = previous ? [...previous.counts] : new Array<number>(slots).fill(0);
  const initial = previous
    ? previous.streams
    : Array.from({ length: single ? 1 : slots }, () => ({ head: 0, occupied: [] }));
  if (
    initial.length !== (single ? 1 : slots) ||
    counts.length !== slots ||
    counts.some((n) => !Number.isInteger(n) || n < 0 || n > cellsPerStream)
  )
    return invalid;
  const members = counts.reduce((a, b) => a + b, 0);
  for (const [id, stream] of initial.entries()) {
    const used = occupiedCells(stream, cellsPerStream);
    if (
      used === null ||
      (single ? used > members || counts.some((n) => n > used) : used !== counts[id])
    )
      return invalid;
  }
  let coupled = false;
  let outputCount = 0;
  for (const { sequences, output } of tokens) {
    if (
      typeof output !== 'boolean' ||
      !sequences.length ||
      sequences.length > slots ||
      (sequences.length > 1 && new Set(sequences).size !== sequences.length)
    )
      return invalid;
    for (const id of sequences) {
      if (!Number.isInteger(id) || id < 0 || id >= slots) return invalid;
      if (counts[id] !== counts[sequences[0]]) return invalid;
    }
    coupled ||= sequences.length > 1;
    if (output) outputCount++;
  }
  if (outputCount > maxOutputs) return invalid;
  // prepare saves every physical head, but restores with the local
  // stream index (llama-kv-cache.cpp:814–840). In reverse order the
  // earliest snapshot for each touched stream wins. Preserve this pinned
  // behavior on failure, even if no cells remain in that stream.
  const streams = [...initial];
  const restore = new Map<number, number>();
  const oldCounts = counts.slice();
  function noSlot() {
    return {
      status: 'no-slot' as const,
      state: {
        counts: oldCounts,
        streams: initial.map((s, id) => ({
          ...s,
          head: restore.get(id) ?? s.head,
        })),
      },
    };
  }
  if (!single && coupled) return noSlot();
  const groups = split(tokens, slots, single, microbatchTokens);
  const batches = [];
  for (const indices of groups) {
    const ids = indices.map((i) => tokens[i].sequences);
    const active = single ? [0] : [...new Set(ids.map((row) => row[0]))];
    const writes = [];
    for (const id of active) {
      const placed = planKvWrites(streams[id], cellsPerStream, ids.length / active.length);
      if (!placed) return noSlot();
      writes.push({ id, ...placed });
    }
    // Save all the heads before applying any writes from this group.
    for (const [local, id] of active.entries()) {
      if (!restore.has(id)) restore.set(id, streams[local].head);
    }
    for (const write of writes) streams[write.id] = write.stream;
    for (const seqs of ids) {
      const pos = counts[seqs[0]];
      for (const id of seqs) {
        if (counts[id] !== pos) return invalid;
        counts[id]++;
      }
    }
    const spans = streams.map((s) => s.occupied.at(-1)?.[1] ?? 0);
    const outputs = indices.filter((i) => tokens[i].output);
    const inputs = llamaLiveKvInputs(mode, { tokens: ids, outputs: outputs.length, spans, counts });
    if (!inputs) return invalid;
    const placements = writes.map(({ id, first, last, ranges }) => ({ id, first, last, ranges }));
    batches.push({
      indices,
      outputs,
      inputs,
      placements,
      exceedsMicrobatch: indices.length > microbatchTokens,
    });
  }
  const preparedHeads = initial.map((stream, id) => restore.get(id) ?? stream.head);
  return { status: 'ok' as const, batches, state: { streams, counts }, preparedHeads, outputCount };
}
