// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { llamaAppendBatch, type LlamaAppendState } from './llamaBatch';
import type { LlamaContext } from './llamaContext';
import { llamaWarmupTokens, type CudaCliStartup } from './llamaCudaSchedule';
import { llamaReserveKvInputs, type LlamaKvMode, validKvMode } from './llamaKvRows';

export interface LlamaSlotCall {
  /** Whole sequence removals before the batch. Remaining slots stay live. */
  readonly remove?: readonly number[];
  /** One slot per token in submission order. No shared prefixes. */
  readonly tokens: readonly { readonly slot: number; readonly output: boolean }[];
}

interface OwnedRun {
  slot: number;
  start: number;
  end: number;
}

// llama-kv-cache.cpp, seq_rm. Rebuild the physical union only on removal.
// A late hole must never advance the cursor past an earlier free cell.
function removeSlots(state: LlamaAppendState, runs: OwnedRun[][], ids: readonly number[]) {
  const removed = new Set(ids);
  const streams = state.streams.map(({ head }, i) => {
    const occupied: [number, number][] = [];
    const retained: OwnedRun[] = [];
    for (const run of runs[i]) {
      if (removed.has(run.slot)) {
        head = Math.min(head, run.start);
        continue;
      }
      retained.push(run);
      const last = occupied.at(-1);
      if (last && last[1] === run.start) last[1] = run.end;
      else occupied.push([run.start, run.end]);
    }
    runs[i] = retained;
    return { head, occupied };
  });
  return { streams, counts: state.counts.map((n, i) => (removed.has(i) ? 0 : n)) };
}

/** Physical writes are in token order, even if a range wraps around a hole.
 * Track ownership independently of the allocator's merged occupied ranges. */
function recordWrites(
  runs: OwnedRun[][],
  slots: readonly number[],
  placements: readonly { id: number; ranges: readonly (readonly [number, number])[] }[],
) {
  let cursor = 0;
  for (const { id, ranges } of placements) {
    const owned = runs[id];
    for (const [start, end] of ranges) {
      for (let cell = start; cell < end; cell++) {
        const slot = slots[cursor++];
        const prior = owned.at(-1);
        if (prior && prior.slot === slot && prior.end === cell) prior.end++;
        else owned.push({ slot, start: cell, end: cell + 1 });
      }
    }
  }
}

type LiveBatch = Extract<ReturnType<typeof llamaAppendBatch>, { status: 'ok' }>;
export type LlamaSlotMode = Pick<LlamaKvMode, 'indexed' | 'valueWidth'>;
type Phase = 'warmup' | 'probe' | 'live';

/** Single target context, ordinary causal text, explicit logical batches.
 * The request stream starts empty. No prefix hits, cache shifts, automatic
 * retry, sampling or drafts. Removal never frees physical KV allocations. */
export function llamaSlotBatches(
  context: LlamaContext,
  mode: LlamaSlotMode,
  warmup: CudaCliStartup['warmup'],
  calls: readonly LlamaSlotCall[],
) {
  const cfg = { ...context, indexed: mode.indexed, valueWidth: mode.valueWidth, flash: true };
  const { slots, streams, batchTokens, unified } = context;
  if (!validKvMode(cfg) || batchTokens < 2 || streams !== (unified ? 1 : slots))
    throw new RangeError('Unsupported slot context');
  const prefill = llamaReserveKvInputs(cfg, context.prefill);
  const decode = llamaReserveKvInputs(cfg, context.decode);
  if (!prefill || !decode) throw new RangeError('Invalid slot reservation');
  const reserves = [prefill, decode, prefill];
  const batches: {
    phase: Phase;
    call: number;
    batch: LiveBatch;
    startupTokens: ReturnType<typeof llamaWarmupTokens>;
  }[] = [];
  const warm = llamaWarmupTokens(warmup);
  function startup(phase: 'warmup' | 'probe', ids: ReturnType<typeof llamaWarmupTokens>) {
    const tokens = ids.map((_, i) => ({ sequences: [0], output: i === ids.length - 1 }));
    const batch = llamaAppendBatch(cfg, tokens);
    if (batch.status !== 'ok') throw new RangeError('Failed startup batch');
    batches.push({ phase, call: -1, batch, startupTokens: ids });
  }
  // common.cpp:1517–1558,1594–1639. Each starts and ends empty.
  // The probe removes [1,end) before its final full clear.
  if (warm.length) startup('warmup', warm);
  startup('probe', ['zero', 'zero']);
  const owners: OwnedRun[][] = Array.from({ length: streams }, () => []);
  let state: LlamaAppendState = {
    counts: Array<number>(slots).fill(0),
    streams: Array.from({ length: streams }, () => ({ head: 0, occupied: [] })),
  };
  const validId = (id: number) => Number.isInteger(id) && id >= 0 && id < slots;
  for (const [call, { remove = [], tokens }] of calls.entries()) {
    if (!remove.every(validId) || !tokens.length || tokens.length > batchTokens)
      throw new RangeError('Invalid slot batch or removal');
    if (remove.length) {
      for (const list of owners) list.sort((a, b) => a.start - b.start);
      state = removeSlots(state, owners, remove);
    }
    const selected = new Set<number>();
    for (const { slot, output } of tokens) {
      if (!validId(slot) || typeof output !== 'boolean' || (output && selected.has(slot)))
        throw new RangeError('Invalid sequence or multiple outputs for one slot');
      if (output) selected.add(slot);
    }
    const result = llamaAppendBatch(
      cfg,
      tokens.map((t) => ({ sequences: [t.slot], output: t.output })),
      state,
    );
    if (result.status === 'invalid') throw new RangeError('Invalid slot configuration');
    if (result.status === 'no-slot')
      return { reserves, batches, failedCall: call, state: result.state };
    if (result.state.counts.some((n) => n > context.slotLimit))
      throw new RangeError('Batch exceeds configured slot limit');
    for (const group of result.batches)
      recordWrites(
        owners,
        group.indices.map((i) => tokens[i].slot),
        group.placements,
      );
    state = result.state;
    batches.push({ phase: 'live', call, batch: result, startupTokens: [] });
  }
  return { reserves, batches, failedCall: null, state };
}
