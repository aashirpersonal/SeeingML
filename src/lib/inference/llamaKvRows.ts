// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_MAX_SLOTS, llamaCacheLength, type LlamaContext } from './llamaContext';

/** Resolved runtime flags. Indexed rows require Flash Attention, unified KV,
 * a successful backend probe and no LLAMA_KV_ROWS_DISABLE override. */
export interface LlamaKvMode extends Pick<LlamaContext, 'slots' | 'unified' | 'cellsPerStream'> {
  readonly flash: boolean;
  readonly indexed: boolean;
  readonly valueWidth: number;
}

export interface LlamaKvSnapshot {
  /** Sequence IDs for each token in one already split text microbatch. */
  readonly tokens: readonly (readonly number[])[];
  readonly outputs: number;
  /** Highest occupied cell plus one for each stream, after applying the batch. */
  readonly spans: readonly number[];
  /** Occupied cell count for each sequence. A shared cell counts for each owner. */
  readonly counts: readonly number[];
}

const positive = (n: number) => Number.isInteger(n) && n > 0 && n <= 0x7fff_ffff;

export function validKvMode(mode: LlamaKvMode) {
  return (
    positive(mode.slots) &&
    mode.slots <= LLAMA_MAX_SLOTS &&
    positive(mode.cellsPerStream) &&
    mode.cellsPerStream % 256 === 0 &&
    positive(mode.valueWidth) &&
    typeof mode.unified === 'boolean' &&
    typeof mode.flash === 'boolean' &&
    typeof mode.indexed === 'boolean' &&
    (!mode.indexed || (mode.unified && mode.flash))
  );
}

// src/llama-graph.cpp:72–132. Masks and indices are graph inputs.
// Their sum is not a scheduler reservation or additional resident KV.
function inputs(
  mode: LlamaKvMode,
  tokens: number,
  outputs: number,
  ids: number[],
  equal: boolean,
  span: number,
  slices: number,
  candidateRows: number,
) {
  const { unified, flash, indexed, valueWidth } = mode;
  // The transposed value index count is multiplied in uint32_t upstream.
  if (!flash && tokens * valueWidth > 0xffff_ffff) return null;
  const rows = indexed ? candidateRows : 0;
  const groups = indexed ? slices : unified ? 1 : ids.length;
  const maskShape = [rows || span, tokens / groups, 1, groups] as const;
  const maskBytes = maskShape[0] * tokens * (flash ? 2 : 4);
  const indexBytes = 4 * rows * slices;
  const kBytes = 8 * tokens;
  const vBytes = kBytes * (flash ? 1 : valueWidth);
  if (!Number.isSafeInteger(maskBytes + indexBytes + kBytes + vBytes)) return null;
  return {
    tokens,
    outputs,
    ids,
    equal,
    span,
    slices,
    rows,
    maskShape,
    maskType: flash ? ('f16' as const) : ('f32' as const),
    maskBytes,
    indexBytes,
    kBytes,
    vBytes,
  };
}

/** Full-stream reservation with equal runs, without materializing tokens. */
export function llamaReserveKvInputs(
  mode: LlamaKvMode,
  batch: { tokens: number; outputs: number },
) {
  if (
    !validKvMode(mode) ||
    !positive(batch.tokens) ||
    batch.tokens % mode.slots ||
    !positive(batch.outputs) ||
    batch.outputs > batch.tokens
  )
    return null;
  return inputs(
    mode,
    batch.tokens,
    batch.outputs,
    Array.from({ length: mode.slots }, (_, i) => i),
    true,
    mode.cellsPerStream,
    mode.slots,
    mode.cellsPerStream,
  );
}

/** src/llama-kv-cache.cpp:747,1316–1422,3191. Ordinary dense attention
 * without a sliding window. Snapshot geometry does not establish that
 * the scheduler can produce this batch or that allocations will succeed. */
export function llamaLiveKvInputs(mode: LlamaKvMode, snapshot: LlamaKvSnapshot) {
  if (!validKvMode(mode)) return null;
  const { slots, unified, cellsPerStream } = mode;
  const { tokens, outputs, spans, counts } = snapshot;
  const n = tokens.length;
  if (
    !positive(n) ||
    !Number.isInteger(outputs) ||
    outputs < 0 ||
    outputs > n ||
    spans.length !== (unified ? 1 : slots) ||
    counts.length !== slots
  )
    return null;
  for (const span of spans) {
    if (!Number.isInteger(span) || span < 0 || span > cellsPerStream) return null;
  }
  for (const [id, count] of counts.entries()) {
    if (!Number.isInteger(count) || count < 0 || count > spans[unified ? 0 : id]) return null;
  }
  const seen = new Set<number>();
  const added = new Array<number>(slots).fill(0);
  for (const token of tokens) {
    if (
      !token?.length ||
      token.length > slots ||
      (token.length > 1 && new Set(token).size !== token.length)
    )
      return null;
    for (const id of token) {
      if (!Number.isInteger(id) || id < 0 || id >= slots) return null;
      seen.add(id);
      added[id]++;
    }
  }
  // Each new token occupies a distinct cell, even with shared membership.
  // A prior cell can be shared by multiple sequences.
  for (const [id, count] of counts.entries()) {
    if (count < added[id] || (unified && n + count - added[id] > spans[0])) return null;
  }
  const ids = [...seen];
  const width = n / ids.length;
  const runs =
    Number.isInteger(width) &&
    tokens.every((token, i) => token.length === 1 && token[0] === ids[Math.floor(i / width)]);
  const equal = !unified && slots > 1;
  // split_equal requires adjacent stream IDs. An unsplit request may be
  // regrouped or split into several valid batches before reaching here.
  if (equal && (!runs || ids.some((id, i) => id !== ids[0] + i))) return null;
  const slices = runs ? ids.length : 1;
  const used = unified ? spans[0] : Math.max(...ids.map((id) => spans[id]));
  const pad = (k: number) => Math.max(256, llamaCacheLength(k));
  let rows = 0;
  if (mode.indexed) {
    const occupied = ids.map((id) => counts[id]);
    const bound = slices === 1 ? occupied.reduce((sum, k) => sum + k, 0) : Math.max(...occupied);
    // Upstream accumulates a slice in uint32_t. Exclude wraparound.
    if (bound > 0xffff_ffff) return null;
    rows = pad(Math.min(used, bound));
  }
  return inputs(mode, n, outputs, ids, equal, pad(used), slices, rows);
}

export type LlamaKvInputs = NonNullable<ReturnType<typeof inputs>>;

/** Necessary reuse checks within a fixed text context with owned batches.
 * Graph identity, other inputs and CUDA capture are separate decisions. */
export function llamaKvReuseChecks(a: LlamaKvInputs, b: LlamaKvInputs) {
  const mask =
    a.maskType === b.maskType &&
    a.span === b.span &&
    a.rows === b.rows &&
    a.maskShape.every((dim, i) => dim === b.maskShape[i]);
  // llama-graph.h:938–975. With split_simple there is one token per
  // sequence set. With split_equal the run width follows from these counts.
  const batch =
    a.equal === b.equal &&
    a.tokens === b.tokens &&
    a.outputs === b.outputs &&
    a.ids.length === b.ids.length &&
    (!a.equal || a.ids.every((id, i) => id === b.ids[i]));
  return { mask, batch, eligible: mask && batch };
}
