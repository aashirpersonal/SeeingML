// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// ggml-org/llama.cpp 7b923e60af99239b876f33c192b736623ab573cf
export const LLAMA_BATCH = 2048;
export const LLAMA_UBATCH = 512;
export const LLAMA_MAX_SLOTS = 256;
export const llamaCacheLength = (n: number) => Math.ceil(n / 256) * 256;

export interface LlamaContextRequest {
  readonly frontend: 'cli' | 'server';
  readonly trainingContext: number;
  /** 'full' requires successful fitting without context reduction. */
  readonly fit: 'off' | 'full';
  readonly context?: number;
  readonly parallel?: number;
  readonly unified?: boolean;
  readonly perSlotCap?: number;
  readonly batch?: number;
  readonly microbatch?: number;
}

const validSize = (n: number) => Number.isInteger(n) && n >= 0 && n <= 0x7fff_ffff;

/** The tools start at one KV page. Passing zero through to -c would
 * request the model's training length instead of that minimum. */
export function llamaRequestLength(tokens: number) {
  const length = Math.max(256, Math.round(tokens));
  if (!Number.isFinite(tokens) || !validSize(llamaCacheLength(length)))
    throw new RangeError('Invalid llama.cpp context length');
  return length;
}

/** Causal decoder only. No drafts, embeddings, router or external server.
 * The slot limit is an upper bound for one request. Unified slots compete
 * for the same cells. This does not predict whether the context will fit. */
export function llamaContext(request: LlamaContextRequest) {
  const {
    frontend,
    trainingContext,
    fit,
    context,
    parallel = frontend === 'cli' ? 1 : -1,
    unified,
    perSlotCap = 0,
    batch = LLAMA_BATCH,
    microbatch = LLAMA_UBATCH,
  } = request;
  if (
    (frontend !== 'cli' && frontend !== 'server') ||
    (frontend === 'cli' && (unified !== undefined || perSlotCap !== 0)) ||
    (fit !== 'off' && fit !== 'full') ||
    (unified !== undefined && typeof unified !== 'boolean') ||
    !Number.isInteger(parallel) ||
    parallel < -0x8000_0000 ||
    parallel === 0 ||
    parallel > LLAMA_MAX_SLOTS ||
    ![trainingContext, perSlotCap, batch, microbatch].every(validSize) ||
    !trainingContext
  )
    return null;

  // common/arg.cpp:1394 and tools/server/server.cpp:153–169. Auto
  // parallelism forces unified KV even with --no-kv-unified.
  const slots = parallel < 0 ? 4 : parallel;
  const shared = parallel < 0 || unified === true;
  const streams = shared ? 1 : slots;
  // An explicit -c 0 bypasses the per-slot pool sizing shortcut.
  const pool = context === undefined ? perSlotCap * slots : context;
  if (!validSize(pool) || batch < slots) return null;
  // common/fit.cpp:351–365 and src/llama-context.cpp:363–369,441–456
  const requested = pool || trainingContext * (fit === 'full' ? streams : 1);
  const batchTokens = Math.min(requested, batch);
  const microbatchTokens = Math.min(batchTokens, microbatch || batch);
  const padded = llamaCacheLength(requested);
  const cellsPerStream = llamaCacheLength(Math.floor(padded / streams));
  const totalCells = streams * cellsPerStream;
  if (!validSize(totalCells)) return null;
  const slotLimit = Math.min(trainingContext, cellsPerStream, perSlotCap || trainingContext);

  // Select outputs before graph_reserve rounds PP up to equal sequences.
  // llama-context.cpp:1021–1092,3254–3276 reserves PP, TG, then PP again.
  const prefill = {
    tokens: Math.ceil(microbatchTokens / slots) * slots,
    outputs: Math.min(microbatchTokens, slots),
  };
  const decode = { tokens: slots, outputs: slots };
  return {
    slots,
    unified: shared,
    streams,
    requested,
    padded,
    cellsPerStream,
    totalCells,
    slotLimit,
    batchTokens,
    microbatchTokens,
    maxOutputs: slots,
    maxOutputsPerSequence: 1,
    prefill,
    decode,
  };
}

export type LlamaContext = NonNullable<ReturnType<typeof llamaContext>>;

/** Tools express prompt plus generation tokens per user. The server accepts
 * a total context, then pads each independent stream to a whole KV page.
 * An explicit slot cap prevents the extra cells from increasing the request. */
export function llamaServerContext(length: number, slots: number): LlamaContext {
  const context = llamaContext({
    frontend: 'server',
    trainingContext: length,
    fit: 'off',
    context: length * slots,
    parallel: slots,
    unified: false,
    perSlotCap: length,
  });
  if (!context || slots < 1 || length < 256 || context.slotLimit !== length)
    throw new RangeError('Invalid llama.cpp server context');
  return context;
}

export function llamaParallelIssue(length: number, slots: number, ceiling: number) {
  if (!Number.isInteger(slots) || slots < 1 || slots > LLAMA_MAX_SLOTS)
    return `llama.cpp supports between 1 and ${LLAMA_MAX_SLOTS} independent sequences.`;
  if (slots === 1) return null;
  if (length > ceiling)
    return `This server supports up to ${ceiling.toLocaleString('en-US')} tokens per user without context extension.`;
  if (!validSize(llamaCacheLength(length) * slots))
    return 'Reduce the number of users or the context per user to fit the llama.cpp context limit.';
  return null;
}
