// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_BATCH, LLAMA_UBATCH, llamaCacheLength } from './llamaWorkspace';

export interface CudaCliStartup {
  /** Availability of the vocabulary IDs, independent of prompt tokenization. */
  readonly warmup: 'disabled' | { readonly bos: boolean; readonly eos: boolean };
  /** Cover first capture, a KV page transition and recapture, or stop at prompt logits. */
  readonly decodeSteps: 0 | 1 | 2 | 3 | 4 | 5;
}

export interface CudaCall {
  readonly kind: 'warmup' | 'probe' | 'prefill' | 'decode';
  readonly rows: number;
  readonly cells: number;
  readonly outputs: 0 | 1;
  /** A logical clear requests buffer zeroing. It does not release KV storage,
   * synchronize all device streams or reset any CUDA runtime pool. */
  readonly clearBefore: boolean;
  readonly removeFrom: number | null;
  readonly clearAfter: boolean;
  readonly tokensAfter: number;
  readonly startupTokens: readonly ('bos' | 'eos' | 'zero')[];
}

/** common.cpp:1517–1558. The synthetic decoder input bypasses tokenization. */
export function llamaWarmupTokens(warmup: CudaCliStartup['warmup']): CudaCall['startupTokens'] {
  if (warmup === 'disabled') return [];
  if (typeof warmup?.bos !== 'boolean' || typeof warmup?.eos !== 'boolean')
    throw new RangeError('Missing CUDA warmup token evidence');
  const ids: ('bos' | 'eos' | 'zero')[] = [];
  if (warmup.bos) ids.push('bos');
  if (warmup.eos) ids.push('eos');
  if (!ids.length) ids.push('zero');
  return ids;
}

// ggml-org/llama.cpp 7b923e60. One contiguous causal text sequence, no
// recurrent rollback, prompt hits, shifts or speculation. Omit cli for the
// cold API control. Within a logical prompt only its last row needs logits.
export function llamaCudaSchedule(
  promptTokens: number,
  contextLength: number,
  maxContext: number,
  selection: 'last' | 'per-chunk',
  cli?: CudaCliStartup,
) {
  const steps = cli === undefined ? 1 : cli.decodeSteps;
  if (
    !Number.isSafeInteger(promptTokens) ||
    promptTokens < 1 ||
    // Keep the diagnostic trace bounded to four logical batches on
    // the CLI profile. A raw API control has only one logical call.
    promptTokens > (cli ? 4 * LLAMA_BATCH : LLAMA_BATCH) ||
    !Number.isSafeInteger(contextLength) ||
    contextLength < LLAMA_UBATCH ||
    !Number.isSafeInteger(maxContext) ||
    contextLength > maxContext ||
    ![0, 1, 2, 3, 4, 5].includes(steps) ||
    (selection !== 'last' && (cli !== undefined || selection !== 'per-chunk'))
  )
    throw new RangeError('Invalid CUDA prompt, context or decode schedule');

  // llama-context.cpp:441–447 pads the single slot. server-context.cpp:
  // 5069–5076 caps it at training length. Lines 4105, 2196 and 3792
  // leave one position for sampling. A raw API decode may fill its buffer.
  const limit = cli ? Math.min(llamaCacheLength(contextLength), maxContext) - 1 : contextLength;
  if (promptTokens + steps > limit) throw new RangeError('CUDA sequence exceeds the context limit');

  const calls: CudaCall[] = [];
  if (cli) {
    // common/common.cpp:1517–1558 and 1594–1639. Both synthetic decodes
    // start empty. Only the probe removes position 1 before the full clear.
    function startup(kind: 'warmup' | 'probe', tokens: CudaCall['startupTokens']) {
      calls.push({
        kind,
        rows: tokens.length,
        cells: llamaCacheLength(tokens.length),
        outputs: 1,
        clearBefore: kind === 'probe',
        removeFrom: kind === 'probe' ? 1 : null,
        clearAfter: true,
        tokensAfter: 0,
        startupTokens: tokens,
      });
    }
    const ids = llamaWarmupTokens(cli.warmup);
    if (ids.length) startup('warmup', ids);
    // tools/server/server-context.cpp:1521 also runs this with --no-warmup.
    startup('probe', ['zero', 'zero']);
  }

  // llama-context.cpp:362–365 caps the logical batch *before* padding.
  // The server may submit a short microbatch at that boundary and continue
  // without logits (server-context.cpp:4466,4544–4551). The KV view spans
  // the occupied prefix across both calls (llama-kv-cache.cpp:1316–1331).
  const batch = Math.min(contextLength, LLAMA_BATCH);
  let used = 0;
  while (used < promptTokens + steps) {
    const decode = used >= promptTokens;
    const rows = decode ? 1 : Math.min(LLAMA_UBATCH, promptTokens - used, batch - (used % batch));
    used += rows;
    calls.push({
      kind: decode ? 'decode' : 'prefill',
      rows,
      cells: llamaCacheLength(used),
      outputs: selection === 'per-chunk' || used >= promptTokens ? 1 : 0,
      clearBefore: false,
      removeFrom: null,
      clearAfter: false,
      tokensAfter: used,
      startupTokens: [],
    });
  }
  return calls;
}
