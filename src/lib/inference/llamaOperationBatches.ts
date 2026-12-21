// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_BATCH, type LlamaContext } from './llamaContext';
import type { CudaCliStartup } from './llamaCudaSchedule';
import type { LlamaCachePrecision } from './llamaFlashResolution';
import type { LlamaKvInputs } from './llamaKvRows';
import type { LlamaOperationShape } from './llamaOperationGraph';
import { llamaSlotBatches, type LlamaSlotCall } from './llamaSlotBatches';

interface Completion {
  readonly kind: 'cli';
  /** Already tokenized, including any special tokens. */
  readonly promptTokens: number;
  /** Decoder submissions consuming sampled tokens, starting with the first. */
  readonly decodeSteps: number;
}

export interface LlamaOperationWorkload extends Pick<CudaCliStartup, 'warmup'> {
  /** Explicit submissions share startup but bypass frontend sampling rules. */
  readonly request:
    | Completion
    | {
        readonly kind: 'submissions';
        readonly calls: readonly LlamaSlotCall[];
      };
}

// server-context.cpp:2195–2203,4105–4113. No shifting or other
// stopping condition. This bound is independent of the trace window.
export function llamaCompletionLimit(slotLimit: number, promptTokens: number, decodeSteps: number) {
  if (!Number.isSafeInteger(slotLimit) || slotLimit < 1) throw new RangeError('Invalid slot limit');
  if (
    !Number.isSafeInteger(promptTokens) ||
    promptTokens < 1 ||
    !Number.isSafeInteger(decodeSteps) ||
    decodeSteps < 0
  )
    throw new RangeError('Invalid completion length');
  if (promptTokens >= slotLimit) return { status: 'reject' as const, executed: 0 };
  const executed = Math.min(decodeSteps, slotLimit - promptTokens - 1);
  return { status: executed === decodeSteps ? ('ok' as const) : ('stopped' as const), executed };
}

// server-context.cpp:4466–4551. Split at the unpadded logical limit
// first. Preserve the requested trace length or decline it explicitly.
function completionCalls(
  { batchTokens, slotLimit }: LlamaContext,
  { promptTokens, decodeSteps }: Completion,
) {
  if (llamaCompletionLimit(slotLimit, promptTokens, decodeSteps).status !== 'ok')
    throw new RangeError('Completion exceeds sampling limit');
  // The same finite diagnostic window as llamaCudaSchedule. Longer
  // explicit submissions remain available independently of this helper.
  if (promptTokens > 4 * LLAMA_BATCH || decodeSteps > 5)
    throw new RangeError('Completion exceeds diagnostic window');
  const calls: LlamaSlotCall[] = [];
  for (let start = 0; start < promptTokens; start += batchTokens) {
    const length = Math.min(batchTokens, promptTokens - start);
    calls.push({
      tokens: Array.from({ length }, (_, i) => ({
        slot: 0,
        output: start + i === promptTokens - 1,
      })),
    });
  }
  for (let i = 0; i < decodeSteps; i++) calls.push({ tokens: [{ slot: 0, output: true }] });
  return calls;
}

function snapshotCall(call: LlamaSlotCall): LlamaSlotCall {
  const { remove = [], tokens } = call ?? {};
  if (!Array.isArray(remove) || !Array.isArray(tokens))
    throw new RangeError('Invalid decoder submission');
  return {
    remove: [...remove],
    tokens: Array.from(tokens, (t) => ({ slot: t?.slot, output: t?.output })),
  };
}

export function llamaOperationBatches(
  context: LlamaContext,
  precision: LlamaCachePrecision,
  valueWidth: number,
  work: LlamaOperationWorkload,
) {
  const { warmup, request } = work ?? {};
  if (
    !request ||
    context.slots !== 1 ||
    context.unified ||
    !Number.isSafeInteger(context.batchTokens) ||
    context.batchTokens < 2 ||
    !Number.isSafeInteger(context.microbatchTokens) ||
    context.microbatchTokens < 1 ||
    context.microbatchTokens > context.batchTokens
  )
    throw new RangeError('Expected a single CLI slot');
  const input = { ...request };
  let calls: readonly LlamaSlotCall[];
  if (input.kind === 'cli') calls = completionCalls(context, input);
  else if (input.kind === 'submissions' && Array.isArray(input.calls))
    calls = Array.from(input.calls, snapshotCall);
  else throw new RangeError('Invalid decoder workload');
  const slots = llamaSlotBatches(
    context,
    { indexed: false, valueWidth },
    warmup === 'disabled' ? warmup : { ...warmup },
    calls,
  );

  function stage(
    { tokens, outputs, span }: LlamaKvInputs,
    phase: 'reserve' | 'warmup' | 'probe' | 'live',
    call: number | null,
    indices: readonly number[],
    startupTokens: readonly string[],
  ) {
    const shape: LlamaOperationShape = {
      tokens,
      outputs,
      span,
      capacity: context.cellsPerStream,
      streams: 1,
      groups: 1,
      rows: 0,
      precision,
      reserve: phase === 'reserve',
    };
    return Object.freeze({
      phase,
      call,
      shape: Object.freeze(shape),
      outputs: Object.freeze([...indices]),
      startupTokens: Object.freeze([...startupTokens]),
    });
  }
  const stages = slots.reserves.map((s) => stage(s, 'reserve', null, [], []));
  for (const { phase, call, batch, startupTokens } of slots.batches) {
    for (const { inputs, indices, outputs } of batch.batches) {
      stages.push(
        stage(
          inputs,
          phase,
          call < 0 ? null : call,
          outputs,
          phase === 'live' ? [] : indices.map((i) => startupTokens[i]),
        ),
      );
    }
  }
  return {
    stages: Object.freeze(stages),
    failedCall: slots.failedCall,
    used: slots.state.counts[0],
  };
}
