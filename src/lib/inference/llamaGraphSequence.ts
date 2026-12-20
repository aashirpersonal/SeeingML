// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { replanGraphBuffers, reserveGraphBuffers } from './ggmlGraphBuffers';
import type { LlamaKvInputs } from './llamaKvRows';

type Dimensions = Pick<
  LlamaKvInputs,
  'tokens' | 'outputs' | 'maskType' | 'maskBytes' | 'indexBytes'
> & {
  /** Raw allocation of a single FA result, including any conversion
   * extension. Supply it on every phase when conversion is possible. */
  readonly attentionBytes?: number;
};

export interface LlamaGraphPhase {
  readonly kind: 'reserve' | 'live';
  readonly inputs: Dimensions;
  /** Standalone scheduler sizes for this graph, in distinct buffer order.
   * CPU only, or device followed by host. One physical chunk per buffer. */
  readonly isolatedBytes: readonly number[];
}

// ggml-alloc.c:1074–1148 tests owned tensors individually. For fixed
// dense graph topology, variable inputs and activations scale with
// tokens, selected outputs, mask bytes or row-list bytes. FA conversion
// can change independently of all four. Compare with
// the last placement plan, not with an elementwise peak across plans.
function fitsLayout(plan: Dimensions, next: Dimensions) {
  return (
    next.tokens <= plan.tokens &&
    next.outputs <= plan.outputs &&
    next.maskBytes <= plan.maskBytes &&
    next.indexBytes <= plan.indexBytes &&
    (next.attentionBytes ?? 0) <= (plan.attentionBytes ?? 0)
  );
}

/** Conditional host scheduler replay, pinned 7b923e60. Use one stable
 * dense Llama/Qwen graph family, fixed KV type, Flash Attention, fixed placement,
 * one copy, private buffers. Live phases describe actual graph rebuilds.
 * Isolated sizes are supplied evidence, not inferred from tensor sums.
 * CUDA graph capture and process peaks are outside the scheduler. */
export function traceLlamaGraphBuffers(
  phases: readonly LlamaGraphPhase[],
  budgets?: readonly number[],
) {
  const count = phases[0]?.isolatedBytes.length;
  if (
    (count !== 1 && count !== 2) ||
    phases[0].kind !== 'reserve' ||
    (budgets && budgets.length !== count)
  )
    return null;
  let retained = Array<number>(count).fill(0);
  let plan: Dimensions | undefined;
  const steps = [];
  for (const { kind, inputs, isolatedBytes } of phases) {
    const { tokens, outputs, maskBytes, indexBytes } = inputs;
    if (
      (kind !== 'reserve' && kind !== 'live') ||
      inputs.maskType !== 'f16' ||
      (kind === 'reserve' && !outputs) ||
      isolatedBytes.length !== count ||
      ![tokens, outputs, maskBytes, indexBytes, ...isolatedBytes].every(
        (n) => Number.isSafeInteger(n) && n >= 0,
      ) ||
      (inputs.attentionBytes !== undefined &&
        (!Number.isSafeInteger(inputs.attentionBytes) || inputs.attentionBytes <= 0)) ||
      (plan && (plan.attentionBytes === undefined) !== (inputs.attentionBytes === undefined)) ||
      !tokens ||
      outputs > tokens ||
      !maskBytes ||
      isolatedBytes.includes(0) ||
      (plan && Boolean(plan.indexBytes) !== Boolean(indexBytes))
    )
      return null;
    const replan = kind === 'reserve' || !plan || !fitsLayout(plan, inputs);
    if (!replan) {
      steps.push({ replanned: false, retainedBytes: [...retained], events: [] });
      continue;
    }
    const requests = isolatedBytes.map((bytes, i) => ({
      retained: retained[i] ? [retained[i]] : [],
      required: [bytes],
      budgetBytes: budgets?.[i],
    }));
    const result =
      kind === 'reserve'
        ? reserveGraphBuffers(requests, false)
        : replanGraphBuffers(requests, false);
    if (!result) return null;
    retained = result.after.map((chunks) => chunks[0] ?? 0);
    steps.push({ replanned: true, retainedBytes: [...retained], events: result.events });
    if (result.failedBuffer !== null) return { steps, failedBuffer: result.failedBuffer };
    plan = inputs;
  }
  return { steps, failedBuffer: null };
}
