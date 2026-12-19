// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  replayCudaPool,
  type CudaPoolEvent,
  type CudaPoolPolicy,
  type CudaPoolStep,
} from './llamaCudaPool';
import type { CudaCall, CudaCliStartup } from './llamaCudaSchedule';
import {
  expandLlamaCudaCalls,
  type CudaSequenceModel,
  type CudaSequenceRequest,
} from './llamaCudaSequence';

export interface CudaCliRequest extends CudaSequenceRequest, CudaCliStartup {
  readonly outputSelection: 'last';
  /** Stable requires a compatible graph build and split, fixed first-node
   * identities and unchanged node, source and scratch bindings at equal
   * geometry, without key expiry. Shape alone cannot establish this. */
  readonly graphs: 'disabled' | 'stable-bindings';
}

type Execution = 'direct' | 'capture' | 'replay';
interface CompletedCall extends CudaCall {
  readonly execution: Execution;
  readonly firstEvent: number;
  readonly eventCount: number;
  readonly firstLaunch: number;
  /** Host dispatches only. Replay still runs the captured GPU work. */
  readonly launchCount: number;
  readonly retainedBytes: number;
  readonly invalidated: boolean;
}

// llama-context.cpp:3188–3190 keeps distinct results for zero and positive
// outputs. ggml-cuda.cu:2499–2550,2910–2976 keys the graph by its first node.
// A changed signature restarts warmup. Capture itself visits host allocators.
function graphExecution(enabled: boolean) {
  const previous = new Map<number, { rows: number; cells: number; captured: boolean }>();
  function select({ rows, cells, outputs }: CudaCall): Execution {
    if (!enabled) return 'direct';
    const last = previous.get(outputs);
    if (!last || last.rows !== rows || last.cells !== cells) {
      previous.set(outputs, { rows, cells, captured: false });
      return 'direct';
    }
    if (last.captured) return 'replay';
    last.captured = true;
    return 'capture';
  }
  return { select, invalidate: () => previous.clear() };
}

/** ggml-org/llama.cpp 7b923e60. Successful single-slot CLI initialization
 * with a fresh projection/attention pool, then one uncached text request.
 * Same dense device and dispatch assumptions as traceLlamaCudaSequence.
 * Capacity is net of fixed allocations. The exact stream of requests can
 * depend on that capacity. Do not reuse it for other budgets or search.
 * No driver, graph executable storage, physical KV contents or peak claim. */
export function replayLlamaCudaCli(
  model: CudaSequenceModel,
  request: CudaCliRequest,
  policy: CudaPoolPolicy,
  capacityBytes?: number,
  observe?: (step: CudaPoolStep) => void,
) {
  const { graphs, warmup, decodeSteps, ...sequence } = request;
  if (!['disabled', 'stable-bindings'].includes(graphs))
    throw new RangeError('Missing CUDA graph execution conditions');
  const plan = expandLlamaCudaCalls(model, sequence, { warmup, decodeSteps });
  const graph = graphExecution(graphs === 'stable-bindings' && policy.mode !== 'debug');
  const phases: CompletedCall[] = [];
  const launches: typeof plan.launches = [];
  const events: CudaPoolEvent[] = [];
  let retainedBytes = 0;
  let invalidated = false;

  function* requests() {
    for (const [index, call] of plan.calls.entries()) {
      const execution = graph.select(call);
      const firstEvent = events.length;
      const firstLaunch = launches.length;
      invalidated = false;
      if (execution !== 'replay') {
        const phase = plan.phases[index];
        let cursor = phase.firstEvent;
        for (let i = phase.firstLaunch; i < phase.firstLaunch + phase.launchCount; i++) {
          const launch = plan.launches[i];
          launches.push(launch);
          // Each scoped request also has a matching release. Stop producing
          // work at the first failed request, even in the middle of a launch.
          const end = cursor + 2 * launch.buffers.length;
          while (cursor < end) {
            const event = plan.events[cursor++];
            events.push(event);
            yield event;
          }
        }
      }
      if (invalidated && execution === 'capture')
        throw new RangeError('Cannot establish CUDA capture after a pool invalidation');
      phases.push({
        ...call,
        execution,
        firstEvent,
        eventCount: events.length - firstEvent,
        firstLaunch,
        launchCount: launches.length - firstLaunch,
        retainedBytes,
        invalidated,
      });
    }
  }

  const pool = replayCudaPool(policy, requests(), capacityBytes, (step) => {
    retainedBytes = step.deviceBytes;
    // ggml-cuda.cu:590–599,646–654,678–682. Freeing a legacy block
    // invalidates every graph in the context, even after a successful retry.
    if (step.invalidated) {
      invalidated = true;
      graph.invalidate();
    }
    observe?.(step);
  });
  return {
    evidence: 'conditional' as const,
    phases,
    launches,
    events,
    pool,
    failedPhase: pool.status === 'ok' ? null : phases.length,
  };
}
