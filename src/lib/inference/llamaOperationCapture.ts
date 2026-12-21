// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { cudaCaptureState } from './llamaCudaCapture';
import { cudaLaunchEvents } from './llamaCudaExecution';
import type { operationCudaWork } from './llamaOperationCuda';
import type { LlamaOperationShape } from './llamaOperationGraph';
import { operationSplitSchedule } from './llamaOperationSplits';

export type OperationComputeTime =
  | number
  | readonly [number, number, number]
  | readonly [number, number, number, number]
  /** Prospective clock for simulation. The fourth lookup occurs only on
   * capture or replay. No knowledge of the chosen path is required. */
  | { readonly potentialUs: readonly [number, number, number, number] };
interface Binding {
  readonly split: number;
  /** Equality label for the first tensor object, independent of its data pointer. */
  readonly key: number;
  /** Per-key equivalence class for the full CUDA node snapshot, including
   * source data, shapes, strides and conversion scratch. Null on reserve. */
  readonly property: number | null;
  /** All optimizations precede any computation. Null on framework reuse. */
  readonly optimizeUs: number | null;
  /** A single time co-times the lookups within this compute. Supply
   * three times for direct, four for capture/replay, null for reserves. */
  readonly computeUs: OperationComputeTime | null;
}

export interface OperationCaptureEvidence {
  /** Pre-reservation CUDA optimization calls in order. */
  readonly probes: readonly { readonly key: number; readonly timeUs: number }[];
  /** One row per CUDA split in scheduler order, including empty work. */
  readonly stages: readonly (readonly Binding[])[];
}

type Cache = ReturnType<typeof cudaCaptureState>;
type Launch = ReturnType<typeof operationCudaWork>['launches'][number];
type ScheduleHeads = Parameters<ReturnType<typeof operationSplitSchedule>>[1];
type Schedule = ReturnType<ReturnType<typeof operationSplitSchedule>>;
type Path = ReturnType<Cache['select']>;
export interface OperationCaptureStep {
  readonly reused: boolean;
  readonly splits: (Schedule['splits'][number] & {
    key: number;
    execution: Path | 'reserve';
    invalidated: boolean;
    plannedLaunches: number;
  })[];
}

function label(n: unknown): asserts n is number {
  if (typeof n !== 'number' || !Number.isSafeInteger(n) || n < 0)
    throw new RangeError('Invalid graph identity or timestamp');
}

// Dense compatible splits at ggml-cuda.cu:2910–2976. The first
// lookup selects and refreshes this key. Later lookups of that same
// key can still change the expiry of other keys in the context.
// Discard the trace and cache on invalid timing evidence.
export function selectOperationCapture(
  cache: Cache,
  key: number,
  property: number,
  uid: number,
  clock: OperationComputeTime,
) {
  label(key);
  label(property);
  if (typeof clock === 'number') return cache.select(key, String(property), clock, true, uid);
  if (!clock || typeof clock !== 'object') throw new RangeError('Missing CUDA clock');
  const potential = 'potentialUs' in clock;
  if (potential && Array.isArray(clock)) throw new RangeError('Ambiguous CUDA clock');
  const input = potential ? clock.potentialUs : clock;
  if (!Array.isArray(input) || (input.length !== 4 && (potential || input.length !== 3)))
    throw new RangeError('Invalid CUDA lookup count');
  const n = input.length;
  const times = Array.from({ length: n }, (_, i) => input[i]);
  if (input.length !== n) throw new RangeError('Unstable CUDA clock');
  for (const [i, t] of times.entries()) {
    label(t);
    if (!Number.isSafeInteger(t + 10_000_000) || (i && times[i - 1] > t))
      throw new RangeError('Invalid CUDA clock');
  }
  const execution = cache.select(key, String(property), times[0], true, uid);
  const count = execution === 'direct' ? 3 : 4;
  if (!potential && times.length !== count) throw new RangeError('Inconsistent CUDA lookup count');
  for (let i = 1; i < count; i++) cache.touch(key, times[i]);
  return execution;
}

/** One cold scheduler and CUDA context. Binding labels are evidence,
 * never inferred from retained graph bytes or equality of token counts.
 * A split can contain several executable chunks. Their memory is unknown. */
export function operationCapture(
  evidence: OperationCaptureEvidence,
  count: number,
  frameworkReuse: boolean,
) {
  const cache = cudaCaptureState(true);
  const assign = operationSplitSchedule(frameworkReuse);
  const { probes, stages } = evidence;
  if (!Array.isArray(probes) || !Array.isArray(stages) || stages.length !== count)
    throw new RangeError('Missing CUDA capture evidence');
  for (const probe of probes) {
    const key = probe?.key,
      time = probe?.timeUs;
    label(key);
    label(time);
    cache.touch(key, time);
  }
  let last: Binding[] = [];
  let active: OperationCaptureStep['splits'][number] | undefined;
  const kernels = new Map<string, string>();
  const arenas = new Map<number, number>();

  function begin(index: number, shape: LlamaOperationShape, heads: ScheduleHeads) {
    const schedule = assign(shape, heads);
    const rows = stages[index];
    if (!Array.isArray(rows) || rows.length !== heads.length)
      throw new RangeError('Missing CUDA split');
    const entries = Array.from(rows, (r: Binding) => ({ ...r }));
    const keys = new Set<number>();
    const arena = shape.reserve ? 2 : shape.outputs;
    const outcome: OperationCaptureStep = { reused: schedule.reused, splits: [] };
    for (const [i, entry] of entries.entries()) {
      const { split, key, property, optimizeUs, computeUs } = entry;
      label(key);
      if (
        split !== heads[i].split ||
        keys.has(key) ||
        (arenas.has(key) && arenas.get(key) !== arena)
      )
        throw new RangeError('Invalid CUDA split key');
      keys.add(key);
      arenas.set(key, arena);
      if (schedule.reused) {
        if (
          optimizeUs !== null ||
          last[i]?.key !== key ||
          last[i].property !== property ||
          last[i].split !== split
        )
          throw new RangeError('Changed binding on reused host graph');
      } else {
        label(optimizeUs);
        cache.touch(key, optimizeUs);
      }
      if (shape.reserve) {
        if (property !== null || computeUs !== null) throw new RangeError('Compute during reserve');
      } else {
        label(property);
        if (computeUs === null) throw new RangeError('Missing CUDA compute time');
      }
    }
    last = entries;
    function enter(i: number, launches: readonly Launch[]) {
      const { key, property, computeUs } = entries[i];
      const head = schedule.splits[i];
      let execution: Path | 'reserve' = 'reserve';
      if (property !== null && computeUs !== null) {
        // Reject contradictory evidence even if a stale label would
        // otherwise suppress all host allocation requests for this split.
        const id = key + '/' + property;
        const kernel = JSON.stringify([
          head.layer,
          head.role,
          launches.map((l) => [
            l.layer,
            l.role,
            l.path,
            l.rows,
            l.fusion,
            l.scratchHit,
            l.buffers,
            l.role === 'fa' ? shape.span : 0,
          ]),
        ]);
        if (kernels.has(id) && kernels.get(id) !== kernel)
          throw new RangeError('Changed CUDA launch under equal node properties');
        kernels.set(id, kernel);
        execution = selectOperationCapture(cache, key, property, head.uid, computeUs);
      }
      active = { ...head, key, execution, invalidated: false, plannedLaunches: launches.length };
      outcome.splits.push(active);
      return execution;
    }
    return { outcome, enter };
  }
  return {
    begin,
    invalidate() {
      if (active?.execution === 'capture') throw new RangeError('Invalidation during CUDA capture');
      cache.invalidate();
      if (active) active.invalidated = true;
    },
    capturing: () => active?.execution === 'capture',
  };
}

// A CPU worker can grow between any two CUDA splits, so the caller
// advances this iterator up to each CPU split, never across it.
export function operationSubmissions(
  launches: Launch[],
  heads: ScheduleHeads | undefined,
  schedule?: ReturnType<ReturnType<typeof operationCapture>['begin']>,
) {
  let cursor = 0,
    gpu = 0;
  const issued: Launch[] = schedule ? [] : launches;
  function* before(bound: number) {
    if (schedule && heads) {
      // Even an empty split can expire another key or warm its own.
      while (gpu < heads.length && heads[gpu].split < bound) {
        const start = cursor,
          split = heads[gpu].split;
        while (launches[cursor]?.split === split) cursor++;
        const group = launches.slice(start, cursor);
        if (schedule.enter(gpu++, group) === 'replay') continue;
        for (const launch of group) {
          issued.push(launch);
          yield* cudaLaunchEvents(launch, { stream: 0 });
        }
      }
    } else {
      while (cursor < launches.length && launches[cursor].split < bound)
        yield* cudaLaunchEvents(launches[cursor++], { stream: 0 });
    }
    if (cursor < launches.length && launches[cursor].split < bound)
      throw new RangeError('Unmatched CUDA launch');
  }
  return { before, issued };
}
