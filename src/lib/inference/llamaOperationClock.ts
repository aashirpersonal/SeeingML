// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { OperationBindingStage } from './llamaOperationBindings';
import type { OperationCaptureEvidence, OperationComputeTime } from './llamaOperationCapture';

interface StageLookups {
  /** All optimizers run before any compute. Empty on host reuse. */
  readonly optimizeUs: readonly number[];
  /** Empty on reserve. One scalar, observed tuple or prospective clock per split. */
  readonly computeUs: readonly OperationComputeTime[];
}

export type OperationGraphClock =
  | {
      /** All lookups of each setup check and then each stage coincide. */
      readonly probesUs: readonly number[];
      readonly stagesUs: readonly number[];
    }
  | {
      /** One timestamp per CUDA split for each split-only setup probe. */
      readonly probeLookupsUs: readonly (readonly number[])[];
      readonly lookups: readonly StageLookups[];
    };

// Keep caller arrays out of the replay. Recheck every length after the
// last getter, including earlier arrays that a later getter may resize.
function clockReader() {
  const snapshots = new Map<readonly unknown[], readonly unknown[]>();
  const stages = new Map<StageLookups, StageLookups>();
  const potential = new Map<object, readonly number[]>();
  let last = 0;
  function list<T, U>(input: readonly T[], n: number, read: (v: T, i: number) => U) {
    if (!Array.isArray(input) || input.length !== n) throw new RangeError('Invalid lookup count');
    // A repeated reference has one snapshot, even if later getters
    // replace or resize the original. Recheck order on every use.
    const values = snapshots.get(input) ?? Array.from({ length: n }, (_, i) => input[i]);
    if (values.length !== n) throw new RangeError('Reused lookup array changed length');
    snapshots.set(input, values);
    return values.map((v, i) => read(v as T, i));
  }
  function stage(row: StageLookups) {
    if (!row || typeof row !== 'object' || Array.isArray(row))
      throw new RangeError('Missing stage clock');
    const fields = stages.get(row) ?? { optimizeUs: row.optimizeUs, computeUs: row.computeUs };
    stages.set(row, fields);
    return fields;
  }
  function time(t: number) {
    if (!Number.isSafeInteger(t) || !Number.isSafeInteger(t + 10_000_000) || t < last)
      throw new RangeError('Invalid lookup time');
    last = t;
    return t;
  }
  function compute(v: OperationComputeTime): OperationComputeTime {
    if (typeof v === 'number') return time(v);
    if (v && typeof v === 'object' && 'potentialUs' in v) {
      if (Array.isArray(v)) throw new RangeError('Ambiguous compute clock');
      const samples = potential.get(v) ?? v.potentialUs;
      potential.set(v, samples);
      const [a, b, c, d] = list(samples, 4, time);
      return { potentialUs: [a, b, c, d] };
    }
    const n = v?.length;
    if (n !== 3 && n !== 4) throw new RangeError('Invalid compute clock');
    const [a, b, c, d] = list(v, n, time);
    return n === 3 ? [a, b, c] : [a, b, c, d];
  }
  return {
    list,
    time,
    compute,
    stage,
    complete() {
      for (const [row, saved] of snapshots) if (row.length !== saved.length) return false;
      return true;
    },
  };
}

/** Cold, one-slot decoder. Split-only placement checks use a one-token
 * full KV view like the token-generation reserve. Co-timed checks can
 * use one representative reserve key because no live key exists yet. */
export function operationBindingTimes(
  stages: readonly OperationBindingStage[],
  probeCount: number,
  clock: 'no-expiry' | OperationGraphClock,
): OperationCaptureEvidence | null {
  if (probeCount !== 3 && probeCount !== 4) return null;
  const key = stages[0]?.splits[0]?.key;
  if (key === undefined) return null;
  const { list, time, compute, stage, complete } = clockReader();
  try {
    if (clock !== 'no-expiry' && (!clock || typeof clock !== 'object' || Array.isArray(clock)))
      return null;
    if (clock !== 'no-expiry' && ('lookups' in clock || 'probeLookupsUs' in clock)) {
      if ('stagesUs' in clock || 'probesUs' in clock) return null;
      const setup = stages[1]?.splits;
      if (!setup?.length || setup.some((s) => s.property !== null)) return null;
      const { probeLookupsUs, lookups } = clock;
      const probes = list(probeLookupsUs, probeCount, (row) =>
        list(row, setup.length, (v, i) => ({ key: setup[i].key, timeUs: time(v) })),
      ).flat();
      const rows = list(lookups, stages.length, (row, i) => {
        const { optimizeUs, computeUs } = stage(row);
        const { splits, reused } = stages[i];
        const reserve = splits[0]?.property === null;
        const starts = list(optimizeUs, reused ? 0 : splits.length, time);
        const runs = list(computeUs, reserve ? 0 : splits.length, compute);
        return splits.map(({ split, key, property }, j) => ({
          split,
          key,
          property,
          optimizeUs: reused ? null : starts[j],
          computeUs: reserve ? null : runs[j],
        }));
      });
      return complete() ? { probes, stages: rows } : null;
    }
    const { probesUs, stagesUs } =
      clock === 'no-expiry'
        ? { probesUs: Array<number>(probeCount).fill(0), stagesUs: stages.map(() => 0) }
        : clock;
    const prefix = list(probesUs, probeCount, time);
    const times = list(stagesUs, stages.length, time);
    if (!complete()) return null;
    return {
      probes: prefix.map((timeUs) => ({ key, timeUs })),
      stages: stages.map(({ reused, splits }, i) =>
        splits.map(({ split, key, property }) => ({
          split,
          key,
          property,
          optimizeUs: reused ? null : times[i],
          computeUs: property === null ? null : times[i],
        })),
      ),
    };
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}
