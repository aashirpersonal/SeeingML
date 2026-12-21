// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { file, runtimeEvidence } from './llamaOperationFixture';
import { resolveLlamaOperationRuntime } from '../../inference/llamaOperationRuntime';
import type { OperationComputeTime } from '../../inference/llamaOperationCapture';
import type { OperationBindingPolicy } from '../../inference/llamaOperationWorkspace';

function profile(bindings: OperationBindingPolicy = 'observed-bindings') {
  const f = runtimeEvidence(2);
  const r = resolveLlamaOperationRuntime(file(), {
    ...f,
    bindings,
    build: { ...f.build, graphs: true },
    context: { ...f.context, context: 3840, batch: 1024, microbatch: 64 },
  });
  assert.equal(r.status, 'resolved');
  return r;
}

const call = (n: number, remove = false) => ({
  remove: remove ? [0] : [],
  tokens: Array.from({ length: n }, (_, i) => ({ slot: 0, output: n === 2 && i === 1 })),
});
// Five zero-output microbatches grow the device graph twice. Clearing
// the slot puts the output arena back at its warmup geometry.
const work = {
  warmup: { bos: true, eos: true },
  request: { kind: 'submissions' as const, calls: [call(320), call(2, true), call(2), call(2)] },
};
const growth = [
  { stage: 0, bytes: 56_033_792, handle: 0, baseBytes: 0 },
  { stage: 5, bytes: 56_066_560, handle: 1, baseBytes: -67_108_864 },
  { stage: 9, bytes: 57_147_904, handle: 0, baseBytes: 0 },
];
function setup(events = growth) {
  const p = profile();
  const plan = p.plan(work, events);
  assert.equal(plan.status, 'planned');
  const bindings = plan.graphBindings;
  assert.ok(bindings);
  const options = {
    cpu: { batchThreads: 3, decodeThreads: 2, blas: false },
    upload: { mode: 'mmap' as const, pageBytes: 4096 },
    activeBlocksPerSm: plan.deviceAttentionLayers.map((n) => (n ? 1 : null)),
  };
  const execute = plan.replay;
  function replay(clock: NonNullable<Parameters<typeof execute>[0]['clock']> = 'no-expiry') {
    const r = execute({ ...options, clock });
    assert.equal(r.status, 'replayed');
    assert.equal(r.trace.failure, null);
    return r.trace.steps;
  }
  const clock = {
    probeLookupsUs: Array.from({ length: p.probes }, () => bindings[1].splits.map(() => 0)),
    lookups: bindings.map(({ reused, splits }, i) => ({
      optimizeUs: reused ? [] : splits.map(() => 0),
      computeUs: i < 3 ? [] : splits.map((): OperationComputeTime => 0),
    })),
  };
  return { plan, options, bindings, clock, replay };
}

test('an inactive CUDA entry can replay when both workspace identities return', () => {
  const { replay, bindings } = setup();
  assert.notEqual(bindings[4].splits[0].uid, bindings[10].splits[0].uid);
  assert.equal(bindings[4].splits[0].property, bindings[10].splits[0].property);
  const steps = replay();
  for (const { stage, bytes } of growth) assert.equal(steps[stage].state.deviceGraphBytes, bytes);
  assert.deepEqual(
    steps.slice(10).map((s) => s.capture!.splits[0].execution),
    ['replay', 'replay', 'replay'],
  );
});

test('moving just the buffer or just the data can require a new capture', () => {
  for (const change of [{ handle: 7 }, { baseBytes: 256 }]) {
    const rows = growth.map((r, i) => (i === 2 ? { ...r, ...change } : r));
    const { replay } = setup(rows);
    rows[2].handle = 0;
    rows[2].baseBytes = 0;
    assert.deepEqual(
      replay()
        .slice(10)
        .map((s) => s.capture!.splits[0].execution),
      ['direct', 'capture', 'replay'],
    );
  }
});

test('observed workspace identities must describe exactly the growth events', () => {
  const p = profile();
  const [a, b, c] = growth;
  for (const rows of [
    undefined,
    [],
    [a, b],
    [a, c, b],
    [a, b, c, c],
    [a, { ...b, bytes: b.bytes + 1 }, c],
    [a, b, { ...c, stage: 8 }],
    [a, { ...b, handle: -1 }, c],
    [a, b, { ...c, baseBytes: Number.MAX_SAFE_INTEGER }],
    [a, b, { ...c, baseBytes: NaN }],
  ]) {
    assert.equal(p.plan(work, rows).status, 'unknown');
  }
  assert.equal(profile('stable-bindings').plan(work, growth).status, 'outside-profile');
});

test('one mutable growth record cannot stand for several different allocations', () => {
  const row = { ...growth[0] };
  const repeated = [row, row, row];
  Object.defineProperty(repeated, 1, { get: () => Object.assign(row, growth[1]) });
  Object.defineProperty(repeated, 2, { get: () => Object.assign(row, growth[2]) });
  assert.equal(profile().plan(work, repeated).status, 'unknown');
});

test('per-lookup times include all setup probes and skip optimizers on reuse', () => {
  const { replay, plan, options, clock } = setup();
  assert.deepEqual(replay(clock), replay());
  clock.lookups[4].optimizeUs.push(0);
  assert.equal(plan.replay({ ...options, clock }).status, 'unknown');
  clock.lookups[4].optimizeUs.pop();
  clock.probeLookupsUs[1].pop();
  assert.equal(plan.replay({ ...options, clock }).status, 'unknown');
});

test('a sweep during the fourth lookup changes another split at the microsecond boundary', () => {
  const { clock, replay } = setup();
  for (const row of clock.lookups.slice(8)) {
    row.optimizeUs.fill(10_000_000);
    row.computeUs.fill(10_000_000);
  }
  function next(t: number) {
    clock.lookups[8].computeUs[0] = { potentialUs: [5_000_000, 5_000_000, 5_000_000, t] };
    return replay(clock)[8].capture!.splits[1].execution;
  }
  assert.equal(next(9_999_999), 'replay');
  assert.equal(next(10_000_000), 'direct');
});

test('prospective samples select the path without knowing the number of lookups', () => {
  const { replay, plan, options, clock } = setup();
  for (const row of clock.lookups) row.computeUs.fill({ potentialUs: [0, 0, 0, 0] });
  const steps = replay(clock);
  assert.deepEqual(steps, replay());
  clock.lookups[3].computeUs[0] = [0, 0, 0, 0];
  assert.equal(plan.replay({ ...options, clock }).status, 'unknown');
  clock.lookups[3].computeUs[0] = [0, 0, 0];
  clock.lookups[4].computeUs[0] = [0, 0, 0, 0];
  assert.deepEqual(replay(clock), steps);
});

test('all optimizer times precede the first compute and prospective clocks are ordered', () => {
  const { clock, plan, options } = setup();
  clock.lookups[5].optimizeUs[1] = 1;
  assert.equal(plan.replay({ ...options, clock }).status, 'unknown');
  clock.lookups[5].optimizeUs[1] = 0;
  clock.lookups[3].computeUs[0] = { potentialUs: [0, 0, 1, 0] };
  assert.equal(plan.replay({ ...options, clock }).status, 'unknown');
});

test('a shared clock array cannot acquire a different length at the next lookup', () => {
  const { clock, plan, options } = setup();
  const t: [number, number, number] = [0, 0, 0];
  clock.lookups[3].computeUs[0] = t;
  Object.defineProperty(clock.lookups[4].computeUs, 0, {
    get() {
      t.push(0);
      return t;
    },
  });
  assert.equal(plan.replay({ ...options, clock }).status, 'unknown');
});

test('identical probe fields are snapshotted once and rechecked in order', () => {
  const { clock, replay } = setup();
  let reads = 0;
  const shared = [0];
  Object.defineProperty(shared, 0, {
    get() {
      reads++;
      return 0;
    },
  });
  clock.probeLookupsUs.fill(shared);
  assert.deepEqual(replay(clock), replay());
  assert.equal(reads, 1);
});
