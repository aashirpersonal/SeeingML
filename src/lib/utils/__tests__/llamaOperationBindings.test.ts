// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { file, runtimeEvidence } from './llamaOperationFixture';
import {
  operationBindingTimes,
  type OperationBindingPolicy,
} from '../../inference/llamaOperationBindings';
import { resolveLlamaOperationRuntime } from '../../inference/llamaOperationRuntime';

function config(bindings: OperationBindingPolicy = 'stable-bindings', forced = false) {
  const f = runtimeEvidence(2);
  return {
    ...f,
    bindings,
    context: { ...f.context, context: 3840, microbatch: 64 },
    build: { ...f.build, graphs: true },
    environment: forced ? { LLAMA_GRAPH_REUSE_DISABLE: '1' } : {},
  };
}
const call = (length: number, remove = false, output = length - 1) => ({
  remove: remove ? [0] : [],
  tokens: Array.from({ length }, (_, i) => ({ slot: 0, output: i === output })),
});
const warmup = { bos: true, eos: true };
// The first zero-output prompt grows device backing after warmup and
// the mandatory removal probe. A new request repeats their geometry.
const workload = {
  warmup,
  request: {
    kind: 'submissions' as const,
    calls: [call(64, false, -1), call(2, true), call(2), call(2)],
  },
};
function setup(bindings?: OperationBindingPolicy, forced = false, work = workload) {
  const profile = resolveLlamaOperationRuntime(file(), config(bindings, forced));
  assert.equal(profile.status, 'resolved');
  const plan = profile.plan(work);
  assert.equal(plan.status, 'planned');
  const stages = plan.graphBindings;
  assert.ok(stages);
  const opts = {
    cpu: { batchThreads: 3, decodeThreads: 2, blas: false },
    upload: { mode: 'mmap' as const, pageBytes: 4096 },
    activeBlocksPerSm: plan.deviceAttentionLayers.map((n) => (n ? 1 : null)),
  };
  return { plan, stages, opts, probes: profile.probes };
}
function run(bindings?: OperationBindingPolicy, forced = false) {
  const { plan, opts } = setup(bindings, forced);
  const r = plan.replay({ ...opts, clock: 'no-expiry' });
  assert.equal(r.status, 'replayed');
  assert.equal(r.trace.failure, null);
  return r.trace.steps;
}

test('the same metadata key can acquire a new UID while retaining CUDA properties', () => {
  const { stages } = setup();
  const [warm, probe, , again] = stages.slice(3);
  assert.equal(probe.reused, true);
  assert.equal(again.reused, false);
  assert.equal(warm.splits[0].uid, probe.splits[0].uid);
  assert.notEqual(warm.splits[0].uid, again.splits[0].uid);
  assert.equal(warm.splits[0].key, again.splits[0].key);
  assert.equal(warm.splits[0].property, again.splits[0].property);
  assert.ok(
    stages.slice(0, 3).every((s) => s.splits.every((v) => v.uid === 0 && v.property === null)),
  );
});

test('workspace growth changes capture eligibility when the CUDA buffer moves', () => {
  const fixed = run(),
    moved = run('relocate-on-growth');
  const paths = (steps: typeof fixed) => steps.slice(6).map((s) => s.capture!.splits[0].execution);
  assert.ok(fixed[5].state.deviceGraphBytes > fixed[4].state.deviceGraphBytes);
  assert.deepEqual(paths(fixed), ['replay', 'replay', 'replay']);
  assert.deepEqual(paths(moved), ['direct', 'capture', 'replay']);
  assert.equal(fixed[6].launches.length, 0);
  assert.ok(moved[6].launches.length > 0);
  assert.deepEqual(
    fixed.map((s) => s.state),
    moved.map((s) => s.state),
  );
});

test('disabling host reuse rebuilds UIDs without preventing a CUDA replay', () => {
  const normal = run(),
    forced = run('stable-bindings', true);
  assert.equal(normal[7].capture!.reused, true);
  assert.ok(forced.every((s) => !s.capture!.reused));
  assert.notEqual(forced[6].capture!.splits[0].uid, forced[7].capture!.splits[0].uid);
  assert.equal(forced[7].capture!.splits[0].execution, 'replay');
  assert.deepEqual(
    normal.map((s) => s.state),
    forced.map((s) => s.state),
  );
});

test('the output arena and KV extent both participate in bindings', () => {
  const { stages } = setup('stable-bindings', false, {
    warmup,
    request: {
      kind: 'submissions',
      calls: [call(64), call(64), call(64), call(64), call(64), call(64, true, -1)],
    },
  });
  assert.ok(stages[6].reused);
  assert.equal(stages[9].reused, false);
  assert.ok(
    stages[9].splits.some(
      (v, i) => v.key === stages[5].splits[i].key && v.property !== stages[5].splits[i].property,
    ),
  );
  assert.ok(stages[10].splits.every((v) => !stages[9].splits.some((prev) => prev.key === v.key)));
});

test('same-shaped splits outside the KV dependency can replay independently', () => {
  const { opts, plan } = setup('stable-bindings', false, {
    warmup,
    request: { kind: 'submissions', calls: Array.from({ length: 6 }, () => call(64)) },
  });
  const r = plan.replay({ ...opts, clock: 'no-expiry' });
  assert.equal(r.status, 'replayed');
  const step = r.trace.steps[9];
  const paths = new Set(step.capture!.splits.map((s) => s.execution));
  assert.ok(paths.has('replay') && paths.has('direct'));
  for (const l of step.launches)
    assert.notEqual(step.capture!.splits.find((s) => s.split === l.split)?.execution, 'replay');
});

test('missing binding or timing evidence cannot substitute direct execution', () => {
  const f = config();
  assert.equal(
    resolveLlamaOperationRuntime(file(), { ...f, bindings: undefined }).status,
    'outside-profile',
  );
  assert.equal(
    resolveLlamaOperationRuntime(file(), { ...f, build: { ...f.build, graphs: false } }).status,
    'outside-profile',
  );
  const { plan, opts, probes, stages } = setup();
  assert.equal(plan.replay(opts).status, 'unknown');
  const times = stages.map((_, i) => i + probes);
  const prefix = Array.from({ length: probes }, (_, i) => i);
  for (const [probesUs, stagesUs] of [
    [prefix.slice(1), times],
    [prefix, times.slice(1)],
    [prefix, times.toReversed()],
    [prefix, [...times.slice(0, -1), Number.MAX_SAFE_INTEGER]],
  ]) {
    assert.deepEqual(plan.replay({ ...opts, clock: { probesUs, stagesUs } }), {
      status: 'unknown',
      reason: 'graph-timing',
    });
  }
  assert.equal(operationBindingTimes(stages, Number.MAX_SAFE_INTEGER, 'no-expiry'), null);
  assert.equal(
    plan.replay({ ...opts, clock: { probesUs: prefix, stagesUs: times } }).status,
    'replayed',
  );
});

test('a clock cannot change its length while being copied', () => {
  const { plan, stages, opts, probes } = setup();
  for (const prefix of [false, true])
    for (const grow of [true, false]) {
      const clock = { probesUs: Array<number>(probes).fill(0), stagesUs: stages.map(() => 0) };
      const a = prefix ? clock.probesUs : clock.stagesUs;
      Object.defineProperty(a, 0, {
        get() {
          if (grow) a.push(0);
          else a.length = 1;
          return 0;
        },
      });
      assert.deepEqual(plan.replay({ ...opts, clock, deviceBudgetBytes: 0 }), {
        status: 'unknown',
        reason: 'graph-timing',
      });
    }
});

test('graph metadata is immutable and each replay starts with a fresh cold cache', () => {
  const { plan, stages, opts } = setup();
  for (const value of [stages, stages[0], stages[0].splits, stages[0].splits[0]])
    assert.ok(Object.isFrozen(value));
  const args = { ...opts, clock: 'no-expiry' as const };
  const first = plan.replay(args);
  assert.equal(first.status, 'replayed');
  const pressure = plan.replay({
    ...args,
    deviceBudgetBytes: 0,
    activeBlocksPerSm: stages.map(() => null),
  });
  assert.equal(pressure.status, 'replayed');
  assert.equal(pressure.trace.failure?.component, 'weights');
  assert.equal(pressure.trace.steps.length, 0);
  assert.deepEqual(plan.replay(args), first);
});
