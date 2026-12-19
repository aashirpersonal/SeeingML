// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { replayCudaPool, type CudaPoolEvent } from '../../inference/llamaCudaPool';
import { cudaLaunchEvents, evaluateLlamaCudaRun } from '../../inference/llamaCudaExecution';
import { calculateVramBreakdown, DEFAULT_CALCULATOR_STATE } from '../llmVramEngine';

const mib = 2 ** 20;
const vmm = { mode: 'vmm', granularityBytes: 2 * mib } as const;
const legacy = { mode: 'legacy' } as const;
const debug = { mode: 'debug' } as const;
const scope = (buffers: number[], stream = 0, owner = 0) =>
  cudaLaunchEvents({ buffers }, { stream, owner });

test('VMM aligns live ranges, maps only the shortfall and retains per owner and stream', () => {
  const first = scope([2 * mib]);
  const next = scope([1]);
  const single = replayCudaPool(vmm, [...first, ...next], 2 * mib);
  assert.equal(single.status, 'ok');
  assert.equal(single.addressBytes, 2 ** 35);
  assert.equal(single.retainedBytes, 2 * mib);
  assert.equal(single.openAllocations, 0);
  assert.equal(replayCudaPool(vmm, scope([2 * mib - 127, 1])).peakBytes, 4 * mib);
  assert.equal(replayCudaPool(vmm, scope([2 * mib - 128, 1])).peakBytes, 2 * mib);
  for (const other of [scope([1], 1), scope([1], 0, 1)]) {
    const r = replayCudaPool(vmm, [...first, ...other]);
    assert.equal(r.peakBytes, 4 * mib);
    assert.equal(r.addressBytes, 2 ** 36);
  }
});

test('VMM address retry, reservation exhaustion and stack order are independent of physical OOM', () => {
  const small = { ...vmm, virtualLimitBytes: 3 * mib };
  const [a, b, freeB, freeA] = scope([1, 1]);
  assert.equal(replayCudaPool(small, [a, freeA]).addressBytes, 2 * mib);
  assert.equal(replayCudaPool(small, scope([2 * mib + 1])).status, 'virtual-oom');
  assert.equal(replayCudaPool(small, scope([1, 2 * mib])).status, 'virtual-cap');
  assert.equal(replayCudaPool(vmm, [a, b, freeA, freeB]).status, 'order');
  assert.equal(replayCudaPool(vmm, [a, b, freeB, freeA], 2 * mib - 1).missingBytes, 1);
});

test('legacy best-fit uses the entire cached block and releases excess cache entries', () => {
  const hits: number[] = [];
  replayCudaPool(
    legacy,
    [...scope([400, 900]), ...scope([499]), ...scope([513])],
    undefined,
    (step) => {
      if (step.index === 4 || step.index === 6) hits.push(step.actualBytes);
    },
  );
  assert.deepEqual(hits, [512, 1024]);
  const full = replayCudaPool(legacy, scope(Array(257).fill(1)));
  assert.equal(full.peakBytes, 257 * 256);
  assert.equal(full.retainedBytes, 256 * 256);
  assert.equal(full.invalidations, 1);
  assert.equal(replayCudaPool(debug, scope([137, 9])).retainedBytes, 0);
});

test('one local retry makes legacy success nonmonotone across capacities', () => {
  const events = [...scope([400]), ...scope([900]), ...scope([1], 1)];
  const small = replayCudaPool(legacy, events, 1280);
  assert.equal(small.status, 'ok');
  assert.equal(small.flushes, 1);
  const large = replayCudaPool(legacy, events, 1536);
  assert.equal(large.status, 'oom');
  assert.equal(large.index, 4);
  assert.equal(large.missingBytes, 256);
  assert.equal(large.retainedBytes, 1536);
  assert.equal(replayCudaPool(legacy, events, 1792).status, 'ok');
});

test('bad requests and handle contradictions are rejected at the source', () => {
  const [a, free] = scope([1]);
  const handle = { op: 'cublas', workspaceBytes: mib, stream: 0 } as const;
  for (const events of [
    [a, a],
    [free],
    scope([0]),
    scope([0.5]),
    scope([1], 8),
    [handle, { ...handle, workspaceBytes: 0 }],
  ]) {
    assert.throws(() => replayCudaPool(legacy, events), RangeError);
  }
  assert.throws(() => replayCudaPool({ ...vmm, granularityBytes: 0 }, []), RangeError);
  assert.throws(
    () => cudaLaunchEvents({ buffers: [], handle: { after: 1, workspaceBytes: 0 } }, { stream: 0 }),
    RangeError,
  );
});

const base = {
  ...DEFAULT_CALCULATOR_STATE,
  runtime: 'llamacpp',
  modelId: 'llama-3.1-8b',
  quantId: 'q4_k_m',
  gpuId: 'rtx-4060-8',
  kvPrecisionId: 'q4',
  hostRamGB: 64,
  offloadLayers: 1,
  gpuReserveGiB: 0.2,
  contextLength: 83712,
} as const;
const trace = (events: CudaPoolEvent[], slotIndex = 0) => ({ slotIndex, events, policy: debug });

test('fixed split prices a failing request at the exact byte without changing the search or host', () => {
  const plan = calculateVramBreakdown(base).singleLlama!;
  const free = 3478949;
  assert.equal(plan.memory.marginBytes, free);
  for (const delta of [-1, 0, 1]) {
    const r = evaluateLlamaCudaRun(plan, [trace(scope([free + delta]))]);
    assert.equal(r.devices[0].memory?.marginBytes, 0 - delta);
    assert.equal(r.status, delta > 0 ? 'oom' : 'tight');
    assert.equal(r.host, plan.host);
  }
  const mapped = evaluateLlamaCudaRun(plan, [{ ...trace(scope([2 * mib + 1])), policy: vmm }]);
  assert.equal(mapped.devices[0].memory?.marginBytes, -715355);
  assert.equal(mapped.devices[0].replay.peakBytes, 0);
  assert.equal(mapped.devices[0].replay.missingBytes, 715355);
  assert.equal(plan.memory.marginBytes, free);
  assert.equal(plan.maxContext, 83712);
});

test('spare variable allowance covers execution once, driver residency has a separate floor', () => {
  const plan = calculateVramBreakdown({
    ...base,
    contextLength: 1024,
    kvPrecisionId: 'fp16',
  }).singleLlama!;
  const shard = plan.workspace.devices[0];
  const credit = shard.graphEstimateBytes - shard.graphReservationBytes!;
  assert.equal(credit, 165941464);
  for (const delta of [-1, 0, 1]) {
    const r = evaluateLlamaCudaRun(plan, [
      { ...trace(scope([credit + delta])), otherFixedBytes: shard.runtimeReserveBytes + 7 },
    ]);
    assert.equal(
      r.devices[0].memory?.requiredBytes,
      plan.memory.requiredBytes + 7 + Math.max(0, delta),
    );
  }
});

test('two-card traces bind to physical slots, independent of argument order', () => {
  const plan = calculateVramBreakdown({
    ...base,
    modelId: 'llama-3.3-70b',
    kvPrecisionId: 'fp16',
    gpuId: 'rtx-3090-24',
    gpuCount: 2,
    gpuReservesGiB: [0.2, 0.15],
    contextLength: 19456,
    offloadLayers: 0,
  }).devicePlan!;
  const empty = trace([], 1);
  const r = evaluateLlamaCudaRun(plan, [empty, trace(scope([12952826]))]);
  assert.equal(r.devices[0].memory?.marginBytes, -1);
  assert.equal(r.devices[1].memory?.marginBytes, 777488592);
  assert.equal(r.status, 'oom');
  assert.throws(() => evaluateLlamaCudaRun(plan, [empty, empty]), RangeError);
  assert.throws(() => evaluateLlamaCudaRun(plan, [empty]), RangeError);
  for (const slotIndex of [-1, 0.5, Number.MAX_SAFE_INTEGER + 1]) {
    const devices = [{ ...plan.devices[0], slotIndex }, plan.devices[1]];
    assert.throws(
      () => evaluateLlamaCudaRun({ ...plan, devices }, [empty, trace([], slotIndex)]),
      RangeError,
    );
  }
  const sparse = [{ ...plan.devices[0], slotIndex: 7 }, plan.devices[1]];
  assert.equal(
    evaluateLlamaCudaRun({ ...plan, devices: sparse }, [empty, trace([], 7)]).devices[0].slotIndex,
    7,
  );
});

test('unavailable reservation, invalid lifetime, virtual failure and unknown host never claim a fit', () => {
  const plan = calculateVramBreakdown({ ...base, hostRamGB: 0 }).singleLlama!;
  assert.equal(evaluateLlamaCudaRun(plan, [trace([])]).status, 'unknown');
  const invalid = evaluateLlamaCudaRun(plan, [
    { ...trace(scope([1])), policy: { ...vmm, virtualLimitBytes: 1 } },
  ]);
  assert.equal(invalid.status, 'failed');
  assert.equal(invalid.devices[0].memory, null);
  assert.throws(() => evaluateLlamaCudaRun(plan, [trace(scope([1]).slice(0, 1))]), RangeError);
  for (const change of [
    { gpuId: 'rx-7900-xtx-24' },
    { contextLength: 511 },
    { offloadLayers: 32 },
  ]) {
    const p = calculateVramBreakdown({ ...base, ...change }).singleLlama!;
    assert.throws(() => evaluateLlamaCudaRun(p, [trace([])]), RangeError);
  }
});
