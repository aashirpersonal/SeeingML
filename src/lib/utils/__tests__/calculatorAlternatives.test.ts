// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  calculatorFitOptions,
  calculatorSpeed,
  compareCalculatorFormats,
  needsRamCheck,
} from '../calculatorAlternatives';
import { resolveCalculatorChoice as update } from '../calculatorChoices';
import {
  calculateVramBreakdown as estimate,
  DEFAULT_CALCULATOR_STATE as base,
  QUICK_SCENARIOS,
  round1,
  round2,
  type CalculatorState,
} from '../llmVramEngine';

const demo = update(base, {
  ...QUICK_SCENARIOS.find((s) => s.id === 'oom-70b-demo')!.state,
  hostRamGB: 16,
});

test('70B offers a higher precision fit and a faster fit on the original single card', () => {
  const original = estimate(demo);
  assert.equal(original.status, 'oom');
  const { local, hardware } = calculatorFitOptions(demo, original);
  assert.ok(hardware.length && hardware.every((f) => f.next.gpuCount > 1));
  assert.equal(local[0].next.quantId, 'q3_k_m');
  assert.equal(local[0].next.kvPrecisionId, 'fp16');
  const fast = local.find((f) => f.next.quantId === 'iq2_s' && f.next.kvPrecisionId === 'q4')!;
  assert.equal(fast.next.offloadLayers, 7);
  assert.equal(fast.estimate.headroomGB, 0.17);
  assert.equal(fast.estimate.estimatedTokPerSec, 10.8);
  for (const fix of local) {
    const state = update(demo, fix.patch);
    assert.deepEqual(state, fix.next);
    assert.deepEqual(estimate(state), fix.estimate);
    assert.equal(state.gpuId, demo.gpuId);
    assert.equal(state.gpuCount, 1);
    assert.equal(state.hostRamGB, 16);
    assert.equal(state.contextLength, demo.contextLength);
    assert.equal(state.batchSize, demo.batchSize);
    assert.equal(state.runtime, demo.runtime);
    assert.equal(fix.estimate.unsupportedReason, null);
    assert.notEqual(fix.estimate.status, 'oom');
    assert.ok(fix.estimate.hostMemory!.marginBytes! > 0);
    assert.equal(fix.estimate.singleLlama!.minimumHostLayers, state.offloadLayers);
  }
});

test('host-only overflow and reserved memory are checked separately from GPU capacity', () => {
  const state = { ...demo, offloadLayers: 50 };
  const current = estimate(state);
  assert.equal(current.hostMemory!.status, 'oom');
  assert.equal(current.overflowGB, 0);
  assert.equal(calculatorSpeed(state, current), null);
  const { local } = calculatorFitOptions(state, current);
  assert.ok(local.length && local.every((fix) => fix.estimate.requiredHostRamGB <= 16));
  const reserved = { ...demo, gpuReserveGiB: 1, hostReserveGiB: 4 };
  const fixes = calculatorFitOptions(reserved, estimate(reserved));
  assert.ok(fixes.local.length);
  for (const { next, estimate } of fixes.local) {
    assert.equal(next.hostReserveGiB, 4);
    assert.equal(next.gpuReserveGiB, 1);
    assert.ok(estimate.requiredHostRamGB <= 12 && estimate.totalVramGB <= 23);
  }
  const unknown = { ...demo, hostRamGB: 0 };
  const pending = calculatorFitOptions(unknown, estimate(unknown));
  assert.ok(pending.local.length && pending.local.every((f) => needsRamCheck(f.estimate)));
});

test('weight and KV rows keep workload, runtime and placement constant and replay their deltas', () => {
  const state = { ...base, contextLength: 8192, batchSize: 2, hostRamGB: 32, offloadLayers: 2 };
  const current = estimate(state);
  for (const kind of ['weights', 'cache'] as const) {
    const { rows, unavailable } = compareCalculatorFormats(state, current, kind);
    assert.ok(unavailable.some((message) => message.includes('FP8')));
    assert.ok(!rows.some((row) => row.id === 'fp8'));
    assert.equal(rows.filter((row) => row.selected).length, 1);
    for (const row of rows) {
      assert.deepEqual(Object.keys(row.patch), [kind === 'weights' ? 'quantId' : 'kvPrecisionId']);
      const next = update(state, row.patch);
      assert.deepEqual(next, { ...state, ...row.patch });
      const applied = estimate(next);
      assert.equal(row.deltaGiB, round2(applied.totalVramGB - current.totalVramGB));
      assert.equal(
        row.deltaSpeed,
        round1(applied.estimatedTokPerSec! - current.estimatedTokPerSec!),
      );
    }
  }
});

test('supported over-capacity formats remain comparable without a fictitious launch speed', () => {
  const state: CalculatorState = { ...base, gpuId: 'rtx-3060-12', runtime: 'vllm' };
  const current = estimate(state);
  const { rows } = compareCalculatorFormats(state, current, 'weights');
  assert.equal(rows.find((r) => r.selected)!.speed, null);
  assert.ok(rows.some((r) => r.id === 'awq' && r.speed && r.deltaSpeed === null));
  const { local } = calculatorFitOptions(state, current);
  assert.ok(local.some((f) => f.next.quantId === 'awq' && f.next.gpuCount === 1));
  const invalid = { ...state, quantId: 'nvfp4' as const };
  const unsupported = estimate(invalid);
  assert.match(unsupported.unsupportedReason!, /NVFP4/);
  assert.equal(calculatorSpeed(invalid, unsupported), null);
  assert.deepEqual(calculatorFitOptions(invalid, unsupported), { local: [], hardware: [] });
});

test('file-backed comparisons keep the selected GGUF and its exact quantization', () => {
  const blocks = Array.from({ length: 41 }, (_, i) => i * 300 * 1024 ** 2);
  const payloadBytes = blocks[40] + 1024 ** 3;
  const state: CalculatorState = {
    ...base,
    gpuId: 'rtx-4060-8',
    hostRamGB: 32,
    modelId: 'custom',
    quantId: 'q8_0',
    customModel: {
      ...base.customModel,
      gguf: {
        filename: 'fixed.gguf',
        revision: 'test',
        quantId: 'q8_0',
        fileSize: payloadBytes + 1024,
        dataStart: 1024,
        payloadBytes,
        tensorCount: 361,
        inputBytes: 512 * 1024 ** 2,
        sharedBytes: 0,
        blockOffsets: blocks,
        blockParameters: 12e9,
        devicePadding: { blockOffsets: blocks.map(() => 0), sharedBytes: 0, outputBytes: 0 },
      },
    },
  };
  const current = estimate(state);
  assert.equal(current.status, 'oom');
  const weights = compareCalculatorFormats(state, current, 'weights');
  assert.deepEqual(
    weights.rows.map((row) => row.id),
    ['q8_0'],
  );
  assert.match(weights.unavailable[0], /another GGUF/);
  const { local, hardware } = calculatorFitOptions(state, current);
  assert.ok(local.length);
  for (const fix of [...local, ...hardware]) {
    assert.equal(fix.next.customModel.gguf, state.customModel.gguf);
    assert.equal(fix.next.runtime, 'llamacpp');
    assert.equal(fix.next.quantId, 'q8_0');
  }
});

test('expert offload with no separate host plan cannot overcommit known RAM', () => {
  const state = { ...demo, modelId: 'qwen-4-35b-a3b', batchSize: 8 };
  const current = estimate(state);
  assert.equal(current.status, 'oom');
  const { local } = calculatorFitOptions(state, current);
  assert.ok(local.length);
  for (const fix of local) {
    const b = fix.estimate;
    assert.ok(round2(b.requiredHostRamGB - b.nvmeExpertSpillGB) <= state.hostRamGB);
  }
});
