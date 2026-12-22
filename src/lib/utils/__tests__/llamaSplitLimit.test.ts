// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { GIB } from '../../inference/residentMemory';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  applyCalculatorPatch,
  calculatePreloadSplit,
  calculateSplitLimit,
  calculateVramBreakdown,
  readCalculatorSetup,
  serializeStateToQuery,
} from '../llmVramEngine';
import { simulateRigRun, simulateSplitLimit } from '../rigPhysicsEngine';

const gpuId = 'rtx-3090-24';
const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.3-70b')!;
const rig = {
  gpus: [{ gpuId }, { gpuId }],
  osEnv: 'linux_headless',
  hostRamGB: 64,
  cpuFamilyId: 'ryzen_7000_9000',
  storageTier: 'nvme4',
} as const;
const config = {
  engineId: 'llamacpp',
  batchSize: 1,
  contextLength: 8192,
  quantId: 'q4_k_m',
  kvPrecisionId: 'fp16',
  forceAllGpus: true,
} as const;
const state = {
  ...DEFAULT_CALCULATOR_STATE,
  ...config,
  modelId: model.id,
  gpuId,
  gpuCount: 2,
  gpuReservesGiB: [0.2, 0.15],
  hostRamGB: 64,
  hostReserveGiB: 1.5,
};

test('the maximum across cuts is distinct from the current command limit', () => {
  const original = calculateVramBreakdown(state);
  assert.equal(original.maxSafeContextTokens, 19456);
  assert.match(original.runCommand, /--tensor-split 41,40\b/);
  const result = calculateSplitLimit(state);
  assert.equal(result.status, 'planned');
  assert.equal(result.maxContextTokens, 20480);
  assert.deepEqual(result.units, [40, 41]);
  assert.equal(result.evidence, null);
  assert.deepEqual(simulateSplitLimit(rig, model, { ...config, offloadMode: 'vram_only' }), result);
  const replay = calculateVramBreakdown({ ...state, contextLength: result.maxContextTokens });
  assert.deepEqual(replay.devicePlan, result.plan);
  assert.match(replay.runCommand, /--tensor-split 40,41\b/);
  assert.equal(calculateVramBreakdown({ ...state, contextLength: 20481 }).status, 'oom');
  assert.deepEqual(calculateVramBreakdown(state), original);
});

test('Auto selects the fewest CPU blocks at the joint host and GPU maximum', () => {
  for (const [hostRamGB, max, prefix, units] of [
    [16, 63232, 18, [31, 32]],
    [64, 131072, 35, [23, 23]],
  ] as const) {
    const machine = { ...rig, hostRamGB };
    const result = simulateSplitLimit(machine, model, config);
    assert.equal(result.status, 'planned');
    assert.equal(result.maxContextTokens, max);
    assert.equal(result.plan.hostLayers, prefix);
    assert.deepEqual(result.units, units);
    assert.deepEqual(calculateSplitLimit({ ...state, hostRamGB }, 'auto'), result);
    const replay = simulateRigRun(machine, model, { ...config, contextLength: max });
    assert.deepEqual(replay.devicePlan, result.plan);
    if (max < result.ceilingTokens) {
      assert.equal(
        simulateRigRun(machine, model, { ...config, contextLength: max + 1 }).status,
        'oom',
      );
    } else {
      assert.equal(result.ceilingTokens, model.maxContext);
      assert.ok(result.plan.maxContext > max);
    }
  }
});

const small = {
  ...state,
  modelId: 'llama-3.1-8b',
  gpuId: 'rtx-4090-24',
  gpuReservesGiB: [0, 0],
};

test('a context trim can change the GPU split while preserving CPU layers and shared setup', () => {
  for (const [offloadLayers, limit, tokens, split] of [
    [0, 19456, 20480, '40,41'],
    [4, 27904, 28416, '38,39'],
  ] as const) {
    const over = { ...state, offloadLayers, contextLength: tokens + 1 };
    const current = calculateVramBreakdown(over);
    assert.equal(current.status, 'oom');
    assert.equal(current.maxSafeContextTokens, limit);
    const trims = current.smartFixes.filter((f) => f.patch.contextLength !== undefined);
    assert.equal(trims.length, 1);
    const [fix] = trims;
    assert.equal(fix.id, `ctx-${tokens}`);
    assert.deepEqual(fix.patch, { contextLength: tokens });
    const next = applyCalculatorPatch(over, fix.patch);
    assert.deepEqual(next, { ...over, contextLength: tokens });
    const replay = calculateVramBreakdown(next);
    assert.notEqual(replay.status, 'oom');
    assert.equal(replay.devicePlan?.hostLayers, offloadLayers);
    assert.ok(replay.runCommand.includes(`--tensor-split ${split} `));
    const restored = readCalculatorSetup(serializeStateToQuery(next));
    assert.equal(restored.state.contextLength, tokens);
    assert.equal(calculateVramBreakdown(restored.state).runCommand, replay.runCommand);
  }
});

test('a failing split with no feasible length can recover below the first preset', () => {
  const over = {
    ...small,
    hostRamGB: 16,
    hostReserveGiB: 0,
    contextLength: 632,
    gpuReservesGiB: [2650130024, 3233272531].map((bytes) => 24 - bytes / GIB),
  };
  const current = calculateVramBreakdown(over);
  assert.equal(current.maxSafeContextTokens, 0);
  const fix = current.smartFixes.find((f) => f.id === 'ctx-375');
  assert.ok(fix);
  assert.deepEqual(fix.patch, { contextLength: 375 });
  const replay = calculateVramBreakdown(applyCalculatorPatch(over, fix.patch));
  assert.match(replay.runCommand, /--tensor-split 15,18\b/);
  assert.deepEqual(
    replay.devicePlan?.devices.map((d) => d.memory.marginBytes),
    [0, 0],
  );
  assert.equal(calculateVramBreakdown({ ...over, contextLength: 376 }).status, 'oom');
});

test('a host-only shortage keeps the exact token boundary and the host fix ID', () => {
  const over = {
    ...small,
    hostRamGB: 16,
    hostReserveGiB: 16 - 408718655 / GIB,
    contextLength: 1124,
  };
  const current = calculateVramBreakdown(over);
  assert.equal(current.devicePlan?.host?.marginBytes, -4);
  const fix = current.smartFixes.find((f) => f.id === 'host-context');
  assert.ok(fix);
  assert.deepEqual(fix.patch, { contextLength: 1123 });
  const replay = calculateVramBreakdown(applyCalculatorPatch(over, fix.patch));
  assert.equal(replay.devicePlan?.host?.marginBytes, 0);
  assert.notEqual(replay.status, 'oom');
});

test('unknown host capacity keeps the existing stepped trim', () => {
  const over = { ...state, contextLength: 20481, hostRamGB: 0, hostReserveGiB: undefined };
  const trims = calculateVramBreakdown(over).smartFixes.filter((f) => f.patch.contextLength);
  assert.deepEqual(
    trims.map((f) => f.patch),
    [{ contextLength: 16384 }],
  );
});

test('the last host byte can fall between KV pages or on the prompt width transition', () => {
  for (const [tokens, bytes] of [
    [511, 405402543],
    [512, 405570483],
    [513, 406619063],
    [1023, 407669679],
  ]) {
    const target = { ...small, hostReserveGiB: 64 - bytes / GIB };
    const result = calculateSplitLimit(target);
    assert.equal(result.status, 'planned');
    assert.equal(result.maxContextTokens, tokens);
    assert.equal(result.plan.host?.marginBytes, 0);
    assert.equal(calculateVramBreakdown({ ...target, contextLength: tokens + 1 }).status, 'oom');
    const less = calculateSplitLimit({
      ...target,
      hostReserveGiB: target.hostReserveGiB + 1 / GIB,
    });
    assert.equal(less.status, 'planned');
    assert.equal(less.maxContextTokens, tokens - 1);
  }
});

test('the first CPU block can save host memory by disabling pipeline copies', () => {
  const target = { ...small, hostReserveGiB: 64 - 875535755 / GIB, kvPrecisionId: 'q4' } as const;
  const auto = calculateSplitLimit(target, 'auto');
  assert.equal(auto.status, 'planned');
  assert.equal(auto.maxContextTokens, 131072);
  assert.equal(auto.plan.hostLayers, 1);
  assert.equal(auto.plan.host?.marginBytes, 0);
  assert.deepEqual(auto, calculateSplitLimit({ ...target, offloadLayers: 1 }));
  for (const prefix of [0, 2]) {
    const fixed = calculateSplitLimit(target, prefix);
    assert.equal(fixed.status, 'planned');
    assert.ok(fixed.maxContextTokens < auto.maxContextTokens);
  }
});

test('an ordered maximum cannot drop a GPU or swap to CPU-only', () => {
  const head = calculateSplitLimit(small, 31);
  assert.equal(head.status, 'planned');
  assert.deepEqual(head.units, [1, 1]);
  assert.equal(head.plan.devices[1].memory.allocations.cacheBytes, 0);
  assert.equal(calculateSplitLimit(small, 32).status, 'unavailable');
  const exhausted = calculateSplitLimit({ ...state, gpuReservesGiB: [23.5, 23.5] }, 'auto');
  assert.equal(exhausted.status, 'infeasible');
  assert.equal(exhausted.maxContextTokens, 0);
  assert.equal(exhausted.plan, null);
});

test('a fresh group overrides nominal budgets once and the exact maximum replays', () => {
  const sample = {
    nowMs: 11,
    maxAgeMs: 1,
    maxSkewMs: 0,
    devices: [8, 12].map((free, i) => ({
      deviceKey: String(i),
      reading: {
        gpuId,
        deviceKey: String(i),
        capturedAtMs: 10,
        source: 'cudaMemGetInfo',
        phase: 'before-load',
        totalBytes: 24 * GIB,
        freeBytes: free * GIB,
      } as const,
    })),
    host: { capturedAtMs: 10, availableBytes: 32 * GIB },
  } as const;
  const target = { ...state, hostRamGB: 0, hostReserveGiB: undefined };
  assert.deepEqual(calculateSplitLimit(target), { status: 'unavailable', reason: 'missing-host' });
  const result = calculateSplitLimit(target, 'auto', sample);
  assert.equal(result.status, 'planned');
  assert.deepEqual(simulateSplitLimit(rig, model, config, 'auto', sample), result);
  assert.equal(result.evidence?.hostSource, 'observed');
  assert.equal(result.plan.host?.usableBytes, 32 * GIB);
  assert.deepEqual(
    result.plan.devices.map((d) => d.memory.budget.usableBytes),
    [8 * GIB, 12 * GIB],
  );
  const replay = calculatePreloadSplit(
    { ...target, contextLength: result.maxContextTokens },
    sample,
    {
      hostLayers: result.plan.hostLayers,
      units: result.units,
    },
  );
  assert.equal(replay.status, 'planned');
  assert.deepEqual(replay.plan, result.plan);
  assert.deepEqual(calculateSplitLimit(state, 0, { ...sample, nowMs: 12 }), {
    status: 'unavailable',
    reason: 'stale-reading',
  });
});

test('reject invalid budgets, ambiguous profiles and incompatible group policies', () => {
  for (const patch of [
    { gpuId: 'missing' },
    { gpuId: 'custom' },
    { gpuId: 'rx-7900-xtx-24' },
    { hostRamGB: NaN },
    { hostReserveGiB: 65 },
    { hostReserveGiB: -1 },
    { gpuCount: 1 },
    { gpuCount: 16 },
    { gpuReservesGiB: [0] },
    { gpuReservesGiB: [0, NaN] },
    { gpuReservesGiB: [-1, 0] },
    { kvStreaming: true },
    { batchSize: 2 },
  ])
    assert.equal(calculateSplitLimit({ ...state, ...patch }).status, 'unavailable');
  for (const prefix of [-1, 1.5, 80, 81])
    assert.equal(calculateSplitLimit(state, prefix).status, 'unavailable');
  assert.equal(
    simulateSplitLimit(rig, model, { ...config, offloadMode: 'cpu_only' }).status,
    'unavailable',
  );
  assert.equal(
    simulateSplitLimit(rig, model, { ...config, offloadMode: 'vram_only' }, 'auto').status,
    'unavailable',
  );
  assert.equal(
    simulateSplitLimit(rig, model, { ...config, speculativeMode: 'mtp' }).status,
    'unavailable',
  );
});
