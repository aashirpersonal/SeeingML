// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import type { PreloadPlacement } from '../../inference/devicePlan';
import type { PreloadGroupRequest } from '../../inference/preloadMemory';
import { GIB } from '../../inference/residentMemory';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculatePreloadSplit,
  getGpuPreset,
  resolveModel,
} from '../llmVramEngine';
import {
  simulatePreloadSplit,
  simulateRigRun,
  type RigSpec,
  type RigRunConfig,
} from '../rigPhysicsEngine';

const gpuId = 'rtx-4090-24';
const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const settings = {
  contextLength: 8192,
  batchSize: 1,
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
} as const;
const state = {
  ...DEFAULT_CALCULATOR_STATE,
  ...settings,
  gpuCount: 2,
  gpuId,
  modelId: model.id,
  hostRamGB: 64,
};
const config: RigRunConfig = { ...settings, engineId: 'llamacpp', offloadMode: 'auto' };
const rig: RigSpec = {
  gpus: [{ gpuId }, { gpuId }],
  hostRamGB: 64,
  osEnv: 'linux_headless',
  cpuFamilyId: 'ryzen_7000_9000',
  storageTier: 'nvme4',
};
const nominal = 24 * GIB - Math.round(0.2 * GIB);
const auto = { hostLayers: 'auto' } as const;
function sample(
  caps: number[],
  availableBytes = 62.5 * GIB,
  ids = caps.map(() => gpuId),
): PreloadGroupRequest {
  return {
    devices: caps.map((freeBytes, i) => ({
      deviceKey: 'slot' + i,
      reading: {
        deviceKey: 'slot' + i,
        phase: 'before-load',
        gpuId: ids[i],
        capturedAtMs: 1000 + i,
        source: 'cudaMemGetInfo',
        totalBytes: getGpuPreset(ids[i]).vramGB * GIB,
        freeBytes,
      },
    })),
    host: { availableBytes, capturedAtMs: 1000 },
    nowMs: 1100,
    maxAgeMs: 100,
    maxSkewMs: 20,
  };
}
const plenty = sample([nominal, nominal]);
function both(request: PreloadGroupRequest, placement: PreloadPlacement) {
  const result = calculatePreloadSplit(state, request, placement);
  assert.equal(result.status, 'planned');
  assert.deepEqual(simulatePreloadSplit(rig, model, config, request, placement), result);
  return result;
}

test('move the cut between identical cards before offloading another layer to RAM', () => {
  const original = both(plenty, { hostLayers: 0 });
  assert.deepEqual(original.units, [17, 16]);
  const left = original.plan.devices[0].memory.requiredBytes;
  const reduced = sample([left - 1, nominal]);
  const locked = both(reduced, { hostLayers: 0, units: original.units });
  assert.equal(locked.plan.status, 'oom');
  assert.equal(locked.plan.marginBytes, -1);
  assert.ok(locked.plan.usableBytes > locked.plan.requiredBytes);
  assert.ok(locked.maxSafeContextTokens < settings.contextLength);
  const moved = both(reduced, auto);
  assert.equal(moved.plan.hostLayers, 0);
  assert.notEqual(moved.plan.status, 'oom');
  assert.ok(moved.units[0] < 17);
  assert.equal(moved.units[0] + moved.units[1], 33);
  assert.deepEqual(both(reduced, { hostLayers: 0, units: moved.units }), moved);
  assert.equal(moved.plan.workspace?.schedulerCopies, 4);
  const mixed = both(plenty, { hostLayers: 1 });
  assert.equal(mixed.plan.workspace?.schedulerCopies, 1);
});

test('charge the head on its own card and count host RAM once', () => {
  const fixed = { hostLayers: 1, units: [31, 1] };
  const result = both(plenty, fixed);
  const head = result.plan.devices[1];
  assert.equal(head.layerCount, 0);
  assert.equal(head.memory.allocations.cacheBytes, 0);
  assert.ok(head.memory.allocations.weightsBytes > 0);
  const budgets = result.plan.devices.map((d) => d.memory.requiredBytes);
  const host = result.plan.host!.requiredBytes;
  const tight = both(sample(budgets, host), fixed);
  assert.equal(tight.plan.status, 'tight');
  assert.equal(tight.plan.host!.marginBytes, 0);
  assert.equal(tight.maxSafeContextTokens, 8192);
  const short = both({ ...sample(budgets, host), extraHostReserveBytes: 1 }, fixed);
  assert.equal(short.plan.marginBytes, 0);
  assert.equal(short.plan.host!.marginBytes, -1);
  assert.equal(short.plan.status, 'oom');
  const missing = both(sample([nominal, 0]), fixed);
  assert.equal(missing.plan.limitingSlot, 1);
  assert.equal(missing.plan.maxUtilization, null);
  assert.equal(missing.plan.status, 'oom');
});

test('a mandatory group keeps every selected GPU. CPU fallback disables them all', () => {
  const empty = sample([0, nominal]);
  const cpu = both(empty, auto);
  assert.equal(cpu.plan.hostLayers, model.layers);
  assert.equal(cpu.plan.status, 'fit');
  assert.equal(cpu.plan.maxUtilization, 0);
  assert.deepEqual(cpu.units, []);
  assert.deepEqual(both(empty, { hostLayers: model.layers, units: [] }), cpu);
  const forced = both(empty, { ...auto, forceAll: true });
  assert.equal(forced.plan.status, 'oom');
  assert.equal(forced.units.length, 2);
  const all = { ...config, forceAllGpus: true };
  assert.deepEqual(simulatePreloadSplit(rig, model, all, empty, auto), forced);
  assert.equal(
    simulatePreloadSplit(rig, model, all, empty, { ...auto, forceAll: false }).status,
    'unavailable',
  );
  assert.equal(both(sample([0, 0], 0), auto).plan.status, 'oom');
});

test('Lab respects bandwidth overrides, ordered model identity and head-only compatibility', () => {
  const custom = { ...rig, gpus: [{ gpuId, customBandwidthGBs: 100 }, { gpuId }] };
  const run = { ...config, offloadMode: 'vram_only' as const, forceAllGpus: true };
  // The headless policy leaves a smaller OS reserve on the secondary card.
  const equivalent = sample([nominal, 24 * GIB - Math.round(0.15 * GIB)]);
  const observed = simulatePreloadSplit(custom, model, run, equivalent);
  assert.equal(observed.status, 'planned');
  assert.deepEqual(
    observed.plan.devices.map((d) => d.layerCount),
    [16, 16],
  );
  assert.deepEqual(observed.plan, simulateRigRun(custom, model, run).devicePlan);
  const wide = resolveModel('custom', {
    ...state.customModel,
    layers: 4,
    hiddenDim: 6144,
    numHeads: 12,
    numKvHeads: 4,
    headDim: 512,
    attentionType: 'gqa',
    intermediateSize: 16384,
  });
  const invoke = (ids: string[], units?: number[]) =>
    simulatePreloadSplit(
      { ...rig, gpus: ids.map((gpuId) => ({ gpuId })) },
      wide,
      config,
      sample([nominal, nominal], 62.5 * GIB, ids),
      { hostLayers: 0, units },
    );
  const pair = ['rtx-3090-24', 'tesla-v100-32'];
  const allowed = invoke(pair);
  assert.equal(allowed.status, 'planned');
  assert.deepEqual(allowed.units, [4, 1]);
  assert.equal(invoke(pair, [3, 2]).status, 'unavailable');
  assert.equal(invoke(pair.toReversed()).status, 'unavailable');
});

test('invalid or contradictory split recipes have no estimated capacity', () => {
  for (const units of [
    [16, 16],
    [0, 33],
    [33, 0],
    [16.5, 16.5],
    [17],
    [17, 16, 0],
    [],
    [NaN, 1],
    Array(2),
  ]) {
    assert.equal(
      calculatePreloadSplit(state, plenty, { hostLayers: 0, units }).status,
      'unavailable',
    );
  }
  for (const malformed of [
    { hostLayers: 'auto', units: [17, 16] },
    { hostLayers: model.layers, units: [], forceAll: true },
    { hostLayers: 0, units: null },
    { hostLayers: 1.5 },
    { hostLayers: -1 },
    { hostLayers: model.layers + 1 },
  ]) {
    assert.equal(
      calculatePreloadSplit(state, plenty, malformed as PreloadPlacement).status,
      'unavailable',
    );
  }
  for (const gpuCount of [1, 0, -2, 16, NaN, Infinity, 2.5])
    assert.equal(calculatePreloadSplit({ ...state, gpuCount }, plenty, auto).status, 'unavailable');
  assert.equal(
    simulatePreloadSplit(rig, model, { ...config, kvStreaming: true }, plenty).status,
    'unavailable',
  );
  assert.equal(
    simulatePreloadSplit(rig, model, { ...config, speculativeMode: 'mtp' }, plenty).status,
    'unavailable',
  );
  assert.equal(
    simulatePreloadSplit(rig, model, { ...config, offloadMode: 'vram_only' }, plenty, {
      hostLayers: 1,
    }).status,
    'unavailable',
  );
});

test('the last legal group of fifteen devices can own fourteen blocks plus a projection', () => {
  const gpuCount = 15;
  const request = sample(Array(gpuCount).fill(nominal));
  const result = calculatePreloadSplit({ ...state, gpuCount }, request, { hostLayers: 18 });
  assert.equal(result.status, 'planned');
  assert.deepEqual(result.units, Array(15).fill(1));
  assert.equal(result.plan.devices[14].layerCount, 0);
  assert.equal(
    calculatePreloadSplit({ ...state, gpuCount }, request, { hostLayers: 19 }).status,
    'unavailable',
  );
});
