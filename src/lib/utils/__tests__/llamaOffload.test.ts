// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculateVramBreakdown,
  readCalculatorSetup,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';

const gpuId = 'rtx-4060-8';
const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const rig: RigSpec = {
  gpus: [{ gpuId }, { gpuId }],
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  osEnv: 'linux_headless',
  storageTier: 'nvme4',
};
const state = {
  ...DEFAULT_CALCULATOR_STATE,
  gpuId,
  gpuCount: 2,
  hostRamGB: 64,
  gpuReservesGiB: [0.2, 0.2],
  modelId: model.id,
  hostReserveGiB: 1.5,
  contextLength: 8193,
};
const workload = {
  engineId: 'llamacpp',
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
  contextLength: 8193,
  speculativeMode: 'off',
  batchSize: 1,
} as const;

test('a CPU prefix and two layer shards conserve FP16 weights, cache and command units', () => {
  const embedding = 128256 * 4096 * 2;
  const block = (16_060_000_000 - 2 * embedding) / 32;
  const cache = 8448 * 2 * 8 * 128 * 2;
  for (const k of [1, 6, 23, 30, 31, 32]) {
    const x = calculateVramBreakdown({ ...state, offloadLayers: k });
    assert.equal(x.unsupportedReason, null);
    const plan = x.devicePlan!;
    assert.ok(plan);
    const cpu = k === 32;
    const a = cpu ? 0 : Math.ceil((33 - k) / 2);
    const b = 32 - k - a;
    assert.equal(plan.host?.weightsBytes, k * block + (cpu ? 2 : 1) * embedding);
    assert.equal(plan.host?.cacheBytes, k * cache);
    assert.deepEqual(
      plan.devices.map((d) => d.layerCount),
      [a, b],
    );
    assert.deepEqual(
      plan.devices.map((d) => d.memory.allocations.cacheBytes),
      [a * cache, b * cache],
    );
    assert.deepEqual(
      plan.devices.map((d) => d.memory.allocations.weightsBytes),
      [a * block, b * block + (cpu ? 0 : embedding)],
    );
    if (cpu) {
      assert.equal(plan.requiredBytes, 0);
      assert.match(x.runCommand, /-ngl 0 .*--device none/);
      assert.doesNotMatch(x.runCommand, /--tensor-split/);
    } else {
      assert.match(x.runCommand, new RegExp(`-ngl ${33 - k} .*--tensor-split ${a},${b + 1} `));
      assert.match(x.runCommand, /--no-op-offload/);
    }
    if (k === 31) {
      assert.equal(plan.workspace?.devices[0].graphFloorBytes, plan.workspace?.attentionBytes);
      assert.equal(plan.workspace?.devices[1].graphFloorBytes, plan.workspace?.projectionBytes);
    }
  }
});

test('mixed or CPU-only Lab plans replay on the same two cards with identical memory and flags', () => {
  for (const offloadMode of ['auto', 'layer_offload', 'cpu_only'] as const) {
    const x = simulateRigRun(rig, model, { ...workload, offloadMode });
    assert.ok(x.devicePlan);
    assert.ok(x.offloadLayersUsed > 0);
    assert.equal(x.status === 'oom', false);
    assert.equal(x.offloadLayersUsed === 32, offloadMode === 'cpu_only');
    assert.deepEqual(x.usedSlotIndices, offloadMode === 'cpu_only' ? [] : [0, 1]);
    const link = buildRigCalculatorLink(x, rig, model.id);
    assert.ok(link.url, link.differences.join(' '));
    const setup = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
    assert.deepEqual(setup.unavailable, []);
    assert.equal(setup.state.gpuCount, 2);
    const y = calculateVramBreakdown(setup.state);
    assert.deepEqual(y.devicePlan, x.devicePlan);
    assert.equal(y.runCommand, x.runCommand);
    assert.equal(y.maxSafeContextTokens, x.maxSafeContextTokens);
    if (offloadMode !== 'cpu_only') {
      const prior = calculateVramBreakdown({ ...state, offloadLayers: x.offloadLayersUsed - 1 });
      assert.equal(prior.status, 'oom');
    }
  }
});

test('Auto repairs local overflow despite an aggregate surplus and respects VRAM-only', () => {
  const base = { ...workload, quantId: 'q4_k_m', contextLength: 78336 } as const;
  const fixed = simulateRigRun(rig, model, { ...base, offloadMode: 'vram_only' });
  assert.equal(fixed.devicePlan?.marginBytes, -353743637);
  assert.equal(fixed.status, 'oom');
  assert.ok(fixed.devicePlan!.usableBytes > fixed.devicePlan!.requiredBytes);
  const auto = simulateRigRun(rig, model, { ...base, offloadMode: 'auto' });
  assert.equal(auto.offloadLayersUsed, 1);
  assert.equal(auto.devicePlan?.marginBytes, 465870563);
  assert.notEqual(auto.status, 'oom');
  assert.match(auto.runCommand, /-ngl 32 .*--tensor-split 16,16 .*--no-op-offload/);
});

test('a host-limited split rechecks KV pages at every context and has no fictional SSD spill', () => {
  const x = calculateVramBreakdown({
    ...state,
    hostRamGB: 16,
    contextLength: 32768,
    offloadLayers: 28,
  });
  assert.equal(x.hostMemory?.status, 'oom');
  assert.ok(x.devicePlan!.marginBytes > 0);
  assert.ok(x.maxSafeContextTokens >= 256);
  for (const delta of [0, 1]) {
    const y = calculateVramBreakdown({
      ...state,
      hostRamGB: 16,
      offloadLayers: 28,
      contextLength: x.maxSafeContextTokens + delta,
    });
    assert.equal(y.status === 'oom', delta === 1);
    assert.equal(y.hostMemory!.marginBytes! < 0, delta === 1);
    assert.equal(y.nvmeExpertSpillGB, 0);
    assert.equal(y.maxSafeContextTokens, x.maxSafeContextTokens);
  }
});

test('a CPU pin ignores stale GPU streaming on replay for one or two installed cards', () => {
  for (const n of [1, 2]) {
    const machine = { ...rig, gpus: rig.gpus.slice(0, n) };
    const x = simulateRigRun(machine, model, {
      ...workload,
      kvStreaming: true,
      offloadMode: 'cpu_only',
      contextLength: 65536,
    });
    const link = buildRigCalculatorLink(x, machine, model.id);
    assert.ok(link.url);
    const setup = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
    assert.equal(setup.state.kvStreaming, false);
    const replay = calculateVramBreakdown(setup.state);
    assert.equal(replay.unsupportedReason, null);
    assert.equal(replay.runCommand, x.runCommand);
    assert.deepEqual(replay.hostMemory, x.hostMemory);
  }
});

test('a unified GPU is never treated as a discrete layer shard', () => {
  const machine = { ...rig, gpus: [{ gpuId: 'mac-mini-m4-24' }, { gpuId }] };
  for (const offloadMode of ['vram_only', 'layer_offload'] as const) {
    const x = simulateRigRun(machine, model, { ...workload, offloadMode, forceAllGpus: true });
    assert.equal(x.engineCompatible, false);
    assert.equal(x.devicePlan, null);
    assert.match(x.unsupportedReason!, /unified/i);
    assert.doesNotMatch(x.runCommand, /llama-cli/);
  }
});

test('CPU placement is independent of installed GPU count, and partial splits require sufficient units', () => {
  const many = { ...state, gpuCount: 33, gpuReservesGiB: undefined };
  const cpu = calculateVramBreakdown({ ...many, offloadLayers: model.layers });
  assert.equal(cpu.totalVramGB, 0);
  assert.match(cpu.runCommand, /--device none/);
  const invalid = calculateVramBreakdown({ ...many, offloadLayers: 2 });
  assert.ok(invalid.unsupportedReason);
  assert.doesNotMatch(invalid.runCommand, /llama-cli/);
});

test('a multi-socket launch discloses the NUMA flag that a calculator link cannot encode', () => {
  const machine = { ...rig, cpuOverrides: { sockets: 2 } };
  const sim = simulateRigRun(machine, model, { ...workload, offloadMode: 'layer_offload' });
  const link = buildRigCalculatorLink(sim, machine, model.id);
  assert.match(sim.runCommand, /--numa distribute/);
  assert.match(link.differences.join(' '), /--numa distribute/);
});
