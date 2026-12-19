// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { estimateWorkspaceBytes } from '../../inference/workspace';
import { tensorIssue } from '../../inference/devicePlan';
import { MODEL_PRESETS } from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const GiB = 2 ** 30;
const weights = 8_030_000_000 * 2;
const kvPerToken = 32 * 2 * 8 * 128 * 2;
// One vLLM base allocation per GPU. This policy shares the 32 layer buffers
// and one 8K prefill scratch allocation between the two tensor ranks.
const workspace = Math.round((2 * 0.85 + 32 * 0.012) * GiB + 8192 * 4096 * 8 * 0.32);

function run(contextLength: number, utilization = 98, displaySlot = 0) {
  const rig: RigSpec = {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [0, 1].map((i) => ({ gpuId: 'rtx-3060-12', isDisplayPrimary: i === displaySlot })),
  };
  return simulateRigRun(rig, model, {
    engineId: 'vllm',
    quantId: 'fp16',
    kvPrecisionId: 'fp16',
    contextLength,
    batchSize: 1,
    promptTokens: 2048,
    offloadMode: 'vram_only',
    forceAllGpus: true,
    gpuMemUtil: utilization / 100,
    speculativeMode: 'off',
  });
}

function withinByte(actual: number, expected: number) {
  // Odd KV and workspace totals may assign their final byte to different ranks.
  assert.ok(
    Number.isSafeInteger(actual) && Math.abs(actual - expected) <= 1,
    `${actual} vs ${expected}`,
  );
}

test('equal TP shards can overflow the display GPU despite positive pooled headroom', () => {
  const tokens = 48_128;
  const cache = Math.round((tokens * kvPerToken * 104) / 100);
  const needed = weights + workspace + cache;
  const displayCap = 11.5 * GiB;
  const otherCap = Math.floor((12 * GiB * 98) / 100);
  assert.equal(workspace, 2_323_577_307);
  assert.equal(cache, 6_560_562_545);
  assert.equal(displayCap + otherCap - needed, 31_094_974);
  assert.equal(displayCap - needed / 2, -124_038_950);

  for (const displaySlot of [0, 1]) {
    const sim = run(tokens, 98, displaySlot);
    assert.equal(sim.engineCompatible, true);
    assert.equal(sim.parallelismMode, 'tensor_parallel');
    assert.deepEqual(sim.usedSlotIndices, [0, 1]);
    assert.equal(sim.status, 'oom');
    const devices = sim.devicePlan?.devices;
    assert.ok(devices && devices.length === 2);
    for (const [slot, { memory }] of devices.entries()) {
      const cap = slot === displaySlot ? displayCap : otherCap;
      assert.equal(memory.budget.usableBytes, cap);
      assert.equal(memory.allocations.weightsBytes, weights / 2);
      withinByte(memory.allocations.cacheBytes, cache / 2);
      withinByte(memory.allocations.workspaceBytes, workspace / 2);
      withinByte(memory.requiredBytes, needed / 2);
      withinByte(memory.marginBytes, cap - needed / 2);
      assert.equal(memory.status === 'oom', slot === displaySlot);
    }
  }
});

for (const [percent, lastToken] of [
  [98, 46_308],
  [90, 35_280],
] as const) {
  test(`vLLM ${percent}% TP context is bounded by the smaller rank even when starting OOM`, () => {
    const smallerCap = Math.min(11.5 * GiB, Math.floor((12 * GiB * percent) / 100));
    const limit = Math.floor(((2 * smallerCap - weights - workspace) * 100) / (104 * kvPerToken));
    assert.equal(limit, lastToken);
    for (const tokens of [limit, limit + 1, 49_152]) {
      const sim = run(tokens, percent);
      assert.equal(sim.status, tokens === limit ? 'tight' : 'oom', `context ${tokens}`);
      assert.equal(sim.maxSafeContextTokens, limit, `starting at ${tokens}`);
    }
  });
}

test('eight ranks store the repeated KV projections in addition to the repeated cache', () => {
  const small = MODEL_PRESETS.find((m) => m.id === 'minicpm5-2b')!;
  const extraProjectionBytes = 2 * 28 * 2048 * 128 * 4 * 2;
  const eight: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: Array.from({ length: 8 }, () => ({ gpuId: 'rtx-4090-24' })),
  };
  for (const contextLength of [90586, 90587, 90647]) {
    const sim = simulateRigRun(eight, small, {
      engineId: 'vllm',
      quantId: 'fp16',
      kvPrecisionId: 'fp16',
      batchSize: 16,
      contextLength,
      offloadMode: 'vram_only',
      forceAllGpus: true,
      speculativeMode: 'off',
    });
    const plan = sim.devicePlan;
    assert.ok(plan);
    assert.equal(plan.kvReplication, 2);
    assert.equal(plan.weightsBytes, 4_200_000_000 + extraProjectionBytes);
    assert.equal(plan.cacheBytes, Math.round(2 * 28 * 128 * 8 * 2 * 16 * contextLength * 1.04));
    assert.equal(sim.maxSafeContextTokens, 90586);
    assert.equal(sim.status, contextLength === 90586 ? 'tight' : 'oom');
    if (contextLength === 90647) assert.equal(plan.marginBytes, -14_469_842);
  }
});

test('workspace reserves a base for every executor beyond the fourth', () => {
  for (const executors of [4, 5, 8, 16]) {
    const value = estimateWorkspaceBytes({
      layers: 32,
      hiddenDim: 4096,
      contextLength: 8192,
      batchSize: 1,
      executors,
      baseBytes: 0.85 * GiB,
      serving: true,
    });
    assert.equal(value, Math.round(((850 * executors + 384) * GiB + 8192 * 4096 * 8 * 320) / 1000));
  }
});

test('check both KV groups and query heads before forming tensor shards', () => {
  assert.equal(tensorIssue(model, 4), null);
  assert.match(tensorIssue({ ...model, numKvHeads: 6 }, 4) ?? '', /6 KV heads/);
  assert.match(tensorIssue({ ...model, numKvHeads: 3 }, 8) ?? '', /3 KV heads/);
  assert.match(tensorIssue({ ...model, numHeads: 30 }, 4) ?? '', /30 attention heads/);
  assert.equal(tensorIssue({ ...model, numKvHeads: 2 }, 8), null);
});
