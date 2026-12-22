// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { planDenseDevices } from '../../inference/devicePlan';
import { computeInferenceWeightBuckets, getInferenceEngine, MODEL_PRESETS } from '../llmVramEngine';
import { classifyRigPlacement, simulateRigRun, type RigSpec } from '../rigPhysicsEngine';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.3-70b')!;
const rig: RigSpec = {
  osEnv: 'linux_headless',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'rtx-3090-24' }, { gpuId: 'rtx-3090-24' }],
};

function run(contextLength: number) {
  return simulateRigRun(rig, model, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength,
    batchSize: 1,
    promptTokens: 2048,
    offloadMode: 'vram_only',
    forceAllGpus: true,
    speculativeMode: 'off',
  });
}

// Independent estimate for this untied model. Q4_K_M is modeled at 4.85 bits
// per weight. The resident tensor sizes of a particular GGUF could differ.
const GiB = 2 ** 30;
const allWeights = (70_550_000_000 * 485) / 800;
const embedding = (128_256 * 8192 * 485) / 800;
const layerWeights = (allWeights - 2 * embedding) / 80;
const scratch = 512 * 8192 * 8 * 0.32;
const kvPerLayerToken = 2 * 8 * 128 * 2;
const device = [41, 39].map((layers, slot) => ({
  budget: 24 * GiB - Math.round((slot === 0 ? 0.2 : 0.15) * GiB),
  weights: layers * layerWeights + (slot === 1 ? embedding : 0),
  legacy: (0.45 + layers * 0.008) * GiB + (scratch * layers) / 80,
  // Four input slots per GPU. The first keeps two mixed-branch inputs
  // and the DUP. Three hidden widths precede the wide FFN destinations.
  // The final GPU alone receives four 128-byte aligned selectors.
  fixed:
    0.45 * GiB +
    512 * (4 * (3 * 8192 + 3 * 28672) + 4 * (20 + 4 * 8192)) +
    (slot === 0 ? 512 * (9 * 4 * 8192 + 4 * 8) : 512),
  maskPerToken: 4 * 512 * 2,
  kvPerToken: layers * kvPerLayerToken,
}));

function withinByte(actual: number, expected: number) {
  // An indivisible byte can be assigned to either device during partitioning.
  assert.ok(
    Number.isSafeInteger(actual) && Math.abs(actual - Math.round(expected)) <= 1,
    `${actual} vs ${expected}`,
  );
}

test('two 3090s partition Llama 3.3 70B by layer, with CPU input and GPU output', () => {
  const sim = run(8192);
  assert.equal(sim.engineCompatible, true);
  assert.equal(sim.status, 'tight');
  const placement = classifyRigPlacement(sim);
  assert.equal(placement.ramUsedGB, 0.78);
  assert.match(placement.shortSummary, /input embedding/);
  assert.deepEqual(sim.usedSlotIndices, [0, 1]);
  const plan = sim.devicePlan;
  assert.ok(plan);
  assert.deepEqual(
    plan.devices.map((d) => d.layerCount),
    [41, 39],
  );
  assert.equal(plan.hostWeightsBytes, 636_970_598);
  let placed = plan.hostWeightsBytes;
  for (const [slot, { memory }] of plan.devices.entries()) {
    const expected = device[slot];
    assert.equal(memory.budget.usableBytes, expected.budget);
    withinByte(memory.allocations.weightsBytes, expected.weights);
    assert.equal(memory.allocations.cacheBytes, expected.kvPerToken * 8192);
    withinByte(
      memory.allocations.workspaceBytes,
      Math.max(expected.legacy, expected.fixed + expected.maskPerToken * 8192),
    );
    assert.equal(memory.marginBytes, expected.budget - memory.requiredBytes);
    assert.equal(memory.status, 'tight');
    placed += memory.allocations.weightsBytes;
  }
  assert.equal(placed, allWeights);
});

test('the llama.cpp command reproduces the planned layers including the output slot', () => {
  const sim = run(8192);
  assert.match(sim.runCommand, /--fit off\b/);
  const split = sim.runCommand.match(/--tensor-split ([\d.]+),([\d.]+)\b/);
  assert.ok(split);
  const [first, second] = split.slice(1).map(Number);
  assert.ok(first > 0 && second > 0);
  // Upstream compares the normalized layer ordinal with the cumulative
  // split in float32. Equality moves the layer onto the following GPU.
  const boundary = Math.fround(first / (first + second));
  let firstLayers = 0;
  for (let i = 0; i < 81; i++) {
    if (Math.fround(i / 81) < boundary) firstLayers++;
  }
  assert.equal(firstLayers, 41);
  assert.deepEqual(
    sim.devicePlan?.devices.map((d) => d.layerCount),
    [firstLayers, 80 - firstLayers],
  );
});

test('a new boundary absorbs the first 3090 overflow until the next card also runs out', () => {
  const limits = device.map(
    ({ budget, weights, legacy, fixed, maskPerToken, kvPerToken }) =>
      Math.floor(
        Math.min(
          (budget - weights - legacy) / kvPerToken,
          (budget - weights - fixed) / (kvPerToken + maskPerToken),
        ) / 256,
      ) * 256,
  );
  assert.deepEqual(limits, [19_456, 24_064]);
  const limit = Math.min(...limits);
  const last = device[1];
  const nextLimit = Math.floor(
    (last.budget - last.weights - layerWeights - last.fixed) /
      (40 * kvPerLayerToken + last.maskPerToken) / 256,
  ) * 256;
  assert.equal(nextLimit, 20_480);
  for (const tokens of [8192, limit - 1, limit, limit + 1, nextLimit, nextLimit + 1]) {
    const sim = run(tokens);
    const moved: boolean = tokens > limit && tokens <= nextLimit;
    assert.equal(sim.maxSafeContextTokens, moved ? nextLimit : limit);
    assert.equal(sim.status, tokens <= nextLimit ? 'tight' : 'oom');
    const plan = sim.devicePlan;
    assert.ok(plan);
    const [first, second] = plan.devices;
    const padded = Math.ceil(tokens / 256) * 256;
    assert.deepEqual([first.layerCount, second.layerCount], moved ? [40, 40] : [41, 39]);
    const delta: number = moved ? kvPerLayerToken : 0;
    assert.equal(first.memory.allocations.cacheBytes, padded * (device[0].kvPerToken - delta));
    assert.equal(second.memory.allocations.cacheBytes, padded * (device[1].kvPerToken + delta));
    assert.ok(first.memory.marginBytes + second.memory.marginBytes > 0);
    assert.ok(second.memory.marginBytes > 0);
    assert.equal(first.memory.marginBytes < 0, tokens > nextLimit);
  }
});

test('forcing an unequal pair retains both executors across the greedy placement threshold', () => {
  const qwen = MODEL_PRESETS.find((m) => m.id === 'qwen-3-32b')!;
  const mixed = { ...rig, gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-3060-12' }] };
  let previous = 0;
  for (const contextLength of [10240, 11264, 11776, 28672, 65536]) {
    const result = simulateRigRun(mixed, qwen, {
      engineId: 'llamacpp',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      batchSize: 1,
      contextLength,
      offloadMode: 'vram_only',
      forceAllGpus: true,
      speculativeMode: 'off',
    });
    const plan = result.devicePlan;
    assert.ok(plan);
    assert.deepEqual(result.usedSlotIndices, [0, 1]);
    assert.equal(
      plan.devices.reduce((a, d) => a + d.layerCount, 0),
      64,
    );
    assert.ok(plan.devices.every((d) => d.layerCount > 0));
    // The smaller shard still needs a complete attention/FFN graph.
    const legacy = Math.round((2 * 0.45 + 64 * 0.008) * GiB + 512 * 5120 * 8 * 0.32);
    const base = Math.round(0.45 * GiB);
    const share = Math.round(0.45 * GiB + ((legacy - 0.9 * GiB) * plan.devices[0].layerCount) / 64);
    const common = 4 * 512 * (2 * contextLength + 20 + 4 * 5120);
    const mixedInputs = (9 * 4 * 5120 + 4 * 8) * 512;
    const ffn = 4 * 512 * (5120 + 3 * 25600);
    const final = plan.devices[1].layerCount === 1 ? 8 * 512 * 5120 : ffn;
    const first = Math.max(share, base + common + mixedInputs + ffn);
    const second = Math.max(legacy - share, Math.round(0.9 * GiB) - base + common + 16 + final);
    assert.equal(plan.devices[0].memory.allocations.workspaceBytes, first);
    assert.equal(plan.devices[1].memory.allocations.workspaceBytes, second);
    assert.equal(plan.workspaceBytes, first + second);
    assert.equal(
      plan.devices.reduce((a, d) => a + d.memory.requiredBytes, 0),
      plan.requiredBytes,
    );
    assert.ok(plan.requiredBytes > previous);
    previous = plan.requiredBytes;
  }
});

test('a tied token matrix appears once on the host and once on the output device', () => {
  const tied = {
    ...MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!,
    tieWordEmbeddings: true,
    nonLayerParamsB: 0.65,
  };
  const weights = computeInferenceWeightBuckets(tied, 'fp16');
  const recipe = {
    model: tied,
    weights,
    devices: [0, 1].map((slotIndex) => ({
      slotIndex,
      rawVramGB: 24,
      osReserveGB: 0,
      bandwidthGBs: 936,
    })),
    engine: getInferenceEngine('llamacpp'),
    contextLength: 8192,
    batchSize: 1,
    precision: 'fp16',
    prefixShare: 0,
    utilization: 0.9,
  } as const;
  const inputBytes = 128_256 * 4096 * 2;
  const slot = 512 * (8192 * 2 + 4096 * 8 + 36) + 4;
  const buffers = 4 * slot + 2 * 512 * 4096 * 4 + 4 * (128256 * 2 + 2048);
  for (const margin of [-1, 0, 1]) {
    const plan = planDenseDevices({ ...recipe, hostGiB: (inputBytes + buffers + margin) / GiB });
    assert.ok(plan);
    assert.equal(plan.hostWeightsBytes, inputBytes);
    assert.equal(plan.host?.marginBytes, margin);
    assert.equal(plan.weightsBytes, 16_060_000_000);
    assert.ok(plan.marginBytes > 0);
    assert.equal(plan.status, margin < 0 ? 'oom' : 'tight');
    assert.equal(plan.maxContext, margin < 0 ? 7936 : 8192);
  }
});
