// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import test from 'node:test';
import { deviceBudget, evaluateResidentMemory, GIB } from '../../inference/residentMemory';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import assert from 'node:assert/strict';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  buildContextCliffSeries,
  readCalculatorSetup,
  calculateVramBreakdown,
  computeKvCacheGB,
  computeFixedSsmStateGB,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const rig: RigSpec = {
  osEnv: 'linux_headless',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'rtx-4090-24' }],
};

for (const [runtime, baseGiB, serving] of [
  ['llamacpp', 0.45, false],
  ['ollama', 0.55, false],
  ['vllm', 0.85, true],
  ['sglang', 0.85, true],
  ['trtllm', 0.95, true],
] as const) {
  test(runtime + ': both tools charge the same resident weights, KV and workspace', () => {
    const state = { ...DEFAULT_CALCULATOR_STATE, runtime };
    const calc = calculateVramBreakdown(state);
    const lab = simulateRigRun(rig, model, {
      engineId: runtime,
      quantId: 'fp16',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      promptTokens: 2048,
      offloadMode: 'vram_only',
      speculativeMode: 'off',
    });
    const llama = runtime === 'llamacpp';
    const scratch = ((llama ? 512 : 8192) * 4096 * 8 * 0.32) / GIB;
    const workspace = baseGiB + scratch + 32 * (serving ? 0.012 : 0.008);
    assert.equal(calc.runtimeOverheadGB, Number(workspace.toFixed(2)));
    assert.equal(lab.runtimeOverheadGB, calc.runtimeOverheadGB);
    assert.equal(lab.gpuWeightsGB, calc.gpuWeightsGB);
    assert.equal(lab.vramKvGB, calc.vramKvGB);
    assert.equal(lab.totalVramUsedGB, calc.totalVramGB);
    // The generic calculator profile has no OS reserve. Carry over the actual Lab policy.
    assert.ok(lab.residentMemory && calc.residentMemory);
    const hostInput = llama ? 128256 * 4096 * 2 : 0;
    assert.equal(lab.residentMemory.allocations.weightsBytes, 16_060_000_000 - hostInput);
    assert.equal(lab.hostMemory?.weightsBytes ?? 0, hostInput);
    assert.equal(
      lab.residentMemory.allocations.cacheBytes,
      Math.round(2 * GIB * (serving ? 1.04 : 1)),
    );
    assert.equal(lab.residentMemory.allocations.workspaceBytes, Math.round(workspace * GIB));
    assert.equal(lab.residentMemory.budget.reservedBytes, Math.round(0.2 * GIB));
    assert.equal(calc.residentMemory.budget.reservedBytes, 0);
    const link = buildRigCalculatorLink(lab, rig, model.id);
    assert.ok(link.url);
    const restored = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
    assert.deepEqual(restored.unavailable, []);
    const matched = calculateVramBreakdown(restored.state);
    assert.deepEqual(matched.residentMemory, lab.residentMemory);
    assert.equal(matched.usableGpuCapacityGB, lab.usableVramPoolGB);
    assert.equal(matched.status, lab.status);
    assert.equal(matched.runCommand, lab.runCommand);
  });
}

test('full attention KV hand calculation and independent sequences', () => {
  const architecture = { ...model, layers: 64, numKvHeads: 8, headDim: 128 };
  assert.equal(computeKvCacheGB(architecture, 1, 1, 'fp16') * 2 ** 30, 262144);
  assert.equal(computeKvCacheGB(architecture, 32768, 1, 'fp16'), 8);
  assert.equal(computeKvCacheGB(architecture, 32768, 2, 'fp16'), 16);
});

test('the reported recurrent subset is already included once in total cache', () => {
  const hybrid = MODEL_PRESETS.find((m) => m.id === 'qwen-3.5-9b')!;
  const fixed = computeFixedSsmStateGB(hybrid, 1);
  assert.equal(fixed, 27 * 0.002);
  for (const ctx of [8192, 16384]) {
    const attentionGiB = (9 * ctx * 2 * 8 * 128 * 2) / 2 ** 30;
    assert.equal(computeKvCacheGB(hybrid, ctx, 1, 'fp16'), attentionGiB + fixed);
  }
});

test('the cap follows the OS reserve and exact fit differs from one byte over', () => {
  const budget = deviceBudget(24, 4, 0.8);
  assert.equal(budget.usableBytes, 16 * GIB);
  const terms = { weightsBytes: 12 * GIB, cacheBytes: 3 * GIB, workspaceBytes: GIB };
  const exact = evaluateResidentMemory(budget, terms);
  assert.equal(exact.marginBytes, 0);
  assert.equal(exact.status, 'tight');
  const over = evaluateResidentMemory(budget, { ...terms, workspaceBytes: GIB + 1 });
  assert.equal(over.marginBytes, -1);
  assert.equal(over.status, 'oom');
  assert.throws(() => deviceBudget(8, 10, 1), RangeError);
  assert.throws(() => evaluateResidentMemory(budget, { ...terms, weightsBytes: -1 }), RangeError);
});

test('a short prompt cannot freeze workspace when recommending the final context', () => {
  const state = { ...DEFAULT_CALCULATOR_STATE, gpuReserveGiB: 0.2, contextLength: 256 };
  const calc = calculateVramBreakdown(state);
  const simulate = (contextLength: number) =>
    simulateRigRun(rig, model, {
      engineId: 'llamacpp',
      quantId: 'fp16',
      kvPrecisionId: 'fp16',
      contextLength,
      offloadMode: 'vram_only',
      speculativeMode: 'off',
    });
  // Input on CPU. 512-token physical microbatch, 256-token KV allocation.
  const free = 23.8 * GIB - (16_060_000_000 - 128256 * 4096 * 2) - 0.711 * GIB;
  const limit = 256 * Math.floor(free / (256 * 131072));
  assert.equal(limit, 74496);
  assert.equal(calc.maxSafeContextTokens, limit);
  assert.equal(buildContextCliffSeries(state, calc).activeCliffTokens, limit);
  assert.equal(simulate(256).maxSafeContextTokens, limit);
  for (const contextLength of [limit, limit + 1]) {
    const status: 'tight' | 'oom' = contextLength === limit ? 'tight' : 'oom';
    assert.equal(calculateVramBreakdown({ ...state, contextLength }).status, status);
    assert.equal(simulate(contextLength).status, status);
  }
});

test('an unsupported engine does not gain an affirmative resident assessment', () => {
  const lab = simulateRigRun(rig, model, {
    engineId: 'mlx',
    quantId: 'mlx_4bit',
    kvPrecisionId: 'fp16',
    contextLength: 4096,
    offloadMode: 'vram_only',
  });
  assert.equal(lab.engineCompatible, false);
  assert.equal(lab.residentMemory, null);
});

test('a transfer warns when the destination must count shared prefixes independently', () => {
  const lab = simulateRigRun(rig, model, {
    engineId: 'llamacpp',
    quantId: 'fp16',
    kvPrecisionId: 'fp16',
    contextLength: 32768,
    batchSize: 2,
    prefixCacheShare: 0.5,
    offloadMode: 'vram_only',
  });
  const link = buildRigCalculatorLink(lab, rig, model.id);
  assert.match(link.differences.join(' '), /independent sequences/);
  assert.ok(link.url);
  assert.equal(
    readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search).state.prefixCacheShare,
    0,
  );
});

test('4060 Laptop Q6_K cannot regain the OS reserve on transfer', () => {
  const laptop = { ...rig, gpus: [{ gpuId: 'rtx-4060-laptop-8' }] };
  const lab = simulateRigRun(laptop, model, {
    engineId: 'llamacpp',
    quantId: 'q6_k',
    kvPrecisionId: 'fp16',
    // The 8K request now fits. The next page above 10,752 still needs the OS reserve.
    contextLength: 10753,
    offloadMode: 'vram_only',
  });
  assert.equal(lab.status, 'oom');
  const link = buildRigCalculatorLink(lab, laptop, model.id);
  assert.ok(link.url);
  const restored = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
  assert.deepEqual(restored.unavailable, []);
  const calc = calculateVramBreakdown(restored.state);
  assert.equal(calc.usableGpuCapacityGB, 7.8);
  assert.deepEqual(calc.residentMemory, lab.residentMemory);
  assert.equal(calc.status, 'oom');
});
