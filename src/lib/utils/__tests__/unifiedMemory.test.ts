// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  calculateVramBreakdown,
  DEFAULT_CALCULATOR_STATE,
  GPU_PRESETS,
  MODEL_PRESETS,
  readCalculatorSetup,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';

const llama = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const recipe = {
  engineId: 'llamacpp',
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
  offloadMode: 'vram_only',
  speculativeMode: 'off',
} as const;
const G = 2 ** 30;
function machine(gpuId: string, unifiedOverride = false): RigSpec {
  const gpu = GPU_PRESETS.find((g) => g.id === gpuId)!;
  return {
    osEnv: gpu.isAppleSilicon ? 'macos_metal' : 'linux_headless',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 512, // Stale host input from a different machine must not add a second pool.
    storageTier: 'nvme4',
    gpus: [{ gpuId }],
    unifiedOverride,
  };
}

test('each unified device and memory policy uses a single pool across transfer', () => {
  for (const gpu of GPU_PRESETS.filter((g) => g.isUnified)) {
    for (const raised of [false, true]) {
      const rig = machine(gpu.id, raised);
      const lab = simulateRigRun(rig, llama, { ...recipe, contextLength: 32768 });
      const link = buildRigCalculatorLink(lab, rig, llama.id);
      assert.ok(link.url, gpu.id);
      const restored = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
      assert.deepEqual(restored.unavailable, [], gpu.id);
      assert.equal(restored.state.gpuReserveGiB, undefined);
      const calc = calculateVramBreakdown(restored.state);
      assert.ok(lab.residentMemory, gpu.id);
      assert.deepEqual(calc.residentMemory, lab.residentMemory, gpu.id);
      const ratio = raised ? gpu.maxUsableRatio! : gpu.defaultUsableRatio!;
      assert.equal(
        lab.residentMemory.budget.usableBytes,
        Math.floor(gpu.vramGB * G * ratio),
        gpu.id,
      );
      assert.equal(lab.topology.rawHostRamGB, gpu.vramGB);
      assert.equal(lab.topology.usableHostRamGB, lab.usableVramPoolGB);
      assert.equal(
        lab.residentMemory.requiredBytes,
        16_060_000_000 + 4 * G + Math.round(0.686 * G),
      );
      assert.equal(lab.runCommand, calc.runCommand);
    }
  }
});

test('both sides of the last token fit boundary agree even from an oversized prompt', () => {
  const gpuId = 'mac-mini-m4-24';
  for (const [unifiedOverride, expectedMax, margin] of [
    [false, 19308, 27765],
    [true, 40935, 12036],
  ] as const) {
    for (const contextLength of [2048, expectedMax, expectedMax + 1, 65536]) {
      const calc = calculateVramBreakdown({
        ...DEFAULT_CALCULATOR_STATE,
        gpuId,
        contextLength,
        unifiedOverride,
      });
      const lab = simulateRigRun(machine(gpuId, unifiedOverride), llama, {
        ...recipe,
        contextLength,
      });
      assert.equal(calc.maxSafeContextTokens, expectedMax);
      assert.equal(lab.maxSafeContextTokens, expectedMax);
      assert.deepEqual(calc.residentMemory, lab.residentMemory);
      assert.equal(
        calc.residentMemory?.marginBytes,
        margin +
          (expectedMax - contextLength) * 131072 +
          Math.round(0.686 * G) -
          Math.round((0.606 + 0.08 * Math.min(1, contextLength / 8192)) * G),
      );
      assert.equal(
        calc.status,
        contextLength > expectedMax
          ? 'oom'
          : unifiedOverride && contextLength === 2048
            ? 'fit'
            : 'tight',
      );
      assert.equal(lab.status, calc.status);
    }
  }
});

test('CPU layers cannot make a 19.64 GiB workload fit in 16 GiB of shared memory', () => {
  const gpuId = 'mac-mini-m4-16';
  const contextLength = 32768;
  for (const offloadLayers of [0, 21, 32]) {
    const calc = calculateVramBreakdown({
      ...DEFAULT_CALCULATOR_STATE,
      gpuId,
      contextLength,
      offloadLayers,
    });
    assert.equal(calc.status, 'oom');
    assert.equal(calc.totalVramGB, 19.64);
    assert.equal(calc.ramOffloadGB, 0);
  }
  for (const offloadMode of ['layer_offload', 'moe_cache', 'moe_cpu_offload'] as const) {
    const lab = simulateRigRun(machine(gpuId), llama, { ...recipe, contextLength, offloadMode });
    assert.equal(lab.status, 'oom');
    assert.equal(lab.totalVramUsedGB, 19.64);
    assert.equal(lab.requiredHostRamGB, 0);
    assert.equal(lab.resolvedOffloadMode, 'vram_only');
    assert.match(lab.advisories.join(' '), /shared|unified/i);
  }
});

test('vLLM on DGX Spark must satisfy the shared pool and the executor cap', () => {
  const gpuId = 'dgx-spark-128';
  const contextLength = 81920;
  const batchSize = 8;
  for (const [gpuMemUtil, cap, status] of [
    [0.7, 89.6, 'oom'],
    [0.9, 108.8, 'tight'],
  ] as const) {
    const state = { ...DEFAULT_CALCULATOR_STATE, contextLength, batchSize, gpuId, gpuMemUtil };
    const calc = calculateVramBreakdown({ ...state, runtime: 'vllm' });
    const lab = simulateRigRun(machine(gpuId), llama, {
      ...recipe,
      contextLength,
      batchSize,
      gpuMemUtil,
      engineId: 'vllm',
    });
    assert.equal(calc.usableGpuCapacityGB, cap);
    assert.equal(lab.usableVramPoolGB, cap);
    assert.equal(lab.status, status);
    assert.equal(calc.status, status);
    assert.deepEqual(calc.residentMemory, lab.residentMemory);
    assert.equal(calc.maxSafeContextTokens, lab.maxSafeContextTokens);
  }
});

test('serving flags apply to the documented part of a resident workload', () => {
  const gpuId = 'rtx-4090-24';
  const gpuMemUtil = 0.8;
  const physical = 24 * G;
  const available = physical - Math.round(0.2 * G);
  const weights = 16_060_000_000;
  for (const engineId of ['vllm', 'sglang', 'trtllm'] as const) {
    const workspace = Math.round(((engineId === 'trtllm' ? 0.95 : 0.85) + 0.08 + 32 * 0.012) * G);
    const occupied = weights + workspace;
    const limit =
      engineId === 'trtllm'
        ? occupied + Math.floor((available - occupied) * gpuMemUtil)
        : Math.floor(physical * gpuMemUtil) + (engineId === 'sglang' ? workspace : 0);
    const max = Math.floor((limit - occupied) / (131072 * 1.04));
    for (const contextLength of [2048, max, max + 1]) {
      const lab = simulateRigRun(machine(gpuId), llama, {
        ...recipe,
        engineId,
        contextLength,
        gpuMemUtil,
      });
      const calc = calculateVramBreakdown({
        ...DEFAULT_CALCULATOR_STATE,
        gpuId,
        runtime: engineId,
        gpuMemUtil,
        contextLength,
        gpuReserveGiB: 0.2,
      });
      assert.equal(lab.maxSafeContextTokens, max, engineId);
      assert.equal(calc.maxSafeContextTokens, max, engineId);
      assert.deepEqual(lab.residentMemory, calc.residentMemory, engineId);
      assert.equal(lab.status === 'oom', contextLength > max, engineId);
      assert.equal(lab.slotAllocations[0].usableVramGB, lab.usableVramPoolGB, engineId);
      assert.equal(lab.slotAllocations[0].allocatedGB, lab.totalVramUsedGB, engineId);
      assert.equal(lab.slotAllocations[0].utilizationPct, lab.utilizationPct, engineId);
      if (contextLength === max) assert.equal(lab.residentMemory?.budget.usableBytes, limit);
    }
  }
});
