// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculateVramBreakdown,
  type CalculatorState,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { compareAllRuntimesForRig, solveOptimalRecipes } from '../rigSolver';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const mac: RigSpec = {
  osEnv: 'macos_metal',
  cpuFamilyId: 'modern_standard',
  hostRamGB: 24,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'mac-mini-m4-24' }],
};
const spark: RigSpec = {
  ...mac,
  osEnv: 'linux_headless',
  hostRamGB: 128,
  gpus: [{ gpuId: 'dgx-spark-128' }],
};

function evaluate(
  rig: RigSpec,
  runtime: CalculatorState['runtime'],
  quantId: CalculatorState['quantId'],
  kvPrecisionId: CalculatorState['kvPrecisionId'],
) {
  const workload = {
    quantId,
    kvPrecisionId,
    contextLength: rig === mac ? 8192 : 32768,
    batchSize: 1,
  };
  const calculator = calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    ...workload,
    modelId: model.id,
    gpuId: rig.gpus[0].gpuId,
    runtime,
  });
  const lab = simulateRigRun(rig, model, {
    ...workload,
    engineId: runtime,
    offloadMode: 'vram_only',
    speculativeMode: 'off',
  });
  return { calculator, lab };
}

function executableLines(command: string | null) {
  return (command ?? '').split('\n').filter((line) => !/^\s*(#|$)/.test(line));
}

for (const [reason, rig, runtime, quantId, kv] of [
  ['TensorRT-LLM on Apple Silicon', mac, 'trtllm', 'fp16', 'fp16'],
  ['FP8 weights silently changed to GGUF Q4_K_M', mac, 'llamacpp', 'fp8', 'fp16'],
  ['FP8 weights on FP8 hardware with a GGUF-only command', spark, 'llamacpp', 'fp8', 'fp16'],
  ['FP8 cache silently changed to Q8_0', mac, 'llamacpp', 'q4_k_m', 'fp8'],
  ['Q4 cache silently changed to FP8', spark, 'sglang', 'fp16', 'q4'],
] as const) {
  test(`unsupported recipe cannot produce a launch command: ${reason}`, () => {
    const { calculator, lab } = evaluate(rig, runtime, quantId, kv);
    assert.deepEqual(executableLines(calculator.runCommand), []);
    assert.deepEqual(executableLines(lab.runCommand), []);
    assert.equal(lab.engineCompatible, false);
    assert.equal(calculator.residentMemory, null);
    assert.equal(lab.residentMemory, null);
  });
}

test('supported unified recipes still produce a command in both tools', () => {
  for (const { calculator, lab } of [
    evaluate(mac, 'llamacpp', 'q4_k_m', 'q8'),
    evaluate(spark, 'sglang', 'fp16', 'fp8'),
  ]) {
    assert.equal(lab.engineCompatible, true);
    assert.notEqual(lab.status, 'oom');
    assert.ok(executableLines(lab.runCommand).length);
    assert.deepEqual(executableLines(calculator.runCommand), executableLines(lab.runCommand));
  }
});

test('neither ranked candidates nor runtime winners include unsupported recipes', () => {
  for (const rig of [mac, spark]) {
    const options = {
      targetContext: rig === mac ? 8192 : 32768,
      speculativePreference: 'off',
      includeAllCandidates: true,
    } as const;
    const solved = solveOptimalRecipes(rig, model, options);
    const rows = compareAllRuntimesForRig(rig, model, options, solved);
    assert.ok(solved.allCandidates.length && solved.recipes.length && rows.some((r) => r.fits));
    for (const sim of [
      ...solved.allCandidates,
      ...solved.recipes.map((r) => r.simulation),
      ...rows.flatMap((r) => (r.bestSimulation ? [r.bestSimulation] : [])),
    ]) {
      assert.equal(sim.engineCompatible, true);
      const { engineId, quantId, kvPrecisionId } = sim.config;
      if (rig === mac) assert.notEqual(engineId, 'trtllm');
      if (engineId === 'llamacpp') {
        assert.notEqual(quantId, 'fp8');
        assert.notEqual(kvPrecisionId, 'fp8');
      }
      if (engineId === 'sglang') assert.notEqual(kvPrecisionId, 'q4');
    }
  }
});

test('a speed target cannot be displaced by an eligible but slower spilling format', () => {
  const rig: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    cpuOverrides: { ramGen: 'ddr4', channels: 8, sockets: 1 },
    hostRamGB: 256,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-3090-24' }],
  };
  const large = MODEL_PRESETS.find((m) => m.id === 'deepseek-v4.1-flash')!;
  const target = 15;
  const { recipes, allCandidates } = solveOptimalRecipes(rig, large, {
    targetContext: 262144,
    minUsableTokPerSec: target,
    includeAllCandidates: true,
  });
  assert.ok(allCandidates.some((s) => s.estimatedTokPerSec >= target));
  const fastest = recipes.find((r) => r.role === 'max_speed')!;
  assert.ok(fastest.simulation.estimatedTokPerSec >= target);
  assert.equal(fastest.speedFloorRelaxed, false);
});
