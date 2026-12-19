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

const sparse = MODEL_PRESETS.find((m) => m.id === 'gemma-4-e2b')!;
function sparseRun(
  runtime: 'vllm' | 'sglang' | 'trtllm',
  placement: 'resident' | 'table' | 'layers' | 'auto',
) {
  const rig: RigSpec = {
    ...spark,
    gpus: [{ gpuId: placement === 'auto' ? 'rtx-4060-8' : 'h100-80' }],
  };
  const common = {
    quantId: 'fp16',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    batchSize: 1,
    offloadTables: placement === 'table',
    gpuMemUtil: 0.9,
  } as const;
  const calculator = calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    ...common,
    runtime,
    gpuId: rig.gpus[0].gpuId,
    gpuReserveGiB: 0.2,
    modelId: sparse.id,
    offloadLayers: placement === 'layers' ? 4 : 0,
  });
  const lab = simulateRigRun(rig, sparse, {
    ...common,
    engineId: runtime,
    offloadMode:
      placement === 'layers' ? 'layer_offload' : placement === 'auto' ? 'auto' : 'vram_only',
    speculativeMode: 'off',
  });
  return { calculator, lab };
}

for (const runtime of ['vllm', 'sglang', 'trtllm'] as const) {
  test(`${runtime} keeps resident tables in the same pool in its accounting and command`, () => {
    const { calculator, lab } = sparseRun(runtime, 'resident');
    assert.ok(calculator.sparseTableGB > 0);
    assert.equal(calculator.offloadedTableGB, 0);
    assert.ok(lab.residentMemory);
    assert.deepEqual(calculator.residentMemory, lab.residentMemory);
    assert.equal(calculator.runCommand, lab.runCommand);
    assert.doesNotMatch(calculator.runCommand, /offload|host RAM/i);
  });

  test(`${runtime} cannot recommend a placement its command cannot request`, () => {
    for (const placement of ['table', 'layers'] as const) {
      const { calculator, lab } = sparseRun(runtime, placement);
      assert.deepEqual(executableLines(calculator.runCommand), []);
      assert.deepEqual(executableLines(lab.runCommand), []);
      assert.equal(lab.engineCompatible, false);
      assert.ok(calculator.unsupportedReason);
    }
    const { calculator, lab } = sparseRun(runtime, 'auto');
    assert.equal(lab.offloadedTableGB, 0);
    assert.equal(lab.status, 'oom');
    assert.equal(calculator.status, 'oom');
  });
}

test('dense models cannot be sent to the Strata expert-streaming adapter', () => {
  const rig: RigSpec = { ...spark, gpus: [{ gpuId: 'rtx-4090-24' }] };
  const { calculator, lab } = evaluate(rig, 'strata', 'q4_k_m', 'q4');
  assert.ok(calculator.unsupportedReason);
  assert.equal(lab.unsupportedReason, calculator.unsupportedReason);
  assert.deepEqual(executableLines(lab.runCommand), []);
  const solved = solveOptimalRecipes(rig, model, { includeAllCandidates: true });
  assert.ok(!solved.allCandidates.some((s) => s.engine.id === 'strata'));
  const row = compareAllRuntimesForRig(rig, model, {}, solved).find(
    (r) => r.engine.id === 'strata',
  )!;
  assert.equal(row.eligible, false);
  assert.equal(row.reason, calculator.unsupportedReason);
});

test('manual IQ formats do not imply calibrated llama.cpp rankings', () => {
  const rig: RigSpec = { ...spark, gpus: [{ gpuId: 'rtx-4090-24' }] };
  for (const quantId of ['iq4_xs', 'iq3_xxs'] as const) {
    const sim = simulateRigRun(rig, model, {
      engineId: 'llamacpp',
      quantId,
      kvPrecisionId: 'q4',
      contextLength: 8192,
      offloadMode: 'vram_only',
      speculativeMode: 'off',
    });
    assert.equal(sim.engineCompatible, true);
    assert.ok(sim.runCommand.includes(quantId.toUpperCase()));
  }
  const solved = solveOptimalRecipes(rig, model, { includeAllCandidates: true });
  const quants = solved.allCandidates
    .filter((s) => s.engine.id === 'llamacpp')
    .map((s) => s.config.quantId);
  assert.ok(quants.includes('q4_k_m'));
  assert.ok(!quants.includes('iq4_xs') && !quants.includes('iq3_xxs'));
});

test('automatic layer offload does not also remove an unconfigured sparse table', () => {
  const rig: RigSpec = { ...spark, gpus: [{ gpuId: 'rtx-4060-8' }] };
  const config = {
    engineId: 'ollama',
    quantId: 'fp16',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    offloadMode: 'auto',
    speculativeMode: 'off',
  } as const;
  const auto = simulateRigRun(rig, sparse, config);
  assert.equal(auto.resolvedOffloadMode, 'layer_offload');
  assert.equal(auto.offloadedTableGB, 0);
  assert.ok(auto.gpuWeightsGB >= auto.sparseTableGB);
  const manual = simulateRigRun(rig, sparse, { ...config, offloadTables: true });
  assert.equal(manual.engineCompatible, false);
  assert.deepEqual(executableLines(manual.runCommand), []);
});

test('llama.cpp speculative templates request the actual mode, draft length and matching files', () => {
  const rig: RigSpec = { ...spark, gpus: [{ gpuId: 'rtx-4090-24' }] };
  const moe = MODEL_PRESETS.find((m) => m.id === 'qwen-4-35b-a3b')!;
  const dense = MODEL_PRESETS.find((m) => m.id === 'qwen-3-32b')!;
  for (const [target, offloadMode, speculativeMode, count] of [
    [dense, 'vram_only', 'dflash', 6],
    [moe, 'moe_cache', 'dflash', 5],
    [moe, 'moe_cache', 'mtp', 3],
  ] as const) {
    const sim = simulateRigRun(rig, target, {
      engineId: 'llamacpp',
      quantId: 'q4_k_m',
      kvPrecisionId: 'q4',
      contextLength: 16384,
      offloadMode,
      speculativeMode,
      mtpDraftTokens: count,
    });
    assert.equal(sim.speculative.effectiveMode, speculativeMode);
    assert.equal(sim.speculative.draftTokens, count);
    assert.ok(sim.mtpHeadVramGB > 0);
    const cli = sim.runCommand;
    assert.match(cli, /llama-(?:server|cli) -m ".*Q4_K_M\.gguf"/);
    assert.ok(cli.includes(`--spec-draft-n-max ${count}`));
    assert.doesNotMatch(cli, /--draft-max|--dflash2| -hf /);
    if (speculativeMode === 'dflash') {
      assert.match(cli, /--spec-type draft-dflash2 /);
      assert.match(cli, /--spec-draft-model ".*DFlash2\.gguf"/);
      assert.match(cli, /matching DFlash2/);
    } else {
      assert.match(cli, /--spec-type draft-mtp /);
      assert.doesNotMatch(cli, /--spec-draft-model/);
    }
  }
});
