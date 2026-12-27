// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { restoreManualConfig } from '../rigSelection';
import { calculateVramBreakdown, DEFAULT_CALCULATOR_STATE, MODEL_PRESETS } from '../llmVramEngine';
import { DEFAULT_LAB_SETUP, parseLabQuery, serializeLabQuery } from '../rigLabQuery';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { classifyRigPlacement, simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { compareAllRuntimesForRig, solveOptimalRecipes } from '../rigSolver';

const card: RigSpec = {
  osEnv: 'linux_headless',
  hostRamGB: 64,
  storageTier: 'nvme4',
  cpuFamilyId: 'modern_standard',
  gpus: [{ gpuId: 'rtx-4090-24' }],
};
const moe = MODEL_PRESETS.find((m) => m.id === 'qwen-3-30b-a3b')!;
const gpt = MODEL_PRESETS.find((m) => m.id === 'gpt-oss-20b')!;
const config = {
  engineId: 'llamacpp',
  contextLength: 4096,
  promptTokens: 128,
  kvPrecisionId: 'fp16',
  quantId: 'q4_k_m',
  speculativeMode: 'off',
} as const;
const fixed = { ...card, cpuExpertLayers: 12 };

test('CPU expert placement moves only the requested layers and emits a matching command', () => {
  const a = simulateRigRun(fixed, moe, config);
  const b = simulateRigRun({ ...card, cpuExpertLayers: 'all' }, moe, config);
  assert.equal(a.moeOffloadLayersUsed, 12);
  assert.match(a.runCommand, /--fit off/);
  assert.match(a.runCommand, /--no-op-offload/);
  assert.doesNotMatch(a.runCommand, / -hf /);
  assert.equal(a.offloadLayersUsed, 0);
  assert.equal(a.resolvedOffloadMode, 'moe_cpu_offload');
  assert.equal(classifyRigPlacement(a).badgeLabel, 'CPU experts');
  assert.match(a.runCommand, /--n-cpu-moe 12\b/);
  assert.doesNotMatch(a.runCommand, /moe-cache/);
  assert.match(b.runCommand, /--cpu-moe\b/);
  assert.equal(b.moeOffloadLayersUsed, moe.layers);
  assert.ok(b.coldExpertsGB > a.coldExpertsGB);
  assert.equal(a.kvCacheGB, b.kvCacheGB);
  assert.ok(a.estimatedTokPerSec > b.estimatedTokPerSec);
  assert.ok(Math.abs(a.gpuWeightsGB + a.requiredHostRamGB - a.totalWeightsGB) < 0.02);
  assert.ok(
    Math.abs(
      a.latencyWaterfall.cpuRamMs - (1000 * a.coldExpertsGB * 2 ** 30 * 8) / 128 / (68e9 * 0.5),
    ) < 0.05,
  );
  assert.equal(
    simulateRigRun(fixed, moe, { ...config, engineId: 'strata' }).moeOffloadLayersUsed,
    0,
  );
});

test('gate-only placement never offloads the router or silently transfers as all layers', () => {
  const rig = { ...card, cpuExpertLayers: 'gate' } as const;
  const s = simulateRigRun(rig, gpt, { ...config, quantId: 'mxfp4' });
  assert.match(s.runCommand, /-ot "ffn_gate_exps\[\.\]=CPU"/);
  assert.doesNotMatch(s.runCommand, /--cpu-moe|gate_inp/);
  assert.ok(Math.abs(s.hotExpertFraction - 2 / 3) < 0.001);
  assert.equal(buildRigCalculatorLink(s, rig, gpt.id).url, null);
  assert.equal(simulateRigRun(rig, moe, config).engineCompatible, false);
});

test('invalid and over-budget static placements never produce launch commands', () => {
  for (const count of [0, 0.5, moe.layers + 1]) {
    const x = simulateRigRun({ ...card, cpuExpertLayers: count }, moe, config);
    assert.equal(x.engineCompatible, false);
    assert.doesNotMatch(x.runCommand, /llama-cli|llama-server/);
  }
  for (const rig of [
    { ...card, hostRamGB: 8, cpuExpertLayers: 'all' as const },
    { ...card, gpus: [{ gpuId: 'rtx-4060-8' }], cpuExpertLayers: 1 },
  ]) {
    const x = simulateRigRun(rig, moe, config);
    assert.equal(x.status, 'oom');
    assert.doesNotMatch(x.runCommand, /llama-cli|llama-server/);
  }
});

test('the solver and engine comparison respect a static pin even when the whole model fits', () => {
  const opts = {
    targetContext: 4096,
    promptTokens: 128,
    batchSize: 1,
    speculativePreference: 'off' as const,
    includeAllCandidates: true,
  };
  const solve = solveOptimalRecipes(fixed, moe, opts);
  const candidates = solve.allCandidates.filter((s) => s.engine.id === 'llamacpp');
  // The top 24 may be filled by faster engines. The comparison always has a llama.cpp row.
  assert.ok(candidates.every((s) => s.moeOffloadLayersUsed === 12));
  const row = compareAllRuntimesForRig(fixed, moe, opts, solve).find(
    (r) => r.engine.id === 'llamacpp',
  );
  assert.equal(row?.bestSimulation?.moeOffloadLayersUsed, 12);
});

test('links restore placement and legacy SYCL only on compatible hardware and models', () => {
  const encode = (rig: RigSpec, id = moe.id) =>
    new URLSearchParams(
      serializeLabQuery({
        ...DEFAULT_LAB_SETUP,
        activePresetId: null,
        setupComplete: true,
        selectedModelId: id,
        rig,
      }),
    );
  const params = encode(fixed);
  assert.equal(parseLabQuery(params).rig.cpuExpertLayers, 12);
  for (const bad of ['-1', '0', '0.5', '1000', 'gate', 'NaN']) {
    params.set('cpuExperts', bad);
    assert.throws(() => parseLabQuery(params), /CPU expert/);
  }
  assert.throws(() => parseLabQuery(encode(fixed, 'llama-3.1-8b')), /CPU expert/);
  assert.equal(
    parseLabQuery(encode({ ...card, cpuExpertLayers: 'gate' }, gpt.id)).rig.cpuExpertLayers,
    'gate',
  );
  const legacy = encode({ ...card, gpus: [{ gpuId: 'arc-b580-12' }], llamaBackend: 'sycl_legacy' });
  assert.equal(parseLabQuery(legacy).rig.llamaBackend, 'sycl_legacy');
  legacy.set('gpus', 'rtx-4090-24');
  assert.throws(() => parseLabQuery(legacy), /backend/);
});

test('Calculator checks CPU expert weights against usable RAM before offering a command', () => {
  const setup = {
    ...DEFAULT_CALCULATOR_STATE,
    gpuId: 'rtx-4090-24',
    modelId: moe.id,
    runtime: 'llamacpp',
    quantId: 'q4_k_m',
    contextLength: 4096,
    moeOffloadLayers: moe.layers,
    llamaMoeCache: false,
    hostRamGB: 8,
  } as const;
  for (const state of [setup, { ...setup, hostRamGB: 20, hostReserveGiB: 5 }]) {
    const short = calculateVramBreakdown(state);
    assert.equal(short.status, 'oom');
    assert.equal(short.hostMemory?.status, 'oom');
    assert.equal(short.maxSafeContextTokens, 0);
    assert.equal(short.estimatedTokPerSec, null);
    assert.doesNotMatch(short.runCommand, /llama-cli|llama-server/);
  }
  const fit = calculateVramBreakdown({ ...setup, hostRamGB: 32 });
  assert.equal(fit.status, 'fit');
  assert.match(fit.runCommand, /--fit off/);
  assert.match(fit.runCommand, /--no-op-offload/);
  assert.doesNotMatch(fit.runCommand, / -hf /);
  assert.ok(fit.maxSafeContextTokens >= 4096);
  assert.match(fit.runCommand, /--cpu-moe/);
});

test('clearing a shared CPU expert pin restores automatic placement with or without table flags', () => {
  for (const candidatePlacement of [undefined, { offloadTables: false, kvStreaming: false }]) {
    const setup = {
      ...DEFAULT_LAB_SETUP,
      rig: fixed,
      setupComplete: true,
      activePresetId: null,
      selectedModelId: moe.id,
      selectedCandidateKey: 'llamacpp|q4_k_m|fp16|moe_cpu_offload|off',
      candidatePlacement,
    };
    const restored = parseLabQuery(new URLSearchParams(serializeLabQuery(setup)));
    const config = restoreManualConfig(restored)!;
    assert.equal(config.offloadMode, 'auto');
    assert.equal(simulateRigRun(restored.rig, moe, config).moeOffloadLayersUsed, 12);
    assert.equal(simulateRigRun(card, moe, config).moeOffloadLayersUsed, 0);
  }
});

test('catalog hybrid geometry matches text checkpoints used for expert placement and KV cache', () => {
  const find = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;
  for (const id of ['qwen-3.5-4b', 'qwen-3.5-9b', 'qwen-3.6-35b-a3b', 'qwen-3-coder-next']) {
    const model = find(id);
    assert.equal(model.numHeads, 16);
    assert.equal(model.headDim, 256);
    assert.equal(model.numKvHeads, model.isMoE ? 2 : 4);
    if (!model.isMoE) {
      assert.equal(model.layers, 32);
      continue;
    }
    const routed = model.layers * model.numExperts! * 3 * model.hiddenDim * model.intermediateSize;
    assert.equal(model.routedExpertsParamsB, routed / 1e9);
    assert.equal(model.activeRoutedParamsB, routed / model.numExperts! * model.expertsPerTok! / 1e9);
  }
  assert.equal(find('qwen-3.6-35b-a3b').layers, 40);
  assert.equal(find('qwen-3.6-27b').maxContext, 262144);
});
