// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_CALCULATOR_STATE, MODEL_PRESETS, resolveModel } from '../llmVramEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import {
  simulateGpuSubsetLimit,
  simulateRigRun,
  simulateSplitLimit,
  type RigSpec,
} from '../rigPhysicsEngine';

const rig: RigSpec = {
  gpus: [
    { gpuId: 'rtx-3090-24', linkType: 'pcie4_x16' },
    { gpuId: 'rtx-2060-6', isDisplayPrimary: true, linkType: 'pcie3_x4' },
    { gpuId: 'rtx-3090-24', linkType: 'pcie4_x8' },
  ],
  osEnv: 'linux_headless',
  hostRamGB: 16,
  cpuFamilyId: 'ryzen_7000_9000',
  storageTier: 'nvme4',
};
const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.3-70b')!;
const config = {
  engineId: 'llamacpp',
  quantId: 'q4_k_m',
  kvPrecisionId: 'fp16',
  contextLength: 20480,
  offloadMode: 'vram_only',
} as const;

test('a gapped GPU group retains physical budgets and launches in logical order', () => {
  const sim = simulateRigRun(rig, model, config);
  assert.deepEqual(sim.usedSlotIndices, [0, 2]);
  assert.deepEqual(sim.excludedSlotIndices, [1]);
  assert.deepEqual(
    sim.devicePlan?.devices.map((d) => [d.slotIndex, d.layerCount]),
    [
      [0, 40],
      [2, 40],
    ],
  );
  assert.deepEqual(
    sim.slotAllocations.map((a) => a.isUsed),
    [true, false, true],
  );
  assert.equal(sim.slotAllocations[1].allocatedGB, 0);
  assert.equal(sim.slotAllocations[1].weightShare, 0);
  assert.deepEqual(sim.tensorSplitPcts, [49, 0, 51]);
  assert.equal(sim.maxSafeContextTokens, 20480);
  assert.equal(sim.offloadLayersUsed, 0);
  assert.match(sim.runCommand, /CUDA_VISIBLE_DEVICES=0,2 llama-cli /);
  assert.match(sim.runCommand, /--device CUDA0,CUDA1 /);
  assert.match(sim.runCommand, /--tensor-split 40,41\b/);
  assert.equal(buildRigCalculatorLink(sim, rig, model.id).url, null);
  assert.doesNotMatch(sim.advisories.join(' '), /hurts decode|fastest|dominance/i);
  const forced = simulateRigRun(rig, model, { ...config, forceAllGpus: true });
  assert.deepEqual(forced.usedSlotIndices, [0, 1, 2]);
  assert.equal(forced.maxSafeContextTokens, 27136);
  assert.doesNotMatch(forced.runCommand, /VISIBLE_DEVICES/);
  assert.equal(forced.fastSubsetActive, false);
});

test('the launch, the full group and the maximum across groups are separate queries', () => {
  const full = simulateSplitLimit(rig, model, config);
  const best = simulateGpuSubsetLimit(rig, model, config);
  assert.equal(full.status, 'planned');
  assert.equal(best.status, 'planned');
  assert.equal(best.maxContextTokens, 36096);
  assert.deepEqual(best.plan, full.plan);
  assert.deepEqual(best.slotIndices, [0, 1, 2]);
  assert.deepEqual(best.units, [36, 8, 37]);
  const replay = simulateRigRun(rig, model, { ...config, contextLength: best.maxContextTokens });
  assert.deepEqual(replay.devicePlan, best.plan);
  const next = { ...config, contextLength: best.maxContextTokens + 1 };
  assert.equal(simulateRigRun(rig, model, next).status, 'oom');
  const auto = simulateRigRun(rig, model, { ...next, offloadMode: 'auto' });
  assert.equal(auto.offloadLayersUsed, 1);
  assert.equal(auto.resolvedOffloadMode, 'layer_offload');
  for (const [hostRamGB, limit, cpu] of [
    [4, 41472, 1],
    [16, 82176, 17],
  ]) {
    const machine = { ...rig, hostRamGB };
    const cfg = { ...next, offloadMode: 'auto' } as const;
    const maximum = simulateGpuSubsetLimit(machine, model, cfg);
    assert.equal(maximum.status, 'planned');
    assert.equal(maximum.maxContextTokens, limit);
    assert.equal(maximum.plan.hostLayers, cpu);
    assert.deepEqual(
      simulateRigRun(machine, model, { ...cfg, contextLength: limit }).devicePlan,
      maximum.plan,
    );
    assert.equal(
      simulateRigRun(machine, model, { ...cfg, contextLength: limit + 1 }).status,
      'oom',
    );
  }
});

test('a small display card can reduce even the best full-group context', () => {
  const m = MODEL_PRESETS.find((x) => x.id === 'k2-horizon-32b')!;
  const machine = {
    ...rig,
    hostRamGB: 64,
    osEnv: 'windows_wddm',
    gpus: [{ gpuId: 'rtx-2060-6' }, { gpuId: 'rtx-pro-6000-96' }, { gpuId: 'rtx-pro-6000-96' }],
  } as const;
  const cfg = { ...config, quantId: 'fp16' } as const;
  const maximum = simulateGpuSubsetLimit(machine, m, cfg);
  const forced = simulateGpuSubsetLimit(machine, m, { ...cfg, forceAllGpus: true });
  assert.equal(maximum.status, 'planned');
  assert.equal(forced.status, 'planned');
  assert.equal(forced.maxContextTokens, 427776);
  assert.equal(maximum.maxContextTokens, 517632);
  assert.deepEqual(maximum.slotIndices, [1, 2]);
  assert.deepEqual(maximum.units, [32, 33]);
  const at = { ...cfg, contextLength: maximum.maxContextTokens };
  assert.deepEqual(simulateRigRun(machine, m, at).devicePlan, maximum.plan);
  assert.equal(simulateRigRun(machine, m, { ...at, forceAllGpus: true }).status, 'oom');
  assert.equal(
    simulateRigRun(machine, m, { ...at, contextLength: at.contextLength + 1 }).status,
    'oom',
  );
});

test('a synthetic five-block model fits a gapped group skipped by greedy packing', () => {
  const m = {
    ...MODEL_PRESETS.find((x) => x.id === 'llama-3.1-8b')!,
    layers: 5,
    totalParamsB: 18.25,
    activeParamsB: 18.25,
    hiddenDim: 6144,
    intermediateSize: 14336,
    numHeads: 48,
    numKvHeads: 16,
    headDim: 128,
    maxContext: 98309,
  };
  const machine = {
    ...rig,
    hostRamGB: 8,
    gpus: ['rtx-4060-8', 'rtx-2060-6', 'rtx-2060-6', 'rtx-4060-8'].map((gpuId) => ({ gpuId })),
  };
  const cfg = { ...config, kvPrecisionId: 'q8', contextLength: 98309 } as const;
  const sim = simulateRigRun(machine, m, cfg);
  assert.equal(sim.status, 'fit');
  assert.equal(sim.offloadLayersUsed, 0);
  assert.deepEqual(sim.usedSlotIndices, [0, 1, 3]);
  assert.equal(sim.tensorSplitArg, '2,1,3');
  assert.equal(sim.maxSafeContextTokens, 98309);
  assert.match(sim.runCommand, /CUDA_VISIBLE_DEVICES=0,1,3 llama-cli /);
});

test('a masked singleton respects the display reserve, normalized batch and original ordinal', () => {
  const m = MODEL_PRESETS.find((x) => x.id === 'llama-3.1-8b')!;
  const machine = {
    ...rig,
    gpus: [{ gpuId: 'rtx-3060-12' }, { gpuId: 'rtx-3060-12' }],
    osEnv: 'windows_wddm',
  } as const;
  const sim = simulateRigRun(machine, m, {
    ...config,
    batchSize: 1.2,
    contextLength: 54784,
    offloadMode: 'auto',
  });
  assert.deepEqual(sim.usedSlotIndices, [1]);
  assert.equal(sim.singleLlama?.hostLayers, 0);
  assert.equal(sim.slotAllocations[0].allocatedGB, 0);
  assert.equal(sim.slotAllocations[1].allocatedGB, sim.totalVramUsedGB);
  assert.deepEqual(sim.tensorSplitPcts, [0, 100]);
  assert.equal(sim.status, 'tight');
  assert.equal(sim.maxSafeContextTokens, 54784);
  assert.deepEqual(simulateRigRun(machine, m, sim.config), sim);
  assert.equal(buildRigCalculatorLink(sim, machine, m.id).url, null);
  assert.match(sim.runCommand, /CUDA_VISIBLE_DEVICES=1 llama-cli /);
  assert.match(sim.runCommand, /--device CUDA0 --main-gpu 0/);
});

test('an incompatible GPU cannot prevent Auto from trying an explicit CPU fallback', () => {
  const m = resolveModel('custom', {
    ...DEFAULT_CALCULATOR_STATE.customModel,
    hiddenDim: 6144,
    layers: 4,
    numHeads: 12,
    numKvHeads: 4,
    headDim: 512,
    attentionType: 'gqa',
    intermediateSize: 16384,
    maxContext: 1048576,
  });
  const machine = {
    ...rig,
    hostRamGB: 64,
    gpus: [{ gpuId: 'rtx-2060-6' }, { gpuId: 'tesla-v100-32' }],
  };
  const cfg = { ...config, offloadMode: 'auto', contextLength: 363009 } as const;
  const best = simulateGpuSubsetLimit(machine, m, cfg);
  assert.equal(best.status, 'planned');
  assert.deepEqual(best.slotIndices, [0]);
  assert.equal(best.maxContextTokens, 363008);
  const last = simulateRigRun(machine, m, { ...cfg, contextLength: best.maxContextTokens });
  assert.equal(last.offloadLayersUsed, 3);
  assert.deepEqual(last.singleLlama, best.plan);
  const fallback = simulateRigRun(machine, m, cfg);
  assert.equal(fallback.status, 'fit');
  assert.deepEqual(fallback.usedSlotIndices, []);
  assert.equal(fallback.resolvedOffloadMode, 'cpu_only');
  assert.equal(
    fallback.runCommand,
    simulateRigRun(machine, m, { ...cfg, offloadMode: 'cpu_only' }).runCommand,
  );
  assert.match(fallback.runCommand, /--device none/);
  assert.equal(simulateGpuSubsetLimit(machine, m, config).status, 'infeasible');
  assert.equal(
    simulateGpuSubsetLimit(machine, m, { ...cfg, forceAllGpus: true }).status,
    'unavailable',
  );
  assert.notEqual(
    simulateRigRun(machine, m, { ...cfg, offloadMode: 'vram_only' }).resolvedOffloadMode,
    'cpu_only',
  );
});

test('unsupported inputs never become an optimized GPU recommendation', () => {
  for (const patch of [
    { engineId: 'vllm' },
    { kvStreaming: true },
    { batchSize: 2 },
    { offloadMode: 'cpu_only' },
    { speculativeMode: 'mtp' },
    { kvPrecisionId: 'fp8' },
  ] as const)
    assert.equal(simulateGpuSubsetLimit(rig, model, { ...config, ...patch }).status, 'unavailable');
  for (const patch of [
    { hostRamGB: NaN },
    { hostRamGB: 0 },
    { gpus: [{ gpuId: 'unknown' }, rig.gpus[1]] },
    { gpus: [{ gpuId: 'rx-7900-xtx-24' }, rig.gpus[0]] },
    { gpus: [{ ...rig.gpus[0], customVramGB: 20 }, rig.gpus[2]] },
    { gpus: Array(16).fill(rig.gpus[0]) },
  ])
    assert.equal(simulateGpuSubsetLimit({ ...rig, ...patch }, model, config).status, 'unavailable');
});
