// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  applyCalculatorPatch,
  calculateVramBreakdown,
  evaluateHardwareMatrix,
  readCalculatorSetup,
  serializeStateToQuery,
} from '../llmVramEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { simulateRigRun, type RigSimulationResult, type RigSpec } from '../rigPhysicsEngine';

const llama8 = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const llama70 = MODEL_PRESETS.find((m) => m.id === 'llama-3.3-70b')!;
const pair: RigSpec = {
  osEnv: 'linux_headless',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'rtx-3090-24' }, { gpuId: 'rtx-3090-24' }],
};
const recipe = {
  engineId: 'llamacpp',
  quantId: 'q4_k_m',
  kvPrecisionId: 'fp16',
  batchSize: 1,
  offloadMode: 'vram_only',
  speculativeMode: 'off',
  forceAllGpus: true,
} as const;

function transfer(rig: RigSpec, sim: RigSimulationResult) {
  const { url, differences } = buildRigCalculatorLink(sim, rig, sim.model.id);
  assert.ok(url, differences.join(' '));
  const setup = readCalculatorSetup(new URL(url, 'https://seeingml.com').search);
  assert.deepEqual(setup.unavailable, []);
  const calc = calculateVramBreakdown(setup.state);
  assert.equal(calc.unsupportedReason, null);
  assert.equal(calc.status, sim.status);
  assert.equal(calc.maxSafeContextTokens, sim.maxSafeContextTokens);
  assert.deepEqual(calc.residentMemory, sim.residentMemory);
  assert.deepEqual(calc.devicePlan, sim.devicePlan);
  assert.deepEqual(calc.hostMemory, sim.hostMemory);
  if (!sim.excludedSlotIndices.length) assert.equal(calc.runCommand, sim.runCommand);
  return { state: setup.state, differences: differences.join(' '), calc };
}

test('dual 3090 layer transfers preserve both device reserves and the host embedding', () => {
  for (const contextLength of [8192, 20480]) {
    const sim = simulateRigRun(pair, llama70, { ...recipe, contextLength });
    assert.equal(sim.devicePlan?.kind, 'layer');
    assert.equal(sim.status, contextLength === 8192 ? 'tight' : 'oom');
    const { state, differences } = transfer(pair, sim);
    assert.equal(state.gpuCount, 2);
    assert.equal(state.gpuId, 'rtx-3090-24');
    assert.equal(state.gpuReserveGiB, undefined);
    assert.deepEqual(state.gpuReservesGiB, [0.2, 0.15]);
    assert.equal(state.hostRamGB, 64);
    assert.equal(state.hostReserveGiB, 1.5);
    assert.doesNotMatch(differences, /does not preserve|one custom device/);
  }
});

test('98% vLLM transfers keep the 3060 display device in its original slot', () => {
  for (const displaySlot of [0, 1]) {
    const rig: RigSpec = {
      ...pair,
      osEnv: 'linux_desktop',
      gpus: [0, 1].map((i) => ({ gpuId: 'rtx-3060-12', isDisplayPrimary: i === displaySlot })),
    };
    const sim = simulateRigRun(rig, llama8, {
      ...recipe,
      engineId: 'vllm',
      quantId: 'fp16',
      contextLength: 48128,
      gpuMemUtil: 0.98,
    });
    assert.equal(sim.devicePlan?.kind, 'tensor');
    assert.equal(sim.devicePlan.limitingSlot, displaySlot);
    assert.equal(sim.status, 'oom');
    const { state } = transfer(rig, sim);
    assert.equal(state.gpuMemUtil, 0.98);
    assert.equal(state.gpuReservesGiB?.[displaySlot], 0.5);
  }
});

test('a mixed or customized device plan cannot turn into one pooled GPU', () => {
  for (const gpus of [
    [{ gpuId: 'rtx-3060-12' }, { gpuId: 'rtx-4090-24' }],
    [{ gpuId: 'rtx-3090-24', customVramGB: 23 }, { gpuId: 'rtx-3090-24' }],
    [{ gpuId: 'rtx-3090-24' }, { gpuId: 'rtx-3090-24', customBandwidthGBs: 500 }],
  ]) {
    const rig = { ...pair, gpus };
    const sim = simulateRigRun(rig, llama8, { ...recipe, contextLength: 8192 });
    assert.ok(sim.devicePlan);
    const link = buildRigCalculatorLink(sim, rig, llama8.id);
    assert.equal(link.url, null);
    assert.match(link.differences.join(' '), /Lab/);
  }
});

test('an idle display card does not donate its memory or reserve to the active GPU', () => {
  const rig = { ...pair, gpus: [{ gpuId: 'rtx-3060-12' }, { gpuId: 'rtx-4090-24' }] };
  const sim = simulateRigRun(rig, llama8, { ...recipe, contextLength: 8192, forceAllGpus: false });
  assert.deepEqual(sim.usedSlotIndices, [1]);
  assert.ok(sim.residentMemory);
  const { state, differences, calc } = transfer(rig, sim);
  assert.equal(state.gpuId, 'rtx-4090-24');
  assert.equal(state.gpuCount, 1);
  assert.equal(state.gpuReserveGiB, 0.15);
  assert.equal(state.gpuReservesGiB, undefined);
  assert.match(differences, /mask/i);
  assert.match(sim.runCommand, /CUDA_VISIBLE_DEVICES=1/);
  assert.doesNotMatch(calc.runCommand, /CUDA_VISIBLE_DEVICES/);
});

test('an unsupported multi-card configuration cannot produce a calculator recommendation', () => {
  const sim = simulateRigRun(pair, llama70, {
    ...recipe,
    kvPrecisionId: 'fp8',
    contextLength: 8192,
  });
  assert.equal(sim.engineCompatible, false);
  const link = buildRigCalculatorLink(sim, pair, llama70.id);
  assert.equal(link.url, null);
  assert.ok(link.differences.includes(sim.unsupportedReason!));
});

test('a fixed plan stays in the Lab if the link would change a capacity constraint', () => {
  const smallHost = { ...pair, hostRamGB: 8 };
  const layer = simulateRigRun(smallHost, llama70, { ...recipe, contextLength: 8192 });
  assert.ok(layer.devicePlan?.host);
  const host = buildRigCalculatorLink(layer, smallHost, llama70.id);
  assert.equal(host.url, null);
  assert.match(host.differences.join(' '), /host RAM/);

  for (const change of [{ gpuMemUtil: 0.855 }, { prefixCacheShare: 0.8 }]) {
    const tensor = simulateRigRun(pair, llama8, {
      ...recipe,
      engineId: 'vllm',
      quantId: 'fp16',
      contextLength: 8192,
      batchSize: 2,
      ...change,
    });
    assert.equal(tensor.devicePlan?.kind, 'tensor');
    const link = buildRigCalculatorLink(tensor, pair, llama8.id);
    assert.equal(link.url, null);
    assert.match(link.differences.join(' '), /Lab/);
  }
});

test('an inactive KV streaming preference cannot disable per-device tensor budgets', () => {
  const rig: RigSpec = {
    ...pair,
    osEnv: 'linux_desktop',
    gpus: [{ gpuId: 'rtx-3060-12', isDisplayPrimary: true }, { gpuId: 'rtx-3060-12' }],
  };
  const sim = simulateRigRun(rig, llama8, {
    ...recipe,
    engineId: 'vllm',
    quantId: 'fp16',
    contextLength: 48128,
    gpuMemUtil: 0.98,
    kvStreaming: true,
  });
  assert.equal(sim.status, 'oom');
  assert.equal(transfer(rig, sim).calc.maxSafeContextTokens, 46308);
});

test('launch flags preserve a fractional manual ceiling at a fit boundary', () => {
  const rig: RigSpec = { ...pair, gpus: [{ gpuId: 'rtx-3060-12' }, { gpuId: 'rtx-3060-12' }] };
  const settings = { ...recipe, engineId: 'vllm', quantId: 'fp16', contextLength: 26000 } as const;
  const exact = simulateRigRun(rig, llama8, { ...settings, gpuMemUtil: 0.854 });
  assert.equal(exact.status, 'tight');
  assert.equal(simulateRigRun(rig, llama8, { ...settings, gpuMemUtil: 0.85 }).status, 'oom');
  assert.match(exact.runCommand, /--gpu-memory-utilization 0\.854( |$)/);
});

test('TRT-LLM replays the requested shared prefix across four sequences', () => {
  const rig: RigSpec = {
    ...pair,
    osEnv: 'linux_desktop',
    gpus: [{ gpuId: 'rtx-4090-24', isDisplayPrimary: true }, { gpuId: 'rtx-4090-24' }],
  };
  const settings = {
    ...recipe,
    engineId: 'trtllm',
    quantId: 'fp16',
    batchSize: 4,
    contextLength: 60000,
    gpuMemUtil: 0.9,
  } as const;
  for (const prefixCacheShare of [0, 0.5]) {
    const sim = simulateRigRun(rig, llama8, { ...settings, prefixCacheShare });
    const { state, calc } = transfer(rig, sim);
    assert.equal(state.prefixCacheShare, prefixCacheShare);
    assert.equal(calc.devicePlan?.cacheBytes, prefixCacheShare ? 20_447_232_000 : 32_715_571_200);
    assert.equal(calc.maxSafeContextTokens, prefixCacheShare ? 83479 : 52174);
    assert.equal(calc.status, prefixCacheShare ? 'fit' : 'oom');
  }
});

test('malformed reserve vectors are reported without applying a partial vector', () => {
  const url = '?gpu=rtx-3090-24&n=2&reserves=';
  for (const vector of [
    '',
    '0.1',
    '0,',
    '0.2,,0.3',
    '0.1,-1',
    'NaN,1',
    '1,23.5001',
    '1,2,3',
    'Infinity,0',
  ]) {
    const setup = readCalculatorSetup(url + vector);
    assert.ok(setup.unavailable.includes('device reserves'), vector);
    assert.equal(setup.state.gpuReservesGiB, undefined);
  }
  const ok = readCalculatorSetup(url + '23.5,0');
  assert.deepEqual(ok.state.gpuReservesGiB, [23.5, 0]);
  assert.deepEqual(
    readCalculatorSetup('?' + serializeStateToQuery(ok.state)).state.gpuReservesGiB,
    [23.5, 0],
  );
});

test('reject an uneven tensor split in both adapters without emitting a runnable command', () => {
  const rig = { ...pair, gpus: [...pair.gpus, { gpuId: 'rtx-3090-24' }] };
  const sim = simulateRigRun(rig, llama8, {
    ...recipe,
    engineId: 'vllm',
    quantId: 'fp16',
    contextLength: 8192,
  });
  const calc = calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    gpuId: 'rtx-3090-24',
    gpuCount: 3,
    runtime: 'vllm',
    modelId: llama8.id,
    quantId: 'fp16',
    contextLength: 8192,
  });
  assert.match(sim.unsupportedReason ?? '', /32 attention heads/);
  assert.equal(sim.unsupportedReason, calc.unsupportedReason);
  assert.equal(sim.devicePlan, null);
  assert.equal(calc.devicePlan, null);
  for (const cmd of [sim.runCommand, calc.runCommand]) assert.match(cmd, /^# /);
  assert.equal(buildRigCalculatorLink(sim, rig, llama8.id).url, null);
});

test('the matrix cannot recommend four ranks when Phi-4 has ten KV heads', () => {
  const state = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: 'phi-4-14b',
    gpuId: 'rtx-3060-12',
    gpuCount: 4,
    runtime: 'vllm',
    quantId: 'fp16',
    contextLength: 16384,
  } as const;
  const direct = calculateVramBreakdown(state);
  assert.match(direct.unsupportedReason ?? '', /10 KV heads/);
  const row = evaluateHardwareMatrix(state).find((r) => r.gpu.id === state.gpuId);
  assert.ok(row);
  assert.equal(row.isClusterFeasible, false);
  assert.equal(row.estimatedTokPerSec, null);
  assert.equal(row.tokPerSecPer1kUsd, null);
});

test('the current rig keeps its reserves through context changes only while the hardware matches', () => {
  const sim = simulateRigRun(pair, llama70, { ...recipe, contextLength: 8192 });
  const { state } = transfer(pair, sim);
  const changed = applyCalculatorPatch(state, { contextLength: 20480 });
  assert.deepEqual(changed.gpuReservesGiB, [0.2, 0.15]);
  assert.equal(calculateVramBreakdown(changed).status, 'oom');
  for (const patch of [{ gpuId: 'rtx-4090-24' }, { gpuCount: 4 }]) {
    const next = applyCalculatorPatch(changed, patch);
    assert.equal(next.gpuReservesGiB, undefined);
    assert.equal(next.hostReserveGiB, undefined);
    assert.equal(serializeStateToQuery(next).includes('reserves='), false);
    assert.notEqual(calculateVramBreakdown(next).status, 'oom');
  }
});
