// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { basaltSpec } from '../hfBasalt';
import { MODEL_PRESETS, resolveModel } from '../llmVramEngine';
import { simulateRigRun, type RigRunConfig, type RigSpec } from '../rigPhysicsEngine';

const model = (id: string) => MODEL_PRESETS.find((preset) => preset.id === id)!;
const qwen4 = model('qwen-4-35b-a3b');
const basalt: RigRunConfig = {
  engineId: 'basalt',
  quantId: 'nvfp4',
  kvPrecisionId: 'q4',
  contextLength: 262144,
  promptTokens: 2048,
  speculativeMode: 'dflash',
  speculativeWorkload: 'code',
  offloadMode: 'auto',
};

function rig(count: number, gpuId = 'rtx-5090-32'): RigSpec {
  return {
    osEnv: 'windows_wddm',
    cpuFamilyId: 'modern_standard',
    storageTier: 'nvme5',
    hostRamGB: 64,
    gpus: Array.from({ length: count }, (_, i) => ({
      gpuId,
      isDisplayPrimary: i === 0,
      linkType: i === 0 ? 'pcie4_x16' : 'pcie4_x8',
    })),
  };
}

test('Qwen4 on Basalt retains the faster single 5090 when another card makes the head count divisible', () => {
  const one = simulateRigRun(rig(1), qwen4, basalt);
  assert.equal(one.engineCompatible, true);
  assert.equal(one.status, 'fit');
  for (const n of [2, 3, 4, 6, 8]) {
    const run = simulateRigRun(rig(n), qwen4, basalt);
    assert.equal(run.parallelismMode, 'single_gpu');
    assert.deepEqual(run.usedSlotIndices, [1], 'prefer the first non-display card');
    assert.equal(run.excludedSlotIndices.length, n - 1);
    assert.equal(run.slotAllocations.length, n);
    assert.equal(run.totalVramUsedGB, one.totalVramUsedGB);
    assert.equal(run.vramKvGB, one.vramKvGB);
    assert.equal(run.requiredHostRamGB, one.requiredHostRamGB);
    assert.equal(run.estimatedTokPerSec, one.estimatedTokPerSec);
    for (const slot of run.slotAllocations) {
      assert.equal(slot.allocatedGB, slot.slotIndex === 1 ? one.totalVramUsedGB : 0);
    }
  }
});

test('Basalt uses an eligible NVFP4 pair on four 16 GB cards and honors a forced four-card split', () => {
  const gpu = 'rtx-5060-ti-16';
  assert.equal(simulateRigRun(rig(1, gpu), qwen4, basalt).resolvedOffloadMode, 'moe_cache');
  const pair = simulateRigRun(rig(2, gpu), qwen4, basalt);
  const four = simulateRigRun(rig(4, gpu), qwen4, basalt);
  assert.equal(four.engineCompatible, true);
  assert.equal(four.resolvedOffloadMode, 'vram_only');
  assert.equal(four.parallelismMode, 'tensor_parallel');
  assert.equal(four.coldExpertsGB, 0);
  assert.equal(four.estimatedTokPerSec, pair.estimatedTokPerSec);
  assert.deepEqual(four.usedSlotIndices, [1, 2]);
  assert.deepEqual(four.excludedSlotIndices, [0, 3]);
  assert.deepEqual(four.tensorSplitPcts, [0, 50, 50, 0]);
  assert.match(four.runCommand, /--gpu 1,2 --gpu-mode tensor/);
  const forced = simulateRigRun(rig(4, gpu), qwen4, { ...basalt, forceAllGpus: true });
  assert.equal(forced.parallelismMode, 'pipeline_split');
  assert.equal(forced.tpEligibleForModel, false);
  assert.deepEqual(forced.usedSlotIndices, [0, 1, 2, 3]);
  assert.match(forced.runCommand, /--gpu 0,1,2,3 --gpu-mode split/);
  assert(forced.slotAllocations.every((slot) => slot.allocatedGB > 0));
  assert(four.estimatedTokPerSec >= forced.estimatedTokPerSec);
});

test('imported Basalt NVFP4 follows the same placement rules, while MXFP8 uses a layer split', () => {
  const nvfp4 = resolveModel('custom', basaltSpec('nvfp4'));
  const mxfp8 = resolveModel('custom', basaltSpec('mxfp8'));
  const native = { ...basalt, quantId: 'native' } as const;
  for (const system of [rig(4), rig(4, 'rtx-5060-ti-16')]) {
    const catalog = simulateRigRun(system, qwen4, basalt);
    const imported = simulateRigRun(system, nvfp4, native);
    assert.equal(imported.engineCompatible, true);
    assert.equal(imported.parallelismMode, catalog.parallelismMode);
    assert.deepEqual(imported.usedSlotIndices, catalog.usedSlotIndices);
    assert.equal(imported.totalVramUsedGB, catalog.totalVramUsedGB);
    assert.equal(imported.estimatedTokPerSec, catalog.estimatedTokPerSec);
  }
  const split = simulateRigRun(rig(2), mxfp8, native);
  assert.equal(split.engineCompatible, true);
  assert.equal(split.parallelismMode, 'pipeline_split');
  assert.deepEqual(split.usedSlotIndices, [0, 1]);
});

test('Basalt tensor mode is specific to Qwen4 NVFP4 and two sm_120 devices', () => {
  const forced = { ...basalt, forceAllGpus: true };
  for (const run of [
    simulateRigRun(rig(2), qwen4, { ...forced, quantId: 'mxfp4' }),
    simulateRigRun(rig(2), model('llama-3.1-8b'), forced),
    simulateRigRun(rig(2, 'rtx-4090-24'), qwen4, forced),
    simulateRigRun(rig(4), qwen4, forced),
  ]) {
    assert.notEqual(run.parallelismMode, 'tensor_parallel');
    assert.equal(run.tpEligibleForModel, false);
  }
});

test('serving engines compare valid tensor widths with one resident device and respect explicit spans', () => {
  const server = (n: number): RigSpec => ({ ...rig(n), osEnv: 'linux_headless' });
  const config: RigRunConfig = {
    engineId: 'vllm',
    quantId: 'nvfp4',
    kvPrecisionId: 'fp8',
    contextLength: 8192,
    offloadMode: 'vram_only',
  };
  const small = model('llama-3.1-8b');
  const single = simulateRigRun(server(2), small, config);
  const forced = simulateRigRun(server(2), small, { ...config, forceAllGpus: true });
  assert.equal(single.parallelismMode, 'single_gpu');
  assert.equal(forced.parallelismMode, 'tensor_parallel');
  assert(single.estimatedTokPerSec > forced.estimatedTokPerSec);

  const large = model('llama-3.3-70b');
  assert.equal(simulateRigRun(server(1), large, config).status, 'oom');
  const pair = simulateRigRun(server(3), large, config);
  assert.equal(pair.engineCompatible, true);
  assert.equal(pair.parallelismMode, 'tensor_parallel');
  assert.deepEqual(pair.usedSlotIndices, [1, 2]);
  assert.match(pair.runCommand, /CUDA_VISIBLE_DEVICES=1,2 /);
  assert.match(pair.runCommand, /--tensor-parallel-size 2/);
  const all = simulateRigRun(server(4), large, config);
  assert.equal(all.parallelismMode, 'tensor_parallel');
  assert.deepEqual(all.usedSlotIndices, [0, 1, 2, 3]);
  assert(all.estimatedTokPerSec > pair.estimatedTokPerSec);
});
