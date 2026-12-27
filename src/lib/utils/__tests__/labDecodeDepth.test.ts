// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { calculateVramBreakdown, DEFAULT_CALCULATOR_STATE, MODEL_PRESETS } from '../llmVramEngine';
import { DEFAULT_LAB_SETUP, parseLabQuery, serializeLabQuery } from '../rigLabQuery';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { simulateRigRun, type RigRunConfig, type RigSpec } from '../rigPhysicsEngine';

const card = (gpuId: string): RigSpec => ({
  cpuFamilyId: 'ryzen_7000_9000', storageTier: 'nvme4', hostRamGB: 96,
  osEnv: 'linux_headless', gpus: [{ gpuId }],
});
const rig = card('rtx-4090-24');
const cpu: RigSpec = { ...rig, gpus: [] };
const model = (id: string) => MODEL_PRESETS.find(m => m.id === id)!;
const run = (id: string, promptTokens: number, hardware = rig, options: Partial<RigRunConfig> = {}) =>
  simulateRigRun(hardware, model(id), {
    engineId: 'llamacpp', contextLength: 32768, quantId: 'q4_k_m', kvPrecisionId: 'fp16',
    speculativeMode: 'off', promptTokens, ...options,
  });

test('occupied KV drives decode on GPU, CPU, hybrid and sliding-window models', () => {
  for (const [id, hardware] of [
    ['llama-3.1-8b', rig], ['llama-3.1-8b', cpu], ['qwen-3.6-27b', rig],
    ['gemma-4-26b-a4b', rig], ['llama-3.3-70b', rig],
  ] as const) {
    const a = run(id, 128, hardware);
    const b = run(id, 32768, hardware);
    assert.ok(a.engineCompatible && b.engineCompatible, id + ' ' + a.unsupportedReason);
    assert.notEqual(b.status, 'oom', id);
    assert.equal(a.status, b.status);
    assert.equal(a.kvCacheGB, b.kvCacheGB);
    assert.equal(a.totalVramUsedGB, b.totalVramUsedGB);
    assert.equal(a.requiredHostRamGB, b.requiredHostRamGB);
    assert.equal(a.maxSafeContextTokens, b.maxSafeContextTokens);
    assert.deepEqual(a.usedSlotIndices, b.usedSlotIndices);
    assert.ok(a.estimatedTokPerSec > b.estimatedTokPerSec, id);
    assert.ok(a.ttftSeconds < b.ttftSeconds, id);
    if (hardware === cpu || a.resolvedOffloadMode === 'layer_offload')
      assert.ok(b.latencyWaterfall.cpuRamMs > a.latencyWaterfall.cpuRamMs, id);
  }
});

test('the window still constrains placement and does not introduce a 24K speed step', () => {
  const speed = (contextLength: number, promptTokens: number) =>
    run('llama-3.1-8b', promptTokens, rig, { contextLength, offloadMode: 'vram_only' });
  const small = speed(4096, 512);
  const large = speed(65536, 512);
  assert.ok(small.kvCacheGB < large.kvCacheGB);
  assert.equal(small.estimatedTokPerSec, large.estimatedTokPerSec);
  assert.equal(speed(24575, 512).estimatedTokPerSec, speed(24576, 512).estimatedTokPerSec);
  assert.equal(speed(24576, 65536).estimatedTokPerSec, speed(24576, 24576).estimatedTokPerSec);
  assert.equal(speed(131072, 128).status, 'tight');
  assert.equal(run('llama-3.1-8b', 128, rig, {
    contextLength: 131072, quantId: 'fp16', offloadMode: 'vram_only',
  }).status, 'oom');
  const calc = (contextLength: number) => calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE, modelId: 'llama-3.1-8b', gpuId: 'rtx-4090-24',
    quantId: 'q4_k_m', kvPrecisionId: 'fp16', runtime: 'llamacpp', contextLength,
  }).estimatedTokPerSec!;
  assert.ok(Math.abs(calc(24575) - calc(24576)) < 0.2);
  assert.ok(Math.abs(speed(32768, 24575).estimatedTokPerSec - speed(32768, 24576).estimatedTokPerSec) < 0.2);
});

test('streamed cache incurs no cold reads until tokens leave the resident window', () => {
  const stream = (depth: number) => run('qwen-4-35b-a3b', depth, card('rtx-5060-ti-16'), {
    engineId: 'strata', contextLength: 131072, kvStreaming: true,
    offloadTables: true, kvPrecisionId: 'q4', offloadMode: 'moe_cache',
  });
  const a = stream(2048);
  const b = stream(65536);
  assert.ok(a.engineCompatible && a.status !== 'oom', a.unsupportedReason ?? a.status);
  assert.ok(b.ramStreamedKvGB > 0);
  assert.equal(a.ramStreamedKvGB, b.ramStreamedKvGB);
  assert.equal(a.totalVramUsedGB, b.totalVramUsedGB);
  assert.ok(b.latencyWaterfall.pcieDmaMs > a.latencyWaterfall.pcieDmaMs);
  assert.ok(b.estimatedTokPerSec < a.estimatedTokPerSec);
});

test('Vulkan follows llama.cpp through links, eligibility, timing and launch args only', () => {
  const amd = card('rx-7900-xtx-24');
  const vulkan: RigSpec = { ...amd, llamaBackend: 'vulkan' };
  const q = new URLSearchParams(serializeLabQuery({
    ...DEFAULT_LAB_SETUP, rig: vulkan, setupComplete: true, activePresetId: null,
    targetContext: 524288, promptTokens: 262144,
  }));
  const parsed = parseLabQuery(q);
  assert.equal(parsed.rig.llamaBackend, 'vulkan');
  assert.equal(parsed.promptTokens, 262144);
  q.set('llamaBackend', 'invalid');
  assert.throws(() => parseLabQuery(q), /backend/);
  const opts = { quantId: 'mxfp4', contextLength: 4096 } as const;
  const native = run('gpt-oss-20b', 128, amd, opts);
  const vk = run('gpt-oss-20b', 128, vulkan, opts);
  assert.equal(native.topology.backendMode, 'rocm');
  assert.equal(vk.topology.backendMode, 'vulkan');
  assert.ok(vk.engineCompatible && vk.status !== 'oom');
  assert.equal(vk.totalVramUsedGB, native.totalVramUsedGB);
  assert.notEqual(vk.estimatedTokPerSec, native.estimatedTokPerSec);
  assert.match(vk.runCommand, /--device Vulkan0/);
  assert.doesNotMatch(vk.runCommand, /ROCR_VISIBLE|CUDA_VISIBLE|--device CUDA/);
  assert.match(buildRigCalculatorLink(vk, vulkan, vk.model.id).differences.join(' '), /Vulkan/);
  const other = { engineId: 'ollama' } as const;
  assert.equal(run('llama-3.1-8b', 128, amd, other).estimatedTokPerSec,
    run('llama-3.1-8b', 128, vulkan, other).estimatedTokPerSec);
  const nv = { ...card('rtx-5090-32'), llamaBackend: 'vulkan' } as const;
  const blocked = run('qwen-3.6-27b', 128, nv, { quantId: 'nvfp4' });
  assert.equal(blocked.engineCompatible, false);
  assert.match(blocked.unsupportedReason!, /CUDA/);
});
