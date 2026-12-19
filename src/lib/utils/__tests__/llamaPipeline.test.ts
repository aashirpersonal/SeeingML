// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { planLlamaWorkspace } from '../../inference/llamaWorkspace';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculateVramBreakdown,
  readCalculatorSetup,
} from '../llmVramEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { simulateRigRun } from '../rigPhysicsEngine';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.3-70b')!;
const shards = (...layers: number[]) =>
  layers.map((layerCount) => ({ layerCount, conversionBytesPerCell: 0 }));
const GiB = 2 ** 30;
const MiB = 2 ** 20;

test('a full split protects each distinct input, reuses shared inputs and charges logits once', () => {
  const w = planLlamaWorkspace(model, 20480, 0.45, shards(41, 39));
  const hidden = 16 * MiB;
  const indicesAndMask = 20 * MiB + 512 * (4 + 8 + 8);
  const inputs = indicesAndMask + 2 * hidden + 512 * (4 + 4 + 8) + 4;
  assert.equal(w.schedulerCopies, 4);
  assert.equal(w.hostInputBytes, inputs);
  assert.equal(w.host.graphFloorBytes, 4 * inputs + 2 * hidden);
  assert.equal(w.host.totalBytes, 4 * inputs + 2 * hidden + 513024 + 521216);
  assert.deepEqual(
    w.devices.map((d) => d.graphFloorBytes),
    [494985216, 343973904],
  );
  assert.equal(w.deviceBytes, 494985216 + 343973904 + Math.round(0.9 * GiB));

  const more = planLlamaWorkspace(model, 20480, 0.45, shards(12, 20, 47, 1));
  assert.equal(more.schedulerCopies, 4);
  assert.deepEqual(more.host, w.host);
  assert.equal(more.devices[0].graphFloorBytes, w.devices[0].graphFloorBytes);
  assert.equal(more.devices[1].graphFloorBytes, more.devices[2].graphFloorBytes);
  assert.equal(more.devices[1].graphFloorBytes, w.devices[1].graphFloorBytes - 4 * 4);
  // With a single final block the incoming residual already has a slot.
  assert.equal(more.devices[3].graphFloorBytes, 4 * (indicesAndMask + hidden + 4) + 2 * hidden);
});

test('a dedicated projection receives four gathered rows and no prompt cache or mask', () => {
  for (const context of [256, 257, 8192, 131072]) {
    const w = planLlamaWorkspace(model, context, 0.45, shards(79, 1, 0));
    const last = w.devices[2];
    assert.equal(last.graphFloorBytes, 4 * 8192 * 5 + 4 * 128256);
    assert.equal(last.kvConversionBytes, 0);
    assert.equal(last.runtimeReserveBytes, Math.round(1.35 * GiB) - Math.round(0.9 * GiB));
  }
});

test('partial, CPU, single and serial fallback graphs use one slot', () => {
  const full = shards(41, 39);
  const serial = planLlamaWorkspace(model, 20480, 0.45, full, false);
  const single = planLlamaWorkspace(model, 20480, 0.45, shards(80));
  const mixed = planLlamaWorkspace(model, 20480, 0.45, shards(40, 39));
  const cpu = planLlamaWorkspace(model, 20480, 0.45, []);
  for (const w of [serial, single, mixed, cpu]) assert.equal(w.schedulerCopies, 1);
  assert.equal(serial.host.graphFloorBytes, 84 * MiB + 512 * 32 + 4);
  assert.deepEqual(single.host, serial.host);
  assert.equal(serial.devices[0].graphFloorBytes, 220 * MiB + 20 * 512);
  assert.equal(serial.devices[1].graphFloorBytes, 204 * MiB + 20 * 512);
  assert.equal(mixed.devices[0].graphFloorBytes, serial.devices[1].graphFloorBytes);
  assert.equal(single.devices[0].graphFloorBytes, serial.devices[0].graphFloorBytes);
  assert.equal(cpu.deviceBytes, 0);
});

test('two 3090s agree on the last page, the old cutoff and the first feasible CPU prefix', () => {
  const rig = {
    gpus: [{ gpuId: 'rtx-3090-24' }, { gpuId: 'rtx-3090-24' }],
    hostRamGB: 64,
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    storageTier: 'nvme4',
  } as const;
  for (const [contextLength, margin] of [
    [19456, 12952825],
    [19457, -31087367],
    [19712, -31087367],
    [19713, -75127559],
    [20480, -163207943],
  ]) {
    for (const offloadMode of ['auto', 'vram_only'] as const) {
      const sim = simulateRigRun(rig, model, {
        engineId: 'llamacpp',
        kvPrecisionId: 'fp16',
        quantId: 'q4_k_m',
        batchSize: 1,
        contextLength,
        offloadMode,
        forceAllGpus: true,
        speculativeMode: 'off',
      });
      const partial = margin < 0 && offloadMode === 'auto';
      assert.equal(sim.offloadLayersUsed, partial ? 1 : 0);
      assert.equal(sim.devicePlan?.workspace?.schedulerCopies, partial ? 1 : 4);
      if (!partial) {
        assert.equal(sim.devicePlan?.marginBytes, margin);
        assert.equal(sim.maxSafeContextTokens, 19456);
      }
      assert.equal(sim.status, !partial && margin < 0 ? 'oom' : 'tight');
      const link = buildRigCalculatorLink(sim, rig, model.id);
      assert.ok(link.url);
      const parsed = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
      assert.deepEqual(parsed.unavailable, []);
      const replay = calculateVramBreakdown(parsed.state);
      assert.deepEqual(replay.devicePlan, sim.devicePlan);
      assert.equal(replay.runCommand, sim.runCommand);
      assert.equal(replay.maxSafeContextTokens, sim.maxSafeContextTokens);
    }
  }
});

test('the standard scheduler needs a backend for CPU even with every block on GPU', () => {
  const base = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: model.id,
    gpuId: 'h100-80',
    contextLength: 4096,
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    runtime: 'llamacpp',
  } as const;
  assert.equal(calculateVramBreakdown({ ...base, gpuCount: 15 }).devicePlan?.devices.length, 15);
  for (const gpuCount of [16, 32]) {
    const invalid = calculateVramBreakdown({ ...base, gpuCount });
    assert.match(invalid.unsupportedReason ?? '', /15 GPUs/);
    assert.equal(invalid.devicePlan, null);
    assert.doesNotMatch(invalid.runCommand, /llama-cli/);
    const cpu = calculateVramBreakdown({ ...base, gpuCount, offloadLayers: 80 });
    assert.equal(cpu.unsupportedReason, null);
    assert.match(cpu.runCommand, /--device none/);
  }
});

test('Auto can reduce host RAM by giving the first block to the CPU', () => {
  const long = MODEL_PRESETS.find((m) => m.id === 'k2-horizon-7b')!;
  const rig = {
    gpus: [{ gpuId: 'h100-80' }, { gpuId: 'h100-80' }],
    hostRamGB: 4,
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_7000_9000',
    storageTier: 'nvme4',
  } as const;
  const request = {
    engineId: 'llamacpp',
    kvPrecisionId: 'q4',
    quantId: 'q4_k_m',
    batchSize: 1,
    contextLength: 524288,
    forceAllGpus: true,
    speculativeMode: 'off',
  } as const;
  const fixed = simulateRigRun(rig, long, { ...request, offloadMode: 'vram_only' });
  assert.ok(fixed.devicePlan!.marginBytes > 0);
  assert.equal(fixed.hostMemory?.requiredBytes, 2664574992 + 4 * (long.vocabSize + 2048));
  assert.equal(fixed.hostMemory?.status, 'oom');
  assert.equal(fixed.offloadLayersUsed, 0);
  for (const offloadMode of ['auto', 'layer_offload'] as const) {
    const active = simulateRigRun(rig, long, { ...request, offloadMode });
    assert.equal(active.status, 'fit');
    assert.equal(active.offloadLayersUsed, 1);
    assert.equal(active.devicePlan?.workspace?.schedulerCopies, 1);
    assert.equal(active.hostMemory?.requiredBytes, 1784343528 + 4 * (long.vocabSize + 2048));
    assert.equal(active.maxSafeContextTokens, request.contextLength);
    const ample = simulateRigRun({ ...rig, hostRamGB: 8 }, long, { ...request, offloadMode });
    assert.equal(ample.offloadLayersUsed, 0);
    assert.equal(ample.devicePlan?.workspace?.schedulerCopies, 4);
  }
});

test('the local llama.cpp backend cap also applies outside the fixed graph path', () => {
  const base = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: model.id,
    gpuId: 'h100-80',
    contextLength: 4096,
    gpuCount: 16,
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    runtime: 'llamacpp',
  } as const;
  for (const setup of [
    { ...base, batchSize: 2 },
    { ...base, modelId: 'k2-horizon-3.7b' },
  ]) {
    const invalid = calculateVramBreakdown(setup);
    assert.match(invalid.unsupportedReason ?? '', /15 GPUs/);
    assert.doesNotMatch(invalid.runCommand, /llama-cli/);
  }
  const serving = calculateVramBreakdown({ ...base, runtime: 'vllm', quantId: 'fp16' });
  assert.equal(serving.unsupportedReason, null);
  assert.equal(serving.devicePlan?.kind, 'tensor');
});
