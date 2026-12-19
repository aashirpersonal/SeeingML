// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { simulateRigRun } from '../rigPhysicsEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { DEFAULT_CALCULATOR_STATE, MODEL_PRESETS, calculateVramBreakdown } from '../llmVramEngine';

// Frozen ggml scheduler + allocator outputs. Host-backed devices with
// CUDA allocation callbacks. These are graph reservations, not peak VRAM.
const base = {
  ...DEFAULT_CALCULATOR_STATE,
  runtime: 'llamacpp',
  modelId: 'llama-3.1-8b',
  quantId: 'q4_k_m',
  gpuId: 'rtx-4060-8',
  contextLength: 78592,
  kvPrecisionId: 'q4',
  gpuReserveGiB: 0.2,
} as const;

test('single CUDA graph distinguishes simultaneous bytes, reservation and runtime', () => {
  const p = calculateVramBreakdown(base).singleLlama!;
  const d = p.workspace.devices[0];
  assert.equal(d.graphFloorBytes, 435945472);
  assert.equal(d.graphReservationBytes, 461125760);
  assert.equal(d.graphEstimateBytes, 461125760);
  assert.equal(d.totalBytes, 461125760 + d.runtimeReserveBytes);
  assert.equal(p.memory.marginBytes, -18662483);
  assert.equal(p.memory.status, 'oom');
  const plain = calculateVramBreakdown({ ...base, quantId: 'fp16' }).singleLlama!;
  assert.equal(plain.workspace.devices[0].graphReservationBytes, 452737152);
});

test('pipeline high-water includes protected copies and the final aligned selector', () => {
  const p = calculateVramBreakdown({
    ...base,
    modelId: 'llama-3.3-70b',
    kvPrecisionId: 'fp16',
    gpuId: 'rtx-3090-24',
    gpuCount: 2,
    gpuReservesGiB: [0.2, 0.15],
    contextLength: 19712,
  }).devicePlan!;
  assert.deepEqual(
    p.workspace!.devices.map((d) => d.graphReservationBytes),
    [525393920, 374383104],
  );
  assert.equal(p.marginBytes, -31087367);
  assert.equal(p.status, 'oom');
});

test('only supported full CUDA placements receive a reservation estimate', () => {
  for (const overrides of [
    { gpuId: 'tesla-v100-32' },
    { gpuId: 'rx-7900-xtx-24' },
    { modelId: 'qwen-3-32b' },
    { modelId: 'llama-3.2-3b' },
    { offloadLayers: 1 },
    { contextLength: 511 },
  ]) {
    const x = calculateVramBreakdown({ ...base, ...overrides }).singleLlama!;
    assert.equal(x.workspace.devices[0].graphReservationBytes, null);
  }
  const three = calculateVramBreakdown({ ...base, gpuCount: 3 }).devicePlan!;
  assert.deepEqual(
    three.workspace!.devices.map((d) => d.graphReservationBytes),
    [null, null, null],
  );
});

test('CUDA workspace remains monotone across the microbatch and attention crossovers', () => {
  for (const gpuCount of [1, 2]) {
    const previous = [0, 0];
    for (const n of [256, 510, 511, 512, 513, 4096, 15360, 15361, 16128, 16384, 16385, 65536]) {
      const x = calculateVramBreakdown({ ...base, gpuCount, contextLength: n });
      const work = (x.singleLlama ?? x.devicePlan)!.workspace!;
      assert.equal(work.devices.length, gpuCount);
      for (const [i, device] of work.devices.entries()) {
        assert.equal(device.graphReservationBytes !== null, n >= 512);
        assert.ok(device.graphEstimateBytes >= device.graphFloorBytes);
        assert.ok(device.graphEstimateBytes >= (device.graphReservationBytes ?? 0));
        assert.ok(device.totalBytes >= previous[i]);
        previous[i] = device.totalBytes;
      }
    }
  }
});

test('a custom GPU share cannot discard a CUDA graph reservation with FP16 KV', () => {
  const model = MODEL_PRESETS.find((m) => m.id === base.modelId)!;
  const rig = {
    gpus: [{ gpuId: 'h200-141', customVramGB: 26, customBandwidthGBs: 300 }],
    hostRamGB: 64,
    cpuFamilyId: 'ryzen_7000_9000',
    osEnv: 'linux_headless',
    storageTier: 'nvme4',
  } as const;
  // Deliberately extended context. The generic device would have 8,600,277 bytes free.
  const run = (contextLength: number) =>
    simulateRigRun(rig, model, {
      engineId: 'llamacpp',
      batchSize: 1,
      kvPrecisionId: 'fp16',
      quantId: 'q4_k_m',
      contextLength,
      offloadMode: 'vram_only',
      speculativeMode: 'off',
    });
  const short = run(256);
  assert.equal(short.singleLlama?.workspace.devices[0].graphReservationBytes, null);
  assert.equal(short.singleLlama?.maxContext, 170496);
  assert.equal(buildRigCalculatorLink(short, rig, model.id).url, null);
  const sim = run(170752);
  assert.equal(sim.singleLlama?.memory.marginBytes, -7652435);
  assert.equal(sim.status, 'oom');
  const share = buildRigCalculatorLink(sim, rig, model.id);
  assert.equal(share.url, null);
  assert.match(share.differences.join(' '), /CUDA graph reservation/);
});
