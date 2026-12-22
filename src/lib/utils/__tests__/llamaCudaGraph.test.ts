// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { planLlamaWorkspace } from '../../inference/llamaWorkspace';
import { simulateRigRun } from '../rigPhysicsEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  buildContextCliffSeries,
  calculateVramBreakdown,
} from '../llmVramEngine';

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
  // Moving one repeating block keeps both reservations, but the output
  // device now sets the margin. With 40 blocks and the projection it
  // holds half of all weights because both embedding tables are equal.
  assert.deepEqual(p.devices.map((d) => d.layerCount), [40, 40]);
  const outputWeights = 70_550_000_000 * 485 / 800 / 2;
  const cache = 40 * 19712 * 2 * 8 * 128 * 2;
  const available = 24 * 2 ** 30 - Math.round(0.15 * 2 ** 30);
  const runtime = Math.round(0.9 * 2 ** 30) - Math.round(0.45 * 2 ** 30);
  assert.equal(p.marginBytes, available - outputWeights - cache - runtime - 374383104);
  assert.equal(p.marginBytes, 136092747);
  assert.equal(p.status, 'tight');
});

test('only supported CUDA placements receive a reservation estimate', () => {
  for (const overrides of [
    { gpuId: 'tesla-v100-32' },
    { gpuId: 'rx-7900-xtx-24' },
    { modelId: 'qwen-3-32b' },
    { modelId: 'llama-3.2-3b' },
    { offloadLayers: 1, gpuId: 'tesla-v100-32' },
  ]) {
    const x = calculateVramBreakdown({ ...base, ...overrides }).singleLlama!;
    assert.equal(x.workspace.devices[0].graphReservationBytes, null);
    assert.equal(x.workspace.host.graphReservationBytes, null);
  }
  const short = calculateVramBreakdown({ ...base, contextLength: 511 }).singleLlama!;
  assert.equal(short.workspace.host.graphReservationBytes, 34030624);
  assert.equal(short.workspace.devices[0].graphReservationBytes, null);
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

test('Fixed offload prices the CPU prefix and serial CUDA graph separately', () => {
  const single = calculateVramBreakdown({
    ...base,
    contextLength: 78081,
    offloadLayers: 1,
  }).singleLlama!;
  assert.equal(single.minimumHostLayers, 1);
  assert.equal(single.workspace.host.graphReservationBytes, 210257952);
  assert.equal(single.workspace.host.executionBytes, 8372288);
  assert.equal(single.workspace.host.totalBytes, 210257952 + 4 * (2 * 128256 + 2048) + 8372288);
  assert.equal(single.workspace.devices[0].graphReservationBytes, 451459200);
  const dual = calculateVramBreakdown({
    ...base,
    gpuId: 'rtx-3090-24',
    gpuCount: 2,
    gpuReservesGiB: [0.2, 0.15],
    contextLength: 19457,
    modelId: 'llama-3.3-70b',
    kvPrecisionId: 'fp16',
    offloadLayers: 1,
  }).devicePlan!.workspace!;
  assert.equal(dual.schedulerCopies, 1);
  assert.equal(dual.host.graphReservationBytes, 280250400);
  assert.deepEqual(
    dual.devices.map((d) => d.graphReservationBytes),
    [246687744, 246687872],
  );
  const cpu = calculateVramBreakdown({ ...base, offloadLayers: 32 }).singleLlama!;
  assert.equal(cpu.workspace.host.graphReservationBytes, 210520096);
  assert.deepEqual(cpu.workspace.devices, []);
});

const model = calculateVramBreakdown(base).resolvedModel;
const shard = (layerCount: number, conversionBytesPerCell = 4096) => ({
  layerCount,
  conversionBytesPerCell,
  cuda: { normScratch: true },
});

test('the last transformer gathers before its FFN even with a dedicated head', () => {
  for (const [a, b, first, second] of [
    [1, 0, 67119232, 529408],
    [1, 1, 113246208, 62924928],
    [1, 2, 113246208, 146811008],
    [2, 1, 146810880, 62924928],
    [3, 2, 146810880, 146811008],
  ]) {
    const w = planLlamaWorkspace(model, 32768, 0.45, [shard(a, 0), shard(b, 0)]);
    assert.equal(w.host.graphReservationBytes, 163596320);
    assert.deepEqual(
      w.devices.map((d) => d.graphReservationBytes),
      [first, second],
    );
  }
  const dedicated = planLlamaWorkspace(model, 32768, 0.45, [shard(32), shard(0)]);
  assert.equal(dedicated.host.graphReservationBytes, 218177664);
  assert.deepEqual(
    dedicated.devices.map((d) => d.graphReservationBytes),
    [427876864, 594944],
  );
  assert.equal(dedicated.devices[1].kvConversionBytes, 0);
});

test('short CUDA shards distinguish a rotation that fits the freed hidden tensor from the next page', () => {
  for (const [a, b, first, second, nextFirst, nextSecond] of [
    [1, 31, 222392320, 155267584, 231792640, 156316160],
    [30, 2, 230780928, 146878976, 231829504, 156279296],
    [29, 3, 230780928, 155267584, 231829504, 156279296],
    [31, 1, 230780928, 67187200, 231829504, 86061568],
    [1, 1, 113246208, 52439168, 113246208, 53749888],
    [2, 2, 115353600, 115353728, 115615744, 115615872],
    [3, 3, 115353600, 115353728, 124004352, 115615872],
  ]) {
    const at = (n: number) =>
      planLlamaWorkspace(model, n, 0.45, [shard(a), shard(b)]).devices.map(
        (d) => d.graphReservationBytes,
      );
    assert.deepEqual(at(2048), [first, second]);
    assert.deepEqual(at(2049), [nextFirst, nextSecond]);
  }
});

test('the entire placement must match the replay including the head device', () => {
  const short = planLlamaWorkspace(model, 511, 0.45, [shard(1), shard(0)]);
  assert.equal(short.host.graphReservationBytes, 130311200);
  assert.ok(short.devices.every((d) => d.graphReservationBytes === null));
  for (const w of [
    planLlamaWorkspace(model, 8192, 0.45, [shard(32), { ...shard(0), cuda: null }]),
    planLlamaWorkspace(model, 8192, 0.45, [shard(1), shard(31)], false),
    planLlamaWorkspace(model, 8192, 0.45, [shard(1), shard(1), shard(1)]),
  ]) {
    assert.equal(w.host.graphReservationBytes, null);
    assert.ok(w.devices.every((d) => d.graphReservationBytes === null));
  }
});

test('context samples retain the CUDA profile from short and partial plans', () => {
  for (const gpuCount of [1, 2])
    for (const offloadLayers of [0, 1, 30, 31]) {
      const state = { ...base, gpuCount, offloadLayers, contextLength: 256 };
      const points = buildContextCliffSeries(state, calculateVramBreakdown(state)).points;
      for (const { contextTokens, activeTotalGB } of points) {
        const x = calculateVramBreakdown({ ...state, contextLength: contextTokens });
        const bytes = x.devicePlan?.requiredBytes ?? x.residentMemory!.requiredBytes;
        assert.equal(activeTotalGB, Number((bytes / 2 ** 30).toFixed(2)));
      }
    }
});

test('custom Lab hardware cannot lose its partial CUDA graph through a generic link', () => {
  const rig = {
    gpus: [{ gpuId: 'rtx-4060-8', customBandwidthGBs: 300 }],
    hostRamGB: 64,
    cpuFamilyId: 'ryzen_7000_9000',
    osEnv: 'linux_headless',
    storageTier: 'nvme4',
  } as const;
  const preset = MODEL_PRESETS.find((m) => m.id === base.modelId)!;
  for (const [quantId, contextLength] of [
    ['q4_k_m', 32768],
    ['fp16', 256],
    ['fp16', 53760],
  ] as const) {
    const sim = simulateRigRun(rig, preset, {
      engineId: 'llamacpp',
      batchSize: 1,
      kvPrecisionId: 'fp16',
      quantId,
      contextLength,
      offloadMode: 'auto',
      speculativeMode: 'off',
    });
    assert.ok(sim.offloadLayersUsed > 0 && sim.offloadLayersUsed < 32);
    assert.equal(
      sim.singleLlama!.workspace.devices[0].graphReservationBytes !== null,
      contextLength >= 512,
    );
    const link = buildRigCalculatorLink(sim, rig, preset.id);
    assert.equal(link.url, null);
    assert.match(link.differences.join(' '), /CUDA graph reservation/);
  }
});
