// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { autoLlamaSplit, planDenseDevices } from '../../inference/devicePlan';
import { llamaServerContext } from '../../inference/llamaContext';
import { planCpuLlama, planSingleLlama } from '../../inference/llamaLayers';
import { llamaSlotMemory } from '../../inference/llamaSlotMemory';
import { planLlamaWorkspace } from '../../inference/llamaWorkspace';
import { deviceBudget, GIB } from '../../inference/residentMemory';
import { computeInferenceWeightBuckets, getInferenceEngine, MODEL_PRESETS } from '../llmVramEngine';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const gpu = { id: 'rtx-4090-24', vendor: 'nvidia', computeCapability: 'sm_89' };
const request = {
  model,
  gpu,
  weights: computeInferenceWeightBuckets(model, 'q4_k_m'),
  budget: deviceBudget(24, 0, 1),
  hostGiB: 32,
  contextLength: 8192,
  batchSize: 4,
  precision: 'fp16',
  baseGiB: 0.45,
  hostLayers: 0,
} as const;
const split = {
  ...request,
  engine: getInferenceEngine('llamacpp'),
  devices: [0, 1].map((slotIndex) => ({
    slotIndex,
    gpu,
    rawVramGB: 24,
    osReserveGB: 0,
    bandwidthGBs: 1008,
  })),
  prefixShare: 0,
  utilization: 1,
  repairLayerSplit: true,
};

test('four independent 8K slots reserve 4 GiB of KV and four host logit rows', () => {
  const single = planSingleLlama(request)!;
  const pair = planDenseDevices(split)!;
  const cpu = planCpuLlama(model, request.weights, 'fp16', 8192, 32, undefined, 4)!;
  assert.equal(single.memory.allocations.cacheBytes, 4 * GIB);
  assert.equal(pair.cacheBytes, 4 * GIB);
  assert.equal(cpu.host.cacheBytes, 4 * GIB);
  assert.equal(single.allocatedTokens, 8192);
  assert.equal(pair.allocatedTokensPerSequence, 8192);
  for (const w of [single.workspace, pair.workspace!, cpu.workspace]) {
    assert.equal(w.maskBytes, 2 * 8192 * 512);
    assert.equal(w.hostOutputBytes, 4 * 128256 * 4);
    assert.equal(w.hostIdBytes, 4 * (128256 + 2048));
    assert.equal(w.host.graphReservationBytes, null);
    for (const d of w.devices) assert.equal(d.graphReservationBytes, null);
  }
});

test('all server slot counts pad each user independently across a full page', () => {
  for (let slots = 2; slots <= 256; slots++) {
    for (let n = 256; n <= 512; n++) {
      const c = llamaServerContext(n, slots);
      assert.equal(c.totalCells, (n === 256 ? 256 : 512) * slots);
      assert.equal(c.slotLimit, n);
    }
  }
});

test('uneven prompts match independent slot storage with one host table and rotation set', () => {
  for (const precision of ['fp16', 'q8', 'q4'] as const) {
    for (const batchSize of [2, 3, 8, 32]) {
      const contextLength = 257;
      const slot = llamaSlotMemory(
        model,
        {
          frontend: 'server',
          trainingContext: 131072,
          context: contextLength * batchSize,
          perSlotCap: contextLength,
          parallel: batchSize,
          unified: false,
          fit: 'off',
        },
        { indexed: false, cpuLayers: 3, precision },
      )!;
      const params = { precision, batchSize, contextLength, hostLayers: 3 };
      const single = planSingleLlama({ ...request, ...params })!;
      const pair = planDenseDevices({ ...split, ...params })!;
      assert.equal(single.allocatedTokens, 512);
      assert.equal(pair.allocatedTokensPerSequence, 512);
      const deviceCache = slot.device.kvBytes + slot.device.rotationBytes;
      const hostCache = slot.host.kvBytes + slot.host.rotationBytes + slot.hostTableBytes;
      assert.equal(single.memory.allocations.cacheBytes, deviceCache);
      assert.equal(pair.cacheBytes, deviceCache);
      assert.equal(single.host.cacheBytes, hostCache);
      assert.equal(pair.host!.cacheBytes, hostCache);
      for (const w of [single.workspace, pair.workspace!]) {
        assert.equal(w.maskBytes, slot.prefill.maskBytes);
        assert.equal(w.hostOutputBytes, slot.output.hostOutputBytes);
        assert.equal(w.hostIdBytes, slot.output.hostIdBytes);
        for (const d of w.devices)
          assert.equal(d.kvConversionBytes, precision === 'fp16' ? 0 : 512 * batchSize * 4096);
      }
    }
  }
});

test('a projection-only device receives the gathered rows for all slots', () => {
  const shards = [32, 0].map((layerCount) => ({ layerCount, conversionBytesPerCell: 0 }));
  const w = planLlamaWorkspace(model, 257, 0.45, shards, true, null, undefined, 3);
  assert.equal(w.batchTokens, 771);
  assert.equal(w.microbatchTokens, 512);
  assert.equal(w.maskBytes, 2 * 512 * 513);
  assert.equal(w.projectionBytes, 3 * 4 * (4096 + 128256));
  assert.equal(w.devices[1].graphFloorBytes, 3 * 4 * 4 * 4096 + w.projectionBytes);
});

test('single and fixed split limits keep the requested slot count when replayed', () => {
  for (const batchSize of [2, 4, 8]) {
    const single = (n: number) => planSingleLlama({ ...request, batchSize, contextLength: n })!;
    const pair = (n: number) =>
      planDenseDevices({ ...split, repairLayerSplit: false, batchSize, contextLength: n })!;
    for (const run of [single, pair]) {
      const limit = run(8192).maxContext;
      assert.ok(limit > 8192);
      assert.notEqual(run(limit).status, 'oom');
      assert.equal(run(limit + 1).status, 'oom');
    }
    const cpu = (n: number) =>
      planCpuLlama(model, request.weights, 'fp16', n, 32, undefined, batchSize)!;
    const hostLimit = cpu(8192).maxContext;
    assert.notEqual(cpu(hostLimit).host.status, 'oom');
    assert.equal(cpu(hostLimit + 1).host.status, 'oom');
    const automatic = autoLlamaSplit({ ...split, batchSize }, true)!;
    assert.deepEqual(automatic, pair(8192));
  }
  for (const batchSize of [0, -1, 1.5, 257]) {
    assert.equal(planSingleLlama({ ...request, batchSize }), null);
    assert.equal(planDenseDevices({ ...split, batchSize }), null);
    assert.equal(
      planCpuLlama(model, request.weights, 'fp16', 8192, 32, undefined, batchSize),
      null,
    );
  }
});
