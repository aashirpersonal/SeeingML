// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { trialLlamaCudaContext as trial } from '../../inference/llamaCudaFit';
import { planCpuLlama, planSingleLlama } from '../../inference/llamaLayers';
import { llamaTextOutput } from '../../inference/llamaWorkspace';
import { deviceBudget } from '../../inference/residentMemory';
import { MODEL_PRESETS, computeInferenceWeightBuckets, getGpuPreset } from '../llmVramEngine';

const GiB = 2 ** 30;
const full = { contextLength: 8192, deviceBytes: 20480 };
const minimum = { contextLength: 4096, deviceBytes: 4096 };
const fixed = { full, layers: 'fixed' } as const;
const auto = { full, minimum, layers: 'auto', targetBytes: 0 } as const;

test('the initial trial uses the target margin inclusively even for fixed parameters', () => {
  const freeBytes = GiB + full.deviceBytes;
  assert.deepEqual(trial({ ...fixed, freeBytes }), {
    accepted: true,
    selectedContext: 8192,
    canAdjustLayers: false,
  });
  assert.deepEqual(trial({ ...fixed, freeBytes: freeBytes - 1 }), {
    accepted: false,
    selectedContext: 8192,
    canAdjustLayers: false,
  });
  assert.equal(trial({ ...auto, freeBytes: full.deviceBytes }).selectedContext, 8192);
});

test('minimum equality sets the smaller context and passes automatic layers to a separate search', () => {
  assert.deepEqual(trial({ ...auto, freeBytes: 4096 }), {
    accepted: false,
    selectedContext: 4096,
    canAdjustLayers: true,
  });
  assert.deepEqual(trial({ ...auto, layers: 'fixed', freeBytes: 4096 }), {
    accepted: false,
    selectedContext: 4096,
    canAdjustLayers: false,
  });
  assert.deepEqual(trial({ ...auto, freeBytes: 4097 }), {
    accepted: true,
    selectedContext: 4096,
    canAdjustLayers: false,
  });
  assert.equal(trial({ ...auto, freeBytes: 5120 - 1 }).selectedContext, 4096);
  assert.equal(trial({ ...auto, freeBytes: 5120 }).selectedContext, 4352);
  assert.equal(trial({ ...auto, freeBytes: 12288 }).selectedContext, 6144);
});

test('interpolation preserves large integer boundaries and rejects overflow or reversed endpoints', () => {
  const large = { ...auto, full: { contextLength: 4096 + 2 ** 20, deviceBytes: 4096 + 2 ** 38 } };
  assert.equal(
    trial({ ...large, freeBytes: 4096 + 2 ** 37 - 1 }).selectedContext,
    4096 + 2 ** 19 - 256,
  );
  assert.throws(() =>
    trial({ ...large, full: { contextLength: 2 ** 31, deviceBytes: 2 ** 40 }, freeBytes: 2 ** 35 }),
  );
  for (const n of [-1, 1.5, NaN, Infinity, 2 ** 53]) {
    assert.throws(() => trial({ ...auto, freeBytes: n }));
    assert.throws(() => trial({ ...auto, freeBytes: 0, targetBytes: n }));
  }
  assert.throws(() => trial({ ...auto, freeBytes: 0, minimum: full }));
  assert.throws(() =>
    trial({ ...auto, freeBytes: 0, minimum: { ...minimum, deviceBytes: 30000 } }),
  );
});

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
test('one context owns a logit row and two independent ID vectors before cache padding', () => {
  for (const n of [1, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 8192]) {
    const batchTokens = Math.min(n, 2048);
    assert.deepEqual(llamaTextOutput(128256, n), {
      batchTokens,
      hostOutputBytes: 513024,
      hostIdBytes: 513024 + 4 * batchTokens,
    });
  }
});

test('the host budget can stop a CUDA plan inside a KV page', () => {
  const weights = computeInferenceWeightBuckets(model, 'q4_k_m');
  const plan = (bytes: number) =>
    planSingleLlama({
      model,
      weights,
      precision: 'q4',
      hostLayers: 0,
      contextLength: 513,
      hostGiB: bytes / GiB,
      gpu: getGpuPreset('rtx-3090-24'),
      budget: deviceBudget(24, 0.2, 1),
      baseGiB: 0.45,
    })!;
  const exact = plan(353954647);
  const below = plan(353954646);
  assert.equal(exact.host.marginBytes, 0);
  assert.equal(exact.maxContext, 513);
  assert.equal(below.maxContext, 512);
  assert.equal(below.host.marginBytes, -1);
  assert.deepEqual(exact.memory.allocations, below.memory.allocations);
});

test('24 GiB CPU-only FP16 with a 1.5 GiB reserve loses a page when both ID vectors are included', () => {
  const weights = computeInferenceWeightBuckets(model, 'fp16');
  const p = planCpuLlama(model, weights, 'fp16', 57600, 22.5)!;
  assert.equal(p.workspace.hostIdBytes, 521216);
  assert.equal(p.host.marginBytes, -272472);
  assert.equal(p.maxContext, 57344);
});
