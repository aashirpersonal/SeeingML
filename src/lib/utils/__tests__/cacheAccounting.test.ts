// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  MODEL_PRESETS,
  computeFixedSsmStateGB,
  computeKvCacheGB,
  type ModelPreset,
} from '../llmVramEngine';

// Synthetic GQA. The preset supplies unrelated metadata only.
const gqa: ModelPreset = {
  ...MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!,
  layers: 4,
  attentionType: 'gqa',
  numKvHeads: 2,
  headDim: 64,
};
const split = {
  ...gqa,
  kvGlobalLayers: 1,
  globalKvHeads: 4,
  globalHeadDim: 128,
  kvLocalLayers: 2,
  swaWindow: 512,
};
const GiB = 2 ** 30;
// FP16 keys and values. The fourth layer reuses an existing cache.
const localBytes = 2 * 2 * 64 * 2;
const globalBytes = 2 * 4 * 128 * 2;

test('only the global KV owner grows beyond the local window', () => {
  for (const [length, local] of [
    [511, 511],
    [512, 512],
    [513, 512],
  ] as const) {
    const bytes = length * globalBytes + 2 * local * localBytes;
    assert.equal(computeKvCacheGB(split, length, 1, 'fp16') * GiB, bytes);
    assert.equal(computeKvCacheGB(split, length, 3, 'fp16') * GiB, 3 * bytes);
  }
  assert.equal(computeFixedSsmStateGB(split, 3), 0);
});

test('only the common prefix still present in each sliding window can be shared', () => {
  // Three equal sequences share their first half. At 768 tokens each window
  // contains 128 common positions plus 384 private ones. At 1024 none overlap.
  for (const [length, global, local] of [
    [512, 1024, 1024],
    [768, 1536, 1280],
    [1024, 2048, 1536],
    [2048, 4096, 1536],
  ] as const) {
    const bytes = global * globalBytes + 2 * local * localBytes;
    assert.equal(computeKvCacheGB(split, length, 3, 'fp16', undefined, 0.5) * GiB, bytes);
  }
});

// One global layer in each case. Pooling the two sources leaves two local reusers.
for (const [kind, model, localLayers] of [
  ['ratio-based', { ...gqa, swaWindow: 512, swaLocalRatio: 0.75 }, 3],
  ['pooled', { ...gqa, swaWindow: 512, attentionLayerRatio: 0.5, kvEffectiveLayers: 1 }, 2],
] as const) {
  test(kind + ' attention keeps full private windows after prefix eviction', () => {
    const bytes = (2048 + localLayers * 1536) * localBytes;
    assert.equal(computeKvCacheGB(model, 1024, 3, 'fp16', undefined, 0.5) * GiB, bytes);
    assert.equal(computeFixedSsmStateGB(model, 3, 0.5), 0);
  });
}

test('prefix reuse saves attention KV but each live sequence keeps its own recurrent state', () => {
  const hybrid = { ...gqa, attentionLayerRatio: 0.25 };
  // The inherited 0.002 GiB per recurrent layer per sequence is a policy estimate.
  const stateBytes = Math.round(3 * 0.002 * 3 * GiB);
  assert.equal(Math.round(computeFixedSsmStateGB(hybrid, 3, 0.5) * GiB), stateBytes);
  for (const length of [512, 1024]) {
    const shared = computeKvCacheGB(hybrid, length, 3, 'fp16', undefined, 0.5);
    const independent = computeKvCacheGB(hybrid, length, 3, 'fp16');
    assert.equal(Math.round(shared * GiB), stateBytes + 2 * length * localBytes);
    assert.equal(Math.round(independent * GiB), stateBytes + 3 * length * localBytes);
  }
});

test('Q4_0 and Q8_0 include one FP16 scale per 32 cached elements', () => {
  const blocks = (4 * 2 * 2 * 64) / 32;
  assert.equal(computeKvCacheGB(gqa, 1, 1, 'q4') * GiB, blocks * 18);
  assert.equal(computeKvCacheGB(gqa, 1, 1, 'q8') * GiB, blocks * 34);
});

test('lifting the local window keeps cache ownership and each layer width intact', () => {
  const expected = 1024 * (globalBytes + 2 * localBytes);
  assert.equal(computeKvCacheGB(split, 1024, 1, 'fp16', undefined, 0, true) * GiB, expected);
});

test('share only whole prefix tokens and preserve monotone memory at short contexts', () => {
  for (let length = 1; length < 100; length++) {
    const positions = length * 3 - 2 * Math.floor(length * 0.5);
    assert.equal(
      computeKvCacheGB(gqa, length, 3, 'fp16', undefined, 0.5) * GiB,
      4 * positions * localBytes,
    );
  }
});

test('serving page allowance applies to KV only, with no extra recurrent copy', () => {
  const hybrid = { ...gqa, attentionLayerRatio: 0.25 };
  const expected = 2 * 1024 * localBytes * 1.04 + 3 * 3 * 0.002 * GiB;
  const allocated = computeKvCacheGB(hybrid, 1024, 3, 'fp16', undefined, 0.5, false, false, 1.04);
  assert.equal(Math.round(allocated * GiB), Math.round(expected));
});

test('each whole prefix percentage retains exact token boundaries', () => {
  for (let percent = 0; percent <= 85; percent++) {
    for (const length of [3199, 3200, 3201]) {
      const shared = Math.floor((length * percent) / 100);
      const expected = (3 * length - 2 * shared) * 4 * localBytes;
      assert.equal(
        computeKvCacheGB(gqa, length, 3, 'fp16', undefined, percent / 100) * GiB,
        expected,
        `${percent}% at ${length} tokens`,
      );
    }
  }
});
