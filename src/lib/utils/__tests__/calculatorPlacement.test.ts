// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveCalculatorChoice as update } from '../calculatorChoices';
import { calculatorPlacement } from '../calculatorPlacement';
import {
  calculateVramBreakdown as estimate,
  DEFAULT_CALCULATOR_STATE as base,
  type CalculatorState,
} from '../llmVramEngine';

const streaming = update(base, {
  modelId: 'hypernova-60b',
  runtime: 'strata',
  quantId: 'q4_k_m',
  hostRamGB: 16,
});

function placement(state: CalculatorState) {
  return calculatorPlacement(state, estimate(state));
}

test('the full expert pool backs the GPU cache and the first verified RAM size stops spill', () => {
  // 31.74 GiB is below the nominal 32 GiB size but exceeds its usable capacity.
  for (const [hostRamGB, ramGiB, spillGiB, recommendedRamGiB] of [
    [16, 13.5, 18.24, 64],
    [32, 27.2, 4.54, 64],
    [64, 31.74, 0, null],
  ] as const) {
    const state = update(streaming, { hostRamGB });
    const current = estimate(state);
    assert.ok(current.hotExpertCacheGB > 0);
    assert.deepEqual(calculatorPlacement(state, current), {
      ramGiB,
      spillGiB,
      ssdGiB: spillGiB,
      tableGiB: 0,
      hostPoolGiB: 31.74,
      unknownRam: false,
      recommendedRamGiB,
    });
  }
  const lru = update(streaming, { runtime: 'llamacpp', llamaMoeCache: true });
  assert.deepEqual(placement(lru), placement(streaming));
});

test('auto RAM reports demand for streaming and ordinary host allocations without predicting spill', () => {
  const auto = placement(update(streaming, { hostRamGB: 0 }));
  assert.equal(auto.unknownRam, true);
  assert.equal(auto.ramGiB, 31.74);
  assert.equal(auto.ssdGiB, 0);
  assert.equal(auto.recommendedRamGiB, null);
  const split = update(base, { offloadLayers: 8, hostRamGB: 0 });
  assert.equal(placement(split).unknownRam, true);
  const known = placement(update(split, { hostRamGB: 16 }));
  assert.equal(known.unknownRam, false);
  assert.equal(known.ramGiB, 4.87);
  assert.equal(known.recommendedRamGiB, null);
});

test('mapped lookup tables contribute to SSD space independently of expert spill', () => {
  const sparse = update(streaming, { modelId: 'qwen-3.8-flash-next' });
  const current = placement(sparse);
  assert.equal(current.spillGiB, 54.71);
  assert.equal(current.tableGiB, 28.91);
  assert.equal(current.ssdGiB, 83.62);
  assert.equal(current.recommendedRamGiB, 96);
  const next = placement(update(sparse, { hostRamGB: current.recommendedRamGiB }));
  assert.equal(next.spillGiB, 0);
  assert.equal(next.ramGiB, 81.6);
  assert.equal(next.ssdGiB, 15.51);
  assert.equal(next.recommendedRamGiB, null);
});

test('CPU and unified devices use one primary RAM pool and can still map a table to SSD', () => {
  for (const gpuId of ['cpu-ram-32', 'mac-mini-m4-24']) {
    const state = update(base, { gpuId });
    assert.equal(placement(state).hostPoolGiB, 0);
    assert.equal(placement(state).ramGiB, 0);
    assert.equal(placement(state).unknownRam, false);
    const selected = update(state, {
      modelId: 'qwen-4-35b-a3b',
      offloadTables: true,
      quantId: 'iq2_s',
      kvPrecisionId: 'q4',
    });
    assert.equal(selected.offloadTables, true);
    const mapped = placement(update(selected, { storageType: 'nvme3' }));
    assert.equal(update(selected, { runtime: 'ollama' }).offloadTables, false);
    assert.equal(mapped.tableGiB, 6.92);
    assert.equal(mapped.ssdGiB, 6.92);
    assert.equal(mapped.recommendedRamGiB, null);
  }
});

test('no RAM suggestion when GPU memory or the largest offered RAM size is insufficient', () => {
  const oom = { ...streaming, batchSize: 32, contextLength: 131072 };
  assert.equal(estimate(oom).status, 'oom');
  assert.ok(placement(oom).spillGiB > 0);
  assert.equal(placement(oom).recommendedRamGiB, null);
  const large = update(streaming, { modelId: 'deepseek-v4-pro', hostRamGB: 256 });
  assert.ok(placement(large).hostPoolGiB > 512);
  assert.equal(placement(large).recommendedRamGiB, null);
});
