// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  calculateVramBreakdown,
  calculatorShareRestriction,
  parseStateFromSearch,
  readCalculatorSetup,
  serializeStateToQuery,
  type CalculatorState,
} from '../llmVramEngine';

const serving = '?model=qwen-3-32b&quant=fp8&ctx=32768&gpu=h100-80&rt=vllm&b=4';

function replay(state: CalculatorState) {
  return parseStateFromSearch(serializeStateToQuery(state));
}

test('Qwen3 32B on H100: a shared 80% cap retains the shortfall and exact vLLM command', () => {
  const state = { ...parseStateFromSearch(serving), gpuMemUtil: 0.8 };
  const before = calculateVramBreakdown(state);
  assert.equal(before.totalVramGB, 65.85);
  assert.equal(before.usableGpuCapacityGB, 64);
  assert.equal(before.status, 'oom');
  assert.match(before.runCommand, /--gpu-memory-utilization 0\.80\b/);
  const restored = replay(state);
  assert.equal(restored.gpuMemUtil, 0.8);
  assert.deepEqual(restored, state);
  assert.deepEqual(calculateVramBreakdown(restored), before);
});

test('legacy serving URLs retain the 90% default, as do malformed or out-of-range caps', () => {
  for (const suffix of [
    '',
    '&util=',
    '&util=NaN',
    '&util=0.8',
    '&util=69',
    '&util=99',
    '&util=80x',
  ]) {
    const original = parseStateFromSearch(serving + suffix);
    assert.equal(original.gpuMemUtil, 0.9);
    const result = calculateVramBreakdown(original);
    assert.equal(result.usableGpuCapacityGB, 72);
    assert.equal(result.status, 'tight');
    assert.match(result.runCommand, /--gpu-memory-utilization 0\.90\b/);
  }
});

test('serving budgets and prefix sharing replay across runtimes, including both slider endpoints', () => {
  for (const runtime of ['vllm', 'sglang', 'trtllm'] as const) {
    for (const gpuMemUtil of [0.7, 0.82, 0.9, 0.98]) {
      const state = {
        ...parseStateFromSearch(serving),
        runtime,
        gpuMemUtil,
        prefixCacheShare: 0.35,
      };
      assert.deepEqual(replay(state), state);
      assert.deepEqual(calculateVramBreakdown(replay(state)), calculateVramBreakdown(state));
    }
  }
});

test('calculator count aliases survive canonicalization and preserve training outcomes', () => {
  const short = '?m=llama-3.1-8b&q=q4_k_m&b=2&n=2&gpu=rtx-3090-24';
  const long = '?model=llama-3.1-8b&quant=q4_k_m&batch=2&gpus=2&gpu=rtx-3090-24';
  for (const mode of ['inference', 'lora', 'qlora', 'full_ft']) {
    const state = parseStateFromSearch(short + '&mode=' + mode);
    assert.deepEqual(state, parseStateFromSearch(long + '&mode=' + mode));
    assert.equal(state.gpuCount, 2);
    assert.equal(state.batchSize, 2);
    assert.deepEqual(calculateVramBreakdown(replay(state)), calculateVramBreakdown(state));
  }
});

test('invalid links name unsupported settings instead of presenting a default device as a result', () => {
  assert.deepEqual(readCalculatorSetup(serving).unavailable, []);
  assert.deepEqual(readCalculatorSetup('?gpu=future-card&gpus=a,b&rt=unknown').unavailable, [
    'hardware',
    'runtime',
    'device count',
  ]);
  assert.deepEqual(readCalculatorSetup('?v=999&model=gone&util=80.5').unavailable, [
    'link version',
    'model',
    'memory cap',
  ]);
  assert.deepEqual(readCalculatorSetup('?gpu=custom&gvram=16').unavailable, ['device bandwidth']);
});

test('a custom architecture retains numeric precision without publishing a name or repository ID', () => {
  const state = parseStateFromSearch(
    '?model=custom&name=private&params=14.006&active=14.006&aratio=0.3125',
  );
  const query = serializeStateToQuery({
    ...state,
    customModel: { ...state.customModel, hfRepoId: 'private/model' },
  });
  assert.doesNotMatch(query, /private/);
  const restored = readCalculatorSetup(query);
  assert.deepEqual(restored.unavailable, []);
  assert.equal(restored.state.customModel.totalParamsB, 14.006);
  assert.equal(restored.state.customModel.attentionLayerRatio, 0.3125);
  assert.equal(
    calculateVramBreakdown(restored.state).totalVramGB,
    calculateVramBreakdown(state).totalVramGB,
  );
});

test('custom names cannot imply a particular device or suppress runtime compatibility advice', () => {
  const state = parseStateFromSearch(
    '?model=custom&name=Qwen4&params=30&active=2&moe=1&rt=strata&gpu=custom&gvram=36&gbw=1008',
  );
  assert.equal(state.customGpu.name, 'Custom device');
  assert.equal(
    calculateVramBreakdown(state).runCommand,
    calculateVramBreakdown(replay(state)).runCommand,
  );
});

test('out-of-range pasted model dimensions cannot be shared as a different architecture', () => {
  for (const patch of [{ layers: 300 }, { hiddenDim: 384 }, { numHeads: 512 }]) {
    const state = parseStateFromSearch('?model=custom&gpu=custom&gvram=128&gbw=600');
    const imported = { ...state, customModel: { ...state.customModel, ...patch } };
    const replay = readCalculatorSetup(serializeStateToQuery(imported));
    assert.ok(replay.unavailable.length > 0);
    assert.ok(calculatorShareRestriction(imported));
    assert.equal(calculatorShareRestriction(state), null);
  }
});

test('a fractional prefix percentage in a saved URL keeps the same cache and verdict', () => {
  for (const pcache of ['29', '28.5', '33.33', '74.99']) {
    const state = parseStateFromSearch(serving + '&pcache=' + pcache);
    const restored = replay(state);
    assert.equal(restored.prefixCacheShare, state.prefixCacheShare);
    assert.deepEqual(calculateVramBreakdown(restored), calculateVramBreakdown(state));
  }
});
