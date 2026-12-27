// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DEFAULT_CALCULATOR_STATE,
  buildContextCliffSeries,
  buildSpecCardViewModel,
  calculateVramBreakdown,
  evaluateHardwareMatrix,
  parseStateFromSearch,
  serializeStateToQuery,
  type CalculatorState,
} from '../llmVramEngine';

function stateWith(patch: Partial<CalculatorState>): CalculatorState {
  return { ...DEFAULT_CALCULATOR_STATE, ...patch };
}

interface GoldenCase {
  readonly id: string;
  readonly state: CalculatorState;
  readonly expected: {
    readonly status: 'fit' | 'tight' | 'oom';
    readonly totalVramGB: number;
    readonly usable: number;
    readonly gpuW: number;
    readonly kv?: number;
    readonly rt: number;
    readonly toks?: number | null;
    readonly maxCtx: number;
    readonly ramOff?: number;
    readonly ssdTab?: number;
    readonly hit?: number;
    readonly trainM?: number;
  };
}

// 17 golden regression snapshots captured from unmodified llmVramEngine.ts before Phase 0 edits.
const GOLDEN_CASES: readonly GoldenCase[] = [
  {
    id: 'llama31-8b-fp16-4090',
    state: stateWith({
      modelId: 'llama-3.1-8b',
      quantId: 'fp16',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      gpuId: 'rtx-4090-24',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 16.69,
      usable: 24,
      gpuW: 13.98,
      ramOff: 1.0,
      kv: 2,
      rt: 0.71,
      toks: 41.9,
      maxCtx: 76032,
    },
  },
  {
    id: 'llama31-8b-q4-4060',
    state: stateWith({
      modelId: 'llama-3.1-8b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      contextLength: 8192,
      gpuId: 'rtx-4060-8',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 5.95,
      usable: 8,
      gpuW: 4.24,
      ramOff: 0.31,
      kv: 1,
      rt: 0.71,
      toks: 34.4,
      maxCtx: 24832,
    },
  },
  {
    id: 'llama33-70b-q4-2x4090',
    state: stateWith({
      modelId: 'llama-3.3-70b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      gpuId: 'rtx-4090-24',
      gpuCount: 2,
    }),
    expected: {
      status: 'tight',
      // Full layer split includes the host embedding and four scheduler slots.
      totalVramGB: 45.95,
      usable: 48,
      gpuW: 39.24,
      ramOff: 0.81,
      kv: 5,
      rt: 1.71,
      toks: 16,
      maxCtx: 20736,
    },
  },
  {
    id: 'deepseek-r1-fp8-8xh100',
    state: stateWith({
      modelId: 'deepseek-r1-671b',
      quantId: 'fp8',
      runtime: 'vllm',
      contextLength: 32768,
      gpuId: 'h100-80',
      gpuCount: 8,
    }),
    expected: {
      status: 'oom',
      // All eight executors reserve their own vLLM base allocation.
      totalVramGB: 636.55,
      usable: 576,
      gpuW: 626.64,
      kv: 2.23,
      rt: 7.67,
      toks: 143.5,
      maxCtx: 0,
    },
  },
  {
    id: 'deepseek-v41-native-4xh200-ot',
    state: stateWith({
      modelId: 'deepseek-v4.1-flash',
      quantId: 'native',
      contextLength: 65536,
      gpuId: 'h200-141',
      gpuCount: 4,
      offloadTables: true,
    }),
    expected: {
      status: 'fit',
      totalVramGB: 294.52,
      usable: 564,
      gpuW: 292.24,
      kv: 0.0558,
      rt: 2.22,
      toks: null, // Native mixed checkpoint has no matching llama.cpp command.
      maxCtx: 1048576,
      ramOff: 183.1,
    },
  },
  {
    id: 'qwen4-35b-q4-5090-ot',
    state: stateWith({
      modelId: 'qwen-4-35b-a3b',
      quantId: 'q4_k_m',
      contextLength: 32768,
      gpuId: 'rtx-5090-32',
      offloadTables: true,
    }),
    expected: {
      status: 'fit',
      totalVramGB: 22.01,
      usable: 32,
      gpuW: 20.51,
      kv: 0.69,
      rt: 0.81,
      toks: 255,
      maxCtx: 548393,
      ramOff: 11.57,
    },
  },
  {
    id: 'qfn-180b-q4-4090-strata',
    state: stateWith({
      modelId: 'qwen-3.8-flash-next',
      quantId: 'q4_k_m',
      runtime: 'strata',
      contextLength: 32768,
      gpuId: 'rtx-4090-24',
      hostRamGB: 128,
    }),
    expected: {
      status: 'fit',
      totalVramGB: 23,
      usable: 24,
      gpuW: 21.28,
      kv: 0.83,
      rt: 0.88,
      toks: 80.6,
      maxCtx: 262144,
      ramOff: 80.35,
      hit: 0.734,
    },
  },
  {
    id: 'qfn-180b-iq2s-4060-lru',
    state: stateWith({
      modelId: 'qwen-3.8-flash-next',
      quantId: 'iq2_s',
      runtime: 'llamacpp',
      llamaMoeCache: true,
      contextLength: 16384,
      gpuId: 'rtx-4060-8',
      hostRamGB: 96,
    }),
    expected: {
      status: 'tight',
      totalVramGB: 7.36,
      usable: 8,
      gpuW: 6.02,
      kv: 0.45,
      rt: 0.88,
      toks: 14.8,
      maxCtx: 18655,
      ramOff: 56.52,
      hit: 0.475,
    },
  },
  {
    id: 'gemma4-e4b-q4-cpu16-ssd',
    state: stateWith({
      modelId: 'gemma-4-e4b',
      quantId: 'q4_k_m',
      contextLength: 16384,
      gpuId: 'cpu-ram-16',
      offloadTables: true,
    }),
    expected: {
      status: 'fit',
      totalVramGB: 3.83,
      usable: 12,
      gpuW: 2.92,
      kv: 0.27,
      rt: 0.64,
      toks: 12.2,
      maxCtx: 131072,
      ssdTab: 2.17,
    },
  },
  {
    id: 'gemma4-26b-q4-m4max64',
    state: stateWith({
      modelId: 'gemma-4-26b-a4b',
      quantId: 'q4_k_m',
      contextLength: 32768,
      gpuId: 'm4-max-64',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 15.69,
      usable: 48,
      gpuW: 14.23,
      kv: 0.82,
      rt: 0.65,
      toks: 62.9,
      maxCtx: 262144,
    },
  },
  {
    id: 'gpt-oss-120b-mxfp4-dgxspark',
    state: stateWith({
      modelId: 'gpt-oss-120b',
      quantId: 'mxfp4',
      contextLength: 32768,
      gpuId: 'dgx-spark-128',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 61.3,
      usable: 108.8,
      gpuW: 59.47,
      kv: 1.13,
      rt: 0.69,
      toks: 37.6, // llama.cpp uses the GPT-OSS MXFP4 GGUF on this CUDA device.
      maxCtx: 131072,
    },
  },
  {
    id: 'llama4-scout-q4-m4max128',
    state: stateWith({
      modelId: 'llama-4-scout-109b',
      quantId: 'q4_k_m',
      contextLength: 65536,
      gpuId: 'm4-max-128',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 66.5,
      usable: 96,
      gpuW: 61.54,
      kv: 4.13,
      rt: 0.83,
      toks: 19.3,
      maxCtx: 709930,
    },
  },
  {
    id: 'qwen3-30b-q4-cpu32-ddr4',
    state: stateWith({
      modelId: 'qwen-3-30b-a3b',
      quantId: 'q4_k_m',
      contextLength: 16384,
      gpuId: 'cpu-ram-32',
      ramType: 'ddr4',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 19.39,
      usable: 25.6,
      gpuW: 17.22,
      kv: 1.5,
      rt: 0.67,
      toks: 7.2,
      maxCtx: 84162,
    },
  },
  {
    id: 'n150-40x-cluster-deepseek',
    state: stateWith({
      modelId: 'deepseek-r1-671b',
      quantId: 'q4_k_m',
      contextLength: 8192,
      gpuId: 'n150-mini-12',
      gpuCount: 40,
    }),
    expected: {
      status: 'tight',
      totalVramGB: 380.27,
      usable: 422.4,
      gpuW: 378.86,
      kv: 0.54,
      rt: 0.88,
      toks: 10.1,
      maxCtx: 131072,
    },
  },
  {
    id: 'llama31-8b-qlora-3060',
    state: stateWith({
      modelId: 'llama-3.1-8b',
      mode: 'qlora',
      optimizer: 'adamw_8bit',
      contextLength: 4096,
      gpuId: 'rtx-3060-12',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 9.1,
      usable: 12,
      gpuW: 5.41,
      rt: 1.58,
      maxCtx: 13128,
      trainM: 41.94,
    },
  },
  {
    id: 'llama33-70b-fullft-8xh100-z3',
    state: stateWith({
      modelId: 'llama-3.3-70b',
      mode: 'full_ft',
      optimizer: 'adamw_8bit',
      sharding: 'zero3',
      contextLength: 4096,
      gpuId: 'h100-80',
      gpuCount: 8,
    }),
    expected: {
      status: 'oom',
      totalVramGB: 749.36,
      usable: 640,
      gpuW: 131.41,
      rt: 39.9,
      maxCtx: 0,
      trainM: 70550,
    },
  },
  {
    id: 'gemma4-e4b-qlora-m4pro48',
    state: stateWith({
      modelId: 'gemma-4-e4b',
      mode: 'qlora',
      optimizer: 'adamw_8bit',
      contextLength: 4096,
      gpuId: 'm4-pro-48',
    }),
    expected: {
      status: 'fit',
      totalVramGB: 11.67,
      usable: 36,
      gpuW: 8.73,
      rt: 0.65,
      maxCtx: 102152,
      trainM: 36.13,
    },
  },
];

for (const tc of GOLDEN_CASES) {
  test(`Golden regression: ${tc.id}`, () => {
    const b = calculateVramBreakdown(tc.state);
    assert.equal(b.status, tc.expected.status, `${tc.id}: status mismatch`);
    assert.ok(
      Math.abs(b.totalVramGB - tc.expected.totalVramGB) <= 0.02,
      `${tc.id}: totalVramGB ${b.totalVramGB} !== ${tc.expected.totalVramGB}`,
    );
    assert.ok(
      Math.abs(b.usableGpuCapacityGB - tc.expected.usable) <= 0.02,
      `${tc.id}: usable ${b.usableGpuCapacityGB} !== ${tc.expected.usable}`,
    );
    assert.ok(
      Math.abs(b.gpuWeightsGB - tc.expected.gpuW) <= 0.02,
      `${tc.id}: gpuWeightsGB ${b.gpuWeightsGB} !== ${tc.expected.gpuW}`,
    );
    if (tc.expected.kv !== undefined) {
      assert.ok(
        Math.abs(b.kvCacheGB - tc.expected.kv) <= 0.02,
        `${tc.id}: kvCacheGB ${b.kvCacheGB} !== ${tc.expected.kv}`,
      );
    }
    assert.ok(
      Math.abs(b.runtimeOverheadGB - tc.expected.rt) <= 0.02,
      `${tc.id}: runtimeOverheadGB ${b.runtimeOverheadGB} !== ${tc.expected.rt}`,
    );
    if (tc.expected.toks === null) {
      assert.ok(b.unsupportedReason);
      assert.equal(b.estimatedTokPerSec, null);
      assert.doesNotMatch(b.runCommand, /llama-cli|Q4_K_M/);
    } else if (tc.expected.toks !== undefined) {
      assert.ok(
        b.estimatedTokPerSec !== null && Math.abs(b.estimatedTokPerSec - tc.expected.toks) <= 0.2,
        `${tc.id}: toks ${b.estimatedTokPerSec} !== ${tc.expected.toks}`,
      );
    }
    assert.ok(
      Math.abs(b.maxSafeContextTokens - tc.expected.maxCtx) <= 20,
      `${tc.id}: maxCtx ${b.maxSafeContextTokens} !== ${tc.expected.maxCtx}`,
    );
    if (tc.expected.ramOff !== undefined) {
      assert.ok(
        Math.abs(b.ramOffloadGB - tc.expected.ramOff) <= 0.05,
        `${tc.id}: ramOffloadGB ${b.ramOffloadGB} !== ${tc.expected.ramOff}`,
      );
    }
    if (tc.expected.ssdTab !== undefined) {
      assert.ok(
        Math.abs(b.ssdOffloadedTableGB - tc.expected.ssdTab) <= 0.02,
        `${tc.id}: ssdOffloadedTableGB ${b.ssdOffloadedTableGB} !== ${tc.expected.ssdTab}`,
      );
    }
    if (tc.expected.hit !== undefined) {
      assert.ok(
        Math.abs(b.expertCacheHitRate - tc.expected.hit) <= 0.005,
        `${tc.id}: hitRate ${b.expertCacheHitRate} !== ${tc.expected.hit}`,
      );
    }
    if (tc.expected.trainM !== undefined) {
      assert.ok(
        Math.abs(b.trainableParamsM - tc.expected.trainM) <= 0.1,
        `${tc.id}: trainableParamsM ${b.trainableParamsM} !== ${tc.expected.trainM}`,
      );
    }
  });
}

test('Auxiliary calculator exports: Context Cliff, Hardware Matrix, Spec Card, URL round-trip', () => {
  const st = stateWith({
    modelId: 'llama-3.1-8b',
    quantId: 'fp16',
    contextLength: 16384,
    gpuId: 'rtx-4090-24',
  });
  const b = calculateVramBreakdown(st);

  const cliff = buildContextCliffSeries(st, b);
  assert.ok(cliff.points.length >= 8);
  assert.ok(cliff.points[0].activeTotalGB < cliff.points[cliff.points.length - 1].activeTotalGB);

  const matrix = evaluateHardwareMatrix(st);
  assert.ok(matrix.length >= 115);

  const specCard = buildSpecCardViewModel(st, b);
  assert.ok(specCard.segments.length >= 2);
  assert.ok(specCard.kpis.length >= 3);

  // URL round-trip including new MTP/vision custom fields
  const customState = stateWith({
    modelId: 'custom',
    customModel: {
      name: 'Test Custom MoE',
      totalParamsB: 80,
      activeParamsB: 6,
      isMoE: true,
      isVision: true,
      mtpHeads: 2,
      mtpParamsB: 1.5,
      layers: 48,
      hiddenDim: 4096,
      numHeads: 32,
      numKvHeads: 8,
      headDim: 128,
      attentionType: 'gqa',
      numExperts: 128,
      expertsPerTok: 8,
    },
    quantId: 'q4_k_m',
    gpuId: 'rtx-5090-32',
    runtime: 'strata',
    hostRamGB: 128,
  });
  const qs = serializeStateToQuery(customState);
  const parsed = parseStateFromSearch(qs);
  assert.equal(parsed.modelId, 'custom');
  assert.equal(parsed.customModel.mtpHeads, 2);
  assert.equal(parsed.customModel.mtpParamsB, 1.5);
  assert.equal(parsed.customModel.isVision, true);
  assert.equal(parsed.customModel.numExperts, 128);
  assert.equal(parsed.gpuId, 'rtx-5090-32');
  assert.equal(parsed.runtime, 'strata');
});
