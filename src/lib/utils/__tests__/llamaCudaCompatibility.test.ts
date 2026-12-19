// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculateVramBreakdown,
  resolveModel,
} from '../llmVramEngine';
import { simulateRigRun } from '../rigPhysicsEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { parseHuggingFaceConfigJson } from '../hfConfigParser';

const base = {
  ...DEFAULT_CALCULATOR_STATE,
  runtime: 'llamacpp',
  gpuId: 'rtx-4090-24',
  batchSize: 1,
  kvPrecisionId: 'fp16',
  quantId: 'q4_k_m',
  contextLength: 8192,
  hostRamGB: 64,
} as const;

test('published decoder shapes agree with HF imports when attention width differs from hidden size', () => {
  for (const [modelId, layers, ff, vocab, ctx, kv] of [
    ['deephermes-3-mistral-24b', 40, 32768, 131078, 32768, 1342177280],
    ['apriel-1.6-15b-thinker', 48, 14336, 131072, 262400, 1610612736],
  ] as const) {
    const model = MODEL_PRESETS.find((m) => m.id === modelId)!;
    const decoder = {
      model_type: 'mistral',
      hidden_size: 5120,
      num_hidden_layers: layers,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      head_dim: 128,
      intermediate_size: ff,
      vocab_size: vocab,
      max_position_embeddings: ctx,
      tie_word_embeddings: false,
    };
    const config =
      layers === 40
        ? decoder
        : {
            model_type: 'llava',
            text_config: decoder,
            vision_config: {
              hidden_size: 1024,
              head_dim: 64,
              num_attention_heads: 16,
              num_hidden_layers: 24,
              intermediate_size: 4096,
            },
          };
    const imported = parseHuggingFaceConfigJson(config, model.hfRepoId).spec;
    for (const x of [model, imported])
      assert.deepEqual(
        [
          x.layers,
          x.hiddenDim,
          x.numHeads,
          x.numKvHeads,
          x.headDim,
          x.intermediateSize,
          x.vocabSize,
          x.maxContext,
          x.tieWordEmbeddings,
        ],
        [layers, 5120, 32, 8, 128, ff, vocab, ctx, false],
      );
    const result = calculateVramBreakdown({ ...base, modelId });
    assert.equal(result.singleLlama?.blockCacheBytes, kv);
    assert.match(result.runCommand, /llama-cli/);
  }
});

const customModel = {
  ...base.customModel,
  name: 'Dense test',
  hiddenDim: 5120,
  layers: 4,
  numHeads: 32,
  numKvHeads: 8,
  headDim: 160,
  attentionType: 'gqa',
  intermediateSize: 14336,
} as const;
const state = { ...base, modelId: 'custom', customModel };
const rig = {
  hostRamGB: 64,
  cpuFamilyId: 'ryzen_7000_9000',
  osEnv: 'linux_headless',
  storageTier: 'nvme4',
} as const;
const cfg = {
  engineId: 'llamacpp',
  quantId: base.quantId,
  kvPrecisionId: base.kvPrecisionId,
  contextLength: 8192,
  batchSize: 1,
  speculativeMode: 'off',
  offloadMode: 'vram_only',
} as const;

test('impossible CUDA widths suppress commands, capacity and transfers only for active CUDA attention', () => {
  for (const headDim of [160, 192]) {
    const custom = { ...customModel, headDim };
    for (const [gpuId, batchSize] of [
      [base.gpuId, 1],
      [base.gpuId, 2],
      ['dgx-spark-128', 1],
    ] as const) {
      const target = { ...rig, gpus: [{ gpuId }] };
      const calc = calculateVramBreakdown({ ...state, customModel: custom, gpuId, batchSize });
      const lab = simulateRigRun(target, resolveModel('custom', custom), { ...cfg, batchSize });
      assert.match(calc.unsupportedReason ?? '', /Flash Attention/);
      assert.equal(calc.verdict, calc.unsupportedReason);
      assert.equal(lab.unsupportedReason, calc.unsupportedReason);
      for (const x of [lab, calc]) {
        assert.doesNotMatch(x.runCommand, /llama-cli/);
        assert.equal(x.maxSafeContextTokens, 0);
      }
      assert.equal(buildRigCalculatorLink(lab, target, 'custom').url, null);
    }
    const cpu = calculateVramBreakdown({
      ...state,
      customModel: custom,
      offloadLayers: custom.layers,
    });
    assert.match(cpu.runCommand, /--device none/);
    const amd = calculateVramBreakdown({ ...state, customModel: custom, gpuId: 'rx-7900-xtx-24' });
    assert.match(amd.runCommand, /llama-cli/);
  }
});

test('invalid GQA broadcasting and unaligned query strides fail before backend selection', () => {
  for (const bad of [
    { ...customModel, headDim: 128, numKvHeads: 7 },
    { ...customModel, headDim: 130 },
  ]) {
    for (const gpuId of ['cpu-ram-64', 'rx-7900-xtx-24', base.gpuId]) {
      const calc = calculateVramBreakdown({ ...state, gpuId, customModel: bad });
      const cpu = gpuId === 'cpu-ram-64';
      const lab = simulateRigRun(
        { ...rig, gpus: cpu ? [] : [{ gpuId }] },
        resolveModel('custom', bad),
        { ...cfg, offloadMode: cpu ? 'cpu_only' : 'vram_only' },
      );
      assert.match(calc.unsupportedReason ?? '', bad.headDim === 130 ? /stride/ : /multiple/);
      assert.equal(lab.unsupportedReason, calc.unsupportedReason);
      for (const x of [lab, calc]) {
        assert.equal(x.maxSafeContextTokens, 0);
        assert.doesNotMatch(x.runCommand, /llama-cli/);
      }
    }
  }
});

test('a Volta output-only card never runs the 512-wide odd-ratio attention kernel', () => {
  const model = resolveModel('custom', {
    ...customModel,
    hiddenDim: 6144,
    numHeads: 12,
    numKvHeads: 4,
    headDim: 512,
    intermediateSize: 16384,
  });
  const run = (a: string, b: string) =>
    simulateRigRun(
      {
        ...rig,
        gpus: [
          { gpuId: a, customVramGB: 3 },
          { gpuId: b, customVramGB: 2 },
        ],
      },
      model,
      { ...cfg, forceAllGpus: true, offloadMode: 'layer_offload' },
    );
  const good = run('rtx-3090-24', 'tesla-v100-32');
  assert.deepEqual(
    good.devicePlan?.devices.map((d) => d.layerCount),
    [1, 0],
  );
  assert.match(good.runCommand, /llama-cli/);
  assert.match(run('tesla-v100-32', 'rtx-3090-24').unsupportedReason ?? '', /Flash Attention/);
});

test('512-wide CUDA prefill converts separate quantized K and V once per live cell', () => {
  const custom = {
    ...customModel,
    hiddenDim: 6144,
    numHeads: 12,
    numKvHeads: 4,
    headDim: 512,
    intermediateSize: 16384,
  };
  const model = resolveModel('custom', custom);
  const gpuId = 'rtx-3090-24';
  for (const kvPrecisionId of ['q4', 'q8', 'fp16'] as const) {
    const contextLength = 65535;
    const calc = calculateVramBreakdown({
      ...state,
      customModel: custom,
      gpuId,
      kvPrecisionId,
      contextLength,
    });
    const lab = simulateRigRun({ ...rig, gpus: [{ gpuId }] }, model, {
      ...cfg,
      contextLength,
      kvPrecisionId,
    });
    for (const x of [calc, lab]) {
      const shard = x.singleLlama!.workspace.devices[0];
      assert.equal(shard.kvConversionBytes, kvPrecisionId === 'fp16' ? 0 : 536870912);
      assert.ok(shard.graphEstimateBytes >= shard.kvConversionBytes);
    }
  }
});
