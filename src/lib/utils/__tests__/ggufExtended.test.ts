// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { modelFromGguf } from '../../inference/ggufModel';
import { validGgufLayerTotals } from '../../inference/weights';
import { computeInferenceWeightBuckets, resolveModel } from '../llmVramEngine';
import { simulateRigRun } from '../rigPhysicsEngine';

// Directory-only fixtures. The mixed-width projections follow the public
// Qwen3.5 35B A3B, GPT-OSS 20B and Gemma 4 26B A4B GGUF tensor layouts.
function fixture(
  arch: string,
  layers: number,
  fields: Record<string, number | number[]>,
  recipe: number,
) {
  const metadata = new Map<string, string | number>([
    ['general.architecture', arch],
    ['general.file_type', recipe],
    [arch + '.context_length', 131072],
    [arch + '.block_count', layers],
  ]);
  const numericArrays = new Map<string, number[]>();
  for (const [key, v] of Object.entries(fields)) {
    if (Array.isArray(v)) numericArrays.set(arch + '.' + key, v);
    else metadata.set(arch + '.' + key, v);
  }
  const tensors: {
    name: string;
    dimensions: number[];
    type: number;
    offset: number;
    bytes: number;
  }[] = [];
  let payloadBytes = 0;
  function add(name: string, dimensions: number[], type = dimensions.length === 1 ? 0 : 8) {
    const bytes =
      dimensions.reduce((p, n) => p * n, 1) *
      (
        { 0: 4, 2: 18 / 32, 8: 34 / 32, 23: 136 / 256, 30: 2, 39: 17 / 32, 40: 36 / 64 } as Record<
          number,
          number
        >
      )[type];
    tensors.push({ name, dimensions, type, offset: payloadBytes, bytes });
    payloadBytes += bytes;
  }
  function parse() {
    return modelFromGguf('example/repo', 'a'.repeat(40), {
      filename: 'test.gguf',
      fileSize: payloadBytes + 65536,
      header: {
        metadata,
        numericArrays,
        metadataTypes: new Map(),
        arrayLengths: new Map([...numericArrays].map(([k, v]) => [k, v.length])),
        alignment: 32,
        tensors,
        payloadBytes,
        dataStart: 65536,
      },
    });
  }
  return { metadata, numericArrays, tensors, add, parse };
}

function qwen(hybrid: boolean) {
  const f = fixture(
    hybrid ? 'qwen35moe' : 'qwen3moe',
    4,
    {
      embedding_length: 2048,
      'attention.head_count': 16,
      'attention.head_count_kv': 2,
      'attention.key_length': 256,
      'attention.value_length': 256,
      expert_count: 256,
      expert_used_count: 8,
      expert_feed_forward_length: 512,
      ...(hybrid && {
        full_attention_interval: 4,
        expert_shared_feed_forward_length: 512,
        'ssm.inner_size': 4096,
        'ssm.state_size': 128,
        'ssm.group_count': 16,
        'ssm.time_step_rank': 32,
        'ssm.conv_kernel': 4,
      }),
    },
    30,
  );
  f.add('token_embd.weight', [2048, 248320]);
  f.add('output_norm.weight', [2048]);
  f.add('output.weight', [2048, 248320]);
  for (let i = 0; i < 4; i++) {
    const b = 'blk.' + i + '.';
    f.add(b + 'attn_norm.weight', [2048]);
    f.add(b + (hybrid ? 'post_attention_norm' : 'ffn_norm') + '.weight', [2048]);
    if (hybrid && i !== 3) {
      f.add(b + 'attn_gate.weight', [2048, 4096]);
      f.add(b + 'attn_qkv.weight', [2048, 8192]);
      f.add(b + 'ssm_a', [32]);
      f.add(b + 'ssm_alpha.weight', [2048, 32]);
      f.add(b + 'ssm_beta.weight', [2048, 32]);
      f.add(b + 'ssm_conv1d.weight', [4, 8192], 0);
      f.add(b + 'ssm_dt.bias', [32]);
      f.add(b + 'ssm_norm.weight', [128]);
      f.add(b + 'ssm_out.weight', [4096, 2048]);
    } else {
      f.add(b + 'attn_q.weight', [2048, hybrid ? 8192 : 4096]);
      for (const v of ['k', 'v']) f.add(b + 'attn_' + v + '.weight', [2048, 512]);
      for (const v of ['k', 'q']) f.add(b + 'attn_' + v + '_norm.weight', [256]);
      f.add(b + 'attn_output.weight', [4096, 2048]);
    }
    if (hybrid) {
      f.add(b + 'ffn_gate_inp_shexp.weight', [2048]);
      f.add(b + 'ffn_gate_shexp.weight', [2048, 512]);
      f.add(b + 'ffn_up_shexp.weight', [2048, 512]);
      f.add(b + 'ffn_down_shexp.weight', [512, 2048]);
    }
    f.add(b + 'ffn_gate_inp.weight', [2048, 256]);
    f.add(b + 'ffn_gate_exps.weight', [2048, 512, 256], 23);
    f.add(b + 'ffn_up_exps.weight', [2048, 512, 256], 23);
    f.add(b + 'ffn_down_exps.weight', [512, 2048, 256], 23);
  }
  return f;
}

for (const hybrid of [true, false])
  test(
    (hybrid ? 'Qwen3.5' : 'Qwen3') + ' MoE keeps real layer splits and IQ4_XS expert bytes',
    () => {
      const spec = qwen(hybrid).parse();
      const file = spec.gguf;
      const n = 4 * 3 * 2048 * 512 * 256;
      const routed = (n * 136) / 256;
      assert.equal(file.routedExpertParameters, n);
      assert.equal(file.routedExpertBytes, routed);
      assert.equal(file.quantId, 'native');
      assert.equal(spec.attentionLayerRatio, hybrid ? 0.25 : undefined);
      assert.equal(spec.recurrentLayers, hybrid ? 3 : undefined);
      assert.equal(spec.activeRoutedParamsB, n / 32 / 1e9);
      assert.equal(file.blockOffsets[4] === 4 * file.blockOffsets[1], !hybrid);
      assert.ok(validGgufLayerTotals(file, 4));
      assert.equal(
        validGgufLayerTotals({ ...file, routedExpertBytes: file.payloadBytes }, 4),
        false,
      );
      const model = resolveModel('custom', spec);
      const b = computeInferenceWeightBuckets(model, file.quantId);
      assert.equal(b.label, 'GGUF IQ4_XS');
      assert.equal(b.gguf, file);
      assert.equal(b.routedExpertsGB, routed / 2 ** 30);
      assert.equal(b.routedExpertsGB + b.nonExpertWeightsGB, b.totalWeightsGB);
      const activeBytes = file.payloadBytes - file.inputBytes - (routed * 31) / 32;
      assert.ok(Math.abs((b.activeBpw * spec.activeParamsB * 1e9) / 8 - activeBytes) < 1e-5);
      const lab = simulateRigRun(
        {
          osEnv: 'linux_headless',
          cpuFamilyId: 'ryzen_7000_9000',
          hostRamGB: 64,
          storageTier: 'nvme4',
          gpus: [{ gpuId: 'rtx-4060-8' }],
        },
        model,
        {
          engineId: 'llamacpp',
          quantId: file.quantId,
          contextLength: 8192,
          kvPrecisionId: 'fp16',
          batchSize: 1,
        },
      );
      assert.ok(lab.engineCompatible);
      assert.match(lab.runCommand, /test\.gguf/);
    },
  );

test('Missing recurrent tensors, malformed experts and extra draft layers cannot inherit a dense layout', () => {
  const f = qwen(true);
  f.metadata.set('qwen35moe.nextn_predict_layers', 2);
  assert.throws(f.parse, /nextn_predict_layers/);
  f.metadata.delete('qwen35moe.nextn_predict_layers');
  f.tensors.find((x) => x.name === 'blk.1.ffn_down_exps.weight')!.dimensions[2] = 128;
  assert.throws(f.parse, /blk.1.ffn_down_exps/);
  f.tensors.splice(
    f.tensors.findIndex((x) => x.name === 'blk.0.ssm_a'),
    1,
  );
  assert.throws(f.parse, /blk.0.ssm_a/);
});

test('GPT-OSS counts MXFP4 experts even under a Q8 recipe, including expert biases and alternating attention', () => {
  const f = fixture(
    'gpt-oss',
    24,
    {
      embedding_length: 2880,
      'attention.head_count': 64,
      'attention.head_count_kv': 8,
      'attention.key_length': 64,
      'attention.value_length': 64,
      'attention.sliding_window': 128,
      expert_count: 32,
      expert_used_count: 4,
      expert_feed_forward_length: 2880,
    },
    38,
  );
  f.add('token_embd.weight', [2880, 201088]);
  f.add('output_norm.weight', [2880]);
  f.add('output.weight', [2880, 201088]);
  for (let i = 0; i < 24; i++) {
    const b = 'blk.' + i + '.';
    f.add(b + 'attn_norm.weight', [2880]);
    f.add(b + 'post_attention_norm.weight', [2880]);
    f.add(b + 'attn_sinks.weight', [64]);
    for (const [key, rows, cols] of [
      ['q', 2880, 4096],
      ['k', 2880, 512],
      ['v', 2880, 512],
      ['output', 4096, 2880],
    ] as const) {
      f.add(b + 'attn_' + key + '.weight', [rows, cols]);
      f.add(b + 'attn_' + key + '.bias', [cols]);
    }
    f.add(b + 'ffn_gate_inp.weight', [2880, 32]);
    f.add(b + 'ffn_gate_inp.bias', [32]);
    for (const key of ['up', 'down', 'gate']) {
      f.add(b + 'ffn_' + key + '_exps.weight', [2880, 2880, 32], 39);
      f.add(b + 'ffn_' + key + '_exps.bias', [2880, 32], 0);
    }
  }
  const m = f.parse();
  assert.equal(m.gguf.quantId, 'mxfp4');
  assert.equal(m.kvGlobalLayers, 12);
  assert.equal(m.kvLocalLayers, 12);
  assert.equal(m.gguf.routedExpertBytes, 24 * 3 * 32 * ((2880 * 2880 * 17) / 32 + 2880 * 4));
  assert.equal(m.gguf.gateExpertBytes, m.gguf.routedExpertBytes! / 3);
  assert.equal(m.gguf.routedExpertOffsets?.[10], m.gguf.routedExpertBytes! * 10 / 24);
  assert.equal(m.gguf.gateExpertOffsets?.[24], m.gguf.gateExpertBytes);
  f.metadata.set('general.file_type', 7);
  assert.equal(f.parse().gguf.quantLabel, 'Q8_0 + MXFP4');
  f.tensors.pop();
  assert.throws(f.parse, /ffn_gate_exps.bias/);
});

test('Gemma 4 uses local KV geometry, tied global keys and fused expert weights', () => {
  const f = fixture(
    'gemma4',
    6,
    {
      embedding_length: 2816,
      feed_forward_length: 2112,
      'attention.head_count': 16,
      'attention.head_count_kv': [8, 8, 8, 8, 8, 2],
      'attention.key_length': 512,
      'attention.value_length': 512,
      'attention.sliding_window': 1024,
      'attention.sliding_window_pattern': [1, 1, 1, 1, 1, 0],
      'attention.key_length_swa': 256,
      'attention.value_length_swa': 256,
      expert_count: 128,
      expert_used_count: 8,
      expert_feed_forward_length: 704,
    },
    2,
  );
  f.add('token_embd.weight', [2816, 262144], 2);
  f.add('output_norm.weight', [2816]);
  f.add('rope_freqs.weight', [256]);
  for (let i = 0; i < 6; i++) {
    const b = 'blk.' + i + '.';
    for (const key of [
      'attn_norm',
      'ffn_norm',
      'post_attention_norm',
      'post_ffw_norm',
      'post_ffw_norm_1',
      'post_ffw_norm_2',
      'pre_ffw_norm_2',
    ])
      f.add(b + key + '.weight', [2816]);
    f.add(b + 'layer_output_scale.weight', [1]);
    f.add(b + 'attn_q.weight', [2816, i < 5 ? 4096 : 8192]);
    f.add(b + 'attn_k.weight', [2816, i < 5 ? 2048 : 1024]);
    if (i < 5) f.add(b + 'attn_v.weight', [2816, 2048]);
    for (const key of ['q', 'k']) f.add(b + 'attn_' + key + '_norm.weight', [i < 5 ? 256 : 512]);
    f.add(b + 'attn_output.weight', [i < 5 ? 4096 : 8192, 2816]);
    f.add(b + 'ffn_gate.weight', [2816, 2112]);
    f.add(b + 'ffn_up.weight', [2816, 2112]);
    f.add(b + 'ffn_down.weight', [2112, 2816]);
    f.add(b + 'ffn_gate_inp.weight', [2816, 128]);
    f.add(b + 'ffn_gate_inp.scale', [2816]);
    f.add(b + 'ffn_gate_up_exps.weight', [2816, 1408, 128], 2);
    f.add(b + 'ffn_down_exps.weight', [704, 2816, 128], 2);
    f.add(b + 'ffn_down_exps.scale', [128]);
  }
  const m = f.parse();
  assert.deepEqual([m.kvGlobalLayers, m.globalHeadDim, m.globalKvHeads], [1, 512, 2]);
  assert.deepEqual([m.kvLocalLayers, m.headDim, m.numKvHeads], [5, 256, 8]);
  assert.equal(m.gguf.sharedBytes, 1024);
  assert.equal(m.gguf.quantLabel, 'Q4_0');
  assert.ok(m.tieWordEmbeddings);
  f.numericArrays.get('gemma4.attention.head_count_kv')![1] = 2;
  assert.throws(f.parse, /KV head counts/);
});

test('A complete Qwen3.6 MoE draft block is verified but skipped in non-speculative mode', () => {
  const f = qwen(true);
  const trunk = f.parse();
  f.metadata.set('qwen35moe.block_count', 5);
  f.metadata.set('qwen35moe.nextn_predict_layers', 1);
  for (const { name, dimensions, type } of f.tensors.filter((t) => t.name.startsWith('blk.3.'))) {
    f.add(name.replace('blk.3.', 'blk.4.'), dimensions, type);
  }
  assert.throws(f.parse, /nextn.eh_proj/);
  f.add('blk.4.nextn.eh_proj.weight', [4096, 2048], 23);
  f.add('blk.4.nextn.enorm.weight', [2048]);
  f.add('blk.4.nextn.hnorm.weight', [2048]);
  f.add('blk.4.nextn.shared_head_norm.weight', [2048]);
  const bundled = f.parse();
  assert.equal(bundled.layers, 4);
  assert.equal(bundled.recurrentLayers, 3);
  assert.equal(bundled.totalParamsB, trunk.totalParamsB);
  assert.equal(bundled.nativeActiveBpw, trunk.nativeActiveBpw);
  assert.deepEqual(bundled.gguf.blockOffsets, trunk.gguf.blockOffsets);
  assert.equal(bundled.gguf.routedExpertBytes, trunk.gguf.routedExpertBytes);
  assert.equal(bundled.gguf.skippedDraftBytes, bundled.gguf.payloadBytes - trunk.gguf.payloadBytes);
  const b = computeInferenceWeightBuckets(resolveModel('custom', bundled), bundled.gguf.quantId);
  assert.equal(b.totalWeightsGB, trunk.gguf.payloadBytes / 2 ** 30);
  f.numericArrays.set('qwen35moe.attention.recurrent_layers', [1, 0, 1, 0, 0]);
  assert.throws(f.parse, /Recurrent layer order/);
});

test('GLM4 text projections require both halves of the fused gate and exclude a vision projector', () => {
  const f = fixture(
    'glm4',
    4,
    {
      embedding_length: 4096,
      feed_forward_length: 13696,
      'attention.head_count': 32,
      'attention.head_count_kv': 2,
    },
    32,
  );
  f.add('token_embd.weight', [4096, 151552], 30);
  f.add('output_norm.weight', [4096]);
  f.add('output.weight', [4096, 151552], 30);
  for (let i = 0; i < 4; i++) {
    const b = 'blk.' + i + '.';
    for (const key of ['attn_norm', 'ffn_norm', 'post_attention_norm', 'post_ffw_norm'])
      f.add(b + key + '.weight', [4096]);
    for (const key of ['q', 'k', 'v']) {
      const width = key === 'q' ? 4096 : 256;
      f.add(b + 'attn_' + key + '.weight', [4096, width]);
      f.add(b + 'attn_' + key + '.bias', [width]);
    }
    f.add(b + 'attn_output.weight', [4096, 4096]);
    f.add(b + 'ffn_down.weight', [13696, 4096]);
    f.add(b + 'ffn_up.weight', [4096, 27392]);
  }
  const spec = f.parse();
  assert.equal(spec.gguf.architecture, 'glm4');
  assert.equal(spec.gguf.quantLabel, 'BF16');
  assert.equal(spec.headDim, 128);
  assert.equal(spec.numKvHeads, 2);
  assert.ok(!spec.isVision);
  f.add('mm.projector.weight', [4096, 4096]);
  assert.throws(f.parse, /outside the supported text/);
  f.tensors.find((t) => t.name === 'blk.2.ffn_up.weight')!.dimensions[1] = 13696;
  assert.throws(f.parse, /blk.2.ffn_up/);
});

test('Qwen3.6 NVFP4 projections keep scalar scale bytes beside the right layer', () => {
  const f = fixture(
    'qwen35',
    4,
    {
      embedding_length: 2048,
      feed_forward_length: 6144,
      'attention.head_count': 16,
      'attention.head_count_kv': 2,
      'attention.key_length': 256,
      'attention.value_length': 256,
      full_attention_interval: 4,
      'ssm.inner_size': 4096,
      'ssm.state_size': 128,
      'ssm.group_count': 16,
      'ssm.time_step_rank': 32,
      'ssm.conv_kernel': 4,
    },
    39,
  );
  // Share the attention and recurrent dimensions of the Qwen3.5 MoE fixture.
  for (const t of qwen(true).tensors) {
    if (t.name.includes('ffn_')) continue;
    const projection = t.name.startsWith('blk.') && t.dimensions.length === 2 && t.type !== 0;
    f.add(t.name, t.dimensions, projection ? 40 : t.type);
  }
  for (let i = 0; i < 4; i++) {
    f.add('blk.' + i + '.ffn_gate.weight', [2048, 6144], 40);
    f.add('blk.' + i + '.ffn_up.weight', [2048, 6144], 40);
    f.add('blk.' + i + '.ffn_down.weight', [6144, 2048], 40);
  }
  const unscaled = f.parse();
  for (const t of f.tensors.filter((t) => t.type === 40)) {
    f.add(t.name.replace('.weight', '.scale'), [1]);
    f.add(t.name.replace('.weight', '.input_scale'), [1]);
  }
  const scaled = f.parse();
  assert.equal(scaled.gguf.quantId, 'nvfp4');
  assert.equal(scaled.totalParamsB, unscaled.totalParamsB);
  assert.equal(scaled.gguf.blockOffsets[1] - unscaled.gguf.blockOffsets[1], 8 * 8);
  assert.equal(scaled.gguf.payloadBytes - unscaled.gguf.payloadBytes, 8 * (8 * 3 + 7));
  const scale = f.tensors.find((t) => t.name === 'blk.3.ffn_down.input_scale')!;
  scale.type = 30;
  assert.throws(f.parse, /F32/);
  scale.type = 0;
  scale.dimensions = [2];
  assert.throws(f.parse, /ffn_down.input_scale/);
});

test('a Q8 backbone does not label lower-precision experts as an all-Q8 file', () => {
  const f = qwen(true);
  const original = f.parse();
  f.metadata.set('general.file_type', 7);
  const dynamic = f.parse();
  assert.match(dynamic.gguf.quantLabel!, /^Mixed · [0-9.]+ bpw$/);
  assert.equal(dynamic.gguf.payloadBytes, original.gguf.payloadBytes);
  assert.equal(dynamic.gguf.routedExpertBytes, original.gguf.routedExpertBytes);
});
