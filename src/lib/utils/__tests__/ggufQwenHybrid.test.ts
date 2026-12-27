// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { formatIssue } from '../../inference/compatibility';
import { modelFromGguf } from '../../inference/ggufModel';
import { ggmlQuantBytesPerElement } from '../../inference/ggufReader';
import {
  calculateVramBreakdown,
  computeInferenceWeightBuckets,
  DEFAULT_CALCULATOR_STATE,
  getInferenceEngine,
  getLabQuantFormat,
  resolveModel,
} from '../llmVramEngine';
import { simulateRigRun } from '../rigPhysicsEngine';
import { getAllowedQuantsForEngineOnRig } from '../rigSolver';

// Recreate the three public directories without storing any payload or tokenizer.
// unsloth/Qwen3.6-27B-MTP-GGUF @ 5cb35eb3, Q6_K
// unsloth/Qwen3.5-35B-A3B-GGUF @ bc014a17, MXFP4_MOE
// unsloth/Qwen3-Coder-Next-GGUF @ ce09c67b, Q3_K_M
function directory(arch: 'qwen35' | 'qwen35moe' | 'qwen3next') {
  const dense = arch === 'qwen35';
  const coder = arch === 'qwen3next';
  const layers = dense ? 65 : coder ? 48 : 40;
  const h = dense ? 5120 : 2048;
  const rank = dense ? 48 : 32;
  const inner = rank * 128;
  const q = dense ? 6144 : 4096;
  const kv = dense ? 1024 : 512;
  const vocab = coder ? 151936 : 248320;
  const experts = coder ? 512 : 256;
  const base = dense ? 14 : coder ? 11 : 8;
  const metadata = new Map<string, string | number>([
    ['general.architecture', arch],
    ['general.file_type', dense ? 18 : coder ? 12 : 15],
  ]);
  const fields = {
    block_count: layers,
    context_length: 262144,
    embedding_length: h,
    'attention.head_count': q / 256,
    'attention.head_count_kv': kv / 256,
    'attention.key_length': 256,
    'attention.value_length': 256,
    full_attention_interval: 4,
    'ssm.conv_kernel': 4,
    'ssm.state_size': 128,
    'ssm.group_count': 16,
    'ssm.time_step_rank': rank,
    'ssm.inner_size': inner,
    ...(dense
      ? { feed_forward_length: 17408, nextn_predict_layers: 1 }
      : {
          expert_count: experts,
          expert_used_count: coder ? 10 : 8,
          expert_feed_forward_length: 512,
          expert_shared_feed_forward_length: 512,
        }),
  };
  for (const [key, value] of Object.entries(fields)) metadata.set(arch + '.' + key, value);
  const tensors: {
    name: string;
    type: number;
    dimensions: number[];
    offset: number;
    bytes: number;
  }[] = [];
  let payloadBytes = 0;
  let prefix = '';
  function add(name: string, type: number, ...dimensions: number[]) {
    const bytes = dimensions.reduce((a, b) => a * b) * (type ? ggmlQuantBytesPerElement(type) : 4);
    tensors.push({ name: prefix + name, dimensions, type, offset: payloadBytes, bytes });
    payloadBytes += bytes;
  }
  add('token_embd.weight', base, h, vocab);
  add('output.weight', coder ? 14 : base, h, vocab);
  add('output_norm.weight', 0, h);
  for (let i = 0; i < layers; i++) {
    prefix = 'blk.' + i + '.';
    add('attn_norm.weight', 0, h);
    add('post_attention_norm.weight', 0, h);
    if ((i + 1) % 4 && i !== 64) {
      add('attn_qkv.weight', coder ? 12 : base, h, inner + 4096);
      add('attn_gate.weight', base, h, inner);
      add('ssm_a', 0, rank);
      if (coder) add('ssm_ba.weight', 11, h, 2 * rank);
      else
        for (const key of ['alpha', 'beta'])
          add('ssm_' + key + '.weight', dense ? 0 : base, h, rank);
      add('ssm_conv1d.weight', 0, 4, inner + 4096);
      add('ssm_dt.bias', 0, rank);
      add('ssm_norm.weight', 0, 128);
      add('ssm_out.weight', coder ? 12 : 8, inner, h);
    } else {
      add('attn_q.weight', base, h, 2 * q);
      add('attn_k.weight', base, h, kv);
      add('attn_v.weight', coder ? (i < 8 ? 13 : 12) : base, h, kv);
      add('attn_output.weight', coder ? 12 : base, q, h);
      add('attn_q_norm.weight', 0, 256);
      add('attn_k_norm.weight', 0, 256);
    }
    if (dense) {
      add('ffn_gate.weight', 14, h, 17408);
      add('ffn_up.weight', 14, h, 17408);
      add('ffn_down.weight', 14, 17408, h);
      if (i === 64) {
        add('nextn.eh_proj.weight', 8, 2 * h, h);
        for (const key of ['enorm', 'hnorm', 'shared_head_norm'])
          add('nextn.' + key + '.weight', 0, h);
      }
    } else {
      add('ffn_gate_inp.weight', 0, h, experts);
      add('ffn_gate_inp_shexp.weight', 0, h);
      for (const key of ['gate', 'up']) {
        add('ffn_' + key + '_exps.weight', coder ? 11 : i === 10 ? 13 : 39, h, 512, experts);
        add('ffn_' + key + '_shexp.weight', coder ? 39 : 8, h, 512);
      }
      add('ffn_down_exps.weight', coder ? (i < 3 ? 13 : 12) : i === 10 ? 14 : 13, 512, h, experts);
      add('ffn_down_shexp.weight', coder ? 39 : 8, 512, h);
    }
  }
  const header = {
    metadata,
    tensors,
    payloadBytes,
    alignment: 32,
    dataStart: 65536,
    metadataTypes: new Map(),
    arrayLengths: new Map(),
    numericArrays: new Map(),
  };
  const parse = () =>
    modelFromGguf('example/renamed', 'a'.repeat(40), {
      header,
      filename: 'renamed.gguf',
      fileSize: payloadBytes + header.dataStart,
    });
  const tensor = (name: string) => tensors.find((t) => t.name === name)!;
  return { parse, tensor, header };
}

test('Dense Qwen3.6 verifies the entire NextN block, then excludes its bytes and layers', () => {
  const f = directory('qwen35');
  const m = f.parse();
  assert.equal(m.layers, 64);
  assert.equal(m.recurrentLayers, 48);
  assert.equal(m.gguf.tensorCount, 866);
  assert.equal(m.gguf.payloadBytes, 22873411584);
  assert.equal(m.gguf.skippedDraftBytes, 361166848);
  assert.equal(m.gguf.blockOffsets.length, 65);
  assert.equal(m.gguf.quantId, 'q6_k');
  assert.equal(
    computeInferenceWeightBuckets(resolveModel('custom', m), 'q6_k').totalWeightsGB,
    (22873411584 - 361166848) / 2 ** 30,
  );
  f.header.metadata.set('qwen35.nextn_predict_layers', 2);
  assert.throws(f.parse, /nextn_predict_layers/);
  f.header.metadata.set('qwen35.nextn_predict_layers', 1);
  f.tensor('blk.64.nextn.eh_proj.weight').dimensions[0] /= 2;
  assert.throws(f.parse, /nextn.eh_proj/);
  f.tensor('blk.64.nextn.eh_proj.weight').dimensions[0] *= 2;
  f.tensor('blk.64.ffn_gate.weight').name = 'blk.64.unknown.weight';
  assert.throws(f.parse, /blk.64.ffn_gate/);
});

test('Qwen3.5 uses actual mixed expert bytes even when the Q4_K_M file tag is stale', () => {
  const f = directory('qwen35moe');
  const m = f.parse();
  assert.equal(m.gguf.tensorCount, 733);
  assert.equal(m.gguf.payloadBytes, 21576649216);
  assert.equal(m.gguf.quantId, 'mxfp4');
  assert.equal(m.gguf.mixedMxfp4Experts, 'routed');
  assert.match(m.gguf.quantLabel!, /MXFP4/);
  assert.doesNotMatch(m.gguf.quantLabel!, /Q4_K/);
  assert.equal(m.gguf.routedExpertBytes, 18910019584);
  assert.equal(m.gguf.routedExpertOffsets?.[40], 18910019584);
  const gate = f.tensor('blk.2.ffn_gate_exps.weight');
  gate.type = 13;
  assert.throws(f.parse, /weight format/);
  gate.type = 39;
  f.tensor('blk.0.ffn_gate_inp.weight').type = 8;
  assert.throws(f.parse, /weight format/);
  f.tensor('blk.0.ffn_gate_inp.weight').type = 0;
  f.header.metadata.set('general.file_type', 31);
  assert.throws(f.parse, /weight format/);
});

test('Qwen3-Coder-Next validates combined beta/alpha and its shared-only MXFP4 layout', () => {
  const f = directory('qwen3next');
  const m = f.parse();
  assert.equal(m.gguf.tensorCount, 843);
  assert.equal(m.gguf.payloadBytes, 38316497920);
  assert.equal(m.gguf.routedExpertBytes, 36842766336);
  assert.equal(m.gguf.quantId, 'q3_k_m');
  assert.equal(m.gguf.mixedMxfp4Experts, 'shared');
  assert.equal(m.gguf.quantLabel, 'Q3_K_M + MXFP4');
  assert.equal(m.recurrentLayers, 36);
  f.tensor('blk.0.ssm_ba.weight').dimensions[1] = 32;
  assert.throws(f.parse, /ssm_ba/);
  f.tensor('blk.0.ssm_ba.weight').dimensions[1] = 64;
  f.tensor('blk.0.ffn_gate_exps.weight').type = 39;
  assert.throws(f.parse, /MXFP4 expert layout/);
});

test('Lab and Calculator lock imported expert layouts to the selected file and runtime', () => {
  for (const arch of ['qwen35moe', 'qwen3next'] as const) {
    const spec = directory(arch).parse();
    const m = resolveModel('custom', spec);
    const quantId = spec.gguf.quantId;
    const engine = getInferenceEngine('llamacpp');
    const quant = getLabQuantFormat(quantId);
    assert.match(formatIssue(engine, quant, 'fp16', m, 'unknown')!, /backend/);
    if (arch === 'qwen35moe') {
      const unverified = { ...m, gguf: { ...spec.gguf, mixedMxfp4Experts: undefined } };
      assert.match(formatIssue(engine, quant, 'fp16', unverified, 'cuda')!, /verified/);
    }
    const gpuId = 'rtx-5090-32';
    const sim = simulateRigRun(
      {
        osEnv: 'linux_desktop',
        cpuFamilyId: 'ryzen_7000_9000',
        hostRamGB: 64,
        storageTier: 'nvme4',
        gpus: [{ gpuId }],
      },
      m,
      {
        engineId: 'llamacpp',
        quantId,
        contextLength: 2048,
        kvPrecisionId: 'fp16',
        speculativeMode: 'off',
      },
    );
    assert.deepEqual(getAllowedQuantsForEngineOnRig(sim.topology, sim.engine, m), [quantId]);
    const calc = calculateVramBreakdown({
      ...DEFAULT_CALCULATOR_STATE,
      modelId: 'custom',
      customModel: spec,
      gpuId,
      quantId,
      runtime: 'llamacpp',
      contextLength: 2048,
      hostRamGB: 64,
    });
    for (const result of [sim, calc]) {
      assert.equal(result.unsupportedReason, null);
      assert.match(result.runCommand, /renamed\.gguf/);
    }
  }
});
