// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { estimateCacheBytes } from '../../inference/cache';
import { mistralArchiveBytes } from '../hfMistral';
import { calculatorFitOptions } from '../calculatorAlternatives';
import { resolveCalculatorChoice } from '../calculatorChoices';
import { fetchHuggingFaceConfig, parseHuggingFaceConfigJson } from '../hfConfigParser';
import {
  DEFAULT_CALCULATOR_STATE,
  calculateVramBreakdown,
  computeInferenceWeightBuckets,
  resolveModel,
} from '../llmVramEngine';

const repo = 'mistralai/NemoChonk-Nano-95B-A7B-Preview';
const sha = '001e8a39c5a0559a4da5683056bcc5547f0a2a18';
const hub = 'https://huggingface.co';
const raw = `${hub}/${repo}/raw/${sha}/`;

// Geometry and packed file sizes from the pinned release. No weight data is needed.
const shards = [19_998_636_842, 19_978_548_978, 19_998_712_196, 3_314_684_526].map((size, i) => ({
  rfilename: `consolidated-0000${i + 1}-of-00004.safetensors`,
  size,
  lfs: { size },
}));
const params = {
  dim: 3072,
  n_layers: 72,
  n_heads: 16,
  n_kv_heads: 1,
  head_dim: 256,
  hidden_dim: 12288,
  vocab_size: 262144,
  tied_embeddings: false,
  max_position_embeddings: 1048576,
  hybrid_layer_pattern: 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-',
  ffn_type: 'squared_relu',
  moe: {
    num_experts: 512,
    num_experts_per_tok: 10,
    num_shared_experts: 1,
    expert_hidden_dim: 4096,
    expert_latent_dim: 768,
    experts_fake_quant: 'mxfp4',
  },
  quantization: { qformat_weight: 'fp8_e4m3' },
  converted: { PackMxfp4RoutedExperts: true },
  gdp: { n_qk_heads: 24, n_v_heads: 24, qk_head_dim: 128, v_head_dim: 64, conv_kernel_size: 4 },
  dsa: { topk: 2048, n_heads: 4, head_dim: 128, fp8_indexer: true, fp8_kv_cache: true },
  vision_encoder: { hidden_size: 2048, num_hidden_layers: 30, num_attention_heads: 16 },
  mtp: { n_layers: 1, depth: 3, is_moe: true },
};

function mockHub(
  t: TestContext,
  options: { pinned?: boolean; configStatus?: number; metadata?: object; derivative?: string } = {},
) {
  const id = options.derivative ?? repo;
  const api = `${hub}/api/models/${id}${options.pinned ? '/revision/' + sha : ''}?blobs=true`;
  const config = `${hub}/${id}/raw/${sha}/config.json`;
  const requests: string[] = [];
  const unexpected: string[] = [];
  t.after(() => assert.deepEqual(unexpected, [], 'unexpected network requests'));
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    requests.push(url);
    if (url === api) {
      return Response.json({
        id,
        sha,
        ...(options.derivative ? { cardData: { base_model: repo } } : {}),
        siblings: options.derivative
          ? [{ rfilename: 'model.safetensors' }]
          : [
              { rfilename: 'params.json' },
              { rfilename: 'consolidated.safetensors.index.json' },
              ...shards,
            ],
      });
    }
    if (url === config) return new Response(null, { status: options.configStatus ?? 404 });
    if (!options.derivative && url === raw + 'params.json')
      return Response.json(options.metadata ?? params);
    // The Hub may allow file metadata while denying optional header ranges.
    if (
      shards.some((s) => url === `${hub}/${repo}/resolve/${sha}/${s.rfilename}`) &&
      new Headers(init.headers).get('Range') === 'bytes=0-7'
    )
      return new Response(null, { status: 403 });
    unexpected.push(url);
    return new Response(null, { status: 404 });
  });
  return { requests, api, config };
}

for (const pinned of [false, true]) {
  test(`NemoChonk via ${pinned ? 'a pinned params.json link' : 'repository ID'} keeps hybrid KV and mixed weights`, async (t) => {
    const { requests } = mockHub(t, { pinned });
    const input = pinned ? `${hub}/${repo}/blob/${sha}/params.json` : repo;
    const { spec, maxContext } = await fetchHuggingFaceConfig(input);
    assert.ok(requests.includes(raw + 'params.json'));
    assert.equal(spec.hfRepoId, repo);
    assert.equal(spec.hfRevision, sha);
    assert.equal(spec.gguf, undefined);
    assert.equal(spec.totalParamsB, 95.2);
    assert.equal(spec.activeParamsB, 6.7);
    assert.equal(spec.layers, 72);
    assert.equal(spec.kvEffectiveLayers, 8);
    assert.equal(spec.numKvHeads, 1);
    assert.equal(spec.headDim, 256);
    assert.equal(spec.numExperts, 512);
    assert.equal(spec.expertsPerTok, 10);
    assert.equal(spec.maxContext, 1_048_576);
    assert.equal(maxContext, spec.maxContext);
    assert.equal(spec.nativeQuantId, 'native');
    assert.match(spec.nativeQuantLabel ?? '', /MXFP4/i);
    const model = resolveModel('custom', spec);
    const cache = estimateCacheBytes(model, {
      length: 8192,
      batch: 1,
      precision: 'fp16',
      prefixShare: 0,
    });
    assert.equal(cache.globalBytes, 8 * 8192 * 2 * 256 * 2);
    assert.equal(cache.indexBytes, 8 * 8192 * 128);
    assert.equal(cache.recurrentBytes, 32 * 0.002 * 2 ** 30);
    const { totalWeightsGB } = computeInferenceWeightBuckets(model, 'native');
    assert.ok(Math.abs(totalWeightsGB - 63_290_582_542 / 2 ** 30) < 0.01, String(totalWeightsGB));

    // Simulating a GGUF conversion must not invent a runnable file for this import.
    const estimate = calculateVramBreakdown({
      ...DEFAULT_CALCULATOR_STATE,
      modelId: 'custom',
      customModel: spec,
      runtime: 'llamacpp',
      quantId: 'q4_k_m',
      gpuId: 'h100-80',
    });
    assert.match(estimate.runCommand, /^#[^\n]*$/);
  });
}

test('invalid params.json geometry is rejected even for a known repository', async (t) => {
  const { requests } = mockHub(t, { metadata: { ...params, n_layers: 0 } });
  await assert.rejects(fetchHuggingFaceConfig(repo), /params\.json|layer|architecture|invalid/i);
  assert.ok(requests.includes(raw + 'params.json'));
});

test('a gated config.json cannot trigger a params.json fallback', async (t) => {
  const { requests, api, config } = mockHub(t, { configStatus: 403 });
  await assert.rejects(fetchHuggingFaceConfig(repo), /private|gated/i);
  assert.deepEqual(requests, [api, config]);
});

test('weights without metadata cannot inherit params.json from a named base model', async (t) => {
  const derivative = 'community/experimental-merge';
  const { requests, api, config } = mockHub(t, { derivative });
  await assert.rejects(fetchHuggingFaceConfig(derivative), /config\.json|architecture/i);
  assert.deepEqual(requests, [api, config]);
});

test('NemoChonk import preserves native weight size and suppresses speed claims in recovery advice', async (t) => {
  mockHub(t);
  const { spec } = await fetchHuggingFaceConfig(repo);
  const state = resolveCalculatorChoice(DEFAULT_CALCULATOR_STATE, {
    modelId: 'custom',
    customModel: spec,
  });
  const breakdown = calculateVramBreakdown(state);
  assert.equal(state.quantId, 'native');
  assert.equal(state.gpuId, 'rtx-4090-24');
  assert.equal(breakdown.status, 'oom');
  const { local, hardware } = calculatorFitOptions(state, breakdown);
  assert.ok(local.length + hardware.length > 0);
  for (const option of [...local, ...hardware]) assert.doesNotMatch(option.label, /tok\/s/);
});

test('a local non-hybrid Mistral architecture uses its own geometry, without remote identity', () => {
  const result = parseHuggingFaceConfigJson({
    dim: 4096,
    n_layers: 32,
    n_heads: 32,
    n_kv_heads: 8,
    hidden_dim: 14336,
    vocab_size: 32000,
    max_seq_len: 32768,
  });
  assert.equal(result.spec.hiddenDim, 4096);
  assert.equal(result.spec.numKvHeads, 8);
  assert.equal(result.spec.intermediateSize, 14336);
  assert.equal(result.maxContext, 32768);
  assert.equal(result.spec.isMoE, false);
  assert.equal(result.spec.sourceKind, 'pasted-config');
  assert.equal(result.spec.hfRepoId, undefined);
  assert.equal(result.spec.localOnly, true);
});

test('incomplete or duplicate shard metadata never becomes a complete weight estimate', () => {
  assert.equal(mistralArchiveBytes(shards.slice(0, 3)), undefined);
  assert.equal(mistralArchiveBytes([...shards.slice(0, 3), shards[0]]), undefined);
  assert.equal(mistralArchiveBytes([...shards.slice(0, 3), { ...shards[3], size: 1 }]), undefined);
  assert.equal(
    mistralArchiveBytes([...shards, { rfilename: 'other.safetensors', size: 200 }]),
    undefined,
  );
});
