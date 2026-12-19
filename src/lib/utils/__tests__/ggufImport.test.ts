// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { fetchHuggingFaceConfig } from '../hfConfigParser';
import {
  calculateVramBreakdown,
  calculatorShareRestriction,
  computeInferenceWeightBuckets,
  DEFAULT_CALCULATOR_STATE,
  resolveModel,
  type CalculatorState,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { compareAllRuntimesForRig, solveOptimalRecipes, rankModelsForRig } from '../rigSolver';

const repo = 'demo/derived-abliterated-GGUF';
const sha = '1234567890abcdef1234567890abcdef12345678';
const file = 'quants/test Q8_0.gguf';
const direct =
  'https://huggingface.co/' + repo + '/blob/release/' + encodeURI(file) + '?download=true';
const GiB = 2 ** 30;
const rig: RigSpec = {
  osEnv: 'linux_headless',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'rtx-4060-8' }],
};

// Reconstruct the Qwen2.5 0.5B directory from dimensions and named projections.
// Synthetic metadata only. There is no tokenizer or weight download in this test.
function directory(
  opts: {
    output?: boolean;
    uneven?: boolean;
    omit?: string;
    arch?: string;
    kv?: number;
    recipe?: number;
    window?: number;
    context?: number;
    rope?: boolean;
    ff?: number;
  } = {},
) {
  const arch = opts.arch ?? 'qwen2';
  const ff = opts.ff ?? 4864;
  const metadata: Record<string, string | number> = {
    'general.architecture': arch,
    'general.file_type': opts.recipe ?? 7,
    [arch + '.context_length']: opts.context ?? 32768,
    [arch + '.block_count']: 24,
    [arch + '.embedding_length']: 896,
    [arch + '.feed_forward_length']: ff,
    [arch + '.attention.head_count']: 14,
    [arch + '.attention.head_count_kv']: opts.kv ?? 2,
  };
  if (opts.window) metadata[arch + '.attention.sliding_window'] = opts.window;
  const rows: [string, number[], number][] = [];
  function add(name: string, dim: number[], type = dim.length === 1 ? 0 : 8) {
    if (name !== opts.omit) rows.push([name, dim, type]);
  }
  add('token_embd.weight', [896, 151936]);
  add('output_norm.weight', [896]);
  if (opts.output) add('output.weight', [896, 151936]);
  if (opts.rope) add('rope_freqs.weight', [32]);
  for (let i = 0; i < 24; i++) {
    const b = 'blk.' + i + '.';
    add(b + 'attn_norm.weight', [896]);
    add(b + 'ffn_norm.weight', [896]);
    for (const [letter, width] of [
      ['q', 896],
      ['k', 128],
      ['v', 128],
    ] as const) {
      add(b + 'attn_' + letter + '.weight', [896, width]);
      if (arch === 'qwen2') add(b + 'attn_' + letter + '.bias', [width]);
      if (arch === 'qwen3' && letter !== 'v') add(b + 'attn_' + letter + '_norm.weight', [64]);
    }
    add(b + 'attn_output.weight', [896, 896]);
    add(b + 'ffn_gate.weight', [896, ff], opts.uneven && i === 0 ? 1 : 8);
    add(b + 'ffn_up.weight', [896, ff]);
    add(b + 'ffn_down.weight', [ff, 896]);
  }
  const buffer = Buffer.alloc(128 * 1024);
  let cursor = 0;
  const u32 = (n: number) => {
    cursor = buffer.writeUInt32LE(n, cursor);
  };
  const u64 = (n: number) => {
    cursor = buffer.writeBigUInt64LE(BigInt(n), cursor);
  };
  const string = (s: string) => {
    u64(Buffer.byteLength(s));
    cursor += buffer.write(s, cursor);
  };
  cursor += buffer.write('GGUF');
  u32(3);
  u64(rows.length);
  u64(Object.keys(metadata).length);
  for (const [k, v] of Object.entries(metadata)) {
    string(k);
    if (typeof v === 'number') {
      u32(4);
      u32(v);
    } else {
      u32(8);
      string(v);
    }
  }
  let offset = 0;
  for (const [name, dim, type] of rows) {
    string(name);
    u32(dim.length);
    dim.forEach(u64);
    u32(type);
    u64(offset);
    const elements = dim.reduce((x, y) => x * y, 1);
    offset += Math.ceil((elements * (type === 0 ? 4 : type === 1 ? 2 : 34 / 32)) / 32) * 32;
  }
  return { buffer, size: Math.ceil(cursor / 32) * 32 + offset };
}

function hub(
  t: TestContext,
  opts: Parameters<typeof directory>[0] = {},
  status = 404,
  filename = file,
) {
  const { buffer, size } = directory(opts);
  const urls: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    urls.push(url);
    if (url.includes('/api/models/'))
      return Response.json({
        sha,
        siblings: [{ rfilename: filename, size }],
        cardData: { base_model: 'other/base' },
      });
    if (url.endsWith('/config.json')) return new Response(null, { status });
    assert.equal(
      url,
      'https://huggingface.co/' +
        repo +
        '/resolve/' +
        sha +
        '/' +
        filename.split('/').map(encodeURIComponent).join('/'),
    );
    assert.equal(new Headers(init.headers).get('Range'), 'bytes=0-131071');
    return new Response(buffer, {
      status: 206,
      headers: { 'Content-Range': 'bytes 0-131071/' + size },
    });
  });
  return urls;
}
test('a derived repo missing config.json uses its own pinned GGUF and never requests the parent', async (t) => {
  const urls = hub(t);
  const parsed = await fetchHuggingFaceConfig(repo);
  assert.equal(urls.length, 3);
  assert.equal(urls[1], 'https://huggingface.co/' + repo + '/raw/' + sha + '/config.json');
  assert.equal(parsed.spec.hfRepoId, repo);
  assert.equal(parsed.spec.gguf?.revision, sha);
  assert.equal(parsed.spec.gguf?.filename, file);
  assert.equal(parsed.spec.gguf?.payloadBytes, 525_120_000);
  assert.equal(parsed.spec.gguf?.tensorCount, 290);
  assert.equal(parsed.spec.tieWordEmbeddings, true);
  assert.equal(parsed.detectedQuantId, 'q8_0');
  assert.equal(parsed.maxContext, 32768);
});
test('an explicit GGUF file wins over root config, pins its own revision and counts an untied output', async (t) => {
  const urls = hub(t, { output: true }, 200);
  const parsed = await fetchHuggingFaceConfig(direct);
  assert.equal(urls.length, 2);
  assert.equal(
    urls[0],
    'https://huggingface.co/api/models/' + repo + '/revision/release?blobs=true',
  );
  assert.equal(parsed.spec.gguf?.payloadBytes, 669_763_072);
  assert.equal(parsed.spec.gguf?.tensorCount, 291);
  assert.equal(parsed.spec.tieWordEmbeddings, false);
});

function stateFor(spec: CalculatorState['customModel']): CalculatorState {
  return {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: 'custom',
    customModel: spec,
    gpuId: 'rtx-4060-8',
    quantId: 'q8_0',
    gpuReserveGiB: 0.2,
    hostRamGB: 64,
    hostReserveGiB: 1.5,
    contextLength: 8192,
  };
}
const request = {
  engineId: 'llamacpp',
  quantId: 'q8_0',
  contextLength: 8192,
  kvPrecisionId: 'fp16',
  batchSize: 1,
} as const;

for (const output of [false, true]) {
  test(
    'payload is conserved with a ' +
      (output ? 'separate' : 'tied') +
      ' output across one and two GPUs and the CPU',
    async (t) => {
      hub(t, { output });
      const { spec } = await fetchHuggingFaceConfig(repo);
      const model = resolveModel('custom', spec);
      const base = stateFor(spec);
      assert.ok(calculatorShareRestriction(base));
      const calc = calculateVramBreakdown(base);
      const lab = simulateRigRun(rig, model, request);
      assert.equal(calc.unsupportedReason, null);
      assert.ok(lab.engineCompatible);
      assert.equal(calc.runCommand, lab.runCommand);
      assert.match(lab.runCommand, /-m "path\/to\/quants\/test Q8_0\.gguf"/);
      assert.deepEqual(calc.singleLlama, lab.singleLlama);
      assert.equal(calc.hostMemory?.weightsBytes, 144_643_072);
      assert.equal(calc.residentMemory?.allocations.weightsBytes, 525_120_000);
      assert.equal(calc.residentMemory?.allocations.cacheBytes, 8192 * 24 * 2 * 2 * 64 * 2);
      const stored = output ? 669_763_072 : 525_120_000;
      assert.equal(computeInferenceWeightBuckets(model, 'q8_0').totalWeightsGB * GiB, stored);
      assert.equal(
        calculateVramBreakdown({ ...base, offloadLayers: 24 }).hostMemory?.weightsBytes,
        stored,
      );
      const dual = calculateVramBreakdown({
        ...base,
        gpuCount: 2,
        gpuReserveGiB: undefined,
        gpuReservesGiB: [0.2, 0.15],
      });
      const split = simulateRigRun({ ...rig, gpus: [...rig.gpus, ...rig.gpus] }, model, {
        ...request,
        offloadMode: 'vram_only',
        forceAllGpus: true,
      });
      assert.equal(dual.devicePlan?.weightsBytes, 525_120_000);
      assert.equal(dual.devicePlan?.host?.weightsBytes, 144_643_072);
      assert.deepEqual(split.devicePlan, dual.devicePlan);
      assert.equal(split.runCommand, dual.runCommand);
    },
  );
}
test('unequal mixed-precision blocks move with their own exact tensor storage', async (t) => {
  hub(t, { uneven: true });
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base = stateFor(spec);
  const extra = 4864 * 896 * (2 - 34 / 32);
  const layer = 15_853_056;
  for (let k = 0; k < 24; k++) {
    const calc = calculateVramBreakdown({ ...base, offloadLayers: k });
    const transferred = k * layer + (k ? extra : 0);
    assert.equal(calc.displayOffloadedLayersGB, Math.round((transferred / GiB) * 100) / 100);
    assert.equal(calc.hostMemory?.weightsBytes, 144_643_072 + transferred);
    assert.equal(calc.residentMemory?.allocations.weightsBytes, 525_120_000 + extra - transferred);
  }
  const dual = calculateVramBreakdown({
    ...base,
    gpuCount: 2,
    gpuReserveGiB: undefined,
    gpuReservesGiB: [0.2, 0.15],
  });
  const first = dual.devicePlan!.devices[0];
  assert.equal(first.memory.allocations.weightsBytes, first.layerCount * layer + extra);
  assert.equal(dual.devicePlan!.weightsBytes, 525_120_000 + extra);
});
test('shared RoPE data has one copy on each active layer device', async (t) => {
  hub(t, { arch: 'llama', rope: true });
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base = stateFor(spec);
  const single = calculateVramBreakdown(base);
  const mixed = calculateVramBreakdown({ ...base, offloadLayers: 3 });
  const pair = calculateVramBreakdown({
    ...base,
    gpuCount: 2,
    gpuReserveGiB: undefined,
    gpuReservesGiB: [0.2, 0.15],
  });
  assert.equal(spec.gguf!.sharedBytes, 128);
  const total = spec.gguf!.payloadBytes + 144_643_072;
  assert.equal(
    single.hostMemory!.weightsBytes + single.residentMemory!.allocations.weightsBytes,
    total,
  );
  assert.equal(
    mixed.hostMemory!.weightsBytes + mixed.residentMemory!.allocations.weightsBytes,
    total + 128,
  );
  assert.equal(pair.devicePlan!.host!.weightsBytes + pair.devicePlan!.weightsBytes, total + 128);
});
test('the optimizer, manual launches and model ranking preserve file identity', async (t) => {
  hub(t, { arch: 'qwen3' });
  const { spec } = await fetchHuggingFaceConfig(repo);
  const model = resolveModel('custom', spec);
  const base = stateFor(spec);
  for (const patch of [
    { quantId: 'q4_k_m' },
    { runtime: 'vllm' },
    { mode: 'qlora' },
    { batchSize: 2 },
    { contextLength: 65536 },
  ] as const) {
    const calc = calculateVramBreakdown({ ...base, ...patch });
    assert.match(calc.unsupportedReason!, /GGUF/);
    assert.doesNotMatch(calc.runCommand, /llama-cli|vllm serve/);
    assert.equal(calc.estimatedTokPerSec, null);
    assert.equal(calc.maxSafeContextTokens, 0);
  }
  const wrong = simulateRigRun(rig, model, { ...request, quantId: 'q4_k_m' });
  assert.equal(wrong.engineCompatible, false);
  const result = solveOptimalRecipes(rig, model, {
    targetContext: 8192,
    includeAllCandidates: true,
    minUsableTokPerSec: 0,
  });
  assert.ok(result.allCandidates.length > 0);
  const rank = rankModelsForRig(rig, [model], { targetContext: 8192 });
  assert.equal(rank.fitsInVram.length, 1);
  for (const sim of [...result.allCandidates, rank.fitsInVram[0].bestRecipe.simulation]) {
    assert.equal(sim.config.quantId, 'q8_0');
    assert.equal(sim.config.engineId, 'llamacpp');
    assert.equal(sim.model.gguf?.revision, sha);
    assert.equal(sim.model.gguf?.filename, file);
  }
});
test('a file name cannot add shell commands to the local launch template', async (t) => {
  hub(t, {}, 404, 'my-$(echo bad).gguf');
  const { spec } = await fetchHuggingFaceConfig(repo);
  const result = calculateVramBreakdown(stateFor(spec));
  assert.match(result.runCommand, /-m "path\/to\/model\.gguf"/);
  assert.doesNotMatch(result.runCommand, /echo bad/);
});
for (const [title, options] of [
  ['missing projections', { omit: 'blk.6.attn_v.weight' }],
  ['unsupported architecture', { arch: 'qwen3moe' }],
  ['inconsistent KV geometry', { kv: 7 }],
  ['differing file type', { recipe: 15 }],
  ['sliding attention', { window: 4096 }],
  ['context below the current supported minimum', { context: 1024 }],
] as const) {
  test('an import with ' + title + ' cannot silently inherit the base model', async (t) => {
    const urls = hub(t, options);
    await assert.rejects(fetchHuggingFaceConfig(repo), /Cannot verify this GGUF/);
    assert.equal(urls.length, 3);
  });
}
test('a gated config never triggers alternate artifact reads', async (t) => {
  const urls = hub(t, {}, 403);
  await assert.rejects(fetchHuggingFaceConfig(repo), /gated/);
  assert.equal(urls.length, 2);
});
test('a user-pinned file cannot silently move to a different Hub commit', async (t) => {
  const urls = hub(t);
  await assert.rejects(
    fetchHuggingFaceConfig(direct.replace('release', 'f'.repeat(40))),
    /revision differs/,
  );
  assert.equal(urls.length, 1);
});
test('a card base_model is a hint for missing architecture, never an inferred configuration', async (t) => {
  const urls: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    urls.push(url);
    if (url.includes('/api/models/'))
      return Response.json({
        sha,
        siblings: [{ rfilename: 'model.safetensors' }],
        cardData: { base_model: ['other/base'] },
      });
    return new Response(null, { status: 404 });
  });
  await assert.rejects(fetchHuggingFaceConfig(repo), /other\/base.*may differ/);
  assert.equal(urls.length, 2);
});
for (const route of ['tree/release', 'blob/release/config.json', 'raw/release/config.json']) {
  test('a revision link preserves ' + route + ' during a missing-config import', async (t) => {
    const urls = hub(t);
    await fetchHuggingFaceConfig('https://huggingface.co/' + repo + '/' + route);
    assert.equal(
      urls[0],
      'https://huggingface.co/api/models/' + repo + '/revision/release?blobs=true',
    );
    assert.equal(urls[1], 'https://huggingface.co/' + repo + '/raw/' + sha + '/config.json');
  });
}
test('a subdirectory cannot accidentally select a GGUF in another folder', async (t) => {
  const urls = hub(t);
  await assert.rejects(
    fetchHuggingFaceConfig('https://huggingface.co/' + repo + '/tree/main/other'),
    /file/i,
  );
  assert.deepEqual(urls, []);
});
test('failed revision lookup cannot fall back to main', async (t) => {
  const urls: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    urls.push(url);
    return new Response(null, { status: 404 });
  });
  await assert.rejects(
    fetchHuggingFaceConfig('https://huggingface.co/' + repo + '/tree/release'),
    /revision/i,
  );
  assert.equal(urls.length, 1);
});
test('unavailable batch sizes never generate an unrelated upgrade or quant suggestion', async (t) => {
  hub(t);
  const parsed = await fetchHuggingFaceConfig(repo);
  const model = resolveModel('custom', parsed.spec);
  const opts = { batchSize: 2, targetContext: 8192 };
  const result = solveOptimalRecipes(rig, model, opts);
  assert.equal(result.feasibleCount, 0);
  const diag = result.cannotFitDiagnostic!;
  assert.match(diag.explanation, /one sequence/);
  assert.equal(diag.minRamNeededGB, null);
  assert.equal(diag.minVramNeededGB, null);
  assert.doesNotMatch(JSON.stringify(diag), /IQ2_S|Q4_K_M|overflow/);
  assert.ok(
    compareAllRuntimesForRig(rig, model, opts, result).every(
      (r) => !r.eligible && /GGUF/.test(r.reason),
    ),
  );
  assert.deepEqual(
    compareAllRuntimesForRig(rig, model, { targetContext: 8192 })
      .filter((r) => r.eligible)
      .map((r) => r.engine.id),
    ['llamacpp'],
  );
});
test('insufficient RAM explains the actual selected file and rejects alternative weight recipes', async (t) => {
  hub(t, { ff: 262144 });
  const parsed = await fetchHuggingFaceConfig(repo);
  const model = resolveModel('custom', parsed.spec);
  const result = solveOptimalRecipes({ ...rig, hostRamGB: 8 }, model, { targetContext: 8192 });
  assert.equal(result.feasibleCount, 0);
  const diag = result.cannotFitDiagnostic!;
  assert.match(diag.explanation, /Q8_0/);
  assert.match(diag.explanation, /short|exceed/i);
  assert.doesNotMatch(JSON.stringify(diag), /IQ2_S|Q4_K_M/);
  const base = { ...stateFor(parsed.spec), hostRamGB: 8 };
  const failed = calculateVramBreakdown(base);
  assert.equal(failed.status, 'oom');
  assert.equal(failed.cpuFriendlyHint, null);
  for (const f of failed.smartFixes) {
    assert.ok(f.patch.quantId === undefined || f.patch.quantId === 'q8_0');
    const fixed = calculateVramBreakdown({ ...base, ...f.patch });
    assert.equal(fixed.unsupportedReason, null);
    assert.notEqual(fixed.status, 'oom');
  }
});
