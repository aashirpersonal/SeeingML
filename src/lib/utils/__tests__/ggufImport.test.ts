// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { planLlamaCudaLoad } from '../../inference/llamaCudaLoad';
import { readLlamaDirectory } from '../../inference/llamaDirectory';
import { planLlamaWeightStorage } from '../../inference/llamaWeightStorage';
import { planCpuLlama } from '../../inference/llamaLayers';
import { cpuExecution, cpuExecutionProfile } from '../../inference/llamaCpu';
import { modelFromGguf } from '../../inference/ggufModel';
import { readGgufHeader } from '../../inference/ggufReader';
import { tensorPaddingBytes, usesPaddedBuffers } from '../../inference/llamaAllocation';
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
    layers?: number;
    uneven?: boolean;
    mixedQwen?: boolean;
    types?: Record<string, number>;
    fusedQkv?: boolean;
    omit?: string;
    arch?: string;
    kv?: number;
    recipe?: number;
    window?: number;
    context?: number;
    rope?: boolean;
    ff?: number;
    causal?: boolean | number;
    vocab?: number;
    vocabOut?: number;
  } = {},
) {
  const arch = opts.arch ?? 'qwen2';
  const ff = opts.ff ?? 4864;
  const metadata: Record<string, string | number | boolean> = {
    'general.architecture': arch,
    'general.file_type': opts.recipe ?? (opts.mixedQwen ? 15 : 7),
    [arch + '.context_length']: opts.context ?? 32768,
    [arch + '.block_count']: opts.layers ?? 24,
    [arch + '.embedding_length']: 896,
    [arch + '.feed_forward_length']: ff,
    [arch + '.attention.head_count']: 14,
    [arch + '.attention.head_count_kv']: opts.kv ?? 2,
  };
  if (opts.causal !== undefined) metadata[arch + '.attention.causal'] = opts.causal;
  if (opts.vocabOut !== undefined) metadata[arch + '.vocab_size_out'] = opts.vocabOut;
  if (opts.window) metadata[arch + '.attention.sliding_window'] = opts.window;
  const rows: [string, number[], number][] = [];
  function add(name: string, dim: number[], type = dim.length === 1 ? 0 : 8) {
    if (opts.mixedQwen && dim.length === 2 && name.startsWith('blk.')) {
      // Actual Q4_K_M table in Ollama qwen2.5:0.5b, digest c5396e06af29.
      // The exporter selected high-precision tensors in file traversal order.
      const high = [0, 1, 3, 6, 7, 8, 9, 10, 13, 16, 19, 21].includes(Number(name.split('.')[1]));
      type = name.endsWith('ffn_down.weight')
        ? high
          ? 14
          : 12
        : name.endsWith('attn_v.weight') && high
          ? 8
          : 6;
    }
    if (opts.recipe === 1 && dim.length === 2) type = 1;
    if (name !== opts.omit) rows.push([name, dim, opts.types?.[name] ?? type]);
  }
  add('token_embd.weight', [896, opts.vocab ?? 151936]);
  add('output_norm.weight', [896]);
  if (opts.output) add('output.weight', [896, opts.vocab ?? 151936]);
  if (opts.rope) add('rope_freqs.weight', [32]);
  for (let i = 0; i < (opts.layers ?? 24); i++) {
    const b = 'blk.' + i + '.';
    add(b + 'attn_norm.weight', [896]);
    add(b + 'ffn_norm.weight', [896]);
    if (opts.fusedQkv) {
      add(b + 'attn_qkv.weight', [896, 1152]);
    } else {
      for (const [letter, width] of [
        ['q', 896],
        ['k', 128],
        ['v', 128],
      ] as const) {
        add(b + 'attn_' + letter + '.weight', [896, width]);
        if (arch === 'qwen2') add(b + 'attn_' + letter + '.bias', [width]);
        if (arch === 'qwen3' && letter !== 'v') add(b + 'attn_' + letter + '_norm.weight', [64]);
      }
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
    if (typeof v === 'boolean') {
      u32(7);
      buffer[cursor++] = Number(v);
    } else if (typeof v === 'number') {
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
    const bytes: Record<number, number> = {
      0: 4,
      1: 2,
      6: 22 / 32,
      8: 34 / 32,
      12: 144 / 256,
      14: 210 / 256,
      20: 18 / 32,
    };
    offset += Math.ceil((elements * bytes[type]) / 32) * 32;
  }
  return { buffer, size: Math.ceil(cursor / 32) * 32 + offset };
}

function inventory(opts: Parameters<typeof directory>[0]) {
  const { buffer, size } = directory(opts);
  return modelFromGguf(repo, sha, {
    filename: file,
    fileSize: size,
    header: readGgufHeader(buffer, size),
  }).gguf;
}

test('causal text plans require one vocabulary for the input and logit row', () => {
  assert.ok(inventory({ causal: true, vocabOut: 151936 }).prompt);
  for (const causal of [false, 0, 1]) assert.throws(() => inventory({ causal }), /causal/);
  assert.throws(() => inventory({ vocabOut: 151935 }));
});

test('Qwen2 load orders separate query, key and value biases before the attention output', () => {
  const { buffer, size } = directory({});
  const load = planLlamaCudaLoad(
    { repoId: repo, revision: sha, filename: file, headerBytes: buffer, fileSize: size },
    1,
    { mode: 'mmap', pageBytes: 4096 },
  );
  assert.deepEqual(
    load.gpu.slice(5, 10).map((t) => t.name),
    ['v.weight', 'q.bias', 'k.bias', 'v.bias', 'output.weight'].map((s) => 'blk.1.attn_' + s),
  );
  assert.equal(load.duplicatePayloadBytes, load.cpu[0].payloadBytes);
  assert.equal(
    load.upload.payloadBytes + load.hostPayloadBytes - load.duplicatePayloadBytes,
    inventory({}).payloadBytes,
  );
});

test('GGUF prompt observations follow projection types, including the tied output', () => {
  const base = { architecture: 'qwen2', normScratch: true, matchedGateLayers: 24 };
  assert.deepEqual(inventory({}).prompt, base);
  assert.deepEqual(inventory({ mixedQwen: true }).prompt, { ...base, matchedGateLayers: 0 });
  assert.deepEqual(inventory({ types: { 'blk.7.ffn_up.weight': 6 } }).prompt, {
    ...base,
    matchedGateLayers: 23,
  });
  assert.equal(inventory({ ff: 4896 }).prompt?.matchedGateLayers, 0);
  assert.deepEqual(inventory({ arch: 'qwen3', recipe: 1 }).prompt, {
    architecture: 'qwen3',
    normScratch: false,
    matchedGateLayers: 0,
  });
  const types = { 'token_embd.weight': 1 };
  assert.equal(inventory({ types }).prompt, undefined);
  assert.deepEqual(inventory({ types, output: true }).prompt, base);
});

test('mixed projections and alternative graph layouts remain importable without a prompt profile', () => {
  const cases: Parameters<typeof directory>[0][] = [
    { uneven: true },
    { types: { 'blk.21.attn_k.weight': 1 } },
    { types: { 'blk.0.attn_q.bias': 1 } },
    { types: { 'blk.9.ffn_norm.weight': 1 } },
    { arch: 'qwen3', types: { 'blk.0.attn_k_norm.weight': 1 } },
    { omit: 'blk.0.attn_q.bias' },
    { arch: 'llama', fusedQkv: true },
  ];
  for (const opts of cases) assert.equal(inventory(opts).prompt, undefined);
});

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
      // Qwen2, FP16 cache. The 4,096-cell native reservation grows by
      // one FP16 mask page per additional block of 256 cells.
      assert.equal(calc.singleLlama?.workspace.devices[0].graphReservationBytes,
        41_433_216 + 4096 * 512 * 2);
      assert.equal(calc.hostMemory?.weightsBytes, 144_643_072);
      assert.equal(calc.residentMemory?.allocations.weightsBytes, 525_120_000 + 46_336);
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
      assert.equal(dual.devicePlan?.weightsBytes, 525_120_000 + 46_336);
      assert.equal(dual.devicePlan?.host?.weightsBytes, 144_643_072);
      assert.deepEqual(split.devicePlan, dual.devicePlan);
      assert.equal(split.runCommand, dual.runCommand);

      const prefix = { ...base, gpuCount: 2, gpuReserveGiB: undefined, gpuReservesGiB: [0.2, 0.15] };
      const partial = calculateVramBreakdown({ ...prefix, offloadLayers: 23 });
      assert.equal(partial.hostMemory?.weightsBytes, 144_643_072 + 23 * 15_853_056);
      assert.equal(partial.devicePlan?.devices[1].memory.allocations.cacheBytes, 0);
      assert.match(partial.runCommand, /-ngl 2 .*--tensor-split 1,1 .*--no-op-offload/);
      const cpu = calculateVramBreakdown({ ...prefix, offloadLayers: 24 });
      assert.equal(cpu.hostMemory?.weightsBytes, stored);
      assert.equal(cpu.devicePlan?.requiredBytes, 0);
      assert.match(cpu.runCommand, /--device none/);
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
    assert.match(calc.runCommand, /--no-op-offload/);
    assert.doesNotMatch(calc.runCommand, /--device none/);
    const transferred = k * layer + (k ? extra : 0);
    assert.equal(calc.displayOffloadedLayersGB, Math.round((transferred / GiB) * 100) / 100);
    assert.equal(calc.hostMemory?.weightsBytes, 144_643_072 + transferred);
    assert.equal(
      calc.residentMemory?.allocations.weightsBytes,
      525_120_000 + extra - transferred + (24 - k) * 1920 + 256 - (k === 0 ? 256 : 0),
    );
  }
  const dual = calculateVramBreakdown({
    ...base,
    gpuCount: 2,
    gpuReserveGiB: undefined,
    gpuReservesGiB: [0.2, 0.15],
  });
  const first = dual.devicePlan!.devices[0];
  assert.equal(
    first.memory.allocations.weightsBytes,
    first.layerCount * (layer + 1920) + extra - 256,
  );
  assert.equal(dual.devicePlan!.weightsBytes, 525_120_000 + extra + 46_336 - 256);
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
    total + 46_336,
  );
  assert.equal(
    mixed.hostMemory!.weightsBytes + mixed.residentMemory!.allocations.weightsBytes,
    total + 128 + 46_336 - 3 * 1920,
  );
  assert.equal(
    pair.devicePlan!.host!.weightsBytes + pair.devicePlan!.weightsBytes,
    total + 128 + 46_336,
  );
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

test('CUDA padding follows tensor geometry and GPU layers, leaving stored and host bytes intact', async (t) => {
  hub(t);
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base = stateFor(spec);
  const model = resolveModel('custom', spec);
  // Each Q8_0 block has six 896-wide matrices (+256 each) and one
  // 4864-wide matrix (+384). The tied output adds another 256 on CUDA.
  for (const k of [0, 1, 11, 23, 24]) {
    for (const kvPrecisionId of ['q4', 'q8', 'fp16'] as const) {
      const gpu = 24 - k;
      const size = { q4: 18, q8: 34, fp16: 64 }[kvPrecisionId];
      const rotation = kvPrecisionId === 'fp16' ? 0 : 32768;
      const hostTable = kvPrecisionId === 'fp16' ? 0 : 16384;
      const perLayer = (8192 * 2 * 128 * size) / 32 + rotation;
      const extra = { q4: 512, q8: 1024, fp16: 0 }[kvPrecisionId];
      const calc = calculateVramBreakdown({ ...base, offloadLayers: k, kvPrecisionId });
      const p = calc.singleLlama!;
      assert.equal(p.host.weightsBytes, k === 24 ? 525120000 : 144643072 + k * 15853056);
      assert.equal(p.host.cacheBytes, k * perLayer + hostTable);
      assert.equal(p.memory.allocations.cacheBytes, gpu * (perLayer + extra));
      assert.equal(p.blockCacheBytes, 24 * perLayer + gpu * extra);
      assert.equal(
        p.memory.allocations.weightsBytes,
        gpu ? gpu * (15853056 + 1920) + 144643072 + 3584 + 256 : 0,
      );
      if (!k) {
        const lab = simulateRigRun(rig, model, { ...request, kvPrecisionId });
        assert.deepEqual(lab.singleLlama, p);
      }
    }
  }
  assert.equal(spec.gguf!.payloadBytes, 525120000);
  // HIP and SYCL apply the same row and buffer alignment.
  for (const gpuId of ['rx-7900-xtx-24', 'arc-a770-16']) {
    const peer = calculateVramBreakdown({ ...base, gpuId, kvPrecisionId: 'q8' });
    assert.equal(peer.singleLlama!.memory.allocations.weightsBytes, 525120000 + 46336);
    assert.equal(peer.singleLlama!.memory.allocations.cacheBytes, 24 * (8192 * 272 + 32768 + 1024));
  }
});

test('one byte below a padded CUDA plan requires offload and exceeds the fixed budget', async (t) => {
  hub(t);
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base = { ...stateFor(spec), kvPrecisionId: 'q8' as const };
  const work = calculateVramBreakdown(base).singleLlama!.memory.allocations.workspaceBytes;
  const expected = 525120000 + 46336 + 24 * (8192 * 272 + 32768 + 1024) + work;
  for (const margin of [-1, 0, 1]) {
    const gpuReserveGiB = 8 - (expected + margin) / GiB;
    const calc = calculateVramBreakdown({ ...base, gpuReserveGiB });
    const plan = calc.singleLlama!;
    assert.equal(plan.memory.marginBytes, margin);
    assert.equal(plan.minimumHostLayers, margin < 0 ? 1 : 0);
    assert.equal(plan.status, margin < 0 ? 'oom' : 'tight');
    assert.equal(plan.maxContext, margin < 0 ? 7936 : 8192);
  }
});

test('ordinary CUDA allocations pad one final row, then align the tensor', () => {
  assert.equal(tensorPaddingBytes(432, 256, 144 / 256), 640 - 432);
  assert.equal(tensorPaddingBytes(121856, 896, 34 / 32), 256);
  assert.equal(tensorPaddingBytes(544, 512, 34 / 32), 96);
  assert.equal(tensorPaddingBytes(260, 65), 124);
  assert.equal(tensorPaddingBytes(128, 32), 0);
  assert.equal(usesPaddedBuffers({ id: 'custom', vendor: 'nvidia' }), false);
});

test('Qwen mixed GGUF storage differs from the reported CUDA buffer by 26,368 bytes', async (t) => {
  // https://github.com/ollama/ollama/issues/9031#issuecomment-2654855072
  // This is a tensor allocation comparison. The older runner had four slots.
  hub(t, { mixedQwen: true }, 404, 'qwen-Q4_K_M.gguf');
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base: CalculatorState = { ...stateFor(spec), quantId: 'q4_k_m', gpuId: 'h200-141' };
  const calc = calculateVramBreakdown(base);
  const plan = calc.singleLlama!;
  assert.equal(spec.gguf!.tensorCount, 290);
  assert.equal(spec.gguf!.payloadBytes, 391_859_712);
  assert.equal(plan.memory.allocations.weightsBytes, 391_886_080);
  assert.equal(plan.host.weightsBytes, 144_643_072);
  assert.equal(plan.memory.allocations.cacheBytes, 96 * 1024 ** 2);
  assert.equal((spec.gguf!.payloadBytes / 1024 ** 2).toFixed(2), '373.71');
  assert.equal((plan.memory.allocations.weightsBytes / 1024 ** 2).toFixed(2), '373.73');
  // Block 2 is ordinary. Block 3 has Q6_K down and Q8_0 value projections.
  const two = calculateVramBreakdown({ ...base, offloadLayers: 2 }).singleLlama!;
  const three = calculateVramBreakdown({ ...base, offloadLayers: 3 }).singleLlama!;
  const four = calculateVramBreakdown({ ...base, offloadLayers: 4 }).singleLlama!;
  assert.equal(three.host.weightsBytes - two.host.weightsBytes, 9_717_248);
  assert.equal(four.host.weightsBytes - three.host.weightsBytes, 10_883_840);
  assert.equal(
    two.memory.allocations.weightsBytes - three.memory.allocations.weightsBytes,
    9_717_248 + 1024,
  );
  assert.equal(
    three.memory.allocations.weightsBytes - four.memory.allocations.weightsBytes,
    10_883_840 + 1152,
  );
});

test('two CUDA devices charge local cache padding and a single output, including context jumps', async (t) => {
  hub(t);
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base = stateFor(spec);
  for (const contextLength of [8191, 8192, 8193]) {
    const calc = calculateVramBreakdown({
      ...base,
      contextLength,
      kvPrecisionId: 'q4',
      gpuCount: 2,
      gpuReserveGiB: undefined,
      gpuReservesGiB: [0.2, 0.15],
    });
    const lab = simulateRigRun(
      { ...rig, gpus: [...rig.gpus, ...rig.gpus] },
      resolveModel('custom', spec),
      {
        ...request,
        contextLength,
        kvPrecisionId: 'q4',
        offloadMode: 'vram_only',
        forceAllGpus: true,
      },
    );
    const plan = calc.devicePlan!;
    assert.deepEqual(plan, lab.devicePlan);
    assert.equal(plan.weightsBytes, 525120000 + 46336);
    const local = (contextLength > 8192 ? 8448 : 8192) * 144 + 32768 + 512;
    assert.equal(plan.cacheBytes, 24 * local);
    plan.devices.forEach(({ layerCount, memory }, i) => {
      assert.equal(memory.allocations.cacheBytes, layerCount * local);
      assert.equal(
        memory.allocations.weightsBytes,
        layerCount * (15853056 + 1920) + (i === 1 ? 144643072 + 3584 + 256 : 0),
      );
    });
  }
});

test('an output-only GPU has no cache or shared rotation frequencies', async (t) => {
  hub(t, { arch: 'llama', rope: true, layers: 4 });
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base = stateFor(spec);
  const plan = calculateVramBreakdown({
    ...base,
    gpuCount: 4,
    gpuReserveGiB: undefined,
  }).devicePlan!;
  assert.deepEqual(
    plan.devices.map((d) => d.layerCount),
    [2, 1, 1, 0],
  );
  const output = plan.devices[3].memory.allocations;
  assert.equal(output.cacheBytes, 0);
  assert.equal(output.weightsBytes, 144_643_072 + 3584 + 256);
  // Only the final projection runs here. The preceding GPU attends on all
  // 512 rows but executes the final feed-forward block on just one row.
  assert.equal(plan.workspace?.devices[3].graphFloorBytes, 4 * (5 * 896 + 151936));
  assert.equal(plan.workspace?.devices[2].graphFloorBytes,
    4 * (512 * (8192 * 2 + 20 + 4 * 896) + 4) + 512 * 8 * 896);
});

test('matrix directory controls CPU conversion and conditional tied-head copies', async (t) => {
  hub(t);
  const { spec } = await fetchHuggingFaceConfig(repo);
  const model = resolveModel('custom', spec);
  const weights = computeInferenceWeightBuckets(model, 'q8_0');
  assert.deepEqual(weights.gguf?.cpuMatrices?.blocks[0], [8, 8, 8, 8, 8, 8, 8]);
  const dispatch = { batchThreads: 4, decodeThreads: 2, blas: true, kernel: 'neon-repack' } as const;
  const profile = cpuExecutionProfile(model, weights, 'fp16', 24)!;
  const packed = cpuExecution(profile, 512, dispatch)!;
  assert.equal(packed.source, 'directory');
  assert.equal(packed.extraWeightBytes, 144_643_072);
  assert.equal(packed.workerBytes, (4864 * 512 * 34) / 32 + 4 * 64);
  assert.equal(packed.blasBytes, 0);
  const cpu = planCpuLlama(model, weights, 'fp16', 8192, 2, dispatch)!;
  assert.equal(cpu.host.weightsBytes, weights.totalWeightsGB * GiB + 144_643_072);
  const exact = planCpuLlama(model, weights, 'fp16', 8192, cpu.host.requiredBytes / GiB, dispatch)!;
  assert.equal(exact.maxContext, 8192);
  assert.equal(exact.host.marginBytes, 0);
  assert.equal(planCpuLlama(model, weights, 'fp16', 8193,
    cpu.host.requiredBytes / GiB, dispatch)?.host.status, 'oom');
  const plain = cpuExecution(profile, 512, { ...dispatch, kernel: 'plain' })!;
  assert.equal(plain.extraWeightBytes, 0);
  assert.equal(plain.blasBytes, 4 * 896 * 4864);
  const mixed = { ...weights, gguf: inventory({ mixedQwen: true }) };
  assert.deepEqual(mixed.gguf.cpuMatrices?.blocks[0], [6, 6, 8, 6, 6, 6, 14]);
  const prefix = cpuExecutionProfile(model, mixed, 'q4', 1)!;
  const avx = cpuExecution(prefix, 512, { ...dispatch, blas: false, kernel: 'avx2-repack' })!;
  assert.equal(avx.workerBytes, (4864 * 512 * 292) / 256 + 64 + 4 * (524288 + 64));
  assert.equal(cpuExecution(prefix, 512, dispatch)?.extraWeightBytes, 0);
});

test('the offload verdict distinguishes layer payload from total host or shared memory', async (t) => {
  hub(t);
  const { spec } = await fetchHuggingFaceConfig(repo);
  const base = { ...stateFor(spec), offloadLayers: 11, kvPrecisionId: 'q8' as const };
  const result = calculateVramBreakdown(base);
  assert.equal(result.displayOffloadedLayersGB, 0.16);
  assert.equal(
    result.hostMemory?.workspaceBytes,
    512 * (8192 * 2 + 36 + 4 * (5 * 896 + 3 * 4864)) + 32 + 4 * (151936 * 2 + 2048) + (4864 * 512 * 34) / 32 + 64,
  );
  assert.match(result.verdict, /11 CPU layers, 0.37 GiB total host RAM/);
  const shared = calculateVramBreakdown({ ...base, gpuId: 'mac-mini-m4-24' });
  assert.match(shared.verdict, /11 CPU layers in shared memory/);
  assert.doesNotMatch(shared.verdict, /0 GB system RAM/);
});

test('mixed-vendor Vulkan splits exclude CUDA padding in either device order', async (t) => {
  hub(t);
  const { spec } = await fetchHuggingFaceConfig(repo);
  const model = resolveModel('custom', spec);
  const pair = [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rx-7900-xtx-24' }];
  for (const gpus of [pair, [...pair].reverse()]) {
    const lab = simulateRigRun({ ...rig, gpus }, model, {
      ...request,
      kvPrecisionId: 'q8',
      offloadMode: 'vram_only',
      forceAllGpus: true,
    });
    assert.match(lab.runCommand, /GGML_VULKAN/);
    assert.equal(lab.devicePlan!.weightsBytes, 525_120_000);
    assert.equal(lab.devicePlan!.cacheBytes, 54_263_808);
  }
});

function storageFile(opts: Parameters<typeof directory>[0] = {}) {
  const { buffer, size } = directory(opts);
  return { repoId: repo, revision: sha, filename: file, headerBytes: buffer, fileSize: size };
}

const cpuWeights = {
  devices: 'none',
  gpuLayers: 0,
  noHost: false,
  repack: true,
  kernel: 'neon-repack',
  mode: 'mmap',
} as const;

test('CPU repacking replaces ordinary matrices and duplicates only the tied Q8_0 head', () => {
  const dir = readLlamaDirectory(storageFile());
  const mapped = planLlamaWeightStorage(dir, cpuWeights);
  assert.equal(dir.payloadBytes, 525120000);
  assert.equal(mapped.hostBytes, 669763072);
  assert.equal(mapped.duplicatePayloadBytes, 144643072);
  assert.equal(mapped.repackBytes, 524833792);
  assert.equal(mapped.repackReadBytes, 0);
  assert.equal(mapped.deviceBytes, 0);
  assert.deepEqual(
    mapped.tensors.filter((t) => t.name === 'token_embd.weight').map((t) => t.buffer),
    ['CPU_Mapped', 'CPU_REPACK'],
  );
  const buffered = planLlamaWeightStorage(dir, { ...cpuWeights, mode: 'buffered' });
  assert.equal(buffered.hostBytes, mapped.hostBytes);
  assert.equal(buffered.repackReadBytes, 144643072);
  assert.equal(buffered.mappedRanges.length, 0);
  const projected = planLlamaWeightStorage(dir, { ...cpuWeights, mode: 'projection' });
  assert.equal(projected.fitHostWeightBytes, 144929280);
  assert.equal(projected.repackReadBytes, 0);
  const untied = readLlamaDirectory(storageFile({ output: true }));
  assert.equal(planLlamaWeightStorage(untied, cpuWeights).duplicatePayloadBytes, 0);
});

test('CUDA host preference survives zero GPU layers and a failed host pin', () => {
  const dir = readLlamaDirectory(storageFile());
  const cuda = { ...cpuWeights, devices: 'cuda' } as const;
  for (const options of [
    { ...cpuWeights, repack: false },
    { ...cpuWeights, kernel: 'avx2-repack' as const },
    cuda,
    { ...cuda, mode: 'buffered' as const, host: 'pageable' as const },
    { ...cuda, mode: 'buffered' as const, host: 'pinned' as const },
  ]) {
    const plan = planLlamaWeightStorage(dir, options);
    assert.equal(plan.duplicatePayloadBytes, 0);
    assert.equal(plan.repackBytes, 0);
    assert.equal(plan.hostBytes, dir.payloadBytes);
    assert.equal(plan.tensors[0].uses, 2);
  }
  assert.equal(
    planLlamaWeightStorage(dir, { ...cuda, kernel: 'avx512-repack' }).kernel,
    'avx-tiled',
  );
  const bypass = planLlamaWeightStorage(dir, { ...cuda, noHost: true });
  assert.equal(bypass.duplicatePayloadBytes, 144643072);
  assert.equal(bypass.repackBytes, 524833792);
});

test('the output and shared rotary factors cross device boundaries independently', () => {
  const dir = readLlamaDirectory(storageFile({ arch: 'llama', rope: true }));
  const policy = { ...cpuWeights, devices: 'cuda', gpuLayers: 1 } as const;
  const head = planLlamaWeightStorage(dir, policy);
  assert.equal(head.hostPayloadBytes, dir.payloadBytes - 896 * 4);
  assert.equal(head.duplicatePayloadBytes, 144643072);
  assert.equal(head.devicePayloadBytes, 144643072 + 896 * 4);
  const split = planLlamaWeightStorage(dir, { ...policy, gpuLayers: 3 });
  assert.equal(split.duplicatePayloadBytes, 144643072 + 128);
  assert.deepEqual(
    split.tensors.filter((t) => t.name === 'rope_freqs.weight').map((t) => t.uses),
    [22, 2],
  );
  assert.throws(
    () => inventory({ arch: 'llama', rope: true, types: { 'rope_freqs.weight': 1 } }),
    /F32/,
  );
});

test('IQ4_NL lookup and output can fall back to CPU in separate contexts', () => {
  const source = storageFile({ types: { 'token_embd.weight': 20 } });
  const dir = readLlamaDirectory(source);
  const cuda = { ...cpuWeights, devices: 'cuda', repack: false } as const;
  assert.equal(planLlamaWeightStorage(dir, cuda).duplicatePayloadBytes, 0);
  const buffered = planLlamaWeightStorage(dir, { ...cuda, mode: 'buffered', host: 'pageable' });
  const copies = buffered.tensors.filter((t) => t.name === 'token_embd.weight');
  assert.equal(buffered.duplicatePayloadBytes, 76575744);
  assert.deepEqual(
    copies.map((t) => t.context),
    ['CPU', 'CUDA_Host'],
  );
  assert.deepEqual(
    copies.map((t) => t.buffer),
    ['CPU', 'CPU'],
  );
  assert.equal(
    planLlamaWeightStorage(dir, { ...cuda, mode: 'projection' }).duplicatePayloadBytes,
    76575744,
  );
  assert.throws(
    () =>
      planLlamaCudaLoad(source, 1, { mode: 'none', host: 'pageable', setup: 'pinning-disabled' }),
    /lookup buffer/,
  );
});

test('only a buffered CUDA host destination accepts an explicit pinning outcome', () => {
  const dir = readLlamaDirectory(storageFile());
  for (const policy of [
    { ...cpuWeights, gpuLayers: 1 },
    { ...cpuWeights, devices: 'cuda' as const, gpuLayers: 26 },
    { ...cpuWeights, devices: 'cuda' as const, mode: 'buffered' as const },
    { ...cpuWeights, host: 'pinned' as const },
    { ...cpuWeights, gpuLayers: 0.5 },
  ])
    assert.throws(() => planLlamaWeightStorage(dir, policy), RangeError);
});

test('the 4 GiB host split threshold preserves a single larger tensor', () => {
  const source = storageFile({ recipe: 1, vocab: 1200000, types: { 'token_embd.weight': 0 } });
  const policy = { mode: 'none', host: 'pageable', setup: 'pinning-disabled' } as const;
  const embeddingBytes = 1200000 * 896 * 4;
  assert.ok(embeddingBytes > 2 ** 32);
  assert.equal(planLlamaCudaLoad(source, 0, policy).hostAllocationBytes, embeddingBytes);
  assert.throws(() => planLlamaCudaLoad(source, 1, policy), /Multiple host buffers/);
  const mapped = planLlamaCudaLoad(source, 1, { mode: 'mmap', pageBytes: 4096 });
  assert.equal(mapped.hostAllocationBytes, 0);
  assert.equal(mapped.duplicatePayloadBytes, embeddingBytes);
});

// Hold the Hub JSON body after its first byte. The response status alone
// cannot pin a revision or the exact size of a weight file.
function delayedHub(t: TestContext, mainStatus = 404, pinnedStatus = mainStatus) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { buffer, size } = directory({});
  const urls: string[] = [];
  const main = 'https://huggingface.co/' + repo + '/raw/main/config.json';
  const pinned = main.replace('/main/', '/' + sha + '/');
  const config = { num_hidden_layers: 16, hidden_size: 2048, num_attention_heads: 16 };
  let body!: ReadableStreamDefaultController<Uint8Array>;
  let cancelled = false;
  let ready!: () => void;
  const started = new Promise<void>((resolve) => {
    ready = resolve;
  });
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      body = c;
      c.enqueue(Buffer.from('{'));
    },
    pull() {
      ready();
    },
    cancel() {
      cancelled = true;
    },
  });
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    urls.push(url);
    if (url.includes('/api/models/')) return new Response(stream);
    if (url === main || url === pinned) {
      const status = url === main ? mainStatus : pinnedStatus;
      return status === 200 ? Response.json(config) : new Response(null, { status });
    }
    assert.equal(url, 'https://huggingface.co/' + repo + '/resolve/' + sha + '/' + encodeURI(file));
    return new Response(buffer, { status: 206 });
  });
  return {
    urls,
    main,
    pinned,
    started,
    cancelled: () => cancelled,
    complete(revision: unknown = sha) {
      const json = { sha: revision, siblings: [{ rfilename: file, size }] };
      body.enqueue(Buffer.from(JSON.stringify(json).slice(1)));
      body.close();
    },
  };
}

for (const path of [
  'blob/main/' + encodeURI(file),
  'resolve/' + sha + '/' + encodeURI(file),
  'tree/release',
  'raw/release/config.json',
]) {
  test('mandatory Hub identity can outlive optional metadata for ' + path, async (t) => {
    const lookup = delayedHub(t);
    const task = fetchHuggingFaceConfig('https://huggingface.co/' + repo + '/' + path);
    void task.catch(() => {});
    await lookup.started;
    t.mock.timers.tick(3_600);
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(lookup.cancelled(), false);
    assert.equal(lookup.urls.length, 1);
    lookup.complete();
    assert.equal((await task).spec.gguf?.revision, sha);
    assert.ok(!lookup.urls.includes(lookup.main));
  });
}

test('a slow Hub lookup rejoins a missing main config and confirms the pinned 404', async (t) => {
  const lookup = delayedHub(t);
  const task = fetchHuggingFaceConfig(repo);
  void task.catch(() => {});
  await lookup.started;
  t.mock.timers.tick(3_000);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(lookup.urls[1], lookup.main);
  assert.equal(lookup.cancelled(), false);
  lookup.complete();
  const parsed = await task;
  assert.equal(parsed.spec.gguf?.revision, sha);
  assert.equal(lookup.urls[2], lookup.pinned);
  assert.equal(lookup.urls.length, 4);
});

test('a stalled required Hub body is cancelled without a main fallback', async (t) => {
  const lookup = delayedHub(t);
  const task = assert.rejects(fetchHuggingFaceConfig(direct), /timed out/i);
  await lookup.started;
  t.mock.timers.tick(12_000);
  await task;
  assert.ok(lookup.cancelled());
  assert.equal(lookup.urls.length, 1);
});

test('a gated main config cancels the delayed Hub lookup and cannot select a file', async (t) => {
  const lookup = delayedHub(t, 403);
  const task = assert.rejects(fetchHuggingFaceConfig(repo), /private|gated/i);
  await lookup.started;
  t.mock.timers.tick(3_000);
  await task;
  assert.ok(lookup.cancelled());
  assert.deepEqual(lookup.urls.slice(1), [lookup.main]);
});

for (const status of [200, 403]) {
  test(
    'a pinned config returning ' + status + ' after a main 404 prevents weight reads',
    async (t) => {
      const lookup = delayedHub(t, 404, status);
      const task = fetchHuggingFaceConfig(repo);
      await lookup.started;
      t.mock.timers.tick(3_000);
      await new Promise<void>((resolve) => setImmediate(resolve));
      lookup.complete();
      if (status === 200) assert.equal((await task).spec.gguf, undefined);
      else await assert.rejects(task, /gated/i);
      assert.deepEqual(lookup.urls.slice(1), [lookup.main, lookup.pinned]);
    },
  );
}

test('a late malformed revision cannot trigger a second main lookup', async (t) => {
  const lookup = delayedHub(t);
  const task = assert.rejects(fetchHuggingFaceConfig(repo), /verify/i);
  await lookup.started;
  t.mock.timers.tick(3_000);
  await new Promise<void>((resolve) => setImmediate(resolve));
  lookup.complete([sha]);
  await task;
  assert.deepEqual(lookup.urls.slice(1), [lookup.main]);
});

test('selecting an exact file fixes the Calculator workload until the file is replaced', async (t) => {
  const { compatibleCalculatorChoices, resolveCalculatorChoice } = await import('../calculatorChoices');
  hub(t);
  const {spec} = await fetchHuggingFaceConfig(repo);
  const next = resolveCalculatorChoice(DEFAULT_CALCULATOR_STATE, {
    modelId: 'custom', customModel: spec, mode: 'qlora', batchSize: 4, quantId:'q4_k_m',
    contextLength: 131072, runtime:'vllm', kvPrecisionId:'fp8',
  });
  const options = compatibleCalculatorChoices(next);
  assert.deepEqual(options.runtimeIds,['llamacpp']);
  assert.deepEqual(options.quantIds,['q8_0']);
  assert.deepEqual(options.modeIds,['inference']);
  assert.equal(next.contextLength,32768);
  assert.equal(next.quantId,'q8_0');
  assert.equal(next.batchSize,1);
  assert.equal(next.runtime,'llamacpp');
  assert.equal(next.customModel.hfRevision,sha);
  assert.equal(calculateVramBreakdown(next).unsupportedReason,null);
});
