// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  evaluateLlamaMixedOffload,
  type LlamaMixedSettings,
} from '../../inference/llamaMixedExecution';
import { inspectLlamaCudaArtifact } from '../../inference/llamaCudaArtifact';
import { cudaCaptureState } from '../../inference/llamaCudaCapture';
import {
  evaluateLlamaCudaSlots,
  LLAMA_CUDA_REVISION,
  resolveLlamaCudaProfile,
  type LlamaCudaEvidence,
  type LlamaCudaWorkload,
} from '../../inference/llamaCudaEligibility';
import {
  cudaDispatchOptions,
  cudaGraphsEnabled,
  cudaHostTarget,
  cudaPoolMode,
  llamaExecutionFlags,
  llamaRotationWidths,
} from '../../inference/llamaCudaRuntime';
import { resolveLlamaFlash } from '../../inference/llamaFlashResolution';

// Four tied Q8_0 layers. Encode only the v3 directory and a virtual file length.
// These metadata controls make no claims about a tokenizer or real hardware.
function fixture(variant?: 'missing' | 'section' | 'integer') {
  const fields: [string, number, string | number][] = [
    ['general.architecture', 8, 'llama'],
    ['general.file_type', 4, 7],
    ['llama.context_length', 4, 8192],
    ['llama.block_count', 4, 4],
    ['llama.embedding_length', 4, 4096],
    ['llama.feed_forward_length', 4, 14336],
    ['llama.attention.head_count', 4, 32],
    ['llama.attention.head_count_kv', 4, 8],
  ];
  if (variant !== 'missing')
    fields.push(['llama.attention.layer_norm_rms_epsilon', variant === 'integer' ? 4 : 6, 1e-5]);
  if (variant === 'section') fields.push(['llama.rope.section_order', 8, 'xyzt']);
  const rows: [string, number[]][] = [
    ['token_embd', [4096, 4096]],
    ['output_norm', [4096]],
  ];
  for (let i = 0; i < 4; i++) {
    const add = (name: string, ...dims: number[]) => rows.push(['blk.' + i + '.' + name, dims]);
    for (const name of ['attn_norm', 'ffn_norm']) add(name, 4096);
    for (const name of ['attn_q', 'attn_output']) add(name, 4096, 4096);
    for (const name of ['attn_k', 'attn_v']) add(name, 4096, 1024);
    for (const name of ['ffn_gate', 'ffn_up']) add(name, 4096, 14336);
    add('ffn_down', 14336, 4096);
  }
  const buf = Buffer.alloc(16384);
  let pos = buf.write('GGUF');
  const u32 = (v: number) => {
    pos = buf.writeUInt32LE(v, pos);
  };
  const u64 = (v: number) => {
    pos = buf.writeBigUInt64LE(BigInt(v), pos);
  };
  const str = (v: string) => {
    u64(v.length);
    pos += buf.write(v, pos);
  };
  u32(3);
  u64(rows.length);
  u64(fields.length);
  for (const [name, type, v] of fields) {
    str(name);
    u32(type);
    if (typeof v === 'string') str(v);
    else if (type === 6) pos = buf.writeFloatLE(v, pos);
    else u32(v);
  }
  let offset = 0;
  for (const [name, dims] of rows) {
    str(name + '.weight');
    u32(dims.length);
    dims.forEach(u64);
    const norm = dims.length === 1;
    u32(norm ? 0 : 8);
    u64(offset);
    offset += dims.reduce((a, b) => a * b, 1) * (norm ? 4 : 34 / 32);
  }
  pos = Math.ceil(pos / 32) * 32;
  return {
    repoId: 'fixture/decoder',
    filename: 'model.gguf',
    revision: 'a'.repeat(40),
    fileSize: pos + offset,
    headerBytes: buf.subarray(0, pos),
  };
}

function setup() {
  const artifact = inspectLlamaCudaArtifact(fixture());
  assert.equal(artifact.status, 'candidate');
  const evidence = {
    context: { frontend: 'server', fit: 'off', context: 4096, parallel: 2, unified: true },
    attention: { flash: 'auto', key: 'q4', value: 'q4', rowsProbe: 'match' },
    device: {
      vendor: 'nvidia',
      cc: 89,
      smCount: 128,
      sharedMemoryBytes: 101376,
      vmm: true,
      granularityBytes: 2 ** 21,
    },
    build: {
      revision: LLAMA_CUDA_REVISION,
      targets: [89],
      nativeImage: true,
      graphs: true,
      noVmm: false,
      forceCublas: false,
      flash: true,
      vectorPairs: { fp16: true, q4: true },
    },
    environment: {},
    runtime: {
      loaded: artifact.identity,
      standardDecoder: true,
      split: 'layer',
      physicalDevices: 1,
      cudaBackends: 1,
      streams: 1,
      hostLookup: true,
      deviceLayers: 4,
      deviceHead: true,
      deviceKv: true,
      deviceAttention: true,
      rotation: true,
    },
    bindings: 'stable-bindings',
  } satisfies LlamaCudaEvidence;
  const work = {
    warmup: { bos: true, eos: true },
    calls: Array.from({ length: 4 }, () => ({ tokens: [{ slot: 0, output: true }] })),
    occupancy: () => 2,
    clock: 'no-expiry',
  } satisfies LlamaCudaWorkload;
  const resolve = (changes: Partial<LlamaCudaEvidence>) =>
    resolveLlamaCudaProfile(artifact, { ...evidence, ...changes });
  return { artifact, evidence, work, resolve };
}

test('CUDA dispatch distinguishes absent host macro, actual SM list and runnable image', () => {
  assert.equal(cudaHostTarget(89, 'absent'), 89);
  assert.equal(cudaHostTarget(89, [90, 86, 80, 86]), 86);
  assert.equal(cudaHostTarget(89, [90]), -1);
  assert.throws(() => cudaHostTarget(89, []), RangeError);
  const {
    resolve,
    evidence: { build },
  } = setup();
  assert.equal(resolve({ build: { ...build, targets: [80, 86] } }).status, 'outside-profile');
  assert.equal(resolve({ build: { ...build, nativeImage: undefined } }).status, 'unknown');
  assert.equal(resolve({ build: { ...build, nativeImage: false } }).status, 'outside-profile');
  assert.equal(resolve({ build: { ...build, revision: 'other' } }).status, 'outside-profile');
});

test('debug precedes VMM and numeric switches parse like bounded atoi', () => {
  assert.equal(cudaPoolMode({}, false, true), 'vmm');
  assert.equal(cudaPoolMode({}, undefined, false), 'legacy');
  assert.equal(cudaPoolMode({}, true), 'legacy');
  assert.equal(cudaPoolMode({}, false), null);
  assert.equal(cudaPoolMode({ GGML_CUDA_POOL_DEBUG: ' \t-01tail' }, true, false), 'debug');
  assert.equal(cudaPoolMode({ GGML_CUDA_POOL_DEBUG: '0x1' }, false, true), 'vmm');
  assert.throws(() => cudaPoolMode({ GGML_CUDA_POOL_DEBUG: '2147483648' }), RangeError);
  assert.equal(cudaGraphsEnabled(true, 89, { GGML_CUDA_DISABLE_GRAPHS: '0' }), false);
  assert.equal(cudaGraphsEnabled(true, 89, { GGML_CUDA_POOL_DEBUG: '0' }), true);
  assert.equal(cudaGraphsEnabled(true, 89, { GGML_CUDA_POOL_DEBUG: '1' }), false);
});

test('conversion scratch needs fusion even without CUDA graphs', () => {
  assert.equal(cudaDispatchOptions({ GGML_CUDA_GRAPH_OPT: '1' }, false, false).scratch, false);
  assert.equal(cudaDispatchOptions({ GGML_CUDA_GRAPH_OPT: '2' }, false, false).scratch, true);
  assert.equal(
    cudaDispatchOptions(
      { GGML_CUDA_DISABLE_FUSION: '1', GGML_CUDA_CONVERT_SCRATCH: '1' },
      true,
      false,
    ).scratch,
    false,
  );
  assert.equal(cudaDispatchOptions({ GGML_CUDA_CONVERT_SCRATCH: '' }, true, false).scratch, false);
  assert.equal(llamaExecutionFlags({ LLAMA_GRAPH_REUSE_DISABLE: '-2' }).reuse, false);
});

test('key and value rotations use distinct width rules', () => {
  assert.deepEqual(llamaRotationWidths(384, 384, true, true, true, {}), { key: 128, value: 64 });
  assert.deepEqual(llamaRotationWidths(96, 192, true, true, true, {}), { key: 0, value: 64 });
  assert.deepEqual(llamaRotationWidths(128, 128, true, true, false, {}), { key: 0, value: 0 });
  assert.deepEqual(
    llamaRotationWidths(128, 128, true, true, true, { LLAMA_ATTN_ROT_DISABLE: '1' }),
    { key: 0, value: 0 },
  );
});

test('quantized V promotes AUTO before probing and explicit off is incompatible', () => {
  const settings = {
    flash: 'auto',
    key: 'q4',
    value: 'q4',
    flashProbe: 'failure',
    rowsProbe: 'match',
  } as const;
  assert.deepEqual(resolveLlamaFlash(settings, true, {}, 128, 128), {
    status: 'ok',
    flash: true,
    indexed: true,
    faChecked: false,
    rowChecked: true,
    empty: false,
  });
  assert.equal(resolveLlamaFlash(settings, true, {}, 127, 128).status, 'block-k');
  assert.equal(resolveLlamaFlash(settings, true, {}, 128, 127).status, 'block-v');
  assert.equal(
    resolveLlamaFlash({ ...settings, flash: 'off' }, true, undefined, 128, 128).status,
    'quant-v',
  );
});

test('a missing, empty, mismatched or failed placement probe has a distinct meaning', () => {
  const { resolve } = setup();
  const attention = { flash: 'auto', key: 'fp16', value: 'fp16' } as const;
  assert.equal(resolve({ attention }).status, 'unknown');
  assert.equal(
    resolve({ attention: { ...attention, flashProbe: 'failure' } }).status,
    'probe-failed',
  );
  assert.equal(
    resolve({ attention: { ...attention, flashProbe: 'mismatch' } }).status,
    'outside-profile',
  );
  assert.equal(
    resolve({ attention: { ...attention, flashProbe: 'empty', rowsProbe: 'match' } }).status,
    'unknown',
  );
  assert.equal(
    resolve({ attention: { ...attention, flashProbe: 'match', rowsProbe: 'failure' } }).status,
    'probe-failed',
  );
  const result = resolve({
    attention: { ...attention, flashProbe: 'match' },
    environment: { LLAMA_KV_ROWS_DISABLE: '' },
  });
  assert.equal(result.status, 'resolved');
  assert.equal(result.probes, 4);
  assert.equal(result.request.indexed, false);
});

test('a sweep evicts stale neighbors at ten seconds and preserves the current key', () => {
  const state = cudaCaptureState(true);
  assert.equal(state.select(0, 'a', 0), 'direct');
  assert.equal(state.select(0, 'a', 0), 'capture');
  state.touch(1, 0);
  state.touch(2, 5_000_000);
  assert.equal(state.select(0, 'a', 10_000_000), 'replay');
  assert.deepEqual(state.keys(), [0, 2]);
  assert.equal(state.select(1, 'b', 10_000_001), 'direct');
});

test('global inactivity delays sweeping and incompatible visits keep the previous capture', () => {
  const state = cudaCaptureState(true);
  state.select(0, 'a', 0);
  state.select(0, 'a', 0);
  state.touch(1, 10_000_000);
  state.touch(1, 19_999_999);
  assert.equal(state.select(0, 'b', 20_000_000, false), 'direct');
  assert.equal(state.select(0, 'a', 20_000_000), 'replay');
  state.invalidate();
  assert.throws(() => state.touch(1, 19_999_999), RangeError);
  assert.throws(() => state.touch(1, Number.MAX_SAFE_INTEGER), RangeError);
  assert.equal(state.select(0, 'a', 20_000_001), 'direct');
});

test('typed directory inspection excludes altered RoPE and rejects incomplete model evidence', () => {
  assert.equal(inspectLlamaCudaArtifact(fixture('missing')).status, 'unknown');
  assert.equal(inspectLlamaCudaArtifact(fixture('integer')).status, 'outside-profile');
  assert.equal(inspectLlamaCudaArtifact(fixture('section')).status, 'outside-profile');
  assert.equal(inspectLlamaCudaArtifact({ ...fixture(), revision: 'main' }).status, 'unknown');
  const file = fixture();
  assert.equal(
    inspectLlamaCudaArtifact({ ...file, headerBytes: file.headerBytes.subarray(0, 200) }).status,
    'unknown',
  );
});

test('a candidate alone cannot establish a successful load of the same model', () => {
  const { artifact, evidence, resolve } = setup();
  assert.equal(resolve({ runtime: undefined }).status, 'unknown');
  assert.equal(
    resolve({
      runtime: { ...evidence.runtime, loaded: { ...artifact.identity, revision: 'b'.repeat(40) } },
    }).status,
    'unknown',
  );
  assert.equal(
    resolveLlamaCudaProfile(
      { ...artifact, model: { ...artifact.model, vocabSize: 1024 } },
      evidence,
    ).status,
    'unknown',
  );
  assert.ok(Object.isFrozen(artifact.model.gguf?.cpuMatrices?.blocks[0]));
  assert.equal(
    resolve({ runtime: { ...evidence.runtime, deviceLayers: 3 } }).status,
    'outside-profile',
  );
  assert.equal(resolve({ runtime: { ...evidence.runtime, streams: 2 } }).status, 'outside-profile');
});

test('missing allocator and dispatch evidence never implies default startup settings', () => {
  const {
    resolve,
    evidence: { device, build },
  } = setup();
  assert.equal(resolve({ environment: undefined }).status, 'unknown');
  assert.equal(resolve({ device: { ...device, granularityBytes: undefined } }).status, 'unknown');
  assert.equal(resolve({ build: { ...build, vectorPairs: { fp16: true } } }).status, 'unknown');
  assert.equal(resolve({ environment: { GGML_CUDA_POOL_DEBUG: '2147483648' } }).status, 'unknown');
  assert.equal(
    resolve({ environment: { GGML_CUDA_ENABLE_UNIFIED_MEMORY: '1' } }).status,
    'outside-profile',
  );
  assert.equal(resolve({ environment: { LLAMA_ATTN_ROT_DISABLE: '1' } }).status, 'outside-profile');
  const debug = resolve({ environment: { GGML_CUDA_POOL_DEBUG: '-1' }, bindings: undefined });
  assert.equal(debug.status, 'resolved');
  assert.equal(debug.policy.mode, 'debug');
  assert.equal(debug.request.graphs, 'disabled');
});

test('an unresolved workload yields no peak, while budget exhaustion stays a simulated outcome', () => {
  const { artifact, evidence, work } = setup();
  for (const overrides of [
    { occupancy: undefined },
    { occupancy: () => undefined },
    { clock: undefined },
    { clock: { probesUs: [0], stagesUs: [] } },
  ]) {
    const result = evaluateLlamaCudaSlots(artifact, evidence, { ...work, ...overrides });
    assert.equal(result.status, 'unknown');
    assert.ok(!('trace' in result));
  }
  const result = evaluateLlamaCudaSlots(artifact, evidence, work, 1);
  assert.equal(result.status, 'replayed');
  assert.equal(result.trace.status, 'graph-oom');
  assert.equal(result.trace.eventCount, 0);
});

test('an impossible CUDA tile cannot turn a fitting prefill into a simulated OOM', () => {
  const { artifact, evidence, work } = setup();
  const profile: LlamaCudaEvidence = {
    ...evidence,
    context: { frontend: 'cli', fit: 'off', context: 8192 },
    attention: { flash: 'auto', key: 'fp16', value: 'fp16', flashProbe: 'match' },
    build: { ...evidence.build, noVmm: true },
  };
  const tokens = Array.from({ length: 512 }, (_, i) => ({ slot: 0, output: i === 511 }));
  const run = (wide: number, budget = 150_000_000) =>
    evaluateLlamaCudaSlots(
      artifact,
      profile,
      {
        ...work,
        calls: [{ tokens }, ...work.calls],
        occupancy: (shape) => (shape.tokens === 512 ? wide : 1),
      },
      budget,
    );
  const edge = run(2);
  assert.equal(edge.status, 'replayed');
  assert.equal(edge.trace.status, 'ok');
  assert.equal(edge.trace.peakBytes, 141_414_016);
  assert.deepEqual(run(3), { status: 'outside-profile', reason: 'occupancy-conflict' });
  const early = run(3, 1);
  assert.equal(early.status, 'replayed');
  assert.equal(early.trace.status, 'graph-oom');
});

test('indexed warmup and single-query vector decode use their own CUDA limits', () => {
  const { artifact, evidence, work } = setup();
  const run = (startup: number, decode: number) =>
    evaluateLlamaCudaSlots(artifact, evidence, {
      ...work,
      occupancy: (shape) => (shape.tokens === 1 ? decode : startup),
    });
  const conflict = { status: 'outside-profile', reason: 'occupancy-conflict' };
  assert.deepEqual(run(2, 2), conflict);
  assert.deepEqual(run(1, 13), conflict);
  assert.equal(run(1, 12).status, 'replayed');
});

test('framework reuse and CUDA replay can be controlled independently', () => {
  const { artifact, evidence, work } = setup();
  const run = evaluateLlamaCudaSlots(
    artifact,
    { ...evidence, environment: { LLAMA_GRAPH_REUSE_DISABLE: '1' } },
    { ...work, occupancy: () => 1 },
  );
  assert.equal(run.status, 'replayed');
  assert.ok(run.trace.phases.every((p) => !p.reused));
  assert.ok(run.trace.phases.some((p) => p.execution === 'replay'));
  const direct = evaluateLlamaCudaSlots(
    artifact,
    { ...evidence, environment: { GGML_CUDA_DISABLE_GRAPHS: '0' } },
    { ...work, clock: undefined, occupancy: () => 1 },
  );
  assert.equal(direct.status, 'replayed');
  assert.ok(direct.trace.phases.some((p) => p.reused));
  assert.ok(direct.trace.phases.slice(3).every((p) => p.execution === 'direct'));
});

test('occupancy callbacks cannot change the recorded context or future visit times', () => {
  const { artifact, evidence, work } = setup();
  const stagesUs = Array.from({ length: 9 }, (_, i) => i * 5_000_000);
  const result = evaluateLlamaCudaSlots(artifact, evidence, {
    ...work,
    clock: { stagesUs },
    occupancy: () => {
      evidence.context.context = 0;
      stagesUs.fill(-1);
      return 1;
    },
  });
  assert.equal(result.status, 'replayed');
  assert.equal(result.profile.request.context.context, 4096);
  assert.equal(result.trace.status, 'ok');
});

function mixedSetup(gpuLayers = 4) {
  const { evidence, work } = setup();
  const runtime = {
    ...evidence.runtime,
    deviceLayers: gpuLayers - 1,
    deviceKv: undefined,
    deviceAttention: undefined,
    localKv: true,
    localAttention: true,
    opOffload: false,
  };
  const mixed = {
    ...evidence,
    context: { frontend: 'cli', fit: 'off', context: 4096 },
    build: { ...evidence.build, graphs: false },
    runtime,
  } satisfies LlamaCudaEvidence;
  const settings = {
    gpuLayers,
    loader: {
      noHost: false,
      repack: true,
      kernel: 'neon-repack',
      upload: { mode: 'mmap', pageBytes: 4096 },
    },
    cpu: { batchThreads: 4, decodeThreads: 2, blas: false },
  } satisfies LlamaMixedSettings;
  const run = (
    changes: Partial<LlamaCudaEvidence> = {},
    config: Partial<LlamaMixedSettings> = {},
    tasks: Partial<LlamaCudaWorkload> = {},
  ) =>
    evaluateLlamaMixedOffload(
      fixture(),
      { ...mixed, ...changes },
      { ...settings, ...config },
      { ...work, ...tasks },
    );
  return { run, mixed, settings, runtime };
}

test('mixed replay requires proven block-local KV, attention and fixed placement', () => {
  const { run, runtime, mixed } = mixedSetup();
  assert.equal(run({ runtime: { ...runtime, opOffload: undefined } }).status, 'unknown');
  for (const change of [
    { opOffload: true },
    { deviceLayers: 4 },
    { deviceHead: false },
    { localKv: false },
    { localAttention: false },
    { deviceAttention: true },
  ]) {
    assert.equal(run({ runtime: { ...runtime, ...change } }).status, 'outside-profile');
  }
  assert.equal(run({ build: { ...mixed.build, graphs: true } }).status, 'outside-profile');
  assert.equal(
    run({ context: { frontend: 'server', fit: 'off', parallel: 2 } }).status,
    'outside-profile',
  );
  assert.equal(run({}, { gpuLayers: 0 }).status, 'outside-profile');
  assert.equal(run({}, { gpuLayers: 5 }).status, 'outside-profile');
  assert.equal(run({}, {}, { occupancy: undefined }).status, 'unknown');
});

test('mixed placement checks occupancy only for attention that remains on the GPU', () => {
  const { run } = mixedSetup();
  assert.deepEqual(run({}, {}, { occupancy: () => 13 }), {
    status: 'outside-profile',
    reason: 'occupancy-conflict',
  });
  assert.equal(run({}, {}, { occupancy: () => 12 }).status, 'replayed');
});

test('head-only CUDA needs neither device attention occupancy nor device KV', () => {
  const { run, mixed } = mixedSetup(1);
  const result = run(
    { build: { ...mixed.build, flash: false, vectorPairs: undefined } },
    {},
    { occupancy: undefined },
  );
  assert.equal(result.status, 'replayed');
  assert.equal(result.load.weights.hostLayers, 4);
  assert.equal(result.cache.deviceBytes, 0);
  assert.equal(result.eventCount, 0);
  assert.ok(result.stages.every((s) => s.copies.entries.length === 2));
  assert.equal(result.stages[3].copies.transferBytes, 2 * 4 * 4096);
  assert.equal(result.stages[3].copies.logitReadBytes, 4 * 4096);
  assert.ok(result.load.weights.duplicatePayloadBytes > 0);
});

test('one CPU block retains prompt workspace through decode and separates aliases', () => {
  const { run } = mixedSetup();
  const prompt = Array.from({ length: 515 }, (_, i) => ({ slot: 0, output: i === 514 }));
  const result = run(
    {},
    {},
    { calls: [{ tokens: prompt }, { tokens: [{ slot: 0, output: true }] }] },
  );
  assert.equal(result.status, 'replayed');
  assert.equal(result.dispatch.kernel, 'plain');
  assert.equal(result.load.allocatedHostBytes, 0);
  assert.equal(result.load.aliasesBytes, result.load.weights.hostBytes);
  assert.equal(result.cache.hostRotation, 81920);
  assert.equal(result.cache.deviceRotation, 3 * 81920);
  assert.deepEqual(
    result.stages.map((s) => s.tokens),
    [512, 1, 512, 2, 2, 512, 3, 1],
  );
  assert.ok(
    result.stages.slice(0, 3).every((s) => s.copies.transferBytes === 0 && s.cpuStage === null),
  );
  const setupBytes = result.stages.slice(0, 3).map((s) => s.hostBufferBytes - s.hostGraphBytes);
  assert.deepEqual(setupBytes, [setupBytes[0], setupBytes[0], setupBytes[0] + 4 * 4096]);
  const [full, tail, decode] = result.stages.slice(5);
  assert.equal(full.copies.logitReadBytes, 0);
  assert.equal(full.copies.transferBytes, 2 * 4 * 4096 * 512 + 20 * 512 + 2 * 512 * 512);
  assert.equal(full.retainedWorkerBytes, (512 * 14336 * 34) / 32 + 4 * 64);
  assert.equal(decode.retainedWorkerBytes, full.retainedWorkerBytes);
  assert.equal(tail.cpuStage?.threads, 4);
  assert.equal(decode.cpuStage?.threads, 2);
  assert.equal(
    result.hostPeakBufferBytes,
    Math.max(...result.stages.map((s) => s.hostBufferBytes)),
  );
  assert.equal(
    result.devicePeakBytes,
    Math.max(...result.stages.map((s) => s.deviceRetainedBytes)),
  );
  assert.ok(!('maxContext' in result));
});

test('repack input and CUDA staging belong to separate loader contexts', () => {
  const { run, settings } = mixedSetup();
  const loader = {
    ...settings.loader,
    noHost: true,
    upload: { mode: 'none', host: 'pinned', setup: 'no-events' },
  } as const;
  const result = run({}, { loader });
  assert.equal(result.status, 'replayed');
  const { weights, cuda, stagingBytes, aliasesBytes, peakHostBufferBytes } = result.load;
  assert.ok(cuda && cuda.peakStagingBytes > 0 && weights.repackReadBytes > 0);
  assert.equal(result.dispatch.kernel, 'neon-repack');
  assert.equal(aliasesBytes, 0);
  assert.equal(stagingBytes, Math.max(weights.repackReadBytes, cuda.peakStagingBytes));
  assert.equal(peakHostBufferBytes, weights.hostBytes + stagingBytes);
  assert.equal(result.hostPeakBufferBytes, Math.max(peakHostBufferBytes, result.contextHostBytes));
});

test('mixed evidence is snapshotted before callbacks and mutable getters', () => {
  const { run, mixed, settings } = mixedSetup();
  let count = 0;
  const context = {
    ...mixed.context,
    get microbatch() {
      return count++ ? 1024 : 128;
    },
  };
  const cpu = { ...settings.cpu };
  const result = run(
    { context },
    { cpu },
    {
      occupancy: () => {
        cpu.decodeThreads = 8;
        return 2;
      },
    },
  );
  assert.equal(result.status, 'replayed');
  assert.equal(result.profile.request.context.microbatch, 128);
  assert.equal(result.stages[0].tokens, 128);
  assert.equal(result.stages.at(-1)?.cpuStage?.threads, 2);
});

test('the AVX tiling switch remains independent of repack suppression', () => {
  const { run, settings } = mixedSetup();
  const loader = { ...settings.loader, kernel: 'avx2-repack' } as const;
  assert.equal(run({}, { loader }).status, 'unknown');
  for (const tiled of [true, false]) {
    const result = run({}, { loader, cpu: { ...settings.cpu, tiled } });
    assert.equal(result.status, 'replayed');
    assert.equal(result.dispatch.kernel, tiled ? 'avx-tiled' : 'plain');
  }
});

test('a fixed host lookup needs consistent evidence when GET_ROWS can migrate', () => {
  const {
    resolve,
    evidence: { runtime },
  } = setup();
  for (const value of ['', 'none', '-2', '0']) {
    const environment = { GGML_OP_OFFLOAD_MIN_BATCH: value };
    assert.equal(resolve({ environment }).status, 'unknown');
    assert.equal(
      resolve({ environment, runtime: { ...runtime, opOffload: true } }).status,
      'outside-profile',
    );
    assert.equal(
      resolve({ environment, runtime: { ...runtime, opOffload: false } }).status,
      'resolved',
    );
  }
  assert.equal(resolve({ environment: { GGML_OP_OFFLOAD_MIN_BATCH: '1' } }).status, 'resolved');
});
