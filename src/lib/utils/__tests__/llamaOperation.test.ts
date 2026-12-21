// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_CUDA_REVISION } from '../../inference/llamaCudaEligibility';
import { llamaCompletionLimit, llamaOperationBatches } from '../../inference/llamaOperationBatches';
import {
  resolveLlamaOperationRuntime,
  type LlamaOperationEvidence,
} from '../../inference/llamaOperationRuntime';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ggmlLifetimes, type ArenaValue } from '../../inference/ggmlLifetimes';
import { cudaCaptureState } from '../../inference/llamaCudaCapture';
import {
  selectOperationCapture,
  operationCapture,
  type OperationCaptureEvidence,
} from '../../inference/llamaOperationCapture';
import { cudaOperationSplits } from '../../inference/llamaOperationSplits';
import { cudaOperationThreshold } from '../../inference/llamaCudaRuntime';
import { scheduleLlamaOperations, type OperationNode } from '../../inference/llamaOperationCopies';
import { llamaCacheCopy, type LlamaOperationShape } from '../../inference/llamaOperationGraph';
import {
  prepareLlamaOffload,
  type LlamaOperationSettings,
} from '../../inference/llamaOperationOffload';

// Directory-only, four-block model. One host block has Q6_K V and
// down projections. Match the ordinary text and frequency layout.
function file() {
  const bytes = Buffer.alloc(4096);
  let p = bytes.write('GGUF');
  const u32 = (v: number) => {
    p = bytes.writeUInt32LE(v, p);
  };
  const u64 = (v: number) => {
    p = bytes.writeBigUInt64LE(BigInt(v), p);
  };
  const str = (s: string) => {
    u64(s.length);
    p += bytes.write(s, p);
  };
  const items = [
    ['token_embd', 12, 4096, 4096],
    ['output', 14, 4096, 4096],
    ['output_norm', 0, 4096],
    ['rope_freqs', 0, 64],
  ] as [string, number, ...number[]][];
  for (const i of [0, 1, 2, 3]) {
    const b = 'blk.' + i + '.';
    items.push(
      [b + 'attn_norm', 0, 4096],
      [b + 'ffn_norm', 0, 4096],
      [b + 'attn_q', 12, 4096, 4096],
      [b + 'attn_output', 12, 4096, 4096],
      [b + 'attn_k', 12, 4096, 1024],
      [b + 'attn_v', 14, 4096, 1024],
      [b + 'ffn_gate', 12, 4096, 14336],
      [b + 'ffn_up', 12, 4096, 14336],
      [b + 'ffn_down', 14, 14336, 4096],
    );
  }
  const metadata = {
    'general.file_type': 15,
    'llama.context_length': 8192,
    'llama.block_count': 4,
    'llama.embedding_length': 4096,
    'llama.feed_forward_length': 14336,
    'llama.attention.head_count': 32,
    'llama.attention.head_count_kv': 8,
  };
  u32(3);
  u64(items.length);
  u64(Object.keys(metadata).length + 2);
  str('general.architecture');
  u32(8);
  str('llama');
  str('llama.attention.layer_norm_rms_epsilon');
  u32(6);
  p = bytes.writeFloatLE(1e-5, p);
  for (const [k, v] of Object.entries(metadata)) {
    str(k);
    u32(4);
    u32(v);
  }
  let size = 0;
  for (const [name, type, ...dims] of items) {
    str(name + '.weight');
    u32(dims.length);
    dims.forEach(u64);
    u32(type);
    u64(size);
    size +=
      dims.reduce((x, y) => x * y, 1) * (type === 0 ? 4 : type === 12 ? 144 / 256 : 210 / 256);
  }
  p = Math.ceil(p / 32) * 32;
  return {
    repoId: 'test/weights',
    filename: 'dense.gguf',
    revision: 'b'.repeat(40),
    headerBytes: bytes.subarray(0, p),
    fileSize: size + p,
  };
}

const settings: LlamaOperationSettings = {
  gpuLayers: 4,
  noHost: false,
  kernel: 'plain',
  repack: false,
  env: {},
  opOffload: true,
};
function prepare(overrides: Partial<LlamaOperationSettings> = {}) {
  const result = prepareLlamaOffload(file(), { ...settings, ...overrides });
  assert.equal(result.status, 'candidate', JSON.stringify(result));
  return result;
}
const shape: LlamaOperationShape = {
  tokens: 1,
  outputs: 1,
  span: 256,
  capacity: 2048,
  streams: 1,
  groups: 1,
  rows: 0,
  precision: 'q4',
  reserve: false,
};
const probe = {
  slots: 1,
  unified: true,
  key: 'fp16',
  value: 'fp16',
  flash: 'auto',
  denseSupported: true,
  indexedSupported: true,
} as const;
const packed = { kernel: 'avx2-repack', repack: true, noHost: true } as const;

test('threshold follows signed atoi with an absent-only default', () => {
  assert.equal(cudaOperationThreshold({}), 32);
  for (const [value, expected] of [
    ['', 0],
    ['str', 0],
    [' \t+031x', 31],
    ['-2.5', -2],
  ] as const)
    assert.equal(cudaOperationThreshold({ GGML_OP_OFFLOAD_MIN_BATCH: value }), expected);
  for (const value of ['2147483648', '-2147483649', '32\0'])
    assert.throws(() => cudaOperationThreshold({ GGML_OP_OFFLOAD_MIN_BATCH: value }), RangeError);
});

test('unsafe lookup, absent evidence and no GPU head cannot enter the split trace', () => {
  for (const v of ['0', '-1', '']) {
    const env = { GGML_OP_OFFLOAD_MIN_BATCH: v };
    assert.equal(prepareLlamaOffload(file(), { ...settings, env }).status, 'outside-profile');
    assert.equal(prepare({ opOffload: false, env }).trace(shape).splitCount, 2);
  }
  assert.equal(
    prepareLlamaOffload(file(), { ...settings, gpuLayers: 0 }).status,
    'outside-profile',
  );
  assert.equal(prepareLlamaOffload(file(), { ...settings, env: undefined! }).status, 'unknown');
});

test('a shared ordinary copy survives a second weight split and gains a live consumer', () => {
  const base = { layer: 0, bytes: 4, device: false };
  const x = { ...base, role: 'x' },
    w = { ...base, role: 'w', weight: true };
  const step: OperationNode = { ...base, device: true, role: 'a', inputs: [x, w], compute: false };
  const r = scheduleLlamaOperations([step, { ...step, compute: true }], false);
  assert.deepEqual(
    r.copies.map((c) => [c.role, c.lastSplit, c.active]),
    [
      ['x', 1, true],
      ['w', 0, false],
      ['w', 1, true],
    ],
  );
  assert.equal(r.deviceCopyPeakBytes, 256);
});

test('one rotated token redirects attention and leaves both cache stores on their owner', () => {
  const r = prepare().trace(shape);
  assert.equal(r.splitCount, 8);
  assert.equal(
    r.copies.filter((c) => c.device && c.active).reduce((n, c) => n + c.bytes, 0),
    426776,
  );
  assert.equal(r.deviceCopyPeakBytes, 296064);
  assert.deepEqual(
    r.operations
      .filter(
        (o) =>
          o.layer === 0 &&
          ['rotQ', 'rotK', 'rotV', 'storeV', 'storeK', 'fa', 'invV'].includes(o.role),
      )
      .map((o) => o.device),
    [true, false, false, false, false, true, true],
  );
  assert.equal(prepare({ opOffload: false }).trace(shape).splitCount, 2);
});

test('KV duplicates include inter-stream gaps and one quantized tail per destination', () => {
  const input = { ...shape, tokens: 4, groups: 4, streams: 4, precision: 'q8' as const };
  const kv = llamaCacheCopy(input, 128, 1024);
  assert.deepEqual(kv, { bytes: 6963200, tail: 512 });
  const r = prepare().trace(input);
  assert.deepEqual(
    r.copies.filter((t) => t.role.endsWith('Cache')).map((t) => t.storageBytes),
    [6963712, 6963712],
  );
  assert.throws(() => prepare().trace({ ...shape, tokens: 257, span: 512, rows: 256 }), RangeError);
  assert.throws(() => prepare().trace({ ...input, groups: 3 }), RangeError);
  assert.throws(() => prepare().trace({ ...input, capacity: 2 ** 30 }), RangeError);
});

test('reservation retains inactive text branches and issues no transfers', () => {
  const p = prepare();
  const live = p.trace({ ...shape, tokens: 32 });
  const reserve = p.trace({ ...shape, tokens: 32, reserve: true });
  assert.equal(reserve.deviceCopyPeakBytes, live.deviceCopyPeakBytes);
  assert.equal(
    reserve.copies.some((c) => c.active),
    false,
  );
  assert.deepEqual(
    live.copies.filter((c) => !c.active).map((c) => c.role),
    ['mixed', 'alternate', 'location'],
  );
  assert.equal(live.copies.filter((c) => c.role === 'ropeWeight').length, 2);
  assert.equal(live.copies.filter((c) => c.role === 'pos').length, 1);
});

test('the original token count controls RMS pins independently of migrated scales', () => {
  const env = { GGML_OP_OFFLOAD_MIN_BATCH: '31' };
  const p = prepare({ env });
  env.GGML_OP_OFFLOAD_MIN_BATCH = '99';
  const r = p.trace({ ...shape, tokens: 31 });
  const assigned = (role: string) =>
    r.operations.find((o) => o.layer === 0 && o.role === role)?.device;
  assert.equal(assigned('attnNormRms'), false);
  assert.equal(assigned('attnNormMul'), true);
  assert.equal(assigned('q'), true);
});

test('host repacking changes the successor of dense attention at the inclusive boundary', () => {
  const request = { ...probe, slots: 32 };
  assert.equal(prepare().probe({ ...probe, slots: 31 }).dense?.mismatches, 0);
  assert.equal(prepare().probe(request).dense?.mismatches, 1);
  assert.equal(prepare(packed).probe(request).dense?.mismatches, 0);
  assert.equal(prepare({ ...packed, noHost: false }).probe(request).dense?.mismatches, 1);
  const r = prepare(packed).trace({ ...shape, precision: 'fp16', tokens: 32 });
  assert.deepEqual(
    r.copies
      .filter((c) => c.weight && ['vWeight', 'qWeight', 'downWeight'].includes(c.role))
      .map((c) => c.role),
    ['vWeight', 'downWeight'],
  );
});

test('quantized V skips the ordinary probe but can independently lose indexed attention', () => {
  const p = prepare(packed);
  const result = p.probe({ ...probe, value: 'q4' });
  assert.equal(result.dense, undefined);
  assert.equal(result.rows?.successorColumns, 64);
  assert.equal(result.rows?.result, 'mismatch');
  assert.equal(p.probe({ ...probe, key: 'q4' }).rows?.result, 'match');
  assert.equal(p.probe({ ...probe, indexedSupported: false }).rows?.deviceLayers, 0);
  assert.equal(p.probe({ ...probe, denseSupported: undefined }).resolution.status, 'missing-fa');
  assert.equal(
    p.probe({ ...probe, indexedSupported: undefined }).resolution.status,
    'missing-rows',
  );
});

test('presence of the rows override disables indexed layouts even when set to zero', () => {
  const p = prepare({ env: { LLAMA_KV_ROWS_DISABLE: '0' } });
  assert.equal(p.probe(probe).rows, undefined);
  assert.throws(() => p.trace({ ...shape, rows: 256 }), RangeError);
});

const build = { cc: 89, compiled: 89, flash: true, quantPair: true };
const reserve = { ...shape, reserve: true, precision: 'fp16' as const, span: 2048 };

test('last readers can transfer ownership while outputs and other readers block reuse', () => {
  const a = { device: false, bytes: 33 };
  const b = { ...a },
    c = { ...a };
  const claim = (value: ArenaValue) =>
    ggmlLifetimes<ArenaValue>([
      { result: value, reads: [] },
      { result: b, reads: [value], reuse: value },
      { result: c, reads: [b], reuse: b },
    ]);
  assert.equal(claim(a).host, 64);
  assert.equal(claim({ ...a, output: true }).host, 128);
  const shared = ggmlLifetimes([
    { result: a, reads: [] },
    { result: b, reads: [a], reuse: a },
    { result: c, reads: [a, b], reuse: a },
  ]);
  assert.equal(shared.host, 128);
  assert.equal(shared.live.get(c)?.offset, 0);
  assert.throws(() => ggmlLifetimes([{ result: b, reads: [a] }]), RangeError);
});

test('an earlier source dependency releases a slot before the next destination', () => {
  const a = { device: true, bytes: 129 },
    b = { ...a, bytes: 128 },
    c = { ...a };
  const r = ggmlLifetimes([
    { result: a, reads: [] },
    { result: b, reads: [] },
    { reads: [a] },
    { result: c, reads: [] },
  ]);
  assert.equal(r.device, 384);
  assert.equal(r.live.get(c)?.offset, 0);
  assert.equal(r.host, 0);
});

test('replacing an explicit plan shrinks its limits while retaining both backing buffers', () => {
  const large = { ...reserve, tokens: 16 };
  const small = { ...reserve, tokens: 2 };
  const live = { ...reserve, tokens: 4, reserve: false };
  const result = prepare().arenas([large, live, small, live], build);
  assert.ok(result);
  const steps = result.steps;
  assert.deepEqual(
    steps.map((s) => s.replanned),
    [true, false, true, true],
  );
  assert.equal(steps[1].logitOffset, steps[0].logitOffset);
  assert.deepEqual(steps[3].retainedBytes, steps[0].retainedBytes);
  assert.deepEqual(steps[3].events, []);
});

test('an ownership change invalidates smaller shapes and can send all attention back to CPU', () => {
  const r = prepare({ gpuLayers: 1 }).arenas(
    [
      { ...reserve, tokens: 32 },
      { ...reserve, tokens: 31, reserve: false },
    ],
    build,
  );
  assert.ok(r);
  assert.equal(r.steps[0].attention?.kernel, 'mma');
  assert.equal(r.steps[1].attention, null);
  assert.ok(r.steps[1].replanned);
});

test('a moved KV view alone can require a new plan with fewer tokens and a smaller mask', () => {
  const a = { ...reserve, tokens: 127, outputs: 127, span: 512 };
  const b = { ...a, reserve: false, tokens: 33, outputs: 2, span: 768 };
  const run = (opOffload: boolean) => prepare({ opOffload }).arenas([a, b], build)?.steps[1];
  assert.equal(run(true)?.replanned, true);
  assert.equal(run(false)?.replanned, false);
});

test('GPU suffix scratch spans adjacent layers and coexists through the output projection', () => {
  let live = 0,
    peak = 0,
    created = 0,
    atHead = -1;
  const run = prepare().arenas([reserve], build, undefined, (_, e) => {
    if (e.value.role.startsWith('scratch.')) {
      assert.equal(e.bytes, 36864);
      if (e.kind === 'alloc') {
        created++;
        live++;
      } else live--;
      peak = Math.max(peak, live);
    }
    if (e.value.role === 'head') atHead = live;
  });
  assert.ok(run);
  assert.deepEqual([created, peak, atHead, live], [7, 2, 2, 0]);
});

test('rotated K and V convert only the active span including on strided streams', () => {
  const a = { ...shape, reserve: true, groups: 3, streams: 3, tokens: 9 };
  const r = prepare().arenas([a], build);
  assert.equal(r?.steps[0].attention?.conversionBytes, 4 * 1024 * 3 * 256);
  assert.equal(r?.steps[0].attention?.launch, 'strided');
  assert.ok(r!.steps[0].isolatedBytes[0] >= prepare().trace(a).deviceCopyPeakBytes);
});

test('allocation failure preserves earlier successful growth and clears the failed side', () => {
  const a = { ...reserve, tokens: 2 },
    b = { ...reserve, tokens: 128, reserve: false };
  const p = prepare(),
    shapes = [a, b, a];
  const normal = p.arenas(shapes, build)!;
  const [device, host] = normal.steps[1].retainedBytes;
  assert.ok(device > normal.steps[0].retainedBytes[0] && host > normal.steps[0].retainedBytes[1]);
  const hostFail = p.arenas(shapes, build, [device, host - 1])!;
  assert.equal(hostFail.failedBuffer, 1);
  assert.equal(hostFail.steps.length, 2);
  assert.deepEqual(hostFail.steps[1].retainedBytes, [device, 0]);
  assert.equal(hostFail.steps[1].logitOffset, null);
  const gpuFail = p.arenas(shapes, build, [device - 1, host])!;
  assert.equal(gpuFail.failedBuffer, 0);
  assert.deepEqual(gpuFail.steps[1].retainedBytes, [0, normal.steps[0].retainedBytes[1]]);
  assert.deepEqual(p.arenas(shapes, build, [device, host]), normal);
});

test('a zero-row head keeps the native zero-size logit offset', () => {
  const zero = { ...reserve, reserve: false, tokens: 32, outputs: 0 };
  let measured = -1;
  const r = prepare().arenas([reserve, zero], build, undefined, (i, e) => {
    if (i === 1 && e.value.role === 'head') {
      measured = e.offset;
      assert.equal(e.bytes, 0);
    }
  });
  assert.ok(measured >= 0);
  assert.equal(r?.steps[1].logitOffset, measured);
});

test('observer changes cannot affect tensor ownership or upcoming requests', () => {
  const p = prepare(),
    live = { ...reserve, tokens: 4, reserve: false };
  const expected = p.arenas([reserve, live], build);
  const actual = p.arenas([reserve, live], build, undefined, (_, e) => {
    Object.assign(e.value, { output: true, bytes: 32 });
    live.tokens = 512;
  });
  assert.deepEqual(actual, expected);
});

test('unknown graph families, pressure limits and optimization flags fail closed', () => {
  const p = prepare();
  assert.equal(p.arenas([shape], build), null);
  assert.equal(p.arenas([reserve, { ...reserve, capacity: 4096 }], build), null);
  assert.equal(p.arenas([reserve, { ...shape, precision: 'fp16', rows: 256 }], build), null);
  assert.equal(
    p.arenas(
      [
        { ...reserve, rows: 256 },
        { ...reserve, rows: 256, groups: 2, tokens: 2 },
      ],
      build,
    ),
    null,
  );
  assert.equal(p.arenas([reserve], build, [1, undefined!]), null);
  assert.equal(p.arenas([reserve], { ...build, compiled: 80 }), null);
  assert.equal(p.arenas([{ ...shape, reserve: true }], { ...build, quantPair: false }), null);
  for (const env of [
    { GGML_CUDA_CONVERT_SCRATCH: '0' },
    { GGML_CUDA_GRAPH_OPT: '1' },
    { GGML_CUDA_DISABLE_FUSION: '1' },
  ])
    assert.equal(prepare({ env }).arenas([reserve], build), null);
});

test('earlier best-fit choices can grow backing when active KV span shrinks', () => {
  const prompt = { ...reserve, tokens: 256, span: 1024, capacity: 1024 };
  const last = { ...prompt, reserve: false, outputs: 0 };
  const p = prepare({ gpuLayers: 2 });
  const r = p.arenas(
    [
      prompt,
      { ...prompt, tokens: 1 },
      prompt,
      { ...prompt, tokens: 2, span: 256, reserve: false },
      last,
      { ...last, span: 256 },
    ],
    build,
  );
  assert.ok(r);
  const full = r.steps[4],
    partial = r.steps[5];
  assert.equal(partial.replanned, false);
  assert.ok(partial.isolatedBytes[0] > full.isolatedBytes[0]);
  assert.deepEqual(partial.retainedBytes, full.retainedBytes);
  const smaller = p.arenas(
    [
      prompt,
      { ...prompt, tokens: 1 },
      prompt,
      { ...prompt, tokens: 2, span: 256, reserve: false },
      { ...last, span: 256 },
    ],
    build,
  );
  assert.equal(smaller?.steps[4].retainedBytes[0], partial.isolatedBytes[0]);
  assert.ok(partial.isolatedBytes[0] > partial.retainedBytes[0]);
});

test('a range error in the observer is visible to its caller', () => {
  const error = new RangeError('bad observation');
  const p = prepare();
  assert.throws(
    () =>
      p.arenas([reserve], build, undefined, () => {
        throw error;
      }),
    (e) => e === error,
  );
});

const execution = {
  device: { ...build, smCount: 128, sharedMemoryBytes: 101376 },
  graphs: false,
  forceCublas: false,
  pool: { mode: 'legacy' as const },
  activeBlocksPerSm: [null, 1],
  cpu: { batchThreads: 3, decodeThreads: 5, blas: false },
};
const live = { ...reserve, reserve: false, span: 256 };

test('reservation sizes CPU work without executing it or retaining a pool', () => {
  const r = prepare({ gpuLayers: 1 }).execute([{ ...reserve, tokens: 31 }, live], {
    ...execution,
    activeBlocksPerSm: [null, null],
  })!;
  const [first, last] = r.steps;
  assert.ok(first.cpu.plannedBytes > 0);
  assert.deepEqual(
    [first.cpu.workerBytes, first.cpu.retainedBytes, first.poolPeakBytes, first.launches.length],
    [0, 0, 0, 0],
  );
  assert.equal(last.cpu.threads, 5);
  assert.equal(last.cpu.attentionBytes, 5 * (164352 + 64));
  assert.equal(last.cpu.retainedBytes, last.cpu.attentionBytes);
  assert.deepEqual(
    last.launches.map((t) => [t.role, t.scratchHit]),
    [['head', true]],
  );
  assert.equal(r.pool.peakBytes, 0);
});

test('gathered CPU work survives migration at the inclusive token threshold', () => {
  const p = prepare({ gpuLayers: 1 });
  const a = { ...live, tokens: 32 };
  const r = p.execute([reserve, a, { ...a, outputs: 0 }], {
    ...execution,
    activeBlocksPerSm: [null, 1, 1],
  })!;
  assert.equal(r.steps[1].cpu.threads, 3);
  assert.equal(r.steps[1].cpu.workerBytes, 16384 + 3 * 64);
  assert.equal(r.steps[2].cpu.workerBytes, 0);
  assert.equal(r.steps[2].cpu.retainedBytes, 16576);
  assert.equal(r.steps[2].launches.length, 3 * 8 + 5);
  assert.equal(r.steps[2].launches.at(-1)?.role, 'o');
});

test('CPU splits can grow twice and keep the largest allocation through later submissions', () => {
  const p = prepare({ gpuLayers: 1, kernel: 'neon-repack', noHost: true, repack: true });
  const a = { ...shape, tokens: 2 };
  const run = p.execute([{ ...shape, reserve: true }, a, a], {
    ...execution,
    cpu: { ...execution.cpu, batchThreads: 7 },
    activeBlocksPerSm: [null, 1, 1],
  })!;
  const first = run.steps[1].cpu,
    second = run.steps[2].cpu;
  assert.deepEqual(
    first.splits.filter((t) => t.before < t.after).map((t) => t.after),
    [9792, 33152],
  );
  assert.equal(first.retainedBytes, 33152);
  assert.ok(second.splits.every((t) => t.before === 33152 && t.after === 33152));
});

test('RoPE can dominate when rotation migrates attention independently', () => {
  const p = prepare({ gpuLayers: 4, env: { GGML_OP_OFFLOAD_MIN_BATCH: '9' } });
  const a = { ...shape, precision: 'q8' as const };
  const r = p.execute([{ ...a, reserve: true }, a], {
    ...execution,
    cpu: { ...execution.cpu, decodeThreads: 33 },
  })!;
  const { cpu, launches } = r.steps[1];
  assert.deepEqual(
    [cpu.workerBytes, cpu.ropeBytes, cpu.matrixBytes, cpu.attentionBytes],
    [19008, 19008, 18496, 0],
  );
  assert.deepEqual(
    launches.filter((t) => t.layer === 0).map((t) => t.role),
    ['rotQ', 'rotV', 'fa', 'invV'],
  );
});

test('AVX2 repacking leaves an empty tiled Q6_K projection with one task', () => {
  const p = prepare({ ...packed, gpuLayers: 1, env: { GGML_OP_OFFLOAD_MIN_BATCH: '1' } });
  const a = { ...live, tokens: 32, outputs: 0 };
  const r = p.execute([reserve, a], {
    ...execution,
    cpu: { ...execution.cpu, batchThreads: 1, tiled: true },
  })!;
  const { cpu } = r.steps[1];
  assert.equal(cpu.workerBytes, 524288 + 64 + 64);
  assert.deepEqual(
    cpu.splits.filter((t) => t.after > t.before).map((t) => t.after),
    // All down weights here are Q6_K. Nonempty rows migrate,
    // while an empty final operation remains in the CPU plan.
    [149568, 164416, 524416],
  );
});

test('foreign gate and up launch separately while a resident pair can fuse', () => {
  const p = prepare({ env: { GGML_OP_OFFLOAD_MIN_BATCH: '1' } });
  const r = p.execute([reserve, live], execution)!;
  const { launches } = r.steps[1];
  const gate = launches.find((t) => t.layer === 0 && t.role === 'gate')!;
  const up = launches.find((t) => t.layer === 0 && t.role === 'up')!;
  assert.notEqual(gate.split, up.split);
  assert.ok(!gate.scratchHit && !gate.fusion && !up.scratchHit);
  const suffix = launches.filter((t) => t.layer === 1);
  assert.ok(suffix.find((t) => t.role === 'gate' && t.fusion && t.scratchHit));
  assert.ok(!suffix.some((t) => t.role === 'up'));
  assert.equal(launches.at(-1)?.layer, 4);
});

test('the same attention tile cannot take two different occupancy values', () => {
  const p = prepare();
  assert.equal(
    p.execute([reserve, live, live], { ...execution, activeBlocksPerSm: [null, 1, 2] }),
    null,
  );
  assert.equal(p.execute([reserve, live], { ...execution, activeBlocksPerSm: [null, null] }), null);
});

test('counterfactual Ada residency stays distinguishable in direct host controls', () => {
  const p = prepare();
  const run = (tokens: number, n: number) =>
    p.execute(
      [
        { ...reserve, capacity: 4096 },
        { ...live, tokens, span: 4096, capacity: 4096 },
      ],
      { ...execution, activeBlocksPerSm: [null, n] },
    )!;
  const one = run(2, 1),
    two = run(2, 2);
  assert.equal(one.counterfactual, false);
  assert.ok(two.counterfactual && two.steps[1].occupancyConflict);
  assert.deepEqual(
    [one, two].map((r) => r.steps[1].launches.find((t) => t.role === 'fa')?.buffers),
    [[540672], [1081344]],
  );
  assert.equal(run(16, 2).counterfactual, false);
  assert.equal(run(16, 3).counterfactual, true);
  assert.equal(run(1, 13).counterfactual, true);
});

test('VMM retains the mapping across reserves and stops before an unaffordable stage', () => {
  const p = prepare();
  const opts = {
    ...execution,
    pool: { mode: 'vmm' as const, granularityBytes: 2097152 },
    activeBlocksPerSm: [null, 1, null],
  };
  const rows = [reserve, live, reserve];
  const r = p.execute(rows, opts)!;
  assert.deepEqual(
    r.steps.map((s) => s.poolRetainedBytes),
    [0, 2097152, 2097152],
  );
  const failed = p.execute(rows, { ...opts, poolCapacityBytes: 2097151 })!;
  assert.equal(failed.pool.status, 'oom');
  assert.equal(failed.pool.missingBytes, 1);
  assert.equal(failed.failedStage, 1);
  assert.equal(failed.steps.length, 1);
});

test('execution requires a supported direct path and explicit device and CPU settings', () => {
  const p = prepare();
  const stages = [reserve, live];
  for (const opts of [
    { graphs: true },
    { forceCublas: true },
    { cpu: { ...execution.cpu, blas: true } },
    { poolCapacityBytes: -1 },
    { poolCapacityBytes: NaN },
    { pool: { mode: 'debug' as const } },
    { activeBlocksPerSm: Array(2) },
  ])
    assert.equal(p.execute(stages, { ...execution, ...opts }), null);
  assert.equal(prepare(packed).execute(stages, execution), null);
  assert.equal(prepare({ env: { GGML_CUDA_POOL_DEBUG: '1' } }).execute(stages, execution), null);
  assert.equal(
    p.execute([{ ...reserve, rows: 256 }], { ...execution, activeBlocksPerSm: [null] }),
    null,
  );
  assert.equal(p.execute([live, live], execution), null);
});

test('phase occupancy evidence is read once before dispatch', () => {
  let reads = 0;
  const r = prepare().execute([reserve, live], {
    ...execution,
    get activeBlocksPerSm() {
      assert.equal(++reads, 1);
      return [null, 1];
    },
  });
  assert.equal(r?.pool.status, 'ok');
  assert.equal(reads, 1);
});

function timeline(tokens = 64, capacity = 2048) {
  const pp = { ...reserve, tokens, capacity, span: capacity };
  const probe = { ...live, capacity, tokens: 2 };
  return [
    pp,
    { ...pp, tokens: 1 },
    pp,
    probe,
    probe,
    { ...probe, tokens, outputs: 0, span: Math.ceil(tokens / 256) * 256 },
    { ...probe, tokens, span: Math.ceil((2 * tokens) / 256) * 256 },
  ];
}
const residency = {
  ...execution,
  contextTokens: 2048,
  activeBlocksPerSm: [null, null, null, 1, 1, 1, 1],
  upload: { mode: 'mmap' as const, pageBytes: 4096 },
};

test('one-slot output IDs use the unpadded batch and finish after the third reserve', () => {
  const r = prepare().residency(timeline(), { ...residency, contextTokens: 2001 })!;
  assert.equal(r.output.hostIdBytes, 4 * (4096 + 2001));
  assert.equal(r.output.hostOutputBytes, 4 * 4096);
  assert.equal(r.context.totalCells, 2048);
  assert.equal(r.hostBaseBytes, r.cache.hostBytes + 4 * (8192 + 2001));
  assert.ok(r.load.aliasesBytes > 0);
  for (const [i, { state: s }] of r.steps.entries()) {
    assert.equal(
      s.hostBytes,
      r.hostBaseBytes + s.hostGraphBytes + s.workerBytes - (i < 2 ? 4 * 4096 : 0),
    );
    assert.equal(s.deviceBytes, r.deviceBaseBytes + s.deviceGraphBytes + s.poolBytes);
  }
  assert.equal(r.steps[2].state.workerBytes, 0);
  assert.equal(r.steps[2].state.poolBytes, 0);
  assert.equal(r.failure, null);
  assert.equal(r.steps.at(-1)!.state.workerBytes, 493248);
  assert.ok(!('maxContext' in r));
});

test('a host limit can fail on the vocabulary after both graph buffers succeeded', () => {
  const p = prepare();
  const steady = p.residency(timeline(), residency)!.steps[2].state;
  const r = p.residency(timeline(), { ...residency, hostBudgetBytes: steady.hostBytes - 1 })!;
  assert.deepEqual(r.failure, { side: 'host', component: 'vocabulary', stage: 2, missingBytes: 1 });
  assert.equal(r.steps.length, 2);
  assert.equal(r.state.hostBytes, steady.hostBytes - 16384);
  assert.equal(r.state.deviceGraphBytes, steady.deviceGraphBytes);
  assert.equal(r.state.poolBytes, 0);
});

test('buffered loader staging is released before KV and graph allocation', () => {
  const opts = {
    ...residency,
    upload: { mode: 'none', host: 'pinned', setup: 'no-events' } as const,
  };
  const p = prepare();
  const r = p.residency(timeline(), opts)!;
  assert.equal(r.load.aliasesBytes, 0);
  assert.equal(r.load.stagingBytes, 48168960);
  assert.equal(r.state.hostPeakBytes, r.load.peakHostBufferBytes);
  assert.ok(r.state.hostBytes < r.state.hostPeakBytes);
  assert.equal(
    p.residency(timeline(), { ...opts, hostBudgetBytes: r.state.hostPeakBytes })!.failure,
    null,
  );
  const early = p.residency(timeline(), { ...opts, hostBudgetBytes: r.state.hostPeakBytes - 1 })!;
  assert.deepEqual(early.failure, {
    side: 'host',
    component: 'staging',
    stage: null,
    missingBytes: 1,
  });
  assert.equal(early.steps.length, 0);
});

test('device storage checks distinguish weight and KV budgets from graph failure', () => {
  const p = prepare();
  const r = p.residency(timeline(), residency)!;
  for (const [bytes, component] of [
    [r.load.weights.deviceBytes, 'weights'],
    [r.deviceBaseBytes, 'kv'],
    [r.steps[0].state.deviceBytes, 'graph'],
  ] as const) {
    const short = p.residency(timeline(), { ...residency, deviceBudgetBytes: bytes - 1 })!;
    assert.deepEqual(short.failure, {
      side: 'device',
      component,
      stage: component === 'graph' ? 0 : null,
      missingBytes: 1,
    });
    assert.equal(short.state.hostGraphBytes, 0);
    assert.equal(short.steps.length, 0);
  }
});

test('failed host graph preserves the earlier device allocation and stops before CPU work', () => {
  const p = prepare();
  const first = p.residency(timeline(), residency)!.steps[0].state;
  const r = p.residency(timeline(), { ...residency, hostBudgetBytes: first.hostBytes - 1 })!;
  assert.deepEqual(r.failure, { side: 'host', component: 'graph', stage: 0, missingBytes: 1 });
  assert.equal(r.state.hostGraphBytes, 0);
  assert.equal(r.state.deviceGraphBytes, first.deviceGraphBytes);
  assert.equal(r.state.workerBytes, 0);
});

test('a failed CPU worker halts before the next CUDA split', () => {
  const p = prepare();
  const probe = p.residency(timeline(), residency)!.steps[3].state;
  const r = p.residency(timeline(), { ...residency, hostBudgetBytes: probe.hostBytes - 1 })!;
  assert.deepEqual(r.failure, { side: 'host', component: 'worker', stage: 3, missingBytes: 1 });
  assert.equal(r.state.workerBytes, 0);
  assert.equal(r.state.poolBytes, 0);
  assert.equal(r.steps.length, 3);
});

test('pool availability decreases when the scheduler grows a graph with a warm cache', () => {
  const p = prepare();
  const r = p.residency(timeline(), residency)!;
  const before = r.steps[4].state;
  const next = r.steps[5].state;
  assert.ok(next.deviceGraphBytes > before.deviceGraphBytes);
  const limit = r.deviceBaseBytes + before.poolBytes + next.deviceGraphBytes;
  const short = p.residency(timeline(), { ...residency, deviceBudgetBytes: limit - 1 })!;
  assert.deepEqual(short.failure, {
    side: 'device',
    component: 'graph',
    stage: 5,
    missingBytes: 1,
  });
  assert.equal(short.state.deviceGraphBytes, 0);
  assert.equal(short.state.poolBytes, before.poolBytes);
  assert.equal(short.state.devicePeakBytes, before.devicePeakBytes);
  assert.equal(short.pool.flushes, 0);
  const tight = p.residency(timeline(), { ...residency, deviceBudgetBytes: limit })!;
  assert.equal(tight.failure?.component, 'pool');
  assert.equal(tight.state.deviceGraphBytes, next.deviceGraphBytes);
  assert.equal(tight.pool.flushes, 1);
  assert.equal(tight.state.poolBytes, tight.pool.retainedBytes);
});

test('one extra byte can skip a legacy flush and prevent a later graph from fitting', () => {
  const p = prepare({ gpuLayers: 2 });
  const seq = timeline(384, 8960);
  const opts = { ...residency, contextTokens: 8960 };
  const base = p.residency(seq, opts)!.deviceBaseBytes;
  const run = (n: number) => p.residency(seq, { ...opts, deviceBudgetBytes: base + n })!;
  const low = run(136484351),
    gap = run(136484352);
  assert.equal(low.failure, null);
  assert.equal(low.pool.flushes, 1);
  assert.equal(low.state.poolBytes, 17616384);
  assert.deepEqual(gap.failure, {
    side: 'device',
    component: 'graph',
    stage: 6,
    missingBytes: 1048576,
  });
  assert.equal(gap.pool.flushes, 0);
  assert.equal(gap.state.poolBytes, 19565056);
  assert.equal(gap.state.deviceGraphBytes, 0);
  assert.equal(run(137532927).failure?.missingBytes, 1);
  assert.equal(run(137532928).failure, null);
});

test('VMM virtual reservation and mapped pool memory have separate failure modes', () => {
  const p = prepare();
  const pool = { mode: 'vmm' as const, granularityBytes: 2097152 };
  const r = p.residency(timeline(), { ...residency, pool })!;
  const s = r.steps[3].state;
  assert.equal(s.poolBytes, 2097152);
  assert.ok(r.pool.addressBytes > r.state.poolBytes);
  const physical = p.residency(timeline(), {
    ...residency,
    pool,
    deviceBudgetBytes: s.deviceBytes - 1,
  })!;
  assert.deepEqual(physical.failure, {
    side: 'device',
    component: 'pool',
    stage: 3,
    missingBytes: 1,
  });
  assert.equal(physical.state.poolBytes, 0);
  const virtual = p.residency(timeline(), {
    ...residency,
    pool: { ...pool, virtualLimitBytes: 1 },
  })!;
  assert.equal(virtual.pool.status, 'virtual-oom');
  assert.equal(virtual.failure?.missingBytes, null);
});

test('combined traces require a matching single-slot setup and one-output calls', () => {
  const p = prepare();
  const phases = timeline();
  for (const [i, change] of [
    [0, { span: 256 }],
    [1, { tokens: 2 }],
    [2, { tokens: 32 }],
    [3, { reserve: true }],
    [4, { outputs: 2 }],
    [5, { tokens: 65 }],
    [6, { streams: 2 }],
  ] as const) {
    assert.equal(
      p.residency(
        phases.map((s, k) => (i === k ? { ...s, ...change } : s)),
        residency,
      ),
      null,
    );
  }
  for (const change of [
    { contextTokens: 1024 },
    { batch: 63 },
    { hostBudgetBytes: -1 },
    { deviceBudgetBytes: 1.5 },
    { poolCapacityBytes: 0 },
    { graphs: true },
    { forceCublas: true },
  ]) {
    assert.equal(p.residency(phases, { ...residency, ...change }), null);
  }
  assert.equal(prepare({ env: { GGML_CUDA_NO_PINNED: '1' } }).residency(phases, residency), null);
});

test('input snapshots keep the validated upload and unpadded context stable', () => {
  let mode = 0,
    ctx = 0,
    slots = 0;
  const r = prepare().residency(timeline(), {
    ...residency,
    get contextTokens() {
      ctx++;
      return 2040;
    },
    upload: {
      get mode() {
        mode++;
        return 'none' as const;
      },
      host: 'pageable',
      setup: {
        get slots() {
          slots++;
          return ['pinned', 'pageable'] as const;
        },
        backend: false,
        events: 1,
      },
    },
  })!;
  assert.equal(r.output.batchTokens, 2040);
  assert.equal(r.load.cuda!.ringBytes, 2 * 1024 * 1024);
  assert.deepEqual([mode, ctx, slots], [1, 1, 1]);
});

function captureCase(rebuild = false, tokens = 64) {
  const p = prepare({ env: rebuild ? { LLAMA_GRAPH_REUSE_DISABLE: '1' } : {} });
  const row = { ...live, tokens };
  const shapes = [...timeline().slice(0, 3), row, row, row, row];
  const stages = shapes.map((s, i) => {
    const heads = cudaOperationSplits(p.trace(s).operations);
    return heads.map(({ split }) => ({
      split,
      key: 2 ** 34 + (s.reserve ? 1000 : 0) + split,
      property: s.reserve ? null : 1,
      optimizeUs: !rebuild && i > 3 ? null : 10 * i,
      computeUs: s.reserve ? null : 10 * i + 1,
    }));
  });
  const capture = { probes: [{ key: 2 ** 35, timeUs: 0 }], stages };
  const opts = { ...residency, graphs: true, capture };
  const run = () => p.residency(shapes, opts);
  return { run, p, shapes, opts, stages };
}

test('a stable split still issues its host launches during capture and skips them on replay', () => {
  const { run, p, shapes } = captureCase();
  const r = run()!;
  const baseline = p.residency(shapes, residency)!;
  assert.deepEqual(r.state, baseline.state);
  assert.deepEqual(r.pool, baseline.pool);
  const [a, b, c] = r.steps.slice(3);
  assert.deepEqual(
    r.steps.map((s) => s.capture!.reused),
    [false, false, false, false, true, true, true],
  );
  assert.ok(a.capture!.splits.length > 1);
  assert.ok(a.capture!.splits.some((s) => s.plannedLaunches === 0));
  assert.ok(a.capture!.splits.every((s) => s.execution === 'direct'));
  assert.ok(b.capture!.splits.every((s) => s.execution === 'capture'));
  assert.ok(c.capture!.splits.every((s) => s.execution === 'replay'));
  assert.ok(a.launches.length > 0);
  assert.deepEqual(a.launches, b.launches);
  assert.equal(c.launches.length, 0);
  assert.equal(c.state.poolBytes, b.state.poolBytes);
  assert.ok(c.state.poolBytes > 0);
});

test('CUDA replay retains the CPU work plan and worker for each submitted microbatch', () => {
  const { run } = captureCase(false, 2);
  const [direct, capture, replay] = run()!.steps.slice(3);
  assert.ok(direct.state.workerBytes > 0);
  assert.equal(replay.launches.length, 0);
  assert.ok(replay.capture!.splits.every((s) => s.execution === 'replay'));
  assert.equal(replay.state.workerBytes, direct.state.workerBytes);
  assert.deepEqual(replay.cpu, capture.cpu);
});

test('forced host rebuild can replay unchanged splits and recapture one rebound projection', () => {
  const { stages, run } = captureCase(true);
  const first = run()!.steps[3];
  const slot = first.capture!.splits.findIndex((s) => s.plannedLaunches > 0);
  for (const i of [5, 6]) stages[i][slot].property = 2;
  const r = run()!;
  const prior = r.steps[4].capture!;
  const changed = r.steps[5].capture!;
  assert.equal(changed.reused, false);
  assert.notEqual(changed.splits[slot].uid, prior.splits[slot].uid);
  assert.equal(changed.splits[slot].execution, 'direct');
  assert.ok(changed.splits.some((s) => s.execution === 'replay'));
  assert.equal(r.steps[6].capture!.splits[slot].execution, 'capture');
  assert.deepEqual(
    r.steps[5].launches,
    first.launches.filter((l) => l.split === changed.splits[slot].split),
  );
});

test('the same nonzero UID skips comparison without replacing prior CUDA properties', () => {
  const c = cudaCaptureState(true);
  assert.equal(c.select(8, 'a', 0, true, 9), 'direct');
  assert.equal(c.select(8, 'b', 1, false, 9), 'capture');
  assert.equal(c.select(8, 'a', 2, true, 10), 'replay');
  assert.equal(c.select(8, 'b', 3, true, 0), 'direct');
  assert.equal(c.select(8, 'a', 4, true, 0), 'direct');
  assert.throws(() => c.select(8, 'a', 5, true, 1.5), RangeError);
});

test('expiry can occur on the final lookup of another split during capture', () => {
  function after(t: number) {
    const c = cudaCaptureState(true);
    c.select(2, '2', 0);
    c.select(2, '2', 0);
    c.select(1, '1', 5000000);
    assert.equal(selectOperationCapture(c, 1, 1, 0, [9999999, 9999999, 9999999, t]), 'capture');
    return c.select(2, '2', 10000001);
  }
  assert.equal(after(9999999), 'replay');
  assert.equal(after(10000000), 'direct');
});

test('reject mismatched lookup counts, nonmonotone clocks and incomplete probe evidence', () => {
  const { p, opts, shapes, stages } = captureCase();
  function withClock(
    computeUs: readonly [number, number, number] | readonly [number, number, number, number],
  ) {
    const rows = stages.map((s, i) => (i === 3 ? [{ ...s[0], computeUs }, ...s.slice(1)] : s));
    return p.residency(shapes, { ...opts, capture: { ...opts.capture, stages: rows } });
  }
  assert.ok(withClock([31, 31, 31]));
  assert.equal(withClock([31, 31, 31, 31]), null);
  assert.equal(withClock([31, 30, 31]), null);
  opts.capture.probes[0].timeUs = 20;
  assert.equal(p.residency(shapes, opts), null);
});

test('split evidence must cover the optimizer including every zero-launch split', () => {
  for (const change of [
    (s: ReturnType<typeof captureCase>['stages']) => s[0].pop(),
    (s: ReturnType<typeof captureCase>['stages']) => s[3].reverse(),
    (s: ReturnType<typeof captureCase>['stages']) => (s[3][1].key = s[3][0].key),
    (s: ReturnType<typeof captureCase>['stages']) => (s[3][0].key = s[0][0].key),
    (s: ReturnType<typeof captureCase>['stages']) => s[4][0].key++,
    (s: ReturnType<typeof captureCase>['stages']) => (s[4][0].property = 7),
    (s: ReturnType<typeof captureCase>['stages']) => (s[4][0].optimizeUs = 40),
    (s: ReturnType<typeof captureCase>['stages']) => (s[3][0].computeUs = 29),
  ]) {
    const { stages, run } = captureCase();
    change(stages);
    assert.equal(run(), null);
  }
});

test('a matching label cannot hide a changed CUDA launch on a host rebuild', () => {
  const { run, shapes } = captureCase(true);
  shapes[6] = { ...shapes[6], tokens: 63 };
  assert.equal(run(), null);
});

test('graph flags and explicit binding evidence must agree', () => {
  const { opts, p, shapes } = captureCase();
  assert.equal(p.residency(shapes, { ...opts, graphs: false }), null);
  assert.equal(p.residency(shapes, { ...opts, capture: undefined }), null);
  assert.equal(prepare({ env: { GGML_CUDA_DISABLE_GRAPHS: '0' } }).residency(shapes, opts), null);
  assert.equal(prepare({ env: { GGML_CUDA_GRAPH_OPT: '1' } }).residency(shapes, opts), null);
  assert.equal(p.execute(shapes, opts), null);
});

test('invalidation drops all warmed keys and a mid-capture invalidation is unsupported', () => {
  const heads = [
    { split: 1, device: true, role: 'q', layer: 0 },
    { split: 2, device: true, role: 'k', layer: 0 },
  ];
  const stages = [0, 1, 2].map((i) =>
    heads.map(({ split }) => ({
      split,
      key: split,
      property: 1,
      optimizeUs: i === 0 ? 0 : null,
      computeUs: i,
    })),
  );
  const c = operationCapture({ probes: [], stages } satisfies OperationCaptureEvidence, 3, true);
  const first = c.begin(0, live, heads);
  first.enter(0, []);
  first.enter(1, []);
  c.invalidate();
  assert.equal(first.outcome.splits[1].invalidated, true);
  const second = c.begin(1, live, heads);
  assert.equal(second.enter(0, []), 'direct');
  assert.equal(second.enter(1, []), 'direct');
  assert.equal(c.begin(2, live, heads).enter(0, []), 'capture');
  assert.throws(() => c.invalidate(), RangeError);
});

test('an earlier graph failure requires no occupancy from an unreachable kernel', () => {
  const p = prepare({ gpuLayers: 2 });
  const seq = timeline(384, 8960);
  const opts = { ...residency, contextTokens: 8960 };
  const base = p.residency(seq, opts)!.deviceBaseBytes;
  const r = p.residency(seq, {
    ...opts,
    activeBlocksPerSm: [null, null, null, 1, 1, 1, null],
    deviceBudgetBytes: base + 136484352,
  });
  assert.deepEqual(r?.failure, {
    side: 'device',
    component: 'graph',
    stage: 6,
    missingBytes: 1048576,
  });
});

function runtimeEvidence(gpuLayers = 4) {
  const { repoId, revision, filename, fileSize } = file();
  return {
    storage: { gpuLayers, kernel: 'plain', noHost: false, repack: false },
    context: { frontend: 'cli', fit: 'off', context: 513 },
    attention: { flash: 'auto', key: 'fp16', value: 'fp16' },
    build: {
      revision: LLAMA_CUDA_REVISION,
      targets: [89],
      nativeImage: true,
      graphs: false,
      forceCublas: false,
      noVmm: false,
      flash: true,
      vectorPairs: { fp16: true, q4: true, q8: true },
    },
    device: { vendor: 'nvidia', cc: 89, smCount: 128, sharedMemoryBytes: 101376, vmm: false },
    runtime: {
      loaded: { repoId, revision, filename, fileSize },
      standardDecoder: true,
      split: 'layer',
      physicalDevices: 1,
      cudaBackends: 1,
      streams: 1,
      hostLookup: true,
      deviceLayers: gpuLayers - 1,
      deviceHead: true,
      localKv: true,
      opOffload: true,
      rotation: true,
    },
    environment: {},
  } as const satisfies LlamaOperationEvidence;
}
function runtime(evidence: LlamaOperationEvidence = runtimeEvidence()) {
  const r = resolveLlamaOperationRuntime(file(), evidence);
  assert.equal(r.status, 'resolved', JSON.stringify(r));
  return r;
}
const prompt = { kind: 'cli', promptTokens: 760, decodeSteps: 4 } as const;
const both = { bos: true, eos: true };
const direct = { cpu: execution.cpu, upload: residency.upload };

test('automatic operation placement binds post-fit layers, CPU lookup and the loaded file', () => {
  const e = runtimeEvidence();
  const { loaded } = e.runtime;
  for (const [patch, reason] of [
    [{ loaded: { ...loaded, fileSize: loaded.fileSize + 1 } }, 'artifact-mismatch'],
    [{ deviceLayers: 4 }, 'deviceLayers'],
    [{ localKv: false }, 'localKv'],
    [{ hostLookup: false }, 'hostLookup'],
    [{ opOffload: false }, 'opOffload'],
    [{ cudaBackends: 2 }, 'cudaBackends'],
    [{ split: 'row' }, 'split-mode'],
  ] as const) {
    const r = resolveLlamaOperationRuntime(file(), { ...e, runtime: { ...e.runtime, ...patch } });
    assert.ok(r.status !== 'resolved');
    assert.equal(r.reason, reason);
  }
  assert.equal(runtime(runtimeEvidence(1)).probe.dense?.deviceLayers, 0);
  assert.equal(runtime(runtimeEvidence(5)).probe.dense?.deviceLayers, 4);
});

test('automatic dense probing can disable attention without invalidating forced FA', () => {
  const e = { ...runtimeEvidence(), environment: { GGML_OP_OFFLOAD_MIN_BATCH: '1' } };
  const r = resolveLlamaOperationRuntime(file(), e);
  assert.equal(r.status, 'outside-profile');
  assert.equal(r.reason, 'flash-disabled');
  const forced = runtime({ ...e, attention: { ...e.attention, flash: 'on' } });
  assert.equal(forced.probes, 3);
  assert.equal(forced.probe.dense, undefined);
  const packed = runtime({
    ...e,
    storage: { ...e.storage, kernel: 'avx2-repack', noHost: true, repack: true },
  });
  assert.equal(packed.probe.dense?.mismatches, 0);
  assert.equal(packed.probes, 4);
});

test('probe failure, conflicting observations and unobserved build flags stay distinct', () => {
  const e = runtimeEvidence();
  for (const [flashProbe, status] of [
    ['match', 'resolved'],
    ['failure', 'probe-failed'],
    ['empty', 'unknown'],
    ['mismatch', 'unknown'],
  ] as const) {
    const r = resolveLlamaOperationRuntime(file(), {
      ...e,
      attention: { ...e.attention, flashProbe },
    });
    assert.equal(r.status, status);
  }
  assert.equal(
    resolveLlamaOperationRuntime(file(), { ...e, build: { ...e.build, flash: undefined } }).status,
    'unknown',
  );
  assert.equal(
    resolveLlamaOperationRuntime(file(), {
      ...e,
      attention: { ...e.attention, rowsProbe: 'match' },
    }).status,
    'unknown',
  );
});

test('quantized AUTO skips the FA probe and requires the matched pair and rotation', () => {
  const e = {
    ...runtimeEvidence(1),
    attention: { flash: 'auto', key: 'q8', value: 'q8' } as const,
  };
  assert.equal(runtime(e).probes, 3);
  assert.equal(
    resolveLlamaOperationRuntime(file(), { ...e, attention: { ...e.attention, flash: 'off' } })
      .status,
    'incompatible',
  );
  assert.equal(
    resolveLlamaOperationRuntime(file(), {
      ...e,
      build: { ...e.build, vectorPairs: { fp16: true } },
    }).status,
    'unknown',
  );
  assert.equal(
    resolveLlamaOperationRuntime(file(), { ...e, environment: { LLAMA_ATTN_ROT_DISABLE: '1' } })
      .status,
    'outside-profile',
  );
});

test('direct dispatch requires disabled graph capture, a supported pool and conversion scratch', () => {
  const f = runtimeEvidence();
  const e = { ...f, build: { ...f.build, graphs: true } };
  assert.equal(resolveLlamaOperationRuntime(file(), e).status, 'outside-profile');
  assert.equal(
    runtime({ ...e, environment: { GGML_CUDA_DISABLE_GRAPHS: '0' } }).pool.mode,
    'legacy',
  );
  for (const environment of [
    { GGML_CUDA_POOL_DEBUG: '1' },
    { GGML_CUDA_GRAPH_OPT: '1' },
    { GGML_CUDA_ENABLE_UNIFIED_MEMORY: '1' },
    { GGML_CUDA_CONVERT_SCRATCH: '0' },
  ]) {
    assert.equal(
      resolveLlamaOperationRuntime(file(), { ...f, environment }).status,
      'outside-profile',
    );
  }
  assert.equal(
    resolveLlamaOperationRuntime(file(), { ...f, device: { ...f.device, vmm: true } }).status,
    'unknown',
  );
});

test('a CLI completion needs a sampling cell and cannot silently drop decodes', () => {
  assert.deepEqual(llamaCompletionLimit(768, 768, 0), { status: 'reject', executed: 0 });
  assert.deepEqual(llamaCompletionLimit(768, 766, 3), { status: 'stopped', executed: 1 });
  assert.deepEqual(llamaCompletionLimit(768, 766, 1), { status: 'ok', executed: 1 });
  const r = runtime();
  for (const n of [764, 768, 0, -1, 2.5])
    assert.equal(
      r.plan({ warmup: both, request: { ...prompt, promptTokens: n } }).status,
      'outside-profile',
    );
  assert.throws(
    () =>
      llamaOperationBatches({ ...r.context, batchTokens: 0 }, 'fp16', 1024, {
        warmup: both,
        request: prompt,
      }),
    RangeError,
  );
});

test('the unpadded prompt batch leaves a short zero-output tail and preserves the KV span', () => {
  const p = runtime().plan({ warmup: both, request: prompt });
  assert.equal(p.status, 'planned');
  assert.deepEqual(
    p.stages.slice(3, 5).map((s) => s.startupTokens),
    [
      ['bos', 'eos'],
      ['zero', 'zero'],
    ],
  );
  assert.deepEqual(
    p.stages.slice(5, 9).map((s) => [s.call, s.shape.tokens, s.shape.span, s.outputs]),
    [
      [0, 512, 512, []],
      [0, 1, 768, []],
      [1, 247, 768, [246]],
      [2, 1, 768, [0]],
    ],
  );
  assert.equal(p.used, 764);
  const result = p.replay({
    ...direct,
    activeBlocksPerSm: p.deviceAttentionLayers.map((n) => (n ? 1 : null)),
  });
  assert.equal(result.status, 'replayed');
  assert.equal(result.trace.output.hostIdBytes, 4 * (4096 + 513));
  assert.equal(result.trace.steps.length, p.stages.length);
  assert.equal(result.evidence, 'conditional');
});

test('one-row microbatches split the startup tokens before each clear', () => {
  const f = runtimeEvidence();
  const r = runtime({ ...f, context: { ...f.context, microbatch: 1 } });
  const p = r.plan({ warmup: both, request: { ...prompt, promptTokens: 1, decodeSteps: 0 } });
  assert.equal(p.status, 'planned');
  assert.deepEqual(
    p.stages.slice(3).map((s) => [s.phase, s.startupTokens, s.outputs]),
    [
      ['warmup', ['bos'], []],
      ['warmup', ['eos'], [1]],
      ['probe', ['zero'], []],
      ['probe', ['zero'], [1]],
      ['live', [], [0]],
    ],
  );
  assert.equal(p.used, 1);
});

test('a head-only offload can require CUDA occupancy for prefill but skip it on decode', () => {
  const p = runtime(runtimeEvidence(1)).plan({ warmup: 'disabled', request: prompt });
  assert.equal(p.status, 'planned');
  assert.deepEqual(p.deviceAttentionLayers, [0, 0, 0, 0, 4, 0, 4, 0, 0, 0, 0]);
  const empty = p.stages.map(() => null);
  assert.equal(p.replay({ ...direct, activeBlocksPerSm: empty }).status, 'unknown');
  const r = p.replay({
    ...direct,
    activeBlocksPerSm: p.deviceAttentionLayers.map((n) => (n ? 1 : null)),
  });
  assert.equal(r.status, 'replayed');
  assert.equal(r.trace.steps[5].launches.length, 0);
  assert.ok(r.trace.steps[4].state.poolBytes > 0);
  assert.equal(r.trace.steps[5].state.poolBytes, r.trace.steps[4].state.poolBytes);
});

test('the mandatory two-token probe survives disabled warmup and can force a later replan', () => {
  const f = runtimeEvidence(2);
  const r = runtime({
    ...f,
    context: { ...f.context, context: 257, batch: 1024, microbatch: 127 },
    environment: { GGML_OP_OFFLOAD_MIN_BATCH: '33' },
  });
  const p = r.plan({
    warmup: 'disabled',
    request: { kind: 'cli', promptTokens: 509, decodeSteps: 2 },
  });
  assert.equal(p.status, 'planned');
  assert.equal(p.stages[3].phase, 'probe');
  assert.deepEqual(p.stages[3].startupTokens, ['zero', 'zero']);
  assert.equal(p.stages[4].shape.outputs, 0);
  const result = p.replay({ ...direct, activeBlocksPerSm: p.stages.map(() => 1) });
  assert.equal(result.status, 'replayed');
  const steps = result.trace.steps;
  assert.ok(steps[3].state.poolBytes > 0);
  assert.equal(steps[4].arena.replanned, true);
  assert.equal(steps[5].arena.replanned, false);
  assert.equal(steps[4].state.deviceGraphBytes, steps.at(-1)!.state.deviceGraphBytes);
});

function submission(n: number, output = n - 1, clear = false) {
  return {
    remove: clear ? [0] : [],
    tokens: Array.from({ length: n }, (_, i) => ({ slot: 0, output: output === i })),
  };
}
test('a later microbatch failing preparation suppresses the entire logical call', () => {
  const f = runtimeEvidence();
  const r = runtime({ ...f, context: { ...f.context, context: 512, batch: 512, microbatch: 128 } });
  const calls = [submission(300), submission(256)];
  const p = r.plan({ warmup: both, request: { kind: 'submissions', calls } });
  assert.equal(p.status, 'planned');
  assert.equal(p.failedCall, 1);
  assert.equal(p.used, 300);
  assert.equal(p.stages.at(-1)!.call, 0);
  const activeBlocksPerSm = p.stages.map(() => 1);
  const run = p.replay({ ...direct, activeBlocksPerSm });
  assert.equal(run.status, 'replayed');
  assert.equal(run.failedCall, 1);
  const early = p.replay({
    ...direct,
    activeBlocksPerSm: p.stages.map(() => null),
    deviceBudgetBytes: 0,
  });
  assert.equal(early.status, 'replayed');
  assert.equal(early.trace.failure?.component, 'weights');
  assert.equal(early.used, null);
  assert.equal(early.failedCall, null);
});

test('whole removal starts a fresh span while the VMM pool remains allocated', () => {
  const f = runtimeEvidence();
  const r = runtime({ ...f, device: { ...f.device, vmm: true, granularityBytes: 2097152 } });
  const p = r.plan({
    warmup: 'disabled',
    request: { kind: 'submissions', calls: [submission(512), submission(2, 0, true)] },
  });
  assert.equal(p.status, 'planned');
  assert.equal(p.used, 2);
  assert.deepEqual(
    p.stages.slice(-2).map((s) => s.shape.span),
    [512, 256],
  );
  assert.deepEqual(p.stages.at(-1)?.outputs, [0]);
  const run = p.replay({ ...direct, activeBlocksPerSm: p.stages.map(() => 1) });
  assert.equal(run.status, 'replayed');
  const steps = run.trace.steps;
  assert.ok(steps.at(-2)!.state.poolBytes > 0);
  assert.ok(steps.at(-1)!.state.poolBytes >= steps.at(-2)!.state.poolBytes);
});

test('mutating the original tokens or inspecting the plan cannot change the replay', () => {
  const r = runtime();
  const call = submission(33);
  const p = r.plan({ warmup: 'disabled', request: { kind: 'submissions', calls: [call] } });
  assert.equal(p.status, 'planned');
  call.tokens.length = 0;
  for (const v of [
    r.context.prefill,
    r.context.decode,
    p.stages,
    p.stages[4],
    p.stages[4].shape,
    p.stages[4].outputs,
    p.deviceAttentionLayers,
  ])
    assert.ok(Object.isFrozen(v));
  assert.equal(p.stages[4].shape.tokens, 33);
  const opts = { ...direct, activeBlocksPerSm: p.stages.map(() => 1) };
  const changed = { ...opts, graphs: false };
  assert.equal(p.replay(changed).status, 'outside-profile');
  assert.equal(p.replay(opts).status, 'replayed');
});
