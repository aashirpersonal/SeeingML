// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test } from 'node:test';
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
