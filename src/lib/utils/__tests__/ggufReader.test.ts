// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GGUF_HEADER_LIMIT,
  IncompleteGgufHeader,
  readGgufHeader,
} from '../../inference/ggufReader';

// Assemble bytes independently of the browser reader. Never allocate the weights.
const u32 = (n: number) => {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n);
  return b;
};
const u64 = (n: number | bigint) => {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n));
  return b;
};
const str = (s: string) => Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s)]);
const entry = (name: string, type: number, ...data: Buffer[]) =>
  Buffer.concat([str(name), u32(type), ...data]);
const tensor = (name: string, type: number, shape: number[], offset = 0) =>
  Buffer.concat([str(name), u32(shape.length), ...shape.map(u64), u32(type), u64(offset)]);
const file = (tensors: Buffer[], metadata: Buffer[] = []) =>
  Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(tensors.length),
    u64(metadata.length),
    ...metadata,
    ...tensors,
  ]);
const single = tensor('a', 0, [1]);
const padded = (n: number) => Math.ceil(n / 32) * 32;
const fail = (b: Buffer, pattern: RegExp) =>
  assert.throws(() => readGgufHeader(b, 100_000_000), pattern);

test('GGUF v3 directory separates mixed row payloads, inter-tensor padding and tokenizer arrays', () => {
  const b = file(
    [tensor('A', 12, [512, 3]), tensor('B', 8, [32, 2], 896), tensor('C', 30, [5], 1024)],
    [
      entry('general.architecture', 8, str('llama')),
      entry('general.alignment', 4, u32(64)),
      entry('tokenizer.ggml.tokens', 9, u32(8), u64(3), str('a'), str('🌍'), str('')),
      entry('tokenizer.ggml.scores', 9, u32(6), u64(3), Buffer.alloc(12)),
      entry('llama.block_count', 4, u32(28)),
      entry('flag', 7, Buffer.of(1)),
    ],
  );
  const start = Math.ceil(b.length / 64) * 64;
  const backing = Buffer.concat([Buffer.alloc(7), b, Buffer.alloc(5)]);
  const h = readGgufHeader(backing.subarray(7, 7 + b.length), start + 1088);
  assert.equal(h.dataStart, start);
  assert.equal(h.alignment, 64);
  assert.deepEqual(
    h.metadata,
    new Map<string, unknown>([
      ['general.architecture', 'llama'],
      ['general.alignment', 64],
      ['llama.block_count', 28],
      ['flag', true],
    ]),
  );
  assert.deepEqual(
    [...h.arrayLengths],
    [
      ['tokenizer.ggml.tokens', 3],
      ['tokenizer.ggml.scores', 3],
    ],
  );
  assert.equal(h.payloadBytes, 6 * 144 + 2 * 34 + 10);
  assert.deepEqual(
    h.tensors.map((t) => t.bytes),
    [864, 68, 10],
  );
  assert.deepEqual(h.tensors[1], {
    name: 'B',
    dimensions: [32, 2],
    type: 8,
    offset: 896,
    bytes: 68,
  });
  assert.equal(readGgufHeader(b, start + 1034).payloadBytes, h.payloadBytes);
  for (const bad of [1033, 1035, 1089])
    assert.throws(() => readGgufHeader(b, start + bad), /match the file/);
});

test('every truncated prefix is retryable only up to the known file and directory limits', () => {
  const b = file(
    [single],
    [entry('label', 8, str('分')), entry('array', 9, u32(8), u64(1), str('word'))],
  );
  const size = padded(b.length) + 4;
  for (let n = 0; n < b.length; n++) {
    assert.throws(
      () => readGgufHeader(b.subarray(0, n), size),
      (e: unknown) =>
        e instanceof IncompleteGgufHeader && e.requiredBytes > n && e.requiredBytes <= b.length,
    );
  }
  assert.equal(readGgufHeader(b, size).payloadBytes, 4);
  assert.throws(() => readGgufHeader(b.subarray(0, 30), 30), /Truncated header/);
  assert.throws(() => readGgufHeader(b, NaN), /file size/);
  assert.throws(() => readGgufHeader(b, size + 0.5), /file size/);
  fail(file([single], [entry('a', 9, u32(0), u64(GGUF_HEADER_LIMIT))]), /8 MiB/);
});

test('encoded row length uses the tensor type, independent of the advertised file recipe', () => {
  // Each fixture stores exactly 256 values. Values include scales and minima.
  const expected = [
    [0, 1024],
    [1, 512],
    [2, 144],
    [3, 160],
    [6, 176],
    [7, 192],
    [8, 272],
    [10, 84],
    [11, 110],
    [12, 144],
    [13, 176],
    [14, 210],
    [16, 66],
    [17, 74],
    [18, 98],
    [19, 50],
    [20, 144],
    [21, 110],
    [22, 82],
    [23, 136],
    [29, 56],
    [30, 512],
  ];
  for (const [id, size] of expected) {
    const b = file([tensor('t', id, [256])], [entry('general.file_type', 4, u32(15))]);
    assert.equal(readGgufHeader(b, padded(b.length) + size).payloadBytes, size);
  }
  const b = file([tensor('t', 1, [65536, 65536])]);
  assert.equal(readGgufHeader(b, padded(b.length) + 2 ** 33).payloadBytes, 2 ** 33);
  fail(file([tensor('t', 12, [128, 2])]), /within a row/);
  fail(file([tensor('t', 8, [16, 2])]), /within a row/);
  fail(file([tensor('t', 42, [1])]), /Unsupported GGML/);
});

test('little-endian v2 uses the same uint64 counts, tokenizer arrays and aligned offsets as v3', () => {
  const v3 = file(
    [tensor('A', 12, [256, 3]), tensor('B', 0, [4], 448)],
    [entry('tokenizer.ggml.tokens', 9, u32(8), u64(2), str('a'), str('🌍'))],
  );
  const v2 = Buffer.from(v3);
  v2.writeUInt32LE(2, 4);
  const size = padded(v3.length) + 464;
  assert.deepEqual(readGgufHeader(v2, size), readGgufHeader(v3, size));
  assert.throws(() => readGgufHeader(v2, size - 1), /tensor|match the file/i);
  v2.writeUInt32BE(2, 4);
  fail(v2, /little-endian/);
});

test('directory rejects invalid counts, dimensions, overlapping ranges and arithmetic overflow', () => {
  const b = file([single]);
  fail(Buffer.concat([Buffer.from('FUGG'), b.subarray(4)]), /version 2 or 3/);
  for (const version of [0, 1, 4]) {
    fail(Buffer.concat([b.subarray(0, 4), u32(version), b.subarray(8)]), /version 2 or 3/);
  }
  fail(Buffer.concat([b.subarray(0, 8), u64(1n << 63n), b.subarray(16)]), /exact range/);
  fail(Buffer.concat([b.subarray(0, 16), u64(4097)]), /counts/);
  fail(file([]), /counts/);
  fail(file([single, single]), /duplicate tensor/);
  fail(file([single, tensor('b', 0, [2], 4)]), /offset/);
  fail(file([single, tensor('b', 0, [2], 64)]), /offset/);
  fail(file([tensor('a', 0, [0])]), /dimension/);
  fail(file([tensor('a', 0, [1, 1, 1, 1, 1])]), /rank/);
  fail(file([tensor('a', 0, [2 ** 40, 2 ** 14])]), /exact range/);
  fail(file([tensor('a', 0, [2 ** 52])]), /exact range/);
  fail(file([tensor('a', 0, [2 ** 32])]), /Truncated tensor/);
});

test('metadata validation applies to skipped tokenizer fields too', () => {
  const bad = (...values: Buffer[]) => file([single], values);
  fail(bad(entry('a', 9, u32(0), u64(0)), entry('a', 0, Buffer.of(1))), /duplicate metadata/);
  fail(bad(entry('a', 9, u32(9), u64(3))), /element type/);
  fail(bad(entry('a', 9, u32(8), u64(1_000_001))), /Too many/);
  fail(
    bad(entry('tokenizer.ggml.tokens', 9, u32(0), u64(3), Buffer.alloc(3))),
    /tokenizer strings/,
  );
  fail(bad(entry('tokenizer.ggml.merges', 4, u32(10))), /tokenizer array/);
  fail(bad(entry('a', 7, Buffer.of(2))), /boolean/);
  fail(bad(entry('a', 9, u32(7), u64(1), Buffer.of(3))), /boolean/);
  fail(bad(entry('a', 8, u64(2 ** 32))), /string length/);
  fail(bad(entry('a', 6, u32(0x7fc00000))), /Non-finite/);
  fail(bad(entry('a', 17, Buffer.alloc(2))), /metadata type/);
  assert.throws(
    () => readGgufHeader(bad(entry('tokens', 9, u32(8), u64(1), u64(1), Buffer.of(0xff))), 1000),
    TypeError,
  );
  fail(bad(entry('general.alignment', 10, u64(32))), /alignment/);
  for (const n of [0, 4, 24, 2 ** 31])
    fail(bad(entry('general.alignment', 4, u32(n))), /alignment/);
  for (const key of ['split.no', 'split.count', 'split.tensors.count'])
    fail(bad(entry(key, 4, u32(2))), /single-file/);
});
