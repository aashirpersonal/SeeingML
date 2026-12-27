// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { GGUF_PREFIX_LIMIT, readGgufHeader } from '../../inference/ggufReader';
import { fetchHfGguf, type HfGgufChoice } from '../hfGguf';
import { fetchHuggingFaceConfig } from '../hfConfigParser';
import { withDeadline } from '../hfImportReader';

const repo = 'demo/model';
const revision = 'a'.repeat(40);
const url = 'https://huggingface.co/' + repo + '/resolve/' + revision + '/';
const names = ['A/test-00001-of-00002.gguf', 'A/test-00002-of-00002.gguf'];
const MiB = 1024 * 1024;

// Compact, independent directory writer. Only serve synthetic prefixes.
function fixture(
  index: number,
  options: {
    type?: number;
    total?: number;
    count?: number;
    empty?: boolean;
    name?: string;
    arch?: string;
    tokenMiB?: number;
  } = {},
) {
  const { type = index ? 40 : 39, total = 2, count = 2, empty = false, tokenMiB = 0 } = options;
  const arch = options.arch ?? (index === 0 ? 'gemma4' : undefined);
  const bytes = Buffer.alloc(tokenMiB ? GGUF_PREFIX_LIMIT : 128 * 1024);
  let at = 0;
  const u16 = (n: number) => {
    at = bytes.writeUInt16LE(n, at);
  };
  const u32 = (n: number) => {
    at = bytes.writeUInt32LE(n, at);
  };
  const u64 = (n: number) => {
    at = bytes.writeBigUInt64LE(BigInt(n), at);
  };
  const str = (v: string) => {
    u64(Buffer.byteLength(v));
    at += bytes.write(v, at);
  };
  const key = (name: string, kind: number) => {
    str(name);
    u32(kind);
  };
  at += bytes.write('GGUF');
  u32(3);
  u64(empty ? 0 : 1);
  u64((count > 1 ? 3 : 0) + (arch ? 3 : 0) + (tokenMiB ? 1 : 0));
  if (count > 1) {
    key('split.no', 2);
    u16(index);
    key('split.count', 2);
    u16(count);
    key('split.tensors.count', 5);
    u32(total);
  }
  if (arch) {
    key('general.architecture', 8);
    str(arch);
    key('gemma4.attention.sliding_window_pattern', 9);
    u32(7);
    u64(3);
    bytes.set([1, 1, 0], at);
    at += 3;
    key('gemma4.attention.head_count_kv', 9);
    u32(4);
    u64(3);
    u32(4);
    u32(4);
    u32(2);
  }
  if (tokenMiB) {
    key('tokenizer.ggml.tokens', 9);
    u32(8);
    u64(tokenMiB);
    for (let n = 0; n < tokenMiB; n++) {
      u64(MiB);
      at += MiB;
    }
  }
  if (!empty && at < bytes.length) {
    str(options.name ?? 't' + index);
    u32(2);
    u64(64);
    u64(2 ** 18);
    u32(type);
    u64(0);
  }
  const dataStart = Math.ceil(at / 32) * 32;
  const payload = empty ? 0 : (type === 39 ? 34 : 36) * 2 ** 18;
  return {
    bytes,
    dataStart,
    payload,
    size: dataStart + payload,
    rfilename: count > 1 ? names[index] : 'model.gguf',
  };
}

function mockRanges(t: TestContext, parts: ReturnType<typeof fixture>[]) {
  const starts = new Map<string, number>();
  t.mock.method(globalThis, 'fetch', async (target: string, init: RequestInit) => {
    const part = parts.find((p) => url + p.rfilename === target)!;
    const range = new Headers(init.headers).get('Range')!;
    const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(range)!;
    assert.equal(Number(a), starts.get(target) ?? 0);
    assert.ok(Number(b) + 1 < part.size);
    assert.ok(Number(b) < part.bytes.length);
    starts.set(target, Number(b) + 1);
    return new Response(part.bytes.subarray(Number(a), Number(b) + 1), {
      status: 206,
      headers: { 'Content-Range': `bytes ${a}-${b}/${part.size}` },
    });
  });
  return starts;
}

function load(parts: Record<string, unknown>[], filename?: string) {
  return fetchHfGguf(repo, revision, parts, filename, new AbortController().signal);
}

test('a later shard link verifies the complete pinned directory and sums actual mixed block sizes', async (t) => {
  const a = fixture(0);
  const b = fixture(1);
  const seen = mockRanges(t, [a, b]);
  const file = await load([b, a], names[1]);
  assert.deepEqual(
    [...seen.keys()],
    names.map((name) => url + name),
  );
  assert.equal(file.filename, names[0]);
  assert.equal(file.fileSize, a.size + b.size);
  assert.equal(file.header.dataStart, a.dataStart + b.dataStart);
  assert.equal(file.header.payloadBytes, a.payload + b.payload);
  assert.deepEqual(
    file.header.tensors.map((t) => t.bytes),
    [a.payload, b.payload],
  );
  assert.deepEqual(file.header.numericArrays.get('gemma4.attention.head_count_kv'), [4, 4, 2]);
  assert.deepEqual(
    file.header.numericArrays.get('gemma4.attention.sliding_window_pattern'),
    [1, 1, 0],
  );
  assert.throws(() => readGgufHeader(a.bytes, a.size), /single-file/);
});

test('a metadata-only first shard is valid only as part of the verified set', async (t) => {
  const a = fixture(0, { empty: true, total: 1 });
  const b = fixture(1, { total: 1 });
  mockRanges(t, [a, b]);
  assert.throws(() => readGgufHeader(a.bytes.subarray(0, a.size), a.size), /directory counts/);
  const file = await load([a, b]);
  assert.equal(file.header.tensors.length, 1);
  assert.equal(file.header.payloadBytes, b.payload);
});

test('a split is offered once, with the total size, alongside standalone alternatives', async (t) => {
  const a = fixture(0);
  const b = fixture(1);
  t.mock.method(globalThis, 'fetch', () => assert.fail('unexpected fetch'));
  await assert.rejects(
    load([
      b,
      a,
      { rfilename: 'b.gguf', size: 500 },
      { rfilename: 'c-00001-of-00003.gguf', size: 500 },
    ]),
    (err: Error & { choices: HfGgufChoice[] }) => {
      assert.deepEqual(err.choices, [
        { filename: names[0], fileSize: a.size + b.size, url: url + names[0], shardCount: 2 },
        { filename: 'b.gguf', fileSize: 500, url: url + 'b.gguf' },
      ]);
      return true;
    },
  );
});

test('incomplete, oversized, malformed and conflicting split manifests fail before any range', async (t) => {
  const a = fixture(0);
  const b = fixture(1);
  const requests = t.mock.method(globalThis, 'fetch', () => assert.fail('unexpected fetch'));
  for (const files of [
    [a],
    [a, b, b],
    [a, { ...b, rfilename: 'B/test-00002-of-00002.gguf' }],
    [a, { ...b, lfs: { size: b.size + 1 } }],
    [a, { ...b, size: Number.MAX_SAFE_INTEGER }],
    [{ ...a, rfilename: 'test-00001-of-99999.gguf' }],
    [{ ...a, rfilename: 'test-1-of-2.gguf' }],
  ])
    await assert.rejects(load(files), /shard|size/i);
  assert.equal(requests.mock.callCount(), 0);
});

test('no partial result on swapped parts, inconsistent metadata, missing or duplicated tensors', async (t) => {
  const a = fixture(0);
  const b = fixture(1);
  for (const [first, second, issue] of [
    [a, { ...fixture(0), rfilename: names[1] }, /shard metadata/],
    [a, fixture(1, { count: 3 }), /shard metadata/],
    [a, fixture(1, { total: 3 }), /inconsistent/],
    [a, fixture(1, { arch: 'llama' }), /inconsistent/],
    [a, fixture(1, { name: 't0' }), /Duplicate tensor/],
    [a, { ...b, size: b.size + 1 }, /match the file/],
    [fixture(0, { total: 3 }), fixture(1, { total: 3 }), /missing tensors/],
  ] as const) {
    mockRanges(t, [first, second]);
    await assert.rejects(load([first, second]), issue);
    t.mock.restoreAll();
  }
});

test('large tokenizer arrays can cross 8 MiB but still obey the 16 MiB prefix limit', async (t) => {
  const file = fixture(0, { count: 1, tokenMiB: 9 });
  const seen = mockRanges(t, [file]);
  const result = await load([file]);
  assert.equal(result.header.dataStart, file.dataStart);
  assert.equal(result.header.arrayLengths.get('tokenizer.ggml.tokens'), 9);
  assert.ok(seen.get(url + file.rfilename)! <= GGUF_PREFIX_LIMIT);
  const huge = fixture(0, { count: 1, tokenMiB: 16 });
  assert.throws(() => readGgufHeader(huge.bytes, huge.size), /limit/);
});

test('GGUF repositories offer pinned choices even with a sidecar config, preserving explicit configs and mixed repositories', async (t) => {
  const id = repo + '-GGUF';
  const siblings = ['config.json', 'model.gguf', ...names].map((rfilename) => ({
    rfilename,
    size: 1000,
  }));
  t.mock.method(globalThis, 'fetch', async (target: string) => {
    if (target.includes('/api/models/')) return Response.json({ sha: revision, siblings });
    assert.ok(target.endsWith('/config.json'));
    return Response.json({ num_hidden_layers: 16, hidden_size: 2048, num_attention_heads: 16 });
  });
  await assert.rejects(fetchHuggingFaceConfig(id), (e: Error & { choices: HfGgufChoice[] }) => {
    assert.equal(e.choices.length, 2);
    assert.equal(e.choices[1].shardCount, 2);
    return true;
  });
  const config = await fetchHuggingFaceConfig(
    'https://huggingface.co/' + id + '/blob/main/config.json',
  );
  assert.equal(config.spec.sourceKind, 'hub-config');
  siblings.push({ rfilename: 'pytorch_model.bin', size: 10000 });
  assert.equal((await fetchHuggingFaceConfig(id)).spec.sourceKind, 'hub-config');
});

test('verified large directories have a fixed end-to-end deadline and retain the stall timeout', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  for (const stall of [false, true]) {
    await assert.rejects(
      withDeadline(
        60_000,
        async (signal, progress) => {
          for (let i = 0; i < 5; i++) {
            progress(true);
            t.mock.timers.tick(10_000);
            signal.throwIfAborted();
          }
          if (!stall) progress(true);
          t.mock.timers.tick(stall ? 1999 : 9999);
          assert.equal(signal.aborted, false);
          t.mock.timers.tick(1);
          signal.throwIfAborted();
        },
        12_000,
        undefined,
        24_000,
      ),
      { name: 'AbortError' },
    );
  }
});
