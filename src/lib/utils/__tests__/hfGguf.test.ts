// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { fetchHfGguf, parseHfLink } from '../hfGguf';

const repo = 'owner/derived-model';
const sha = '017a'.repeat(10);
const hf = `https://huggingface.co/${repo}`;
const filename = 'weights/derived model-Q4_K_M.gguf';
const first = 128 * 1024;

// GGUF v3 with a skippable byte array followed by one 16 MiB F32 tensor.
// Only allocate the requested prefix. Any request for the full file fails.
function fixture(padding = first) {
  const directory = Buffer.alloc(2 * first);
  directory.write('GGUF');
  directory.writeUInt32LE(3, 4);
  directory.writeBigUInt64LE(1n, 8);
  directory.writeBigUInt64LE(1n, 16);
  directory.writeBigUInt64LE(4n, 24);
  directory.write('meta', 32);
  directory.writeUInt32LE(9, 36);
  directory.writeUInt32LE(0, 40);
  directory.writeBigUInt64LE(BigInt(padding), 44);
  const offset = 52 + padding;
  if (offset < directory.length) {
    directory.writeBigUInt64LE(1n, offset);
    directory.write('w', offset + 8);
    directory.writeUInt32LE(1, offset + 9);
    directory.writeBigUInt64LE(2n ** 22n, offset + 13);
    // GGML type and data offset are both zero.
  }
  const fileSize = Math.ceil((offset + 33) / 32) * 32 + 2 ** 24;
  return { directory, fileSize };
}

function blockNetwork(t: TestContext) {
  return t.mock.method(globalThis, 'fetch', () => assert.fail('Unexpected request'));
}

test('explicit GGUF links preserve exact file, case and revision, discarding signed query text', () => {
  for (const route of ['blob', 'resolve', 'raw']) {
    assert.deepEqual(
      parseHfLink(`${hf}/${route}/refs%2Fpr%2F2/weights/Mini%20A%2BB.GGUF?download=true#foo`, repo),
      { revision: 'refs/pr/2', filename: 'weights/Mini A+B.GGUF' },
    );
  }
  assert.deepEqual(parseHfLink(`huggingface.co/${repo}/blob/${sha}/x.gguf`, repo), {
    revision: sha,
    filename: 'x.gguf',
  });
  for (const input of [repo, hf]) assert.equal(parseHfLink(input, repo), undefined);
  for (const path of ['/tree/main', '/blob/main/config.json'])
    assert.deepEqual(parseHfLink(hf + path, repo), { revision: 'main' });
});

test('unsafe paths and revisions fail before normalization can erase a file selection', () => {
  for (const suffix of [
    '../x.gguf',
    '%2e%2e/x.gguf',
    'main/../x.gguf',
    'main/%2e%2e/x.gguf',
    'main/%252e%252e/x.gguf',
    'main/w%2Fx.gguf',
    'main/x%5Cy.gguf',
    'main/%00.gguf',
    'main//x.gguf',
    '%2F/x.gguf',
    'main/%.gguf',
  ])
    assert.throws(() => parseHfLink(hf + '/blob/' + suffix, repo), /valid revision/i);
  assert.throws(() => parseHfLink(hf + '/resolve/main/test.gguf', 'other/repo'));
});

test('a pinned file is selected exactly, then read in progressive non-overlapping ranges', async (t) => {
  const { directory, fileSize } = fixture();
  const requests: string[] = [];
  const controller = new AbortController();
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    assert.equal(url, `${hf}/resolve/${sha}/weights/derived%20model-Q4_K_M.gguf`);
    assert.equal(init.signal, controller.signal);
    const range = new Headers(init.headers).get('Range')!;
    requests.push(range);
    const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(range)!;
    assert.ok(Number(end) < directory.length);
    return new Response(directory.subarray(Number(start), Number(end) + 1), {
      status: 206,
      headers: { 'Content-Range': `bytes ${start}-${end}/${fileSize}` },
    });
  });
  const result = await fetchHfGguf(
    repo,
    sha,
    [
      { rfilename: 'wrong.gguf', size: fileSize },
      { rfilename: filename, lfs: { size: fileSize } },
    ],
    filename,
    controller.signal,
  );
  assert.deepEqual(requests, ['bytes=0-131071', 'bytes=131072-262143']);
  assert.equal(result.filename, filename);
  assert.equal(result.fileSize, fileSize);
  assert.equal(result.header.payloadBytes, 2 ** 24);
});

test('a single model can be discovered among projectors and adapters with hidden CORS headers', async (t) => {
  const { directory, fileSize } = fixture(0);
  const siblings = [
    'README.md',
    'mmproj-model.gguf',
    'adapter.gguf',
    'model-lora-F16.gguf',
    filename,
  ].map((rfilename) => ({ rfilename, size: fileSize }));
  const reader = t.mock.method(
    globalThis,
    'fetch',
    async () => new Response(directory.subarray(0, first), { status: 206 }),
  );
  const result = await fetchHfGguf(repo, sha, siblings, undefined, new AbortController().signal);
  assert.equal(result.filename, filename);
  assert.equal(reader.mock.callCount(), 1);
});

test('ambiguous, absent, partial and unsafe file selections never read weights', async (t) => {
  const fetch = blockNetwork(t);
  const attempt = (names: string[], file?: string) =>
    fetchHfGguf(
      repo,
      sha,
      names.map((rfilename) => ({ rfilename, size: 1000 })),
      file,
      new AbortController().signal,
    );
  await assert.rejects(
    attempt([filename, 'other.gguf']),
    /2 GGUF files.*other.gguf.*exact GGUF file URL/i,
  );
  await assert.rejects(attempt([filename, filename], filename), /cannot be verified/i);
  await assert.rejects(attempt([filename], 'other.gguf'), /cannot be verified/i);
  await assert.rejects(attempt(['weights/../x.gguf']), /valid revision/i);
  await assert.rejects(attempt(['model-00001-of-00002.gguf']), /shard/i);
  await assert.rejects(attempt(['mmproj.gguf', filename], 'mmproj.gguf'), /projector/i);
  await assert.rejects(attempt(['adapter_config.json', 'adapter_model.safetensors']), /adapter/i);
  await assert.rejects(attempt(['mergekit_config.yml', 'model.safetensors']), /merge recipe/i);
  await assert.rejects(attempt(['model.safetensors']), /weights lack config.json/i);
  await assert.rejects(attempt([]), /no config.json/i);
  assert.equal(fetch.mock.callCount(), 0);
});

test('reject mutable references and absent, conflicting, or unsafe Hub sizes before fetching', async (t) => {
  const fetch = blockNetwork(t);
  const attempt = (meta: Record<string, unknown>, rev = sha) =>
    fetchHfGguf(
      repo,
      rev,
      [{ rfilename: filename, ...meta }],
      undefined,
      new AbortController().signal,
    );
  await assert.rejects(attempt({ size: 512 }, 'main'), /pin/);
  for (const meta of [
    {},
    { size: 0 },
    { size: 24.5 },
    { size: 2 ** 53 },
    { size: '1000' },
    { size: 42, lfs: { size: 48 } },
  ])
    await assert.rejects(attempt(meta), /GGUF size/);
  assert.equal(fetch.mock.callCount(), 0);
});

test('a changed total on a second range aborts the import', async (t) => {
  const { directory, fileSize } = fixture();
  let n = 0;
  t.mock.method(globalThis, 'fetch', async () => {
    const start = n++ * first;
    return new Response(directory.subarray(start, start + first), {
      status: 206,
      headers: {
        'Content-Range': `bytes ${start}-${start + first - 1}/${fileSize + start}`,
      },
    });
  });
  await assert.rejects(
    fetchHfGguf(
      repo,
      sha,
      [{ rfilename: filename, size: fileSize }],
      filename,
      new AbortController().signal,
    ),
    /disagrees/i,
  );
  assert.equal(n, 2);
});

test('a server ignoring Range is cancelled before reading its model body', async (t) => {
  let cancelled = false;
  const stream = new ReadableStream(
    {
      pull() {
        assert.fail('read full model');
      },
      cancel() {
        cancelled = true;
      },
    },
    { highWaterMark: 0 },
  );
  t.mock.method(globalThis, 'fetch', async () => new Response(stream, { status: 200 }));
  await assert.rejects(
    fetchHfGguf(
      repo,
      sha,
      [{ rfilename: filename, size: 10 ** 10 }],
      filename,
      new AbortController().signal,
    ),
    /range/i,
  );
  assert.ok(cancelled);
});

test('a header claiming an oversized array fails without a second request', async (t) => {
  const { directory, fileSize } = fixture(8 * 1024 * 1024);
  const fetch = t.mock.method(
    globalThis,
    'fetch',
    async () => new Response(directory.subarray(0, first), { status: 206 }),
  );
  await assert.rejects(
    fetchHfGguf(
      repo,
      sha,
      [{ rfilename: filename, size: fileSize }],
      filename,
      new AbortController().signal,
    ),
    /limit/i,
  );
  assert.equal(fetch.mock.callCount(), 1);
});

test('a cancelled import cannot continue a partial GGUF read', async (t) => {
  const { directory, fileSize } = fixture();
  const controller = new AbortController();
  let cancelled = false;
  const fetch = t.mock.method(
    globalThis,
    'fetch',
    async () =>
      new Response(
        new ReadableStream(
          {
            pull(stream) {
              stream.enqueue(directory.subarray(0, first));
              controller.abort();
            },
            cancel() {
              cancelled = true;
            },
          },
          { highWaterMark: 0 },
        ),
        { status: 206 },
      ),
  );
  await assert.rejects(
    fetchHfGguf(repo, sha, [{ rfilename: filename, size: fileSize }], filename, controller.signal),
    { name: 'AbortError' },
  );
  assert.equal(fetch.mock.callCount(), 1);
  assert.ok(cancelled);
});

test('a malformed first prefix is terminal, even for files much larger than the import limit', async (t) => {
  const fetch = t.mock.method(
    globalThis,
    'fetch',
    async () => new Response(new Uint8Array(first), { status: 206 }),
  );
  await assert.rejects(
    fetchHfGguf(
      repo,
      sha,
      [{ rfilename: filename, size: 2 ** 34 }],
      undefined,
      new AbortController().signal,
    ),
    /GGUF version/i,
  );
  assert.equal(fetch.mock.callCount(), 1);
});

// Every string has a uint64 length, including an empty string. Deliberately
// split either the length word or its payload across the first boundary.
function strings(count: number, start: number) {
  const end = start + 8 * count + 10;
  const directory = Buffer.alloc(2 ** 20);
  directory.write('GGUF');
  directory.writeUInt32LE(3, 4);
  directory.writeBigUInt64LE(1n, 8);
  directory.writeBigUInt64LE(2n, 16);
  directory.writeBigUInt64LE(1n, 24);
  directory.write('a', 32);
  directory.writeUInt32LE(9, 33);
  directory.writeBigUInt64LE(BigInt(start - 74), 41);
  const key = start - 25;
  directory.writeBigUInt64LE(1n, key);
  directory.write('b', key + 8);
  directory.writeUInt32LE(9, key + 9);
  directory.writeUInt32LE(8, key + 13);
  directory.writeBigUInt64LE(BigInt(count), key + 17);
  directory.writeBigUInt64LE(10n, start);
  if (end + 33 <= directory.length) {
    directory.writeBigUInt64LE(1n, end);
    directory.write('w', end + 8);
    directory.writeUInt32LE(1, end + 9);
    directory.writeBigUInt64LE(2n ** 22n, end + 13);
  }
  return { directory, fileSize: Math.ceil((end + 33) / 32) * 32 + 2 ** 24 };
}

for (const split of [2, 10]) {
  test('string arrays skip impossible prefixes at a split of ' + split + ' bytes', async (t) => {
    const { directory, fileSize } = strings(60_000, first - split);
    const requests: string[] = [];
    t.mock.method(globalThis, 'fetch', async (_url: string, init: RequestInit) => {
      const range = new Headers(init.headers).get('Range')!;
      requests.push(range);
      const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(range)!;
      return new Response(directory.subarray(Number(a), Number(b) + 1), { status: 206 });
    });
    const result = await fetchHfGguf(
      repo,
      sha,
      [{ rfilename: filename, size: fileSize }],
      filename,
      new AbortController().signal,
    );
    assert.equal(result.header.arrayLengths.get('b'), 60_000);
    assert.deepEqual(requests, ['bytes=0-131071', 'bytes=131072-1048575']);
  });
}

test('a known minimum larger than the cap needs no further range', async (t) => {
  const { directory, fileSize } = strings(1_000_000, first - 10);
  // The first length is visible, its value would need another half MiB.
  directory.writeBigUInt64LE(524_288n, first - 10);
  const fetch = t.mock.method(
    globalThis,
    'fetch',
    async () => new Response(directory.subarray(0, first), { status: 206 }),
  );
  await assert.rejects(
    fetchHfGguf(
      repo,
      sha,
      [{ rfilename: filename, size: fileSize }],
      filename,
      new AbortController().signal,
    ),
    /limit/i,
  );
  assert.equal(fetch.mock.callCount(), 1);
});

test('a conflicting exposed file total cancels the range before reading', async (t) => {
  const { fileSize } = fixture();
  let pulls = 0;
  let cancelled = false;
  const body = new ReadableStream(
    {
      pull(c) {
        pulls++;
        c.close();
      },
      cancel() {
        cancelled = true;
      },
    },
    { highWaterMark: 0 },
  );
  t.mock.method(
    globalThis,
    'fetch',
    async () =>
      new Response(body, {
        status: 206,
        headers: { 'Content-Range': 'bytes 0-131071/' + (fileSize + 1) },
      }),
  );
  await assert.rejects(
    fetchHfGguf(
      repo,
      sha,
      [{ rfilename: filename, size: fileSize }],
      filename,
      new AbortController().signal,
    ),
    /disagrees/i,
  );
  assert.equal(pulls, 0);
  assert.ok(cancelled);
});
