// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { fetchHuggingFaceConfig } from '../hfConfigParser';

const repo = 'demo/test-model';
const config = { num_hidden_layers: 16, hidden_size: 2048, num_attention_heads: 16 };
const header = new TextEncoder().encode(
  JSON.stringify({
    'model.layers.0.weight': {
      dtype: 'F16',
      shape: [1_000_000_000],
      data_offsets: [0, 2_000_000_000],
    },
  }),
);

function prefix(n = header.length) {
  const bytes = new Uint8Array(8);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(n), true);
  return bytes;
}

function mockRepo(
  t: TestContext,
  range: (request: string) => Response | Promise<Response>,
  shards = 1,
) {
  const siblings = Array.from({ length: shards }, (_, index) => ({
    rfilename: `model-${index}.safetensors`,
  }));
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    if (url.includes('/api/models/')) return Response.json({ siblings });
    if (url.endsWith('/config.json')) return Response.json(config);
    const requested = new Headers(init.headers).get('Range');
    assert.ok(requested);
    return range(requested);
  });
}

// No implicit prefetch. A pull proves application code attempted to consume the body.
function probe(chunks: Uint8Array[], status = 206, headers: HeadersInit = {}, stall = false) {
  const observed = { pulls: 0, cancelled: false };
  const body = new ReadableStream<Uint8Array>(
    {
      pull(controller) {
        observed.pulls++;
        const chunk = chunks.shift();
        if (chunk) controller.enqueue(chunk);
        else if (!stall) controller.close();
      },
      cancel() {
        observed.cancelled = true;
      },
    },
    { highWaterMark: 0 },
  );
  return { response: new Response(body, { status, headers }), observed };
}

for (const stage of ['prefix', 'header']) {
  test(`ignored ${stage} range (200) is cancelled without reading any shard data`, async (t) => {
    const { response, observed } = probe([stage === 'prefix' ? prefix() : header], 200);
    mockRepo(t, (range) =>
      stage === 'header' && range === 'bytes=0-7'
        ? new Response(prefix(), { status: 206 })
        : response,
    );
    const result = await fetchHuggingFaceConfig(repo);
    assert.deepEqual(observed, { pulls: 0, cancelled: true });
    assert.match(result.detectedNotes[0], /config.json only/i);
  });
}

test('206 without exposed length headers accepts exactly the requested bytes across chunks', async (t) => {
  const requests: string[] = [];
  mockRepo(t, (range) => {
    requests.push(range);
    const bytes = range === 'bytes=0-7' ? prefix() : header;
    return probe([bytes.slice(0, 3), bytes.slice(3)]).response;
  });
  const result = await fetchHuggingFaceConfig(repo);
  assert.deepEqual(requests, ['bytes=0-7', `bytes=8-${7 + header.length}`]);
  assert.equal(result.spec.totalParamsB, 1);
  assert.match(result.detectedNotes[0], /exact/i);
});

for (const [name, headers] of Object.entries<HeadersInit>({
  'incorrect length': { 'Content-Length': '9' },
  'incorrect offset': { 'Content-Range': 'bytes 1-8/10000' },
  'impossible total': { 'Content-Range': 'bytes 0-7/7' },
  'malformed range': { 'Content-Range': 'bytes */0' },
})) {
  test(`206 with ${name} is cancelled before any reads`, async (t) => {
    const { response, observed } = probe([prefix()], 206, headers);
    mockRepo(t, () => response);
    await fetchHuggingFaceConfig(repo);
    assert.deepEqual(observed, { pulls: 0, cancelled: true });
  });
}

test('truncated 206 is rejected even if the returned JSON parses', async (t) => {
  mockRepo(
    t,
    (request) =>
      new Response(request === 'bytes=0-7' ? prefix(header.length + 1) : header, { status: 206 }),
  );
  const result = await fetchHuggingFaceConfig(repo);
  assert.match(result.detectedNotes[0], /config.json only/i);
});

test('oversized 206 without length stops at the first extra byte', async (t) => {
  const { response, observed } = probe([header, new Uint8Array([32]), new Uint8Array(1000)]);
  mockRepo(t, (request) =>
    request === 'bytes=0-7' ? new Response(prefix(), { status: 206 }) : response,
  );
  const result = await fetchHuggingFaceConfig(repo);
  assert.deepEqual(observed, { pulls: 2, cancelled: true });
  assert.match(result.detectedNotes[0], /config.json only/i);
});

test('outstanding shard requests are bounded and oversized aggregate headers are never requested', async (t) => {
  let active = 0;
  let peak = 0;
  const requests: string[] = [];
  mockRepo(
    t,
    async (request) => {
      requests.push(request);
      peak = Math.max(peak, ++active);
      await new Promise<void>((resolve) => setImmediate(resolve));
      active--;
      return new Response(prefix(300_000), { status: 206 });
    },
    10,
  );
  await fetchHuggingFaceConfig(repo);
  assert.deepEqual(requests, Array(10).fill('bytes=0-7'));
  assert.ok(peak <= 4, `observed ${peak} concurrent requests`);
});

test('a stalled shard body is cancelled by the import deadline and preserves the config', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { response, observed } = probe([prefix()], 206, {}, true);
  mockRepo(t, () => response);
  const task = fetchHuggingFaceConfig(repo);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(observed.pulls, 2);
  t.mock.timers.tick(30_000);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.ok(observed.cancelled);
  assert.match((await task).detectedNotes[0], /config.json only/i);
});

test('a stalled config body is cancelled with a manual paste fallback', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { response, observed } = probe([], 200, {}, true);
  t.mock.method(globalThis, 'fetch', async (url: string) =>
    url.endsWith('/config.json') ? response : Response.json({}),
  );
  const task = assert.rejects(fetchHuggingFaceConfig(repo), /paste config.json/i);
  await new Promise<void>((resolve) => setImmediate(resolve));
  t.mock.timers.tick(30_000);
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.ok(observed.cancelled);
  await task;
});

test('config and both ranges use the Hub revision and accept correct response headers', async (t) => {
  const sha = 'f'.repeat(40);
  const urls: string[] = [];
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    if (url.includes('/api/models/'))
      return Response.json({
        sha,
        siblings: [{ rfilename: 'model.safetensors' }],
      });
    urls.push(url);
    if (url.endsWith('/config.json')) return Response.json(config);
    const range = new Headers(init.headers).get('Range')!;
    const data = range === 'bytes=0-7' ? prefix() : header;
    return new Response(data, {
      status: 206,
      headers: {
        'Content-Range': range.replace('=', ' ') + '/2000001000',
        'Content-Length': String(data.length),
      },
    });
  });
  const result = await fetchHuggingFaceConfig(repo);
  assert.equal(result.spec.totalParamsB, 1);
  assert.equal(result.estimateNotice, undefined);
  assert.equal(urls.length, 3);
  assert.ok(urls.every((url) => url.includes('/' + sha + '/')));
});

test('optional Hub lookup cannot consume the whole import deadline', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const { response, observed } = probe([], 200, {}, true);
  t.mock.method(globalThis, 'fetch', async (url: string) =>
    url.endsWith('/config.json') ? Response.json(config) : response,
  );
  const task = fetchHuggingFaceConfig(repo);
  await new Promise<void>((resolve) => setImmediate(resolve));
  t.mock.timers.tick(3_000);
  const result = await task;
  assert.ok(observed.cancelled);
  assert.match(result.estimateNotice ?? '', /config.json only/i);
});

test('an oversized config without a length header stops on overflow and offers paste', async (t) => {
  const { response, observed } = probe([new Uint8Array(2_000_001), new Uint8Array(8)], 200);
  t.mock.method(globalThis, 'fetch', async (url: string) =>
    url.endsWith('/config.json') ? response : Response.json({}),
  );
  await assert.rejects(fetchHuggingFaceConfig(repo), /paste config.json/i);
  assert.deepEqual(observed, { pulls: 1, cancelled: true });
});

test('incomplete tensor inventory cannot override the available Hub count', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url: string, init: RequestInit) => {
    if (url.includes('/api/models/'))
      return Response.json({
        siblings: [{ rfilename: 'a.safetensors' }, { rfilename: 'b.safetensors' }],
        safetensors: { total: 2_000_000_000 },
      });
    if (url.endsWith('/config.json')) return Response.json(config);
    if (new Headers(init.headers).get('Range') === 'bytes=0-7')
      return new Response(prefix(), { status: 206 });
    return new Response(header, { status: url.endsWith('a.safetensors') ? 206 : 200 });
  });
  const result = await fetchHuggingFaceConfig(repo);
  assert.equal(result.spec.totalParamsB, 2);
  assert.match(result.estimateNotice ?? '', /config.json and Hub metadata/i);
});

test('one ignored range stops sibling reads and future batches before trying the fallback index', async (t) => {
  const stalled = probe([], 206, {}, true);
  let cancelledAtIndex = false;
  let shardRequests = 0;
  const siblings = Array.from({ length: 8 }, (_, i) => ({ rfilename: i + '.safetensors' }));
  t.mock.method(globalThis, 'fetch', async (url: string) => {
    if (url.includes('/api/models/'))
      return Response.json({
        siblings: [...siblings, { rfilename: 'model.safetensors.index.json', size: 100 }],
        safetensors: { parameters: { U8: 100 } },
      });
    if (url.endsWith('/config.json')) return Response.json(config);
    if (url.endsWith('.index.json')) {
      cancelledAtIndex = stalled.observed.cancelled;
      return Response.json({});
    }
    shardRequests++;
    if (url.endsWith('0.safetensors')) return stalled.response;
    if (url.endsWith('1.safetensors')) return new Response(null, { status: 200 });
    return new Response(prefix(), { status: 206 });
  });
  await fetchHuggingFaceConfig(repo);
  assert.equal(shardRequests, 4);
  assert.ok(cancelledAtIndex);
});

test('partial responses describing two different file sizes discard the inventory', async (t) => {
  mockRepo(t, (request) => {
    const first = request === 'bytes=0-7';
    const total = first ? 2_000_001_000 : 2_000_002_000;
    return new Response(first ? prefix() : header, {
      status: 206,
      headers: { 'Content-Range': request.replace('=', ' ') + '/' + total },
    });
  });
  const result = await fetchHuggingFaceConfig(repo);
  assert.match(result.estimateNotice ?? '', /config.json only/i);
});
