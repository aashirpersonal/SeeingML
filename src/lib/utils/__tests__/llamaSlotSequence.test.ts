// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { reserveGraphBuffers, replanGraphBuffers } from '../../inference/ggmlGraphBuffers';
import { llamaContext } from '../../inference/llamaContext';
import { llamaAppendBatch } from '../../inference/llamaBatch';
import { occupiedCells, placeKvCells } from '../../inference/llamaKvPlacement';
import { llamaReserveKvInputs, llamaKvReuseChecks } from '../../inference/llamaKvRows';
import { cudaKvAttention } from '../../inference/llamaCudaKv';
import { traceLlamaGraphBuffers } from '../../inference/llamaGraphSequence';
import { llamaOutputBuffers } from '../../inference/llamaOutput';

const mode = {
  ...llamaContext({
    frontend: 'server',
    parallel: 4,
    trainingContext: 8192,
    context: 4096,
    batch: 32,
    microbatch: 3,
    fit: 'off',
  })!,
  indexed: false,
  flash: true,
  valueWidth: 1024,
};
const token = (id: number, output = true) => ({ sequences: [id], output });
const sequence = (id: number, n: number) =>
  Array.from({ length: n }, (_, i) => token(id, i === n - 1));
const cuda = { cc: 89, compiled: 89, flash: true, quantPair: true };
const llama = { headDim: 128, numHeads: 32, numKvHeads: 8 };
const qwen = { headDim: 64, numHeads: 14, numKvHeads: 2 };
const indexed = { ...mode, cellsPerStream: 8192, unified: true, indexed: true };
const queries = (count: number, width: number, span = 8192) => ({
  maskType: 'f16' as const,
  maskShape: [width, count, 1, 4] as const,
  tokens: 4 * count,
  span,
  rows: width,
});

test('the sequential splitter can pass its nominal limit by one with contiguous slots', () => {
  for (const limit of [1, 2, 3]) {
    const request = [0, 1, 2, 3].map((i) => token(i));
    const split = llamaAppendBatch({ ...mode, microbatchTokens: limit }, request);
    const simple = llamaAppendBatch({ ...indexed, microbatchTokens: limit }, request);
    assert.equal(split.status, 'ok');
    assert.equal(simple.status, 'ok');
    assert.equal(split.batches[0].indices.length, limit + 1);
    assert.equal(split.batches[0].exceedsMicrobatch, true);
    assert.ok(simple.batches.every((b) => b.indices.length <= limit));
    assert.deepEqual(
      split.batches.flatMap((b) => b.outputs),
      [0, 1, 2, 3],
    );
  }
});

test('interleaving chooses consecutive streams but consumes each oldest queued token', () => {
  const ids = [0, 2, 1, 2, 3, 0, 1];
  const result = llamaAppendBatch(
    mode,
    ids.map((id, i) => token(id, [1, 2, 4, 6].includes(i))),
  );
  assert.equal(result.status, 'ok');
  assert.deepEqual(
    result.batches.map((b) => b.indices),
    [[0, 2, 1, 4], [3], [5, 6]],
  );
  assert.deepEqual(
    result.batches.map((b) => b.outputs),
    [[2, 1, 4], [], [6]],
  );
  assert.deepEqual(result.state.counts, [2, 2, 2, 1]);
  assert.equal(
    llamaOutputBuffers(128256, mode, ids.length, result.outputCount)!.activeBytes,
    4 * 128256 * 4,
  );
});

test('unified shared prefixes occupy one cell per token, with membership for each owner', () => {
  const prefix = Array.from({ length: 256 }, () => ({ sequences: [0, 1], output: false }));
  const cfg = { ...indexed, microbatchTokens: 256, batchTokens: 512 };
  const input = llamaAppendBatch(cfg, prefix);
  assert.equal(input.status, 'ok');
  assert.deepEqual(input.state.streams[0].occupied, [[0, 256]]);
  assert.deepEqual(input.state.counts, [256, 256, 0, 0]);
  const next = llamaAppendBatch(cfg, [token(0), token(1)], input.state);
  assert.equal(next.status, 'ok');
  assert.deepEqual(next.batches[0].inputs.maskShape, [512, 1, 1, 2]);
  assert.equal(next.state.streams[0].head, 258);
  assert.equal(input.state.streams[0].head, 256);
  assert.equal(llamaAppendBatch(mode, prefix.slice(0, 1)).status, 'no-slot');
});

test('failed preparation restores cells but can change a later stream cursor and retry span', () => {
  const cfg = {
    ...mode,
    slots: 3,
    maxOutputs: 3,
    cellsPerStream: 512,
    batchTokens: 514,
    microbatchTokens: 256,
  };
  const failed = llamaAppendBatch(cfg, [token(0), ...sequence(2, 513)]);
  assert.equal(failed.status, 'no-slot');
  assert.deepEqual(failed.state.counts, [0, 0, 0]);
  assert.deepEqual(
    failed.state.streams.map((s) => s.head),
    [0, 0, 1],
  );
  const retry = [token(0), ...sequence(2, 256)];
  const a = llamaAppendBatch(cfg, retry, failed.state);
  const b = llamaAppendBatch(cfg, retry);
  assert.equal(a.status, 'ok');
  assert.equal(b.status, 'ok');
  assert.equal(a.batches.at(-1)!.inputs.span, 512);
  assert.equal(b.batches.at(-1)!.inputs.span, 256);
  assert.deepEqual(a.state.streams[2].occupied, [[1, 257]]);
});

test('a short final microbatch can reset the cursor and fill an earlier gap', () => {
  const cfg = { ...mode, slots: 3, maxOutputs: 3, batchTokens: 1032, microbatchTokens: 4 };
  const fail = llamaAppendBatch(cfg, [...sequence(0, 7), ...sequence(2, 1025)]);
  assert.equal(fail.status, 'no-slot');
  const next = llamaAppendBatch(cfg, sequence(2, 5), fail.state);
  assert.equal(next.status, 'ok');
  assert.deepEqual(next.state.streams[2], {
    head: 1,
    occupied: [
      [0, 1],
      [7, 11],
    ],
  });
});

test('cell search wraps once and handles sparse ranges without allocating the capacity', () => {
  const state = {
    head: 7,
    occupied: [
      [2, 5],
      [6, 7],
    ] as const,
  };
  assert.deepEqual(placeKvCells(state, 8, 3), {
    first: 7,
    last: 1,
    stream: {
      head: 2,
      occupied: [
        [0, 5],
        [6, 8],
      ],
    },
  });
  assert.equal(placeKvCells(state, 8, 5), null);
  assert.equal(occupiedCells({ head: 0, occupied: [] }, NaN), null);
  assert.equal(
    occupiedCells(
      {
        head: 0,
        occupied: [
          [0, 3],
          [2, 4],
        ],
      },
      8,
    ),
    null,
  );
  assert.equal(placeKvCells({ head: 0, occupied: [] }, 2 ** 30, 2 ** 29)!.last, 2 ** 29 - 1);
});

test('invalid limits and sequence memberships are refused before preparation', () => {
  for (const sequences of [[], [4], [1, 1], [-1], [0.5]])
    assert.equal(llamaAppendBatch(indexed, [{ sequences, output: false }]).status, 'invalid');
  assert.equal(llamaAppendBatch(mode, []).status, 'invalid');
  assert.equal(llamaAppendBatch(mode, sequence(1, 33)).status, 'invalid');
  assert.equal(llamaAppendBatch({ ...mode, indexed: true }, [token(0)]).status, 'invalid');
  assert.equal(llamaAppendBatch(mode, Array(5).fill(token(1))).status, 'invalid');
  assert.equal(
    llamaAppendBatch(mode, [token(0)], { streams: [], counts: [0, 0, 0, 0] }).status,
    'invalid',
  );
});

test('indexed Q8 uses the vector kernel only for one query per slice with a compiled pair', () => {
  const decode = cudaKvAttention(llama, 'q8', cuda, 8192, queries(1, 256))!;
  assert.equal(decode.kernel, 'vec');
  assert.equal(decode.conversionBytes, 0);
  const prefill = cudaKvAttention(llama, 'q8', cuda, 8192, queries(2, 256))!;
  assert.equal(prefill.kernel, 'mma');
  assert.equal(prefill.launch, 'rows');
  assert.equal(prefill.blocksPerTensor, 1025);
  assert.equal(prefill.conversionBytes, 32 * 2 ** 20);
  assert.equal(prefill.allocationBytes, 32 * 2 ** 20 + 4 * 4096 * 8);
  assert.equal(
    cudaKvAttention(llama, 'q8', { ...cuda, quantPair: false }, 8192, queries(1, 256))!.kernel,
    'mma',
  );
});

test('selecting a row converter can still launch full Q8 conversion', () => {
  const a = cudaKvAttention(qwen, 'q8', cuda, 8192, queries(2, 256))!;
  assert.equal(a.launch, 'full');
  assert.equal(a.blocksPerTensor, 512);
  assert.equal(a.conversionBytes, 4 * 2 ** 20);
  const b = cudaKvAttention(llama, 'q8', cuda, 8192, queries(2, 8192))!;
  assert.equal(b.launch, 'full');
  assert.equal(b.conversionBytes, 32 * 2 ** 20);
  assert.equal(cudaKvAttention(llama, 'q4', cuda, 8192, queries(2, 256))!.launch, 'full');
});

test('strided split views cost the current span on each active stream', () => {
  const result = llamaAppendBatch({ ...mode, microbatchTokens: 8 }, [
    ...sequence(1, 3),
    ...sequence(2, 3),
  ]);
  assert.equal(result.status, 'ok');
  const mask = result.batches[0].inputs;
  assert.deepEqual(mask.maskShape, [256, 3, 1, 2]);
  const a = cudaKvAttention(llama, 'q4', cuda, mode.cellsPerStream, mask)!;
  assert.equal(a.launch, 'strided');
  assert.equal(a.conversionBytes, 4 * 1024 * 256 * 2);
  assert.equal(cudaKvAttention(llama, 'q4', cuda, 256, mask)!.launch, 'full');
});

test('Flash Attention build gates and Volta fallback are independent of device generation', () => {
  const fallback = { ...cuda, compiled: 70 };
  const dense = llamaReserveKvInputs(mode, { tokens: 4, outputs: 4 })!;
  assert.equal(cudaKvAttention(llama, 'q4', fallback, 1024, dense)!.kernel, 'tile');
  assert.equal(cudaKvAttention(llama, 'q4', fallback, 1024, dense)!.conversionBytes, 0);
  assert.equal(
    cudaKvAttention(llama, 'q4', { ...fallback, quantPair: false }, 1024, dense)!.conversionBytes,
    4 * 1024 * 1024 * 4,
  );
  assert.equal(cudaKvAttention(llama, 'q4', fallback, 8192, queries(1, 256)), null);
  assert.equal(cudaKvAttention(llama, 'fp16', { ...cuda, flash: false }, 1024, dense), null);
  assert.equal(cudaKvAttention(llama, 'fp16', { ...cuda, compiled: 90 }, 1024, dense), null);
});

test('contiguous Q4 and Q8 conversion cannot overflow signed kernel dimensions', () => {
  const span = 2 ** 27;
  const dense = { ...queries(1, span, span), rows: 0, maskShape: [span, 4, 1, 1] as const };
  assert.equal(cudaKvAttention(llama, 'q4', cuda, span, dense), null);
  assert.equal(
    cudaKvAttention({ ...llama, numHeads: 512, numKvHeads: 256 }, 'q8', cuda, span, dense),
    null,
  );
  assert.equal(cudaKvAttention(llama, 'q8', cuda, span, dense)!.blocksPerTensor, 2 ** 26);
});

test('private and shared graph pools differ when one chunk grows as total demand falls', () => {
  const requests = [{ retained: [1024, 640, 896], required: [896, 896] }];
  const a = reserveGraphBuffers(requests, false)!;
  const b = reserveGraphBuffers(requests, true)!;
  assert.deepEqual(a.after, [[896, 896]]);
  assert.deepEqual(b.after, [[1024, 896, 896]]);
  assert.deepEqual(
    a.events.map((e) => e.kind),
    ['free', 'free', 'free', 'allocate', 'allocate'],
  );
  assert.deepEqual(requests[0].retained, [1024, 640, 896]);
  assert.deepEqual(reserveGraphBuffers(requests, false, 'measure')!.after, [[]]);
  assert.deepEqual(reserveGraphBuffers(requests, true, 'measure')!.after, [[1024, 640, 896]]);
});

test('on allocation failure discard partial replacement, keep earlier changes, skip later buffers', () => {
  const a = reserveGraphBuffers(
    [
      { retained: [768], required: [896], budgetBytes: 896 },
      { retained: [768], required: [1024, 640], budgetBytes: 1663 },
      { retained: [768], required: [1024], budgetBytes: 1024 },
    ],
    false,
  )!;
  assert.equal(a.failedBuffer, 1);
  assert.deepEqual(a.after, [[896], [], [768]]);
  assert.deepEqual(a.events.slice(-3), [
    { buffer: 1, kind: 'allocate', bytes: 1024 },
    { buffer: 1, kind: 'failed', bytes: 640 },
    { buffer: 1, kind: 'free', bytes: 1024 },
  ]);
});

test('one-backend automatic growth may fail and recover by retrying after old chunks were freed', () => {
  const req = { retained: [1024, 640], required: [640, 1152], budgetBytes: 1792 };
  const retry = replanGraphBuffers([req], true)!;
  assert.equal(retry.synchronized, true);
  assert.equal(retry.failedBuffer, null);
  assert.deepEqual(retry.after, [[640, 1152]]);
  assert.equal(retry.events.filter((x) => x.kind === 'failed').length, 1);
  const dual = replanGraphBuffers([req, { retained: [640], required: [640] }], true)!;
  assert.equal(dual.failedBuffer, 0);
  assert.deepEqual(dual.after, [[], [640]]);
  assert.deepEqual(replanGraphBuffers([req], false)!.synchronized, false);
  assert.deepEqual(
    replanGraphBuffers([req, { retained: [640], required: [640] }], true, [2176, 640])!.after,
    [[1024, 1152], [640]],
  );
});

test('unsafe chunk sizes, invalid budgets and impossible chunk counts fail closed', () => {
  for (const required of [[1.2], [-1], [0], [Number.MAX_SAFE_INTEGER, 1], Array(17).fill(32)])
    assert.equal(reserveGraphBuffers([{ retained: [], required }], false), null);
  const invalid = { retained: [], required: [64], budgetBytes: -1 };
  assert.equal(replanGraphBuffers([invalid, invalid], false, [64, 64]), null);
  assert.equal(reserveGraphBuffers([], true), null);
});

test('a smaller live mask can reuse offsets even when rebuilding it in isolation would exceed capacity', () => {
  const first = llamaReserveKvInputs(
    { ...indexed, slots: 64, cellsPerStream: 26624 },
    { tokens: 512, outputs: 64 },
  )!;
  const next = llamaReserveKvInputs(
    { ...indexed, slots: 64, cellsPerStream: 26368 },
    { tokens: 512, outputs: 64 },
  )!;
  assert.equal(llamaKvReuseChecks(first, next).eligible, false);
  const replay = traceLlamaGraphBuffers(
    [
      { kind: 'reserve', inputs: first, isolatedBytes: [71317760, 41437440] },
      { kind: 'live', inputs: next, isolatedBytes: [80001280, 41109760] },
    ],
    [71317760, 41437440],
  )!;
  assert.equal(replay.failedBuffer, null);
  assert.equal(replay.steps[1].replanned, false);
  assert.deepEqual(replay.steps[1].retainedBytes, replay.steps[0].retainedBytes);
  assert.deepEqual(replay.steps[1].events, []);
});

test('decode growth survives repeated prompt reservation and an output-only replan', () => {
  const config = { ...mode, slots: 16 };
  const pp = llamaReserveKvInputs(config, { tokens: 16, outputs: 15 })!;
  const tg = llamaReserveKvInputs(config, { tokens: 16, outputs: 16 })!;
  const live = llamaReserveKvInputs(
    { ...config, cellsPerStream: 256 },
    { tokens: 16, outputs: 16 },
  )!;
  const replay = traceLlamaGraphBuffers([
    { kind: 'reserve', inputs: pp, isolatedBytes: [8777344, 1081984] },
    { kind: 'reserve', inputs: tg, isolatedBytes: [9290368, 1081984] },
    { kind: 'reserve', inputs: pp, isolatedBytes: [8777344, 1081984] },
    { kind: 'live', inputs: live, isolatedBytes: [9265792, 1057408] },
  ])!;
  assert.deepEqual(
    replay.steps.map((s) => s.retainedBytes[0]),
    [8777344, 9290368, 9290368, 9290368],
  );
  assert.equal(replay.steps[3].replanned, true);
  assert.deepEqual(replay.steps[3].events, []);
});

test('graph replay stops on failed growth and rejects incompatible evidence', () => {
  const a = llamaReserveKvInputs(mode, { tokens: 4, outputs: 4 })!;
  const reserve = { kind: 'reserve' as const, inputs: a, isolatedBytes: [1024] };
  const larger = {
    kind: 'live' as const,
    inputs: { ...a, tokens: 8, maskBytes: a.maskBytes * 2 },
    isolatedBytes: [2048],
  };
  const replay = traceLlamaGraphBuffers([reserve, larger, reserve], [2047])!;
  assert.equal(replay.failedBuffer, 0);
  assert.equal(replay.steps.length, 2);
  assert.deepEqual(replay.steps[1].retainedBytes, [0]);
  assert.equal(traceLlamaGraphBuffers([larger]), null);
  assert.equal(traceLlamaGraphBuffers([{ ...reserve, inputs: { ...a, outputs: 0 } }]), null);
  assert.equal(traceLlamaGraphBuffers([{ ...reserve, inputs: { ...a, maskType: 'f32' } }]), null);
  assert.equal(
    traceLlamaGraphBuffers([reserve, { ...larger, inputs: { ...a, indexBytes: 1024 } }]),
    null,
  );
});
