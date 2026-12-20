// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { ggmlArena } from '../../inference/ggmlArena';
import { cudaKvAttentionLaunch } from '../../inference/llamaCudaAttention';
import { cudaLaunchEvents } from '../../inference/llamaCudaExecution';
import { replayCudaPool } from '../../inference/llamaCudaPool';
import { traceLlamaGraphBuffers } from '../../inference/llamaGraphSequence';
import {
  llamaGraphReservation,
  traceLlamaReservations,
  type LlamaGraphProfile,
} from '../../inference/llamaTensorLifetimes';

// Pinned 7b923e60 host scheduler controls. Synthetic CUDA placement and
// supplied per-kernel occupancy, independent of real driver allocation.
const qwen = {
  llamaGraph: 'qwen2',
  layers: 24,
  hiddenDim: 896,
  numHeads: 14,
  numKvHeads: 2,
  headDim: 64,
  intermediateSize: 4864,
  vocabSize: 151936,
  attentionType: 'gqa',
  isMoE: false,
  tieWordEmbeddings: false,
} as const;
const llama = {
  ...qwen,
  llamaGraph: 'llama',
  layers: 32,
  hiddenDim: 4096,
  numHeads: 32,
  numKvHeads: 8,
  headDim: 128,
  intermediateSize: 14336,
  vocabSize: 128256,
} as const;
const cuda = { cc: 89, compiled: 89, flash: true, quantPair: true, retainGateInput: false };
const profile: LlamaGraphProfile = { model: qwen, precision: 'q4', cellsPerStream: 9984, cuda };
const shape = (tokens: number, outputs: number, span: number, groups = 1, rows = 0) => ({
  tokens,
  outputs,
  span,
  rows,
  maskType: 'f16' as const,
  maskShape: [rows || span, tokens / groups, 1, groups] as const,
});
const reserve = (...args: Parameters<typeof shape>) => ({
  kind: 'reserve' as const,
  shape: shape(...args),
});
const live = (...args: Parameters<typeof shape>) => ({
  kind: 'live' as const,
  shape: shape(...args),
});

test('equal internal gaps prefer the later address, ahead of the tail', () => {
  const a = ggmlArena(32);
  const blocks = [33, 1, 60, 1].map(a.allocate);
  a.release(blocks[0]);
  a.release(blocks[2]);
  assert.equal(a.allocate(1).offset, 96);
  assert.equal(a.allocate(55).offset, 0);
  assert.equal(a.peakBytes, 192);
});
test('zero handles can precede a coalescing region or follow the last gap', () => {
  for (const unit of [32, 128] as const) {
    const a = ggmlArena(unit);
    const point = a.allocate(0),
      tensor = a.allocate(unit);
    a.release(point);
    a.release(tensor);
    assert.equal(a.allocate(2 * unit).offset, 0);
    const b = ggmlArena(unit);
    const [x, z, y] = [1, 0, unit + 1].map(b.allocate);
    b.release(x);
    b.release(y);
    b.release(z);
    b.allocate(unit * 2);
    assert.equal(b.allocate(0).offset, unit * 2);
    assert.equal(b.peakBytes, unit * 3);
  }
});
test('allocations keep exact large offsets and validate ownership and byte range', () => {
  const a = ggmlArena(128);
  const block = a.allocate(2 ** 32 + 1);
  assert.equal(a.allocate(1).offset, 2 ** 32 + 128);
  assert.throws(() => a.release({ ...block }), RangeError);
  a.release(block);
  assert.throws(() => a.release(block), RangeError);
  for (const n of [NaN, -1, 1.5, Number.MAX_SAFE_INTEGER])
    assert.throws(() => a.allocate(n), RangeError);
});
test('CPU and split embedding lookup charge the DUP only on its assigned backend', () => {
  const s = shape(256, 4, 1024, 4, 512);
  assert.deepEqual(llamaGraphReservation({ ...profile, cuda: null }, s)?.isolatedBytes, [19809312]);
  assert.deepEqual(llamaGraphReservation(profile, s)?.isolatedBytes, [19807360, 3949600]);
  assert.deepEqual(
    llamaGraphReservation({ ...profile, precision: 'fp16' }, s)?.isolatedBytes,
    [18889856, 3949600],
  );
});
test('quantized KV rotations and conversion are reused across layers', () => {
  const p = { ...profile, model: llama, cuda: { ...cuda, retainGateInput: true } };
  const s = shape(256, 4, 1024, 4, 512);
  for (const precision of ['q4', 'q8'] as const) {
    const g = llamaGraphReservation({ ...p, precision }, s)!;
    assert.deepEqual(g.isolatedBytes, [65289344, 17056800]);
    assert.equal(g.attention?.conversionBytes, 4194304);
  }
  assert.deepEqual(
    llamaGraphReservation({ ...p, precision: 'fp16' }, s)?.isolatedBytes,
    [61095040, 17056800],
  );
});
test('no selected rows still reserves the prompt, with an empty logits tensor', () => {
  const g = llamaGraphReservation(
    { ...profile, cuda: null, precision: 'fp16' },
    shape(87, 0, 4096),
  )!;
  assert.deepEqual(g.isolatedBytes, [7352928]);
  assert.equal(g.isolatedLogitOffset, 1339488);
});
test('conversion alone can force a new layout on a smaller live batch', () => {
  const trace = traceLlamaReservations(profile, [
    reserve(3, 1, 9984, 3, 9984),
    reserve(3, 3, 9984, 3, 9984),
    reserve(3, 1, 9984, 3, 9984),
    live(1, 0, 256, 1, 256),
    live(2, 1, 9984, 1, 256),
  ])!;
  assert.deepEqual(
    trace.steps.map((s) => s.replanned),
    [true, true, true, false, true],
  );
  assert.deepEqual(trace.steps[3].retainedBytes, [2046592, 222944]);
  assert.deepEqual(trace.steps[4].retainedBytes, [5171840, 222944]);
  assert.equal(trace.graphs[4].inputs.attentionBytes, 5118976);
});
test('reused offsets can fit a live graph that would be larger in isolation', () => {
  const p = { ...profile, cellsPerStream: 26368 };
  const phases = [reserve(512, 64, 26368, 64, 26368), live(512, 64, 26112, 64, 26112)];
  const trace = traceLlamaReservations(p, phases)!;
  assert.equal(trace.graphs[1].isolatedBytes[0], 79673600);
  assert.equal(trace.steps[1].retainedBytes[0], 72825088);
  assert.equal(trace.steps[1].logitOffset, 247808);
  assert.notEqual(trace.graphs[1].isolatedLogitOffset, trace.steps[1].logitOffset);
});
test('a failed replacement ends placement and cannot supply a logits offset', () => {
  const phases = [reserve(3, 1, 9984, 3, 9984), live(2, 1, 9984, 1, 256), live(1, 1, 256, 1, 256)];
  const trace = traceLlamaReservations(profile, phases, [5171839, 222944])!;
  assert.equal(trace.failedBuffer, 0);
  assert.equal(trace.steps.length, 2);
  assert.equal(trace.graphs.length, 2);
  assert.equal(trace.steps[1].logitOffset, null);
});
test('a conversion dimension must be supplied consistently throughout a trace', () => {
  const g = llamaGraphReservation(profile, shape(2, 1, 256))!;
  const first = { kind: 'reserve' as const, ...g };
  for (const attentionBytes of [undefined, 0, 1.5, NaN]) {
    assert.equal(
      traceLlamaGraphBuffers([
        first,
        { ...first, kind: 'live', inputs: { ...g.inputs, attentionBytes } },
      ]),
      null,
    );
  }
});
test('reservation padding may exceed actual live KV capacity', () => {
  const p = { ...profile, cellsPerStream: 256 };
  const phase = reserve(258, 3, 256);
  assert.ok(traceLlamaReservations(p, [phase]));
  assert.equal(traceLlamaReservations(p, [phase, live(257, 1, 256)]), null);
  assert.equal(
    traceLlamaReservations(p, [reserve(258, 3, 256, 2, 256), live(258, 1, 256, 2, 256)]),
    null,
  );
  assert.ok(traceLlamaReservations(p, [reserve(258, 3, 256, 2), live(258, 1, 256, 2)]));
});
test('unsupported graph topologies and inconsistent shapes are refused', () => {
  const s = shape(256, 4, 512);
  for (const model of [
    { ...qwen, isMoE: true },
    { ...qwen, headDim: 128 },
    { ...qwen, llamaGraph: 'qwen3' as const },
    { ...qwen, vocabSize: 0 },
  ])
    assert.equal(llamaGraphReservation({ ...profile, model }, s), null);
  for (const bad of [
    shape(3, 4, 256),
    shape(4, 1, 256, 3),
    shape(4, 1, 512, 1, 768),
    shape(2, 1, 511),
  ])
    assert.equal(llamaGraphReservation(profile, bad), null);
  assert.equal(llamaGraphReservation({ ...profile, cuda: { ...cuda, flash: false } }, s), null);
});
test('the last host lookup can fill exactly one 4 GiB CUDA_Host chunk', () => {
  const p = {
    ...profile,
    model: llama,
    precision: 'fp16' as const,
    cuda: { ...cuda, retainGateInput: true },
    cellsPerStream: 32768,
  };
  assert.equal(llamaGraphReservation(p, shape(32759, 64, 32768))?.isolatedBytes[1], 2 ** 32 - 32);
  assert.equal(llamaGraphReservation(p, shape(32759, 65, 32768))?.isolatedBytes[1], 2 ** 32);
  assert.equal(llamaGraphReservation(p, shape(32759, 73, 32768)), null);
});

const hardware = {
  ...llama,
  cc: 89,
  smCount: 128,
  activeBlocksPerSm: 5,
  precision: 'q8',
  quantPair: true,
} as const;
test('indexed scans and vector partials overlap, then release in reverse', () => {
  const launch = cudaKvAttentionLaunch(hardware, shape(4, 4, 8192, 4, 256));
  assert.deepEqual(launch.buffers, [16, 131072, 2048]);
  assert.equal(launch.graphKvBytes, 0);
  const events = cudaLaunchEvents(launch, { stream: 0 });
  assert.deepEqual(
    events.map((e) => (e.op === 'cublas' ? null : e.id)),
    ['0', '1', '2', '2', '1', '0'],
  );
  const vmm = replayCudaPool({ mode: 'vmm', granularityBytes: 65536 }, events);
  assert.equal(vmm.retainedBytes, 196608);
  assert.equal(vmm.openAllocations, 0);
  assert.equal(replayCudaPool({ mode: 'legacy' }, events).retainedBytes, 140288);
});
test('a partial final query tile suppresses the mask scan', () => {
  const pair = cudaKvAttentionLaunch(hardware, shape(8, 1, 8192, 4, 256));
  const tail = cudaKvAttentionLaunch(hardware, shape(12, 1, 8192, 4, 256));
  assert.deepEqual(pair.buffers, [16, 270336]);
  assert.deepEqual(tail.buffers, [1081344]);
  assert.equal(pair.graphKvBytes, 33554432);
  assert.equal(pair.graphKvBytes, tail.graphKvBytes);
});
test('GB10 can keep whole tiles at 75 percent, and switches at 74 percent', () => {
  const gb = { ...hardware, cc: 121, activeBlocksPerSm: 1 };
  const whole = cudaKvAttentionLaunch({ ...gb, ...qwen, smCount: 16 }, shape(144, 1, 8192, 9));
  const partial = cudaKvAttentionLaunch({ ...gb, smCount: 25 }, shape(56, 1, 8192, 7));
  assert.equal(whole.blocks, 36);
  assert.deepEqual(whole.buffers, [72]);
  assert.equal(partial.blocks, 25);
  assert.deepEqual(partial.buffers, [28, 422400]);
});
test('a missing quantized vector pair can require graph conversion even on the vector path', () => {
  const launch = cudaKvAttentionLaunch({ ...hardware, quantPair: false }, shape(2, 1, 8192, 2));
  assert.equal(launch.kernel, 'vec');
  assert.equal(launch.graphKvBytes, 67108864);
  assert.ok(!launch.buffers.includes(launch.graphKvBytes));
});
test('grouped launches guard CUDA grid bounds, occupancy and signed tile arithmetic', () => {
  const wide = { ...hardware, numHeads: 512, numKvHeads: 32 };
  assert.throws(() => cudaKvAttentionLaunch(wide, shape(128, 1, 8192, 128)), /grid.z/);
  assert.throws(
    () => cudaKvAttentionLaunch({ ...hardware, activeBlocksPerSm: 0 }, shape(4, 1, 8192, 4)),
    RangeError,
  );
  assert.throws(
    () =>
      cudaKvAttentionLaunch(
        { ...wide, numKvHeads: 256, precision: 'fp16' },
        shape(2048, 1, 2097152, 256),
      ),
    /tile count/,
  );
});
