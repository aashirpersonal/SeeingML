// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { llamaContext } from '../../inference/llamaContext';
import {
  llamaReserveKvInputs,
  llamaLiveKvInputs,
  llamaKvReuseChecks,
} from '../../inference/llamaKvRows';
import { llamaOutputBuffers } from '../../inference/llamaOutput';
import { llamaSlotMemory } from '../../inference/llamaSlotMemory';
import { llamaTextOutput } from '../../inference/llamaWorkspace';
import { MODEL_PRESETS } from '../llmVramEngine';

const llama = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const server = { frontend: 'server', trainingContext: 8192, fit: 'full' } as const;
const mode = {
  slots: 4,
  unified: true,
  cellsPerStream: 2048,
  indexed: true,
  flash: true,
  valueWidth: 1024,
};
const snapshot = {
  tokens: [[0], [1], [2], [3]],
  counts: [512, 128, 128, 128],
  spans: [2048],
  outputs: 4,
};

test('local CLI and automatic server have different slot and stream defaults', () => {
  const cli = llamaContext({ ...server, frontend: 'cli' })!;
  const automatic = llamaContext({ ...server, unified: false })!;
  const explicit = llamaContext({ ...server, parallel: 4 })!;
  assert.deepEqual([cli.slots, cli.unified, cli.totalCells], [1, false, 8192]);
  assert.deepEqual([automatic.slots, automatic.unified, automatic.totalCells], [4, true, 8192]);
  assert.deepEqual([explicit.slots, explicit.unified, explicit.totalCells], [4, false, 32768]);
  assert.deepEqual(llamaContext({ ...server, parallel: -1 }), automatic);
  assert.equal(llamaContext({ ...server, parallel: 4, fit: 'off' })!.slotLimit, 2048);
});

test('an explicit zero context suppresses pool sizing from the per-slot cap', () => {
  const req = { ...server, perSlotCap: 1000 };
  assert.equal(llamaContext(req)!.totalCells, 4096);
  assert.equal(llamaContext({ ...req, context: 0 })!.totalCells, 8192);
  assert.equal(llamaContext({ ...req, context: 0 })!.slotLimit, 1000);
  assert.equal(llamaContext({ ...req, context: 10000, perSlotCap: 0 })!.slotLimit, 8192);
  assert.equal(llamaContext({ ...req, parallel: 3 })!.totalCells, 3072);
});

test('rounding reserves equal runs after selecting prefill outputs', () => {
  const tiny = llamaContext({ ...server, context: 1 })!;
  assert.deepEqual([tiny.batchTokens, tiny.microbatchTokens, tiny.totalCells], [1, 1, 256]);
  assert.deepEqual(tiny.prefill, { tokens: 4, outputs: 1 });
  assert.deepEqual(tiny.decode, { tokens: 4, outputs: 4 });
  assert.equal(llamaOutputBuffers(100, tiny)!.hostIdBytes, 404);
  const odd = llamaContext({ ...server, parallel: 7 })!;
  assert.deepEqual(odd.prefill, { tokens: 518, outputs: 7 });
  assert.equal(llamaContext({ ...server, batch: 259, microbatch: 0 })!.microbatchTokens, 259);
});

test('independent streams round per stream at every supported slot count', () => {
  for (let parallel = 1; parallel <= 256; parallel++) {
    const step = parallel * 256;
    for (const context of [1, step - 1, step, step + 1, 8192, 131073]) {
      const a = llamaContext({ ...server, parallel, context })!;
      assert.equal(a.totalCells, step * Math.ceil(context / step));
      assert.equal(a.cellsPerStream * parallel, a.totalCells);
      assert.equal(a.prefill.tokens % parallel, 0);
    }
  }
});

test('invalid and overflowing contexts fail closed', () => {
  for (const overrides of [
    { parallel: 0 },
    { parallel: 257 },
    { parallel: 1.5 },
    { context: -1 },
    { trainingContext: 0 },
    { parallel: 256, batch: 255 },
    { perSlotCap: 2 ** 30 },
    { context: 0x7fff_ffff },
    { microbatch: NaN },
  ]) {
    assert.equal(llamaContext({ ...server, ...overrides }), null);
  }
  assert.equal(llamaContext({ ...server, frontend: 'cli', unified: true }), null);
  assert.equal(llamaContext({ ...server, parallel: 3, trainingContext: 2 ** 30 }), null);
});

test('single-slot output and retained ID bytes agree with the workspace profile', () => {
  for (const context of [1, 255, 256, 2047, 2048, 8192]) {
    const a = llamaContext({ ...server, frontend: 'cli', context })!;
    const { batchTokens, hostOutputBytes, hostIdBytes } = llamaOutputBuffers(128256, a)!;
    assert.deepEqual(
      { batchTokens, hostOutputBytes, hostIdBytes },
      llamaTextOutput(128256, context),
    );
  }
});

test('larger API output caps allow growth while smaller views retain host logits', () => {
  const limits = { slots: 1, batchTokens: 2048, maxOutputs: 2048 };
  const a = llamaOutputBuffers(128256, limits, 32, 32, 1)!;
  assert.equal(a.allocated, true);
  assert.equal(a.hostOutputBytes, 16416768);
  const b = llamaOutputBuffers(128256, limits, 1, 1, a.retainedRows)!;
  assert.equal(b.allocated, false);
  assert.equal(b.viewBytes, 513024);
  assert.equal(b.hostOutputBytes, a.hostOutputBytes);
  assert.equal(b.hostIdBytes, 521216);
  assert.equal(llamaOutputBuffers(128256, limits, 10, 0, b.retainedRows)!.activeBytes, 0);
  assert.equal(llamaOutputBuffers(128256, limits, 1, 2), null);
  assert.equal(llamaOutputBuffers(128256, limits, 2049, 1), null);
  assert.equal(llamaOutputBuffers(128256, llamaContext(server)!, 5, 5), null);
  assert.equal(llamaOutputBuffers(0, limits), null);
});

test('indexed reservation and a narrower live mask can have opposite effects', () => {
  const reservation = llamaReserveKvInputs(mode, { tokens: 4, outputs: 4 })!;
  const plain = llamaLiveKvInputs({ ...mode, indexed: false }, snapshot)!;
  const live = llamaLiveKvInputs(mode, snapshot)!;
  assert.equal(reservation.indexBytes, 32768);
  assert.equal(reservation.maskBytes, plain.maskBytes);
  assert.deepEqual(live.maskShape, [512, 1, 1, 4]);
  assert.equal(live.maskBytes + live.indexBytes - plain.maskBytes, -4096);
  assert.equal(live.span, 2048);
});

test('coupled and interleaved tokens use one bounded list of indexed rows', () => {
  const a = llamaLiveKvInputs(mode, {
    ...snapshot,
    tokens: [
      [0, 1],
      [0, 1],
    ],
    outputs: 1,
  })!;
  assert.deepEqual(a.maskShape, [768, 2, 1, 1]);
  const b = llamaLiveKvInputs(mode, { ...snapshot, tokens: [[0], [1], [0], [1]], spans: [520] })!;
  assert.deepEqual(b.maskShape, [768, 4, 1, 1]);
  const c = llamaLiveKvInputs(mode, { ...snapshot, tokens: [[1], [1], [0], [0]] })!;
  assert.deepEqual(c.maskShape, [512, 2, 1, 2]);
});

test('split masks ignore inactive spans and require contiguous equal-length runs', () => {
  const split = { ...mode, unified: false, indexed: false, flash: false };
  const state = {
    tokens: [[1], [2]],
    spans: [2048, 257, 8, 2048],
    counts: [2048, 257, 8, 2048],
    outputs: 2,
  };
  const r = llamaLiveKvInputs(split, state)!;
  assert.deepEqual(r.maskShape, [512, 1, 1, 2]);
  assert.equal(r.maskBytes, 4096);
  assert.equal(r.vBytes, 16384);
  for (const tokens of [[[0], [2]], [[2], [1]], [[1], [1], [2]], [[1], [2], [1], [2]], [[1, 2]]]) {
    assert.equal(llamaLiveKvInputs(split, { ...state, tokens, outputs: 1 }), null);
  }
});

test('mask and logical batch compatibility must be checked separately', () => {
  const a = llamaLiveKvInputs(mode, snapshot)!;
  const b = llamaLiveKvInputs(mode, { ...snapshot, outputs: 1 })!;
  const c = llamaLiveKvInputs(mode, { ...snapshot, spans: [1024] })!;
  assert.deepEqual(llamaKvReuseChecks(a, b), { mask: true, batch: false, eligible: false });
  assert.deepEqual(llamaKvReuseChecks(a, c), { mask: false, batch: true, eligible: false });
  assert.equal(llamaKvReuseChecks(a, a).eligible, true);
});

test('incompatible flags, impossible cell counts and uint32 index overflow are refused', () => {
  assert.equal(llamaLiveKvInputs({ ...mode, flash: false }, snapshot), null);
  assert.equal(llamaLiveKvInputs({ ...mode, unified: false }, snapshot), null);
  assert.equal(llamaLiveKvInputs(mode, { ...snapshot, spans: [512] }), null);
  assert.equal(llamaLiveKvInputs(mode, { ...snapshot, counts: [0, 1, 1, 1] }), null);
  assert.equal(llamaLiveKvInputs(mode, { ...snapshot, tokens: [[4]], outputs: 1 }), null);
  assert.equal(
    llamaReserveKvInputs(
      { ...mode, indexed: false, flash: false, valueWidth: 4096 },
      { tokens: 1048576, outputs: 4 },
    ),
    null,
  );
});

test('three Llama streams round to 8448 total cells for an 8192 token request', () => {
  const req = { ...server, parallel: 3, context: 8192 };
  const placement = { precision: 'fp16', cpuLayers: 0, indexed: false } as const;
  const split = llamaSlotMemory(llama, req, placement)!;
  const shared = llamaSlotMemory(llama, { ...req, unified: true }, placement)!;
  assert.equal(split.context.cellsPerStream, 2816);
  assert.equal(split.device.kvBytes, 1056 * 2 ** 20);
  assert.equal(shared.device.kvBytes, 1024 * 2 ** 20);
  assert.equal(shared.output.hostOutputBytes, 3 * 4 * 128256);
  assert.equal(split.prefill.tokens, 513);
  assert.equal(split.decode.tokens, 3);
  assert.equal(llamaSlotMemory(llama, req, { ...placement, indexed: true }), null);
  assert.equal(llamaSlotMemory({ ...llama, isMoE: true }, req, placement), null);
});

test('stream views share base tensor padding, rotations and host tables', () => {
  const model = { ...llama, headDim: 64, numKvHeads: 2, numHeads: 14, hiddenDim: 896, layers: 24 };
  const req = { ...server, parallel: 3, context: 8192 };
  const placement = { precision: 'q8', cpuLayers: 1, indexed: false } as const;
  const a = llamaSlotMemory(model, req, placement)!;
  const payload = (8448 * 128 * 34) / 32;
  assert.equal(a.host.kvBytes, 2 * payload);
  assert.equal(a.device.kvBytes, 23 * 2 * (payload + 512));
  assert.equal(a.host.rotationBytes, 32768);
  assert.equal(a.device.rotationBytes, 23 * 32768);
  assert.equal(a.hostTableBytes, 16384);
  const b = llamaSlotMemory(model, req, { ...placement, rotations: false })!;
  assert.equal(b.device.kvBytes, a.device.kvBytes);
  assert.equal(b.hostTableBytes + b.host.rotationBytes + b.device.rotationBytes, 0);
});
