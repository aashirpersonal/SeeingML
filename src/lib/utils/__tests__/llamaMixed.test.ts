// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { llamaLayerSplit, llamaSplitCopies } from '../../inference/llamaCudaSplit';
import { llamaCpuStage, type CpuExecutionProfile } from '../../inference/llamaCpu';
import { llamaSplitCache } from '../../inference/llamaMixedStorage';
import {
  llamaGraphReservation,
  type LlamaGraphProfile,
} from '../../inference/llamaTensorLifetimes';

const model = {
  layers: 32,
  hiddenDim: 4096,
  intermediateSize: 14336,
  headDim: 128,
  numHeads: 32,
  numKvHeads: 8,
  vocabSize: 128256,
  attentionType: 'gqa',
  llamaGraph: 'llama',
  tieWordEmbeddings: false,
  isMoE: false,
} as const;
const cuda = { cc: 89, compiled: 89, flash: true, quantPair: true, retainGateInput: true };
const profile = {
  model,
  precision: 'fp16',
  cellsPerStream: 8192,
  cuda,
} satisfies LlamaGraphProfile;
const shape = {
  tokens: 512,
  outputs: 1,
  span: 8192,
  maskType: 'f16',
  maskShape: [8192, 512, 1, 1],
  rows: 0,
} as const;
const live = { tokens: 1, outputs: 1, maskBytes: 512, indexBytes: 0 };

test('offload count includes the output once and never the token lookup', () => {
  for (let n = 0; n <= 33; n++) {
    const p = llamaLayerSplit(32, n);
    assert.equal(p.hostLayers + p.gpuBlocks, 32);
    assert.equal(p.gpuBlocks + Number(p.gpuHead), n);
  }
  assert.deepEqual(llamaLayerSplit(32, 1), { hostLayers: 32, gpuBlocks: 0, gpuHead: true });
  assert.deepEqual(llamaLayerSplit(32, 32), { hostLayers: 1, gpuBlocks: 31, gpuHead: true });
  for (const n of [-1, 2.5, 34, 999, NaN]) assert.throws(() => llamaLayerSplit(32, n), RangeError);
});

test('one-device split inputs distinguish reserved copies and live text traffic', () => {
  const p = llamaSplitCopies(model, 32, live, false);
  assert.equal(p.entries.length, 7);
  assert.equal(p.transferBytes, 33304);
  assert.equal(p.logitReadBytes, 513024);
  const reserve = llamaSplitCopies(model, 32, live, true);
  assert.equal(reserve.inputBytes, p.inputBytes);
  assert.equal(reserve.transferBytes + reserve.logitReadBytes, 0);
  const full = llamaSplitCopies(model, 33, live, false);
  assert.equal(full.entries.length, 9);
  assert.equal(full.entries.filter((e) => e.active).length, 6);
  assert.equal(full.transferBytes, p.transferBytes - 16384);
  const zero = llamaSplitCopies(model, 1, { ...live, outputs: 0 }, false);
  assert.equal(zero.entries.length, 2);
  assert.equal(zero.transferBytes, 0);
  assert.throws(() => llamaSplitCopies(model, 1, { ...live, maskBytes: 1 }, false), RangeError);
});

test('mixed prompt reservations agree with compiled one-copy controls', () => {
  for (const [ngl, host, device] of [
    [1, 138430496, 566272],
    [2, 138430496, 41953408],
    [32, 138430496, 121645184],
    [33, 41961504, 130037888],
  ]) {
    const graph = llamaGraphReservation({ ...profile, hostLayers: 33 - ngl }, shape);
    assert.deepEqual(graph?.isolatedBytes, [device, host]);
    assert.equal(graph?.attention?.kernel, ngl === 1 ? undefined : 'mma');
  }
  assert.equal(
    llamaGraphReservation({ ...profile, hostLayers: 32, cuda: { ...cuda, compiled: 90 } }, shape),
    null,
  );
  assert.equal(llamaGraphReservation({ ...profile, hostLayers: 33 }, shape), null);
});

test('cache rotations follow the block, while the host table is shared', () => {
  const split = llamaSplitCache(model, 32, 4096, 'q4');
  assert.equal(split.hostBytes, 4718592 + 81920 + 81920);
  assert.equal(split.deviceBytes, 146276352 + 2539520);
  assert.equal(llamaSplitCache(model, 33, 4096, 'q4').hostBytes, 81920);
  assert.equal(llamaSplitCache(model, 1, 4096, 'fp16').deviceBytes, 0);
  assert.throws(() => llamaSplitCache(model, 2, 4097, 'q4'), RangeError);
  assert.throws(() => llamaSplitCache({ ...model, numKvHeads: 0 }, 2, 4096, 'q4'), RangeError);
});

test('an empty gathered CPU projection still reserves a single tiled task', () => {
  const cpu: NonNullable<CpuExecutionProfile> = {
    source: 'directory',
    attentionPerThread: 164352,
    matrices: [
      { type: 12, input: 14336, output: 4096, gathered: false },
      { type: 14, input: 14336, output: 4096, gathered: true },
    ],
    tiedOutput: null,
    tiedBytes: 0,
    vocab: 128256,
  };
  const options = {
    kernel: 'avx2-repack',
    batchThreads: 2,
    decodeThreads: 8,
    blas: false,
  } as const;
  assert.equal(llamaCpuStage(cpu, 2, 0, options)?.workerBytes, 524480);
  assert.equal(llamaCpuStage(cpu, 2, 0, { ...options, tiled: false })?.workerBytes, 328832);
  assert.equal(llamaCpuStage(cpu, 2, 3, options), null);
  assert.equal(llamaCpuStage(cpu, 1, 1, { ...options, blas: true }), null);
});
