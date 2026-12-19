// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { modelFromGguf } from '../../inference/ggufModel';
import { readGgufHeader } from '../../inference/ggufReader';
import { projectLlamaCudaFit } from '../../inference/llamaCudaFit';
import { compareLlamaCudaLoad, planLlamaCudaLoad } from '../../inference/llamaCudaLoad';
import {
  llamaMappedFile,
  planCudaUpload,
  type CudaUploadPolicy,
} from '../../inference/llamaCudaUpload';
import { calculateVramBreakdown, DEFAULT_CALCULATOR_STATE } from '../llmVramEngine';

const MiB = 2 ** 20;
const mapped = { mode: 'mmap', pageBytes: 4096 } as const;
const sync = { mode: 'none', host: 'pageable', setup: 'pinning-disabled' } as const;
const asyncUpload = {
  mode: 'none',
  host: 'pinned',
  setup: { slots: ['pinned', 'pageable', 'pinned', 'pageable'], events: 4, backend: true },
} as const;

test('POSIX trim keeps internal gaps and a disjoint partial last page', () => {
  assert.deepEqual(llamaMappedFile(20481, 4097, 12288, 4096), {
    ranges: [
      [4096, 12288],
      [20480, 24576],
    ],
    initialVirtualBytes: 24576,
    retainedVirtualBytes: 12288,
    retainedFileBytes: 8193,
  });
  assert.deepEqual(llamaMappedFile(20480, 4096, 12288, 4096).ranges, [[4096, 12288]]);
  assert.deepEqual(llamaMappedFile(8193, 4096, 8192, 4096).ranges, [[4096, 12288]]);
  assert.deepEqual(llamaMappedFile(100, 1, 100, 4096).ranges, [[0, 4096]]);
  assert.throws(() => llamaMappedFile(50, 20, 51, 4096));
  assert.throws(() => llamaMappedFile(50, 0, 0, 4096));
  assert.throws(() => llamaMappedFile(50, 0, 1, 3000));
  assert.throws(() => llamaMappedFile(Number.MAX_SAFE_INTEGER, 0, 1, 4096));
});

test('each buffered tensor starts a fresh chunk while the upload ring continues', () => {
  const u = planCudaUpload([2 * MiB + 3, 1, MiB], asyncUpload);
  assert.deepEqual(
    u.steps.map((s) => [s.firstSlot, s.chunks, s.lastBytes]),
    [
      [0, 3, 3],
      [3, 1, 1],
      [0, 1, MiB],
    ],
  );
  assert.equal(u.transfers, 5);
  assert.equal(u.eventRecords, 5);
  assert.equal(u.eventWaits, 9);
  assert.equal(u.peakStagingBytes, 4 * MiB);
  assert.equal(u.pinnedRingBytes, 2 * MiB);
  assert.equal(u.retainedStagingBytes, 0);
  const pageable = planCudaUpload([1], {
    ...asyncUpload,
    setup: { ...asyncUpload.setup, slots: Array(4).fill('pageable') },
  });
  assert.equal(pageable.asynchronous, true);
  assert.equal(pageable.pinnedRingBytes, 0);
});

test('synchronous scratch shrinks strictly below half size and is replaced before growth', () => {
  const u = planCudaUpload([100, 50, 49, 51, 1], sync);
  assert.deepEqual(u.readBufferBytes, [100, 49, 51, 1]);
  assert.deepEqual(
    u.steps.map((s) => s.scratchBytes),
    [100, 100, 49, 51, 1],
  );
  assert.equal(u.peakStagingBytes, 100);
  assert.equal(u.eventWaits, 0);
});

test('partial setup retains allocated slots through synchronous fallback', () => {
  const u = planCudaUpload([9 * MiB, 32], {
    ...asyncUpload,
    setup: { slots: ['pageable', 'pinned'], events: 1, backend: false },
  });
  assert.equal(u.peakStagingBytes, 11 * MiB);
  assert.equal(u.eventWaits, 1);
  assert.equal(u.eventRecords, 0);
  assert.equal(u.pinnedRingBytes, MiB);
  assert.equal(u.retainedStagingBytes, 0);
  assert.equal(planCudaUpload([32], { ...asyncUpload, setup: 'no-events' }).peakStagingBytes, 32);
});

test('impossible ring states and inexact byte requests fail closed', () => {
  for (const sizes of [[], [1.5], [0], [-1], [NaN], [Number.MAX_SAFE_INTEGER, 1]])
    assert.throws(() => planCudaUpload(sizes, sync));
  for (const setup of [
    { slots: ['pinned'], events: 1, backend: true },
    { slots: ['pinned', 'pinned'], events: 0, backend: false },
    { slots: [], events: 1, backend: false },
    { slots: Array(5).fill('pinned'), events: 5, backend: false },
    'pinning-disabled',
  ] as const)
    assert.throws(() => planCudaUpload([1], { ...asyncUpload, setup } as CudaUploadPolicy));
});

// Synthetic four-block GGUF. Odd vocabulary forces a 16-byte host tail.
// The tensor table deliberately differs from context creation order.
function fixture(tied = false, scaling = 'linear', headsType = 4, prism = false) {
  function u(n: number) {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(n);
    return b;
  }
  function q(n: number) {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(n));
    return b;
  }
  const str = (s: string) => Buffer.concat([q(s.length), Buffer.from(s)]);
  const kv = Object.entries({
    'general.architecture': 'llama',
    'general.file_type': 15,
    'llama.block_count': 4,
    'llama.context_length': 8192,
    'llama.embedding_length': 1280,
    'llama.feed_forward_length': 5120,
    'llama.attention.head_count': 10,
    'llama.attention.head_count_kv': 2,
    'llama.rope.scaling.type': scaling,
    ...(prism && { 'prism.hadamard.version': 1 }),
  }).map(([key, v]) =>
    Buffer.concat([
      str(key),
      ...(typeof v === 'string'
        ? [u(8), str(v)]
        : [u(key.endsWith('head_count') ? headsType : 4), u(v)]),
    ]),
  );
  const rows: Buffer[] = [];
  const align = (n: number) => Math.ceil(n / 32) * 32;
  let size = 0;
  function add(name: string, shape: number[], type = shape.length === 1 ? 0 : 12) {
    rows.push(
      Buffer.concat([str(name + '.weight'), u(shape.length), ...shape.map(q), u(type), q(size)]),
    );
    size += align(
      shape.reduce((x, y) => x * y, 1) * (type === 0 ? 4 : type === 12 ? 144 / 256 : 210 / 256),
    );
  }
  add('rope_freqs', [64]);
  if (!tied) add('output', [1280, 32003], 14);
  add('token_embd', [1280, 32003]);
  add('output_norm', [1280]);
  for (let i = 0; i < 4; i++) {
    const b = 'blk.' + i + '.';
    for (const n of ['ffn_norm', 'attn_norm']) add(b + n, [1280]);
    for (const n of ['attn_q', 'attn_output']) add(b + n, [1280, 1280]);
    for (const n of ['attn_k', 'attn_v']) add(b + n, [1280, 256]);
    for (const n of ['ffn_up', 'ffn_gate']) add(b + n, [1280, 5120]);
    add(b + 'ffn_down', [5120, 1280]);
  }
  const headerBytes = Buffer.concat([
    Buffer.from('GGUF'),
    u(3),
    q(rows.length),
    q(kv.length),
    ...kv,
    ...rows,
  ]);
  return {
    repoId: 'example/dense',
    revision: 'a'.repeat(40),
    filename: 'model.gguf',
    headerBytes,
    fileSize: align(headerBytes.length) + size,
  };
}

test('mmap aliases CPU weights while the device receives unpadded transfers', () => {
  const r = planLlamaCudaLoad(fixture(), 1, mapped);
  assert.equal(r.firstContext, 'cpu');
  assert.equal(r.hostAllocationBytes, 0);
  assert.equal(r.duplicatePayloadBytes, 256);
  assert.equal(r.upload.peakStagingBytes, 0);
  assert.equal(r.upload.transfers, r.gpu.length);
  assert.deepEqual(
    r.gpu.slice(0, 2).map((t) => t.name),
    ['output_norm.weight', 'output.weight'],
  );
  assert.ok(r.mapping && r.mapping.retainedFileBytes > r.hostPayloadBytes + 30 * MiB);
  assert.ok(r.upload.payloadBytes < r.deviceWeightBytes);
});

test('tied head, shared RoPE and stable sorting preserve allocation offsets', () => {
  const file = fixture(true);
  const r = planLlamaCudaLoad(file, 1, asyncUpload);
  assert.equal(r.firstContext, 'gpu');
  assert.equal(r.gpu[0].name, 'token_embd.weight');
  assert.equal(r.gpu[0].fileOffset, r.cpu[0].fileOffset);
  assert.equal(r.gpu[0].bufferOffset, 5120);
  assert.equal(r.duplicatePayloadBytes, 23042160 + 256);
  assert.equal(r.pinnedWeightBytes, r.hostPayloadBytes + 16);
  assert.equal(r.peakPinnedBytes, r.pinnedWeightBytes + 2 * MiB);
  assert.deepEqual(
    r.gpu.slice(1, 4).map((t) => t.name),
    ['blk.1.ffn_gate.weight', 'blk.1.ffn_down.weight', 'blk.1.ffn_up.weight'],
  );
  assert.equal(planLlamaCudaLoad(file, 0, sync).duplicatePayloadBytes, 23042160);
});

test('compare startup with steady storage including retained alignment and integer IDs', () => {
  const file = fixture();
  const header = readGgufHeader(file.headerBytes, file.fileSize);
  const customModel = modelFromGguf(file.repoId, file.revision, { ...file, header });
  const plan = calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    modelId: 'custom',
    customModel,
    gpuId: 'rtx-4090-24',
    runtime: 'llamacpp',
    contextLength: 8192,
    batchSize: 1,
    kvPrecisionId: 'fp16',
    quantId: 'q4_k_m',
    hostRamGB: 64,
  }).singleLlama;
  assert.ok(plan);
  const load = planLlamaCudaLoad(file, 0, asyncUpload);
  const projection = projectLlamaCudaFit(plan, load);
  assert.deepEqual(projectLlamaCudaFit(plan, planLlamaCudaLoad(file, 0, mapped)), projection);
  assert.equal(projection.host.modelBytes, 23042176);
  assert.equal(projection.host.contextBytes, 0);
  assert.equal(projection.excludedHostOutputBytes, 4 * (2 * 32003 + 2048));
  assert.equal(projection.device.contextBytes, 4 * 8192 * 2 * 128 * 4);
  assert.equal(projection.device.computeBytes, plan.workspace.devices[0].graphReservationBytes);
  assert.throws(() =>
    projectLlamaCudaFit({ ...plan, workspace: { ...plan.workspace, hostIdBytes: 0 } }, load),
  );
  assert.throws(() => projectLlamaCudaFit({ ...plan, allocatedTokens: 4096 }, load));
  const expected = plan.host.requiredBytes + 16;
  const tight = { ...plan, host: { ...plan.host, usableBytes: expected - 1 } };
  const r = compareLlamaCudaLoad(tight, load);
  assert.equal(r.adjustedSteadyHostBytes, expected);
  assert.equal(r.idPayloadBytes, 4 * (2048 + 32003));
  assert.equal(r.adjustedSteadyHostMarginBytes, -1);
  assert.equal(r.loaderHostBufferBytes, 23042176 + 4 * MiB);
  assert.equal(r.additionalHostBytes, expected - plan.host.requiredBytes);
  const fallback = compareLlamaCudaLoad(tight, planLlamaCudaLoad(file, 0, sync));
  assert.equal(fallback.additionalHostBytes, 23042176 + 32003 * 1050 - plan.host.requiredBytes);
  assert.equal(
    compareLlamaCudaLoad(plan, planLlamaCudaLoad(file, 0, mapped)).loaderHostMarginBytes,
    null,
  );
  assert.throws(() => compareLlamaCudaLoad(plan, planLlamaCudaLoad(file, 1, mapped)));
});

test('reject incompatible metadata and placements before assigning load costs', () => {
  for (const count of [-1, 0.25, 4, NaN])
    assert.throws(() => planLlamaCudaLoad(fixture(), count, sync));
  for (const file of [
    fixture(false, 'longrope'),
    fixture(false, 'unknown'),
    fixture(false, 'linear', 5),
    fixture(false, 'linear', 4, true),
  ])
    assert.throws(() => planLlamaCudaLoad(file, 0, mapped));
  const f = fixture();
  assert.throws(() => planLlamaCudaLoad({ ...f, fileSize: f.fileSize - 128 }, 0, sync));
});
