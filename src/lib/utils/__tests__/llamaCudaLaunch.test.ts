// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { cudaAttentionLaunch } from '../../inference/llamaCudaAttention';
import { cudaQuantLaunch } from '../../inference/llamaCudaMatrix';
import { cudaBlasLaunch, cudaBlasLaunches } from '../../inference/llamaCudaBlas';
import { cudaLaunchEvents } from '../../inference/llamaCudaExecution';
import { replayCudaPool } from '../../inference/llamaCudaPool';

// Frozen from pinned 7b923e60 host-side launch fragments. SM counts and
// per-kernel occupancy are scenario inputs, never inferred from VRAM.
const attention = {
  cc: 86,
  smCount: 82,
  activeBlocksPerSm: 2,
  headDim: 128,
  numHeads: 32,
  numKvHeads: 8,
  rows: 512,
  cells: 8192,
  precision: 'q4',
} as const;

test('a partial prompt can need more pool memory than a full one while KV conversion stays in the graph', () => {
  const full = cudaAttentionLaunch(attention);
  assert.equal(full.graphKvBytes, 33554432);
  assert.deepEqual(full.buffers, []);
  const tail = { ...attention, rows: 333 };
  assert.deepEqual(cudaAttentionLaunch(tail).buffers, [5541888]);
  assert.deepEqual(cudaAttentionLaunch({ ...tail, activeBlocksPerSm: 1 }).buffers, [2770944]);
  const ada = { ...attention, cc: 89, smCount: 128, activeBlocksPerSm: 1 };
  assert.deepEqual(cudaAttentionLaunch({ ...ada, rows: 496 }).buffers, [4325376]);
  assert.deepEqual(cudaAttentionLaunch({ ...ada, rows: 497 }).buffers, []);
  assert.throws(() => cudaAttentionLaunch({ ...tail, cells: 8191 }), RangeError);
  assert.throws(() => cudaAttentionLaunch({ ...tail, activeBlocksPerSm: 0 }), RangeError);
});

test('uniform Stream-K splits still need fixup, vector paths read quantized pairs directly', () => {
  const ada = { ...attention, cc: 89, smCount: 128 };
  const qwen = { ...ada, headDim: 64, numHeads: 14, numKvHeads: 2 } as const;
  const uniform = cudaAttentionLaunch(qwen);
  assert.equal(uniform.blocks, 2 * uniform.tilesDst);
  assert.deepEqual(uniform.buffers, [4456448]);
  const vec = cudaAttentionLaunch({ ...ada, rows: 2, activeBlocksPerSm: 5 });
  assert.equal(vec.kernel, 'vec');
  assert.equal(vec.blocks, 20);
  assert.equal(vec.graphKvBytes, 0);
  assert.deepEqual(vec.buffers, [655360, 10240]);
  const fp16 = { ...qwen, precision: 'fp16', rows: 1 } as const;
  assert.equal(cudaAttentionLaunch(fp16).kernel, 'mma');
  assert.equal(cudaAttentionLaunch({ ...fp16, cells: 7936 }).kernel, 'vec');
});

const matrix = {
  cc: 89,
  compiled: 89,
  smCount: 128,
  sharedMemoryBytes: 101376,
  inputWidth: 4096,
  outputWidth: 14336,
  rows: 512,
  ggmlType: 12,
  scratchHit: false,
  gateEligible: true,
};

test('fused gate and up can omit the MMQ fixup but cannot omit the activation conversion', () => {
  const fused = cudaQuantLaunch(matrix);
  assert.deepEqual(fused, { path: 'mmq', J: 128, fusion: true, buffers: [2377728] });
  const unfused = cudaQuantLaunch({ ...matrix, gateEligible: false });
  assert.deepEqual(unfused.buffers, [2377728, 8388608]);
  assert.equal(cudaQuantLaunch({ ...matrix, rows: 256 }).fusion, false);
  assert.deepEqual(
    cudaQuantLaunch({
      ...matrix,
      inputWidth: 14336,
      outputWidth: 4096,
      ggmlType: 14,
      gateEligible: false,
    }).buffers,
    [8275968],
  );
  const events = cudaLaunchEvents(unfused, { stream: 0 });
  assert.equal(replayCudaPool({ mode: 'debug' }, events).peakBytes, 10766336);
  assert.equal(
    replayCudaPool({ mode: 'vmm', granularityBytes: 2 ** 21 }, events).peakBytes,
    12582912,
  );
});

test('few-row dispatch precedes vector selection and only actual MMVQ hits reuse graph scratch', () => {
  const tall = { ...matrix, inputWidth: 2304, outputWidth: 4096, rows: 10, gateEligible: false };
  assert.deepEqual(cudaQuantLaunch(tall), { path: 'few', J: 0, fusion: false, buffers: [41472] });
  const qwen = { ...matrix, rows: 1, inputWidth: 896, outputWidth: 4864, ggmlType: 6 };
  assert.deepEqual(cudaQuantLaunch(qwen).buffers, [1152]);
  assert.deepEqual(cudaQuantLaunch({ ...qwen, scratchHit: true }), {
    path: 'mmvq',
    J: 0,
    fusion: true,
    buffers: [],
  });
  assert.throws(() => cudaQuantLaunch({ ...tall, scratchHit: true }), RangeError);
  assert.throws(() => cudaQuantLaunch({ ...matrix, inputWidth: 4097 }), RangeError);
});

test('few-row Q8_0 shared memory limit depends on group count', () => {
  const q8 = { ...matrix, ggmlType: 8, sharedMemoryBytes: 69631 };
  for (const rows of [5, 8, 9, 16]) {
    assert.throws(() => cudaQuantLaunch({ ...q8, rows }), RangeError);
    assert.equal(cudaQuantLaunch({ ...q8, rows, sharedMemoryBytes: 69632 }).path, 'few');
  }
  assert.equal(cudaQuantLaunch({ ...q8, rows: 17, sharedMemoryBytes: 49152 }).path, 'few');
});

const blas = {
  cc: 86,
  inputWidth: 4096,
  outputWidth: 14336,
  rows: 512,
  weight: 'f16',
  cublasVersion: [12, 0],
} as const;
test('cuBLAS looks up the handle inside the output lifetime, once per stream', () => {
  const launch = cudaBlasLaunch(blas);
  assert.deepEqual(launch, {
    buffers: [14680064, 4194304],
    handle: { after: 1, workspaceBytes: 4194304 },
  });
  const one = cudaLaunchEvents(launch, { stream: 0 });
  assert.deepEqual(
    one.map((e) => e.op),
    ['alloc', 'cublas', 'alloc', 'free', 'free'],
  );
  const debug = { mode: 'debug' } as const;
  assert.equal(replayCudaPool(debug, one, 14680064).index, 1);
  const repeated = replayCudaPool(debug, [
    ...one,
    ...one,
    ...cudaLaunchEvents(launch, { stream: 1 }),
  ]);
  assert.equal(repeated.directBytes, 8388608);
  assert.equal(repeated.peakBytes, 27262976);
  assert.equal(cudaBlasLaunch({ ...blas, cc: 90 }).handle.workspaceBytes, 33554432);
  assert.equal(cudaBlasLaunch({ ...blas, cublasVersion: [11, 1] }).handle.workspaceBytes, 0);
  assert.throws(() => cudaBlasLaunch({ ...blas, weight: 'q4_k' }), RangeError);
});

test('FP32 conversion releases sequential chunks before the next GEMM', () => {
  const large = { ...blas, precision: 'f32', outputWidth: 32769 } as const;
  assert.throws(() => cudaBlasLaunch(large), RangeError);
  const chunks = [...cudaBlasLaunches(large)];
  assert.deepEqual(
    chunks.map((x) => x.buffers),
    [[536870912], [16384]],
  );
  const events = chunks.flatMap((c) => cudaLaunchEvents(c, { stream: 0 }));
  assert.equal(replayCudaPool({ mode: 'debug' }, events).peakBytes, 536870912 + 4194304);
});
