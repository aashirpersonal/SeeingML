// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cudaD128BlockLimit, cudaD128MmaSharedBytes } from '../../inference/llamaCudaOccupancy';
import { resolveLlamaOperationRuntime } from '../../inference/llamaOperationRuntime';
import { file, runtimeEvidence } from './llamaOperationFixture';

function plan(cc: 86 | 89, graphs = false) {
  const e = runtimeEvidence();
  const resolved = resolveLlamaOperationRuntime(file(), {
    ...e,
    build: { ...e.build, targets: [cc], graphs },
    device: { ...e.device, cc, smCount: cc === 86 ? 82 : 128 },
    ...(graphs && { bindings: 'stable-bindings' as const }),
  });
  assert.equal(resolved.status, 'resolved');
  const p = resolved.plan({
    warmup: { bos: true, eos: true },
    request: { kind: 'cli', promptTokens: 512, decodeSteps: 4 },
  });
  assert.equal(p.status, 'planned');
  return (narrow: number, wide: number, vector: number) =>
    p.replay({
      cpu: { batchThreads: 4, decodeThreads: 8, blas: false },
      upload: { mode: 'mmap', pageBytes: 4096 },
      activeBlocksPerSm: p.stages.map(({ shape: s }, i) => {
        if (!p.deviceAttentionLayers[i]) return null;
        if (s.tokens === 1 && cc === 89) return vector;
        return s.tokens <= 2 ? narrow : wide;
      }),
      ...(graphs && { clock: 'no-expiry' as const }),
    });
}

test('SM86 rejects impossible narrow and wide D128 attention occupancies', () => {
  for (const graphs of [false, true]) {
    const run = plan(86, graphs);
    assert.equal(run(1, 2, 1).status, 'replayed');
    for (const result of [run(2, 1, 1), run(1, 3, 1)]) {
      assert.equal(result.status, 'outside-profile');
      assert.equal(result.reason, 'occupancy-conflict');
    }
  }
});

test('SM89 retains the four-warp vector boundary in direct and graph plans', () => {
  for (const graphs of [false, true]) {
    const run = plan(89, graphs);
    const accepted = run(1, 2, 12);
    assert.equal(accepted.status, 'replayed');
    assert.equal(accepted.evidence, 'conditional');
    const bad = run(1, 2, 13);
    assert.equal(bad.status, 'outside-profile');
    assert.equal(bad.reason, 'occupancy-conflict');
  }
});

test('D128 resource ceilings distinguish tile dimensions and unknown targets', () => {
  for (const [ncols1, ncols2, bytes, blocks] of [
    [2, 4, 66080, 1],
    [2, 8, 33056, 3],
    [4, 4, 33344, 2],
    [16, 4, 35072, 2],
  ]) {
    const tile = { kernel: 'mma' as const, ncols1, ncols2 };
    assert.equal(cudaD128MmaSharedBytes(ncols1, ncols2), bytes);
    for (const cc of [86, 89]) assert.equal(cudaD128BlockLimit(cc, tile), blocks);
    for (const cc of [80, 87, 90, 120]) assert.equal(cudaD128BlockLimit(cc, tile), null);
  }
});
