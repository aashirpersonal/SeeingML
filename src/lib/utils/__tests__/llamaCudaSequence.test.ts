// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { ggufMatrixTypes } from '../../inference/ggufPrompt';
import { replayCudaPool } from '../../inference/llamaCudaPool';
import {
  traceLlamaCudaSequence as trace,
  type CudaSequenceRequest,
} from '../../inference/llamaCudaSequence';

// Representative Llama 3.1 8B geometry. Give V and K different types to
// distinguish directory lookup order from graph expansion order.
const tensors = new Map<string, { type: number }>();
for (let i = 0; i < 32; i++) {
  for (const name of [
    'attn_q',
    'attn_v',
    'attn_k',
    'attn_output',
    'ffn_gate',
    'ffn_up',
    'ffn_down',
  ]) {
    const high = i % 2 === 0 && (name === 'attn_v' || name === 'ffn_down');
    tensors.set('blk.' + i + '.' + name + '.weight', { type: high ? 14 : 12 });
  }
}
tensors.set('output.weight', { type: 14 });
const cpuMatrices = ggufMatrixTypes(tensors, 32);
const model = {
  layers: 32,
  hiddenDim: 4096,
  intermediateSize: 14336,
  numHeads: 32,
  numKvHeads: 8,
  headDim: 128,
  attentionType: 'gqa',
  isMoE: false,
  tieWordEmbeddings: false,
  vocabSize: 128256,
  maxContext: 131072,
  gguf: {
    prompt: { architecture: 'llama', normScratch: true, matchedGateLayers: 32 },
    cpuMatrices,
  },
} as const;
const request: CudaSequenceRequest = {
  contextLength: 8192,
  promptTokens: 845,
  precision: 'fp16',
  outputSelection: 'last',
  device: { cc: 89, compiled: 89, smCount: 128, sharedMemoryBytes: 101376 },
  activeBlocksPerSm: [1, 1, 2],
  normScratch: true,
  gateEligible: true,
};
const single = trace(model, request);

test('cold CUDA sequence executes Q,V,K then FA and O before the last-block gather', () => {
  assert.deepEqual(
    single.phases.map((p) => [
      p.rows,
      p.cells,
      p.outputs,
      p.firstLaunch,
      p.launchCount,
      p.firstEvent,
      p.eventCount,
    ]),
    [
      [512, 512, 0, 0, 222, 0, 508],
      [333, 1024, 1, 222, 256, 508, 950],
      [1, 1024, 1, 478, 225, 1458, 256],
    ],
  );
  const { launches, events } = single;
  assert.deepEqual(
    launches.slice(0, 7).map((x) => [x.role, x.ggmlType, x.buffers]),
    [
      ['attn_q', 12, [2377728]],
      ['attn_v', 14, [2377728, 8388608]],
      ['attn_k', 12, [2377728, 8388608]],
      ['attention', null, []],
      ['attn_output', 12, [2377728]],
      ['ffn_gate', 12, [2377728]],
      ['ffn_down', 14, [8275968]],
    ],
  );
  assert.deepEqual(events.slice(2, 6), [
    { stream: 0, op: 'alloc', id: '0', bytes: 2377728 },
    { stream: 0, op: 'alloc', id: '1', bytes: 8388608 },
    { stream: 0, op: 'free', id: '1' },
    { stream: 0, op: 'free', id: '0' },
  ]);
  assert.deepEqual(
    launches.slice(221, 223).map((l) => [l.layer, l.role, l.rows]),
    [
      [31, 'attn_output', 512],
      [0, 'attn_q', 333],
    ],
  );
  assert.deepEqual(
    launches.slice(474, 478).map((l) => [l.role, l.rows, l.scratchHit]),
    [
      ['attn_output', 333, false],
      ['ffn_gate', 1, true],
      ['ffn_down', 1, false],
      ['output', 1, true],
    ],
  );
  assert.deepEqual(launches[225].buffers, [4325376]);
  assert.deepEqual(launches[229].buffers, [5387008, 7340032]);
  assert.deepEqual(launches[481].buffers, [131072, 2048]);
  assert.equal(launches.filter((x) => x.scratchHit).length, 131);
  assert.equal(launches.filter((x) => x.fusion).length, 64);
});

test('CUDA gate fusion and norm reuse are independent of output selection and allocator policy', () => {
  for (const [gateEligible, normScratch, launches, requests, hits, fused] of [
    [true, true, 706, 858, 133, 65],
    [true, false, 706, 991, 0, 65],
    [false, true, 771, 951, 167, 0],
    [false, false, 771, 1118, 0, 0],
  ] as const) {
    const t = trace(model, { ...request, outputSelection: 'per-chunk', gateEligible, normScratch });
    assert.deepEqual(
      t.phases.map((p) => p.outputs),
      [1, 1, 1],
    );
    assert.equal(t.launches.length, launches);
    assert.equal(t.events.length, requests * 2);
    assert.equal(t.launches.filter((l) => l.scratchHit).length, hits);
    assert.equal(t.launches.filter((l) => l.fusion).length, fused);
  }
  const narrow = trace(model, { ...request, device: { ...request.device, smCount: 24 } });
  assert.equal(narrow.launches.filter((l) => l.phase === 1 && l.fusion).length, 32);
  const mixed = new Map(tensors);
  mixed.set('blk.0.ffn_up.weight', { type: 14 });
  const gguf = { ...model.gguf, cpuMatrices: ggufMatrixTypes(mixed, 32) };
  const changed = trace({ ...model, gguf }, request);
  assert.equal(changed.launches[5].gateEligible, false);
  assert.equal(changed.launches[6].role, 'ffn_up');
  assert.equal(changed.launches[6].ggmlType, 14);
  assert.equal(changed.launches.filter((l) => l.fusion).length, 62);
});

test('the first partial FFN down fixup can exhaust a pool, even with a smaller first chunk peak', () => {
  for (const [policy, peak, minimum, retained] of [
    [{ mode: 'debug' }, 12727040, 12727040, [0, 0, 0]],
    [
      { mode: 'vmm', granularityBytes: 2 ** 21 },
      14680064,
      14680064,
      [12582912, 14680064, 14680064],
    ],
    [{ mode: 'legacy' }, 19012096, 16515328, [11304960, 19012096, 19012096]],
  ] as const) {
    const ends = single.phases.map((p) => p.firstEvent + p.eventCount - 1);
    const actual: number[] = [];
    const cold = replayCudaPool(policy, single.events, undefined, (s) => {
      if (ends.includes(s.index)) actual.push(s.retainedBytes);
    });
    assert.equal(cold.peakBytes, peak);
    assert.equal(cold.openAllocations, 0);
    assert.deepEqual(actual, retained);
    const exact = replayCudaPool(policy, single.events, minimum);
    assert.equal(exact.status, 'ok');
    assert.equal(exact.flushes, policy.mode === 'legacy' ? 1 : 0);
    const short = replayCudaPool(policy, single.events, minimum - 1);
    assert.deepEqual([short.status, short.index, short.missingBytes], ['oom', 535, 1]);
  }
});

test('KV visibility follows consumed tokens across microbatch and cache page boundaries', () => {
  for (const [promptTokens, cells] of [
    [1, [256, 256]],
    [255, [256, 256]],
    [256, [256, 512]],
    [257, [512, 512]],
    [512, [512, 768]],
    [513, [512, 768, 768]],
    [1024, [512, 1024, 1280]],
    [2048, [512, 1024, 1536, 2048, 2304]],
  ] as const) {
    const activeBlocksPerSm = cells.map((_, i) =>
      i === cells.length - 1 || promptTokens - i * 512 === 1 ? 2 : 1,
    );
    const { phases } = trace(model, { ...request, promptTokens, activeBlocksPerSm });
    assert.deepEqual(
      phases.map((p) => p.cells),
      cells,
    );
    assert.equal(
      phases.reduce((n, p) => n + p.outputs, 0),
      2,
    );
    assert.equal(
      phases.reduce((n, p) => n + p.rows, 0),
      promptTokens + 1,
    );
  }
  // Four-bit cache conversion storage is already reserved in the graph.
  const q4 = trace(model, { ...request, precision: 'q4' });
  assert.deepEqual(q4.events, single.events);
});

test('a norm conversion is reusable only by a matching vector projection', () => {
  for (const [rows, path, hit] of [
    [2, 'mmvq', true],
    [3, 'mmvq', true],
    [4, 'few', false],
    [8, 'few', false],
    [9, 'few', false],
  ] as const) {
    const { launches } = trace(model, {
      ...request,
      promptTokens: rows,
      activeBlocksPerSm: [1, 2],
    });
    const block = launches.filter((l) => l.layer === 0 && l.phase === 0);
    assert.deepEqual(
      block.map((l) => l.role),
      ['attn_q', 'attn_v', 'attn_k', 'attention', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down'],
    );
    for (const i of [0, 1, 2, 5, 6]) {
      assert.equal(block[i].path, path);
      assert.equal(block[i].scratchHit, hit);
      assert.equal(block[i].buffers.length, hit ? 0 : 1);
    }
    for (const i of [4, 7]) {
      assert.equal(block[i].scratchHit, false);
      assert.equal(block[i].buffers.length, 1);
    }
  }
});

test('sequence replay rejects unknown weights, unsupported plans and incomplete device evidence', () => {
  for (const patch of [
    { gguf: undefined },
    { isMoE: true },
    { swaWindow: 1024 },
    { headDim: 96 },
    { numKvHeads: 3 },
    { vocabSize: 0 },
    { layers: 31 },
    { maxContext: 4096 },
    { gguf: { ...model.gguf, prompt: { ...model.gguf.prompt, architecture: 'qwen2' as const } } },
    { gguf: { ...model.gguf, prompt: { ...model.gguf.prompt, normScratch: false } } },
    { gguf: { ...model.gguf, cpuMatrices: { ...cpuMatrices, output: 1 } } },
    ...[[12], [12, 12, 14, 12, 12, 12, 1]].map((first) => ({
      gguf: {
        ...model.gguf,
        cpuMatrices: { ...cpuMatrices, blocks: [first, ...cpuMatrices.blocks.slice(1)] },
      },
    })),
  ])
    assert.throws(() => trace({ ...model, ...patch }, request), RangeError);
  for (const patch of [
    { promptTokens: 0 },
    { promptTokens: 1.5 },
    { promptTokens: 2049, activeBlocksPerSm: [1, 1, 1, 1, 2, 2] },
    { contextLength: 845 },
    { contextLength: 131073 },
    { activeBlocksPerSm: [1, 2] },
    { activeBlocksPerSm: [1, 0, 2] },
    { activeBlocksPerSm: [1, 1, 33] },
    { promptTokens: 513 },
    { device: { ...request.device, compiled: 86 } },
    { device: { ...request.device, smCount: 0 } },
  ])
    assert.throws(() => trace(model, { ...request, ...patch }), RangeError);
});

test('CUDA occupancy belongs to the kernel tile even when row counts and visible cells change', () => {
  // Both 512 and 333 rows select the same MMA(16,4) kernel on this device.
  assert.throws(() => trace(model, { ...request, activeBlocksPerSm: [1, 2, 2] }), /occupancy/);
  // A 2-row tail uses MMA(2,4), and decode uses a different vector kernel.
  assert.doesNotThrow(() =>
    trace(model, { ...request, promptTokens: 514, activeBlocksPerSm: [2, 1, 2] }),
  );
});

test('small MMA attention tiles must fit their per-block dynamic shared memory limit', () => {
  for (const [numKvHeads, minimum] of [
    [16, 66624],
    [8, 66080],
    [4, 65808],
  ]) {
    const run = (sharedMemoryBytes: number) =>
      trace(
        { ...model, numKvHeads },
        {
          ...request,
          promptTokens: 1,
          activeBlocksPerSm: [1, 1],
          device: { ...request.device, cc: 86, compiled: 86, sharedMemoryBytes },
        },
      );
    assert.throws(() => run(minimum - 1), /shared memory/);
    assert.equal(run(minimum).launches[3].path, 'mma');
  }
});
