// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { llamaCudaSchedule } from '../../inference/llamaCudaSchedule';
import { replayLlamaCudaCli as run, type CudaCliRequest } from '../../inference/llamaCudaStartup';
import { traceLlamaCudaSequence } from '../../inference/llamaCudaSequence';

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
    cpuMatrices: {
      blocks: Array.from(
        { length: 32 },
        (_, i) => [12, 12, i % 2 ? 12 : 14, 12, 12, 12, i % 2 ? 12 : 14] as const,
      ),
      output: 14,
    },
  },
} as const;
const legacy = { mode: 'legacy' } as const;
const vmm = { mode: 'vmm', granularityBytes: 2 ** 21 } as const;
const both = { bos: true, eos: true } as const;
function request(
  promptTokens = 845,
  warmup: CudaCliRequest['warmup'] = both,
  decodeSteps: CudaCliRequest['decodeSteps'] = 1,
): CudaCliRequest {
  const activeBlocksPerSm = warmup === 'disabled' ? [] : [warmup.bos && warmup.eos ? 1 : 2];
  activeBlocksPerSm.push(1);
  for (let n = promptTokens; n > 0; n -= 512) activeBlocksPerSm.push(n === 1 ? 2 : 1);
  return {
    contextLength: 8192,
    precision: 'fp16',
    outputSelection: 'last',
    promptTokens,
    device: { cc: 89, compiled: 89, smCount: 128, sharedMemoryBytes: 101376 },
    warmup,
    decodeSteps,
    graphs: 'stable-bindings',
    normScratch: true,
    gateEligible: true,
    activeBlocksPerSm: [...activeBlocksPerSm, ...Array<number>(decodeSteps).fill(2)],
  };
}

test('single-slot CLI clears the synthetic tokens and still probes with warmup disabled', () => {
  const trace = run(model, request(), legacy);
  assert.deepEqual(
    trace.phases.map((p) => [
      p.kind,
      p.rows,
      p.cells,
      p.outputs,
      p.tokensAfter,
      p.clearBefore,
      p.removeFrom,
      p.clearAfter,
    ]),
    [
      ['warmup', 2, 256, 1, 0, false, null, true],
      ['probe', 2, 256, 1, 0, true, 1, true],
      ['prefill', 512, 512, 0, 512, false, null, false],
      ['prefill', 333, 1024, 1, 845, false, null, false],
      ['decode', 1, 1024, 1, 846, false, null, false],
    ],
  );
  assert.deepEqual(
    trace.phases.map((p) => p.startupTokens),
    [['bos', 'eos'], ['zero', 'zero'], [], [], []],
  );
  const disabled = run(model, request(845, 'disabled'), legacy);
  assert.deepEqual(
    disabled.phases.map((p) => p.kind),
    ['probe', 'prefill', 'prefill', 'decode'],
  );
  assert.deepEqual(disabled.events, trace.events.slice(192));
  const cold = traceLlamaCudaSequence(model, { ...request(), activeBlocksPerSm: [1, 1, 2] });
  assert.deepEqual(disabled.events.slice(192), cold.events);
  assert.deepEqual(
    trace.phases.slice(0, 2).map((p) => [p.launchCount, p.eventCount]),
    [
      [256, 192],
      [256, 192],
    ],
  );
  const warm = trace.launches.slice(0, 256);
  assert.deepEqual(
    warm.flatMap((l) => l.buffers),
    [...Array(31).fill([67584, 9216, 32256]).flat(), 67584, 9216, 16128],
  );
  assert.equal(warm.filter((l) => l.scratchHit).length, 160);
  assert.equal(warm.filter((l) => l.fusion).length, 1);
});

test('legacy retains the two-row block, VMM reuses its mapping and debug frees it', () => {
  for (const [policy, ends, peak] of [
    [legacy, [71168, 71168, 11376128, 19083264, 19083264], 19083264],
    [vmm, [2097152, 2097152, 12582912, 14680064, 14680064], 14680064],
    [{ mode: 'debug' }, [0, 0, 0, 0, 0], 12727040],
  ] as const) {
    for (const enabled of [true, false]) {
      const result = run(model, request(845, enabled ? both : 'disabled'), policy);
      assert.equal(result.pool.status, 'ok');
      assert.equal(result.pool.peakBytes, peak);
      assert.equal(result.pool.openAllocations, 0);
      assert.deepEqual(
        result.phases.map((p) => p.retainedBytes),
        ends.slice(enabled ? 0 : 1),
      );
      if (!enabled || policy.mode === 'debug')
        assert.ok(result.phases.every((p) => p.execution === 'direct'));
    }
  }
});

test('warmup uses each available ID once, or a single zero when both are missing', () => {
  for (const [bos, eos, id] of [
    [true, false, 'bos'],
    [false, true, 'eos'],
    [false, false, 'zero'],
  ] as const) {
    const result = run(model, request(845, { bos, eos }), legacy);
    assert.deepEqual(result.phases[0].startupTokens, [id]);
    assert.deepEqual(
      result.phases.map((p) => p.retainedBytes),
      [35328, 106496, 11411456, 19118592, 19118592],
    );
    assert.equal(result.phases[1].execution, 'direct');
  }
});

test('capture runs host allocations, stable replay skips them until the visible KV page changes', () => {
  const full = run(model, request(845, both, 3), legacy);
  assert.deepEqual(
    full.phases.map((p) => p.execution),
    ['direct', 'capture', 'direct', 'direct', 'direct', 'capture', 'replay'],
  );
  const last = full.phases.at(-1)!;
  assert.deepEqual(
    [last.eventCount, last.launchCount, last.retainedBytes, last.tokensAfter],
    [0, 0, 19083264, 848],
  );
  for (const [prompt, paths] of [
    [1, ['direct', 'capture', 'replay', 'replay']],
    [2, ['replay', 'direct', 'capture', 'replay']],
    [513, ['direct', 'capture', 'replay', 'replay']],
    [254, ['direct', 'direct', 'capture', 'direct']],
    [255, ['direct', 'direct', 'direct', 'capture']],
    [256, ['direct', 'direct', 'capture', 'replay']],
  ] as const) {
    const result = run(model, request(prompt, both, 3), vmm);
    assert.deepEqual(
      result.phases.slice(-4).map((p) => p.execution),
      paths,
    );
    assert.equal(result.phases.at(-1)?.tokensAfter, prompt + 3);
  }
  const two = run(model, request(2, 'disabled', 0), legacy);
  assert.deepEqual(
    two.phases.map((p) => [p.execution, p.eventCount]),
    [
      ['direct', 192],
      ['capture', 192],
    ],
  );
  const direct = run(model, { ...request(2, both, 3), graphs: 'disabled' }, legacy);
  assert.ok(direct.phases.every((p) => p.execution === 'direct' && p.eventCount > 0));
  assert.ok(
    run(model, request(2, both, 3), { mode: 'debug' }).phases.every(
      (p) => p.execution === 'direct',
    ),
  );
});

test('legacy pressure discards graph history and keeps only live blocks on retry', () => {
  const first = request(2, { bos: true, eos: false }, 0);
  assert.equal(run(model, first, legacy).phases[2].execution, 'capture');
  const flushed = run(model, first, legacy, 90000);
  assert.deepEqual(
    flushed.phases.map((p) => [p.execution, p.invalidated, p.retainedBytes]),
    [
      ['direct', false, 35328],
      ['direct', true, 71168],
      ['direct', false, 71168],
    ],
  );
  for (const warmup of [both, 'disabled'] as const) {
    const input = request(845, warmup);
    const exact = run(model, input, legacy, 16515328);
    assert.equal(exact.pool.status, 'ok');
    assert.equal(exact.pool.flushes, 1);
    assert.equal(exact.phases.at(-2)?.invalidated, true);
    const short = run(model, input, legacy, 16515327);
    assert.deepEqual(
      [short.pool.status, short.pool.index, short.pool.missingBytes],
      ['oom', warmup === 'disabled' ? 727 : 919, 1],
    );
    assert.equal(short.events.length, short.pool.index! + 1);
    assert.equal(short.failedPhase, warmup === 'disabled' ? 2 : 3);
    assert.equal(short.phases.at(-1)?.tokensAfter, 512);
  }
});

test('a failed startup cannot claim later calls or completed KV resets', () => {
  const trace = run(model, request(), legacy, 71167);
  assert.deepEqual(
    [trace.pool.status, trace.failedPhase, trace.phases.length, trace.events.length],
    ['oom', 0, 0, 1],
  );
  const tiny = run(model, request(), { ...vmm, virtualLimitBytes: 2 ** 21 - 1 });
  assert.equal(tiny.pool.status, 'virtual-oom');
  const capped = run(model, request(), { ...vmm, virtualLimitBytes: 2 ** 21 });
  assert.equal(capped.pool.status, 'virtual-cap');
  assert.equal(capped.failedPhase, 2);
  assert.equal(capped.pool.retainedBytes, 2 ** 21);
});

test('CLI needs a free sampling position even at a padded or training-capped slot boundary', () => {
  for (const decodeSteps of [0, 1, 2, 3] as const) {
    const cli = { warmup: 'disabled', decodeSteps } as const;
    const plan = (n: number, c = 512, t = 8192) =>
      llamaCudaSchedule(n - decodeSteps, c, t, 'last', cli);
    assert.equal(plan(511).at(-1)?.tokensAfter, 511);
    assert.throws(() => plan(512), /context limit/);
    assert.equal(plan(767, 513).at(-1)?.tokensAfter, 767);
    assert.throws(() => plan(768, 513), /context limit/);
    assert.equal(plan(512, 513, 513).at(-1)?.tokensAfter, 512);
    assert.throws(() => plan(513, 513, 513), /context limit/);
  }
  assert.equal(llamaCudaSchedule(511, 512, 8192, 'last').at(-1)?.tokensAfter, 512);
});

test('CLI evidence covers startup, the requested workload and replayed phases', () => {
  for (const patch of [
    { warmup: undefined },
    { warmup: { bos: false } },
    { graphs: undefined },
    { graphs: 'guess' },
    { decodeSteps: -1 },
    { decodeSteps: 6 },
    { decodeSteps: 0.5 },
    { outputSelection: 'per-chunk' },
    { activeBlocksPerSm: [1, 1, 2] },
    { activeBlocksPerSm: [2, 1, 1, 1, 2] },
    { device: { ...request().device, sharedMemoryBytes: 66079 } },
  ])
    assert.throws(
      () => run(model, { ...request(), ...patch } as CudaCliRequest, legacy),
      RangeError,
    );
  const two = request(2, both, 0);
  assert.throws(() => run(model, { ...two, activeBlocksPerSm: [1, 1, 2] }, legacy), /occupancy/);
});

test('padded context can fit another logical call after a partial microbatch without logits', () => {
  const req = {
    ...request(767, 'disabled', 0),
    contextLength: 513,
    activeBlocksPerSm: [1, 1, 2, 1],
  };
  const phases = run(model, req, vmm).phases;
  assert.deepEqual(
    phases.slice(1).map((p) => [p.rows, p.outputs, p.cells]),
    [
      [512, 0, 512],
      [1, 0, 768],
      [254, 1, 768],
    ],
  );
  assert.deepEqual(
    run(model, request(254, both, 5), legacy)
      .phases.slice(-5)
      .map((p) => p.execution),
    ['direct', 'capture', 'direct', 'capture', 'replay'],
  );
});

test('CLI continues past a logical batch with a single final output, unlike a raw call', () => {
  const input = request(2049, both, 2);
  const trace = run(model, input, vmm);
  assert.deepEqual(
    trace.phases.slice(2).map((p) => [p.rows, p.outputs, p.execution]),
    [
      [512, 0, 'direct'],
      [512, 0, 'direct'],
      [512, 0, 'direct'],
      [512, 0, 'direct'],
      [1, 1, 'direct'],
      [1, 1, 'capture'],
      [1, 1, 'replay'],
    ],
  );
  assert.throws(
    () => traceLlamaCudaSequence(model, { ...input, activeBlocksPerSm: [1, 1, 1, 1, 2, 2] }),
    RangeError,
  );
  assert.throws(() => run(model, { ...request(8193), contextLength: 16384 }, vmm), RangeError);
});
