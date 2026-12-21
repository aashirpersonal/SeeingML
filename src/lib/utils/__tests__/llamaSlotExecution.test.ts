// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { llamaContext } from '../../inference/llamaContext';
import { replayCudaPool } from '../../inference/llamaCudaPool';
import {
  replayLlamaCudaSlots as replay,
  type LlamaSlotExecutionRequest,
} from '../../inference/llamaCudaSlots';
import { llamaSlotBatches, type LlamaSlotCall } from '../../inference/llamaSlotBatches';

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
      blocks: Array.from({ length: 32 }, () => [12, 12, 14, 12, 12, 12, 14]),
      output: 14,
    },
  },
} as const;
function call(ids: number[], outputs: number[] = [], remove: number[] = []): LlamaSlotCall {
  return { tokens: ids.map((slot, i) => ({ slot, output: outputs.includes(i) })), remove };
}
const legacy = { mode: 'legacy' } as const;
const vmm = { mode: 'vmm', granularityBytes: 2097152 } as const;
const req: LlamaSlotExecutionRequest = {
  device: { cc: 89, compiled: 89, smCount: 128, sharedMemoryBytes: 101376 },
  context: {
    frontend: 'server',
    parallel: 2,
    unified: true,
    batch: 1024,
    microbatch: 2,
    context: 4096,
    fit: 'off',
  },
  calls: [],
  indexed: true,
  precision: 'q4',
  quantPair: true,
  warmup: { bos: true, eos: true },
  activeBlocksPerSm: () => 2,
  graphs: 'stable-bindings',
};
const mode = { indexed: true, valueWidth: 1024 };
const ctx = llamaContext({ ...req.context, trainingContext: model.maxContext })!;

test('slot allocator controls retain impossible occupancy as an explicit counterfactual', () => {
  // Indexed two-token attention uses the narrow D128 MMA tile on SM89.
  const control = replay(model, req, legacy);
  const valid = replay(model, { ...req, activeBlocksPerSm: () => 1 }, legacy);
  assert.equal(control.counterfactual, true);
  assert.equal(valid.counterfactual, false);
  assert.equal(control.status, 'ok');
  assert.equal(control.pool.retainedBytes, valid.pool.retainedBytes);
  assert.equal(replay(model, req, legacy, 1).counterfactual, false);
});

test('slot startup runs only slot zero, clears KV and keeps graph backing and the pool', () => {
  const result = replay(model, { ...req, calls: [call([1, 1], [1])] }, legacy);
  assert.equal(result.status, 'ok');
  assert.deepEqual(
    result.phases.map((p) => p.phase),
    ['reserve', 'reserve', 'reserve', 'warmup', 'probe', 'live'],
  );
  assert.deepEqual(
    result.phases.map((p) => p.graphBytes),
    [1206912, 1206912, 1206912, 1313408, 1313408, 1313408],
  );
  const [warm, probe, next] = result.phases.slice(3);
  assert.deepEqual(
    [warm, probe, next].map((x) => x.shape.ids),
    [[0], [0], [1]],
  );
  assert.deepEqual(
    [warm, probe, next].map((x) => x.execution),
    ['direct', 'capture', 'replay'],
  );
  assert.ok(probe.reused && next.reused && warm.poolBytes > 0);
  assert.equal(next.poolBytes, warm.poolBytes);
  assert.equal(next.eventCount, 0);
  assert.equal(result.peakBytes, next.graphBytes + next.poolBytes);
});

test('probe survives disabled warmup, fallback token and split startup follow physical batches', () => {
  const off = replay(model, { ...req, warmup: 'disabled' }, legacy);
  assert.equal(off.phases.length, 4);
  assert.equal(off.phases[3].phase, 'probe');
  assert.equal(off.phases[3].execution, 'direct');
  const { batches } = llamaSlotBatches(
    { ...ctx, microbatchTokens: 1 },
    mode,
    { bos: false, eos: false },
    [],
  );
  assert.deepEqual(
    batches.map((b) => b.startupTokens),
    [['zero'], ['zero', 'zero']],
  );
  assert.deepEqual(
    batches[1].batch.batches.map((b) => b.outputs),
    [[], [1]],
  );
});

test('whole-slot removal reuses holes, retains other owners and preserves selectors', () => {
  const result = llamaSlotBatches(ctx, mode, req.warmup, [
    call([0, 1, 0, 1], [2, 3]),
    call([0, 0], [1], [0]),
    call([1, 1], [0], [1]),
  ]);
  assert.equal(result.failedCall, null);
  const [, , a, b, c] = result.batches;
  assert.deepEqual(
    a.batch.batches.map((g) => g.outputs),
    [[], [2, 3]],
  );
  assert.deepEqual(b.batch.batches[0].placements[0].ranges, [
    [0, 1],
    [2, 3],
  ]);
  assert.deepEqual(c.batch.batches[0].placements[0].ranges, [
    [1, 2],
    [3, 4],
  ]);
  assert.deepEqual(result.state?.counts, [2, 2]);
  assert.deepEqual(result.state?.streams[0].occupied, [[0, 4]]);
});

test('rejected logical batch never launches its tentative groups', () => {
  const full = call(new Array(255).fill(0), [254]);
  const result = replay(
    model,
    {
      ...req,
      context: { ...req.context, context: 256, microbatch: 64 },
      calls: [full, call([1, 1], [1]), call([1])],
    },
    legacy,
  );
  assert.equal(result.status, 'no-slot');
  assert.equal(result.failedCall, 1);
  assert.equal(result.failedStep, null);
  assert.equal(result.phases.at(-1)?.call, 0);
});

test('returning to a zero-output graph compares bindings even when planned attention bytes change', () => {
  const testCase = {
    ...req,
    graphs: 'relocate-on-growth' as const,
    warmup: 'disabled' as const,
    context: { ...req.context, parallel: 4, context: 131072, batch: 256 },
    calls: [
      call(new Array(256).fill(0)),
      call([1, 1], [1]),
      call(new Array(6).fill(0), [], [0, 1]),
    ],
  };
  const result = replay(model, testCase, legacy);
  const [prior, other, back] = result.phases.slice(131);
  assert.equal(prior.execution, 'replay');
  assert.equal(other.replanned, true);
  assert.equal(prior.graphBytes, other.graphBytes);
  assert.equal(back.execution, 'replay');
  assert.equal(back.reused, false);
  assert.equal(back.eventCount, 0);
});

test('a changed layout can move intermediate pointers without increasing the retained graph', () => {
  const active = call([0, 1, 2, 3], [0, 1, 2, 3]);
  const result = replay(
    model,
    {
      ...req,
      indexed: false,
      context: { ...req.context, parallel: 4, unified: false, microbatch: 1, context: 8192 },
      calls: [active, call([0, 3, 0, 3, 0], [3, 4])],
    },
    legacy,
  );
  const [first, after] = [result.phases[3], result.phases[9]];
  assert.equal(first.graphBytes, after.graphBytes);
  assert.equal(first.shape.outputs, 0);
  assert.equal(after.shape.outputs, 0);
  assert.equal(after.execution, 'direct');
});

test('zero outputs skip the final FFN and head while attention and O still run', () => {
  const roles: string[] = [];
  replay(model, { ...req, calls: [call([1, 0])] }, legacy, undefined, (l) => {
    if (l.phase === 5 && (l.layer === 31 || l.layer === null)) roles.push(l.role);
  });
  assert.deepEqual(roles, ['attn_q', 'attn_v', 'attn_k', 'attention', 'attn_output']);
});

test('a late indexed conversion grows the graph with retained pool bytes still charged', () => {
  const prompt = call([...Array.from({ length: 256 }, (_, i) => i % 2), 0, 0], [255, 257]);
  const direct = { ...req, graphs: 'disabled' as const, calls: [prompt] };
  for (const [policy, retained] of [
    [legacy, 72704],
    [vmm, 2097152],
  ] as const) {
    const exact = 2361984 + retained;
    const short = replay(model, direct, policy, exact - 1);
    assert.equal(short.status, 'graph-oom');
    assert.equal(short.failedStep, 133);
    assert.equal(short.graphBytes, 0);
    assert.equal(short.pool.retainedBytes, retained);
    assert.equal(short.pool.flushes, 0);
    const hit = replay(model, direct, policy, exact);
    assert.equal(hit.status, 'ok');
    assert.equal(hit.peakBytes, exact);
    assert.equal(hit.phases.at(-1)?.shape.rows, 256);
    assert.equal(hit.phases.at(-1)?.shape.span, 512);
  }
});

test('execution stops on the first failed pool event, preserving the allocated graph', () => {
  const fail = replay(model, req, legacy, 1313408);
  assert.equal(fail.status, 'pool-oom');
  assert.equal(fail.failedStep, 3);
  assert.equal(fail.eventCount, 1);
  assert.equal(fail.graphBytes, 1313408);
  assert.equal(fail.pool.flushes, 1);
  assert.equal(fail.phases.length, 3);
});

test('changing pool limits cannot erase the retained allocation', () => {
  const allocation = { stream: 0, id: 'a', op: 'alloc', bytes: 128 } as const;
  const release = { stream: 0, id: 'a', op: 'free' } as const;
  let limit = 1024;
  assert.throws(
    () =>
      replayCudaPool(
        { mode: 'vmm', granularityBytes: 1024 },
        [allocation, release],
        () => limit,
        () => {
          limit--;
        },
      ),
    RangeError,
  );
  assert.throws(() => replayCudaPool(legacy, [allocation], () => NaN), RangeError);
});

test('reject inconsistent slot, output, gate and occupancy evidence', () => {
  for (const calls of [[call([2])], [call([0, 0], [0, 1])], [call([0], [], [-1])], [call([])]])
    assert.throws(() => replay(model, { ...req, calls }, legacy), RangeError);
  assert.throws(
    () =>
      replay(
        model,
        { ...req, context: { ...req.context, perSlotCap: 1 }, calls: [call([0, 0])] },
        legacy,
      ),
    RangeError,
  );
  assert.throws(
    () => replay(model, { ...req, context: { ...req.context, unified: false } }, legacy),
    RangeError,
  );
  assert.throws(
    () => replay(model, { ...req, activeBlocksPerSm: (_, i) => (i === 3 ? 1 : 2) }, legacy),
    RangeError,
  );
  assert.throws(
    () =>
      replay(
        {
          ...model,
          gguf: { ...model.gguf, prompt: { ...model.gguf.prompt, matchedGateLayers: 31 } },
        },
        req,
        legacy,
      ),
    RangeError,
  );
  assert.throws(() => replay(model, req, legacy, -1), RangeError);
});

test('do not trust stale aggregate gate metadata or let occupancy callbacks change dispatch', () => {
  const blocks = model.gguf.cpuMatrices.blocks.map(() => [12, 12, 14, 12, 6, 6, 14]);
  assert.throws(
    () =>
      replay(
        { ...model, gguf: { ...model.gguf, cpuMatrices: { blocks, output: 14 } } },
        req,
        legacy,
      ),
    RangeError,
  );
  const result = replay(
    model,
    {
      ...req,
      activeBlocksPerSm: (shape) => {
        Object.assign(shape, { outputs: 0 });
        shape.ids.splice(0);
        return 2;
      },
    },
    legacy,
  );
  const warm = result.phases[3];
  assert.equal(warm.shape.outputs, 1);
  assert.deepEqual(warm.shape.ids, [0]);
  assert.equal(warm.eventCount, replay(model, req, legacy).phases[3].eventCount);
});

test('a stale mode object cannot override the resolved context capacity', () => {
  const small = llamaContext({
    ...req.context,
    trainingContext: model.maxContext,
    context: 256,
    microbatch: 128,
  })!;
  const stale = { ...mode, ...ctx, flash: true };
  const out = llamaSlotBatches(small, stale, 'disabled', [
    call(new Array(200).fill(0)),
    call(new Array(200).fill(1)),
  ]);
  assert.equal(out.reserves[0].span, 256);
  assert.equal(out.failedCall, 1);
  assert.deepEqual(out.state.counts, [200, 0]);
});
