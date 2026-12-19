// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { cpuExecution, cpuExecutionProfile, type CpuDispatch } from '../../inference/llamaCpu';
import { repacksCpuMatrix } from '../../inference/llamaCpuKernel';
import { planCpuLlama } from '../../inference/llamaLayers';
import { classifyRigPlacement, simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import {
  MODEL_PRESETS,
  applyCalculatorPatch,
  buildContextCliffSeries,
  calculateVramBreakdown,
  computeInferenceWeightBuckets,
  readCalculatorSetup,
  serializeStateToQuery,
} from '../llmVramEngine';

const llama = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const qwen = MODEL_PRESETS.find((m) => m.id === 'qwen-2.5-72b')!;
const weights = computeInferenceWeightBuckets(llama, 'q4_k_m');
const prefix = cpuExecutionProfile(llama, weights, 'fp16', 1)!;
const plain: CpuDispatch = { batchThreads: 8, decodeThreads: 4, kernel: 'plain', blas: false };
const tiled = { ...plain, kernel: 'avx-tiled' } as const;

test('CPU execution reuses a split maximum, with distinct prompt and generation threads', () => {
  const fp16 = cpuExecutionProfile(llama, computeInferenceWeightBuckets(llama, 'fp16'), 'fp16', 2)!;
  const q8 = cpuExecutionProfile(llama, computeInferenceWeightBuckets(llama, 'q8_0'), 'fp16', 3)!;
  assert.equal(cpuExecution(fp16, 512, plain)?.workerBytes, 1315328);
  assert.equal(cpuExecution(fp16, 1, plain)?.workerBytes, 657664);
  assert.equal(cpuExecution(q8, 512, plain)?.workerBytes, 7799296);
  assert.equal(cpuExecution(prefix, 512)?.workerBytes, 8372288);
  assert.equal(cpuExecution(prefix, 512, plain)?.workerBytes, 8372736);
  assert.equal(cpuExecution(prefix, 512, tiled)?.workerBytes, 12567104);
  assert.equal(cpuExecution(prefix, 1, { ...tiled, decodeThreads: 8 })?.workerBytes, 4211264);
  assert.equal(
    cpuExecution(prefix, 512, { ...plain, decodeThreads: 64 })?.workerBytes,
    64 * 164416,
  );
  assert.equal(cpuExecution(prefix, 0), null);
  assert.equal(cpuExecution(prefix, 513), null);
  assert.equal(cpuExecution(prefix, 512, { ...plain, batchThreads: 0 }), null);
  assert.equal(cpuExecution(prefix, 512, { ...plain, kernel: 'neon-repack' }), null);
  assert.equal(cpuExecutionProfile(llama, weights, 'q8', 0), null);
  assert.equal(cpuExecutionProfile({ ...llama, llamaGraph: undefined }, weights, 'q8', 1), null);
});

test('BLAS workspace coexists with CPU tails below the 32-row threshold', () => {
  const dispatch = { ...tiled, blas: true };
  const before = cpuExecution(prefix, 31, dispatch)!;
  const at = cpuExecution(prefix, 32, dispatch)!;
  assert.equal(before.blasBytes, 0);
  assert.equal(at.blasBytes, 234881024);
  assert.equal(at.workerBytes, 64 * Math.ceil((31 * 16352) / 64) + 64 + 8 * (524288 + 64));
  assert.equal(at.workerBytes, before.workerBytes);
  assert.deepEqual(cpuExecution(prefix, 512, dispatch), at);
  const p = planCpuLlama(llama, weights, 'fp16', 75000, 14.5, dispatch)!;
  assert.equal(
    p.host.workspaceBytes,
    2 ** 28 + p.workspace.host.graphReservationBytes! + at.executionBytes + 4 * (2 * 128256 + 2048),
  );
  assert.ok(p.maxContext < 77312);
  assert.equal(
    planCpuLlama(llama, weights, 'fp16', 75000, 14.5, { ...plain, kernel: 'avx2-repack' }),
    null,
  );
});

test('mixed BF16 key projection can be smaller on BLAS even with the retained CPU worker', () => {
  const profile = {
    ...prefix,
    source: 'directory' as const,
    attentionPerThread: 98560,
    matrices: [
      { type: 30, input: 512, output: 64, gathered: false },
      { type: 0, input: 512, output: 1536, gathered: false },
    ],
  };
  const one = { ...plain, batchThreads: 1, decodeThreads: 1 };
  assert.equal(cpuExecution(profile, 512, one)?.executionBytes, 524352);
  assert.equal(cpuExecution(profile, 512, { ...one, blas: true })?.executionBytes, 229696);
  const lower = cpuExecution(profile, 512)!;
  assert.equal(lower.blasBytes, 131072);
  assert.equal(lower.workerBytes, 98624);
  assert.equal(lower.executionBytes, 229696);
});

test('Lab-only IQ recipes include matrix conversion for CPU layers', () => {
  for (const id of ['iq3_xxs', 'iq4_xs'] as const) {
    const profile = cpuExecutionProfile(llama, computeInferenceWeightBuckets(llama, id), 'fp16', 1)!;
    assert.equal(cpuExecution(profile, 512)?.workerBytes, 8372288);
    assert.equal(cpuExecution(profile, 512, tiled)?.workerBytes, 12567104);
  }
});

test('Qwen2.5 72B mixed down projections follow the quantizer before width fallback', () => {
  for (const [quant, layers, size] of [
    ['q3_k_m', 1, 36],
    ['q4_k_m', 80, 34],
    ['q5_k_m', 10, 34],
    ['q5_k_m', 11, 36],
    ['q6_k', 80, 34],
    ['iq3_xxs', 80, 34],
    ['iq4_xs', 1, 36],
  ] as const) {
    const p = cpuExecutionProfile(qwen, computeInferenceWeightBuckets(qwen, quant), 'q4', layers)!;
    assert.equal(cpuExecution(p, 512)?.workerBytes, (512 * 29568 * size) / 32 + 64);
  }
});

const rig: RigSpec = {
  gpus: [],
  hostRamGB: 16,
  cpuFamilyId: 'ryzen_7000_9000',
  osEnv: 'linux_headless',
  storageTier: 'nvme4',
};
const cfg = {
  engineId: 'llamacpp',
  quantId: 'q4_k_m',
  kvPrecisionId: 'fp16',
  batchSize: 1,
  speculativeMode: 'off',
  offloadMode: 'cpu_only',
} as const;
test('CPU-only fit and command survive a Lab transfer, reload and the next KV page', () => {
  for (const contextLength of [75000, 77312, 77313]) {
    const sim = simulateRigRun(rig, llama, { ...cfg, contextLength });
    const link = buildRigCalculatorLink(sim, rig, llama.id);
    const setup = readCalculatorSetup(new URL(link.url!, 'https://seeingml.com').search);
    assert.deepEqual(setup.unavailable, []);
    const state = readCalculatorSetup(serializeStateToQuery(setup.state)).state;
    const x = calculateVramBreakdown(state);
    assert.deepEqual(x.hostMemory, sim.hostMemory);
    assert.equal(x.status, contextLength === 77313 ? 'oom' : 'tight');
    assert.equal(sim.status, x.status);
    assert.equal(x.maxSafeContextTokens, 77312);
    assert.equal(sim.maxSafeContextTokens, 77312);
    assert.equal(x.runCommand, sim.runCommand);
    assert.match(x.runCommand, /-ngl 0 .*--fit off -b 2048 -ub 512 --device none/);
    if (contextLength === 75000) assert.equal(x.hostMemory?.requiredBytes, 15248831172 + 4 * (128256 + 2048));
    const chart = buildContextCliffSeries(state, x);
    assert.equal(chart.activeCliffTokens, 77312);
    assert.equal(chart.gqaCliffTokens, chart.activeCliffTokens);
    for (const point of chart.points) {
      const detail = calculateVramBreakdown({ ...state, contextLength: point.contextTokens });
      assert.equal(
        point.activeTotalGB,
        Math.round((100 * detail.hostMemory!.requiredBytes) / 2 ** 30) / 100,
      );
      assert.equal(point.gqaTotalGB, point.activeTotalGB);
    }
    if (contextLength === 77313) {
      assert.ok(x.smartFixes.some((f) => f.patch.contextLength === 77312));
      for (const fix of x.smartFixes) {
        assert.doesNotMatch(fix.detail, /multiple GPUs/);
        assert.notEqual(
          calculateVramBreakdown(applyCalculatorPatch(state, fix.patch)).status,
          'oom',
        );
      }
    }
  }
});

test('a CPU preset uses its own memory pool even when the host field is stale', () => {
  const machine = { ...rig, gpus: [{ gpuId: 'n150-mini-16' }], hostRamGB: 64 };
  const sim = simulateRigRun(machine, llama, { ...cfg, contextLength: 48000 });
  assert.match(classifyRigPlacement(sim).shortSummary, /\/ 14.1 GB/);
  const link = buildRigCalculatorLink(sim, machine, llama.id);
  const state = readCalculatorSetup(new URL(link.url!, 'https://seeingml.com').search).state;
  assert.equal(state.hostRamGB, 16);
  const x = calculateVramBreakdown(state);
  assert.equal(x.hostMemory?.usableBytes, Math.floor(14.08 * 2 ** 30));
  assert.match(x.verdict, /14.08 GiB/);
  const small = { ...rig, hostRamGB: 8 };
  assert.equal(
    buildRigCalculatorLink(
      simulateRigRun(small, llama, { ...cfg, contextLength: 256 }),
      small,
      llama.id,
    ).url,
    null,
  );
});

test('CPU repack eligibility follows the selected binary and output divisibility', () => {
  for (const [kernel, type, output, expected] of [
    ['avx2-repack', 10, 8, false],
    ['avx512-repack', 10, 8, true],
    ['avx512-repack', 10, 4, false],
    ['avx2-repack', 12, 8, true],
    ['avx2-repack', 8, 8, false],
    ['neon-basic', 8, 4, true],
    ['neon-basic', 12, 8, false],
    ['neon-i8mm', 12, 8, true],
    ['neon-i8mm', 20, 4, false],
    ['neon-repack', 20, 4, true],
    ['neon-repack', 20, 5, false],
    ['neon-repack', 13, 4, false],
    ['neon-repack', 14, 8, true],
  ] as const) {
    assert.equal(
      repacksCpuMatrix(type, output, kernel),
      expected,
      [kernel, type, output].join('/'),
    );
  }
});

test('x86 tiled work can survive disabled repacking and vanishes for a packed matrix', () => {
  const profile = {
    ...prefix,
    source: 'directory' as const,
    matrices: [{ type: 10, input: 256, output: 8, gathered: false }],
    tiedOutput: 10,
    tiedBytes: 84 * 8,
    vocab: 8,
  };
  const avx2 = { ...plain, batchThreads: 3, decodeThreads: 3, kernel: 'avx2-repack' } as const;
  const packed = cpuExecution(profile, 1, { ...avx2, kernel: 'avx512-repack' })!;
  assert.equal(packed.matrixBytes, 292);
  assert.equal(packed.extraWeightBytes, 672);
  const unpacked = cpuExecution(profile, 1, avx2)!;
  assert.equal(unpacked.workerBytes, 1573440);
  assert.equal(unpacked.extraWeightBytes, 0);
  assert.equal(cpuExecution(profile, 1, { ...avx2, tiled: false })?.matrixBytes, 320);
  const q4 = { ...profile, matrices: [{ ...profile.matrices[0], type: 12 }], tiedOutput: null };
  assert.equal(cpuExecution(q4, 1, { ...avx2, kernel: 'avx-tiled' })?.workerBytes, 1573440);
  assert.equal(cpuExecution(q4, 1, avx2)?.matrixBytes, 292);
  assert.equal(cpuExecution(q4, 1, { ...plain, tiled: false }), null);
  assert.equal(cpuExecution(q4, 1, null as unknown as CpuDispatch), null);
});
