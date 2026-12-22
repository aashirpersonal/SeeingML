// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculateVramBreakdown,
  buildContextCliffSeries,
  readCalculatorSetup,
  type CalculatorState,
} from '../llmVramEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';

const GiB = 2 ** 30;
const llama = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const input = 128256 * 4096 * 2;
const repeating = 16_060_000_000 - 2 * input;
const kv = 2 * 32 * 8 * 128 * 2;
const gpuId = 'rtx-4080-16';
const rig: RigSpec = {
  gpus: [{ gpuId }],
  hostRamGB: 64,
  cpuFamilyId: 'ryzen_7000_9000',
  osEnv: 'linux_headless',
  storageTier: 'nvme4',
};
const config = {
  engineId: 'llamacpp',
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
  batchSize: 1,
  speculativeMode: 'off',
} as const;
const state: CalculatorState = {
  ...DEFAULT_CALCULATOR_STATE,
  gpuId,
  modelId: llama.id,
  gpuReserveGiB: 0.2,
  hostRamGB: 64,
  hostReserveGiB: 1.5,
};
function calc(contextLength: number, patch: Partial<CalculatorState> = {}) {
  return calculateVramBreakdown({ ...state, contextLength, ...patch });
}
function run(
  contextLength: number,
  offloadMode: 'auto' | 'vram_only' | 'layer_offload' = 'vram_only',
) {
  return simulateRigRun(rig, llama, { ...config, offloadMode, contextLength });
}
test('one-card full offload keeps the input matrix on CPU and rounds only the KV context', () => {
  for (const n of [511, 512, 513, 8191, 8192, 8193, 8960, 8961]) {
    const result = calc(n);
    const lab = run(n);
    const scratch = Math.round(0.706 * GiB + Math.min(n, 512) * 4096 * 8 * 0.32);
    const positions = Math.ceil(n / 256) * 256;
    const memory = result.residentMemory!;
    assert.equal(memory.allocations.weightsBytes, 16_060_000_000 - input);
    assert.equal(result.hostMemory?.weightsBytes, input);
    assert.equal(memory.allocations.cacheBytes, positions * kv);
    assert.equal(memory.allocations.workspaceBytes, scratch);
    assert.equal(result.maxSafeContextTokens, 8960);
    assert.equal(result.status, n > 8960 ? 'oom' : 'tight');
    assert.deepEqual(memory, lab.residentMemory);
    assert.deepEqual(result.hostMemory, lab.hostMemory);
    assert.equal(lab.maxSafeContextTokens, result.maxSafeContextTokens);
    assert.equal(result.runCommand, lab.runCommand);
    assert.match(result.runCommand, /--fit off/);
    assert.match(result.runCommand, /llama-cli -m "path\/to\/llama-3\.1-8b-FP16\.gguf"/);
    assert.doesNotMatch(result.runCommand, /-hf /);
    assert.doesNotMatch(result.runCommand, /--tensor-split/);
  }
});

test('Auto chooses the fewest CPU blocks and preserves the output and KV split on replay', () => {
  for (const [n, blocks] of [
    [8193, 0],
    [8960, 0],
    [8961, 1],
    [16384, 2],
  ]) {
    const sim = run(n, 'auto');
    assert.equal(sim.offloadLayersUsed, blocks);
    assert.equal(sim.resolvedOffloadMode, blocks ? 'layer_offload' : 'vram_only');
    assert.notEqual(sim.status, 'oom');
    assert.match(sim.runCommand, new RegExp('-ngl ' + (blocks ? 33 - blocks : 999) + ' '));
    const positions = Math.ceil(n / 256) * 256;
    const memory = sim.residentMemory!;
    assert.equal(memory.allocations.weightsBytes, input + ((32 - blocks) * repeating) / 32);
    assert.equal(memory.allocations.cacheBytes, ((32 - blocks) * positions * kv) / 32);
    assert.equal(sim.hostMemory?.weightsBytes, input + (blocks * repeating) / 32);
    assert.equal(sim.hostMemory?.cacheBytes, (blocks * positions * kv) / 32);
    assert.equal(sim.ramStreamedKvGB, 0);
    const link = buildRigCalculatorLink(sim, rig, llama.id);
    assert.ok(link.url, link.differences.join(' '));
    const setup = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
    assert.deepEqual(setup.unavailable, []);
    const replay = calculateVramBreakdown(setup.state);
    assert.deepEqual(replay.residentMemory, memory);
    assert.deepEqual(replay.hostMemory, sim.hostMemory);
    assert.equal(replay.runCommand, sim.runCommand);
    assert.equal(replay.maxSafeContextTokens, sim.maxSafeContextTokens);
  }
});

test('before the physical batch limit, scratch can set a cutoff within a KV page', () => {
  const gpuReserveGiB = 1341879986 / GiB;
  const exact = calc(333, { gpuReserveGiB });
  const over = calc(334, { gpuReserveGiB });
  assert.equal(exact.residentMemory?.marginBytes, 0);
  assert.equal(exact.status, 'tight');
  assert.equal(exact.maxSafeContextTokens, 333);
  assert.equal(over.residentMemory?.marginBytes, -10486);
  assert.equal(over.status, 'oom');
  assert.equal(over.maxSafeContextTokens, 333);
});

test('tied token weights require a host copy without subtracting the GPU output', () => {
  const result = calc(8192, { modelId: 'llama-3.2-3b', gpuId: 'rtx-4060-8' });
  assert.equal(result.residentMemory?.allocations.weightsBytes, 6_420_000_000);
  assert.equal(result.hostMemory?.weightsBytes, 788_004_864);
  assert.equal(result.maxSafeContextTokens, 10496);
});

test('quantized KV includes one rotation pair per block and a separate host table', () => {
  for (const [kvPrecisionId, bytes] of [
    ['q8', 34],
    ['q4', 18],
  ] as const) {
    const result = calc(8193, { kvPrecisionId, offloadLayers: 1 });
    const fixed = (128 * 128 + 64 * 64) * 4;
    const perBlock = (8448 * 2 * 8 * 128 * bytes) / 32 + fixed;
    assert.equal(result.residentMemory?.allocations.cacheBytes, 31 * perBlock);
    assert.equal(result.hostMemory?.cacheBytes, perBlock + fixed);
    assert.equal(
      result.kvPer1kTokensGB,
      Math.round(((1024 * 2 * 32 * 8 * 128 * bytes) / 32 / GiB) * 1000) / 1000,
    );
  }
});

test('a fixed layer split checks host cache at every candidate context', () => {
  const layers = 8;
  // Host graph, aligned selector, output and one FP16 attention worker.
  const worker = 4 * (257 * 128 + 8192) + 64;
  const workspace = 512 * (2 * 8192 + 36 + 4 * (5 * 4096 + 3 * 14336)) + 32 + 4 * (128256 * 2 + 2048);
  const available = input + (layers * repeating) / 32 + (layers * 8192 * kv) / 32 + workspace + worker;
  const patch = {
    offloadLayers: layers,
    hostRamGB: 16,
    hostReserveGiB: 16 - available / GiB,
    gpuId: 'rtx-4090-24',
  };
  const exact = calc(8192, patch);
  const over = calc(8193, patch);
  assert.equal(exact.hostMemory?.marginBytes, 0);
  assert.equal(exact.status, 'tight');
  assert.equal(over.status, 'oom');
  assert.equal(over.hostMemory?.marginBytes, -8_388_608 - 256 * 512 * 2);
  assert.equal(over.maxSafeContextTokens, 8192);
  assert.equal(
    buildContextCliffSeries({ ...state, ...patch, contextLength: 8193 }, over).activeCliffTokens,
    8192,
  );
});

test('a partial one-card transfer preserves both the CUDA profile and host reserves', () => {
  for (const hostRamGB of [16, 8]) {
    const card = { ...rig, gpus: [{ gpuId: 'rtx-4060-8' }], hostRamGB };
    const sim = simulateRigRun(card, llama, {
      ...config,
      contextLength: 53760,
      offloadMode: 'auto',
    });
    assert.equal(sim.status, 'oom');
    const link = buildRigCalculatorLink(sim, card, llama.id);
    if (hostRamGB === 8) {
      assert.equal(link.url, null);
      assert.match(link.differences.join(' '), /host RAM/);
      continue;
    }
    assert.ok(link.url);
    const restored = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
    assert.deepEqual(restored.unavailable, []);
    const next = calculateVramBreakdown(restored.state);
    assert.equal(next.status, 'oom');
    assert.deepEqual(next.hostMemory, sim.hostMemory);
    // The fixed 23 CPU blocks consume cache plus a host mask on each new page.
    const fixed = input + (23 * repeating) / 32 + 512 * (36 + 4 * (5 * 4096 + 3 * 14336)) + 32 + 4 * (128256 * 2 + 2048) + 164416;
    const limit = 256 * Math.floor((14.5 * GiB - fixed) / (256 * ((23 * kv) / 32 + 1024)));
    assert.equal(limit, 45568);
    assert.equal(next.maxSafeContextTokens, limit);
  }
});

test('a stale expert preference cannot suppress dense layer placement or produce a runnable expert command', () => {
  const setup = readCalculatorSetup(
    '?v=1&model=llama-3.1-8b&quant=fp16&ctx=8192&gpu=rtx-4060-8&offload=20&lmc=1&hram=16',
  );
  const result = calculateVramBreakdown(setup.state);
  assert.match(result.runCommand, /-ngl 13 /);
  assert.equal(result.singleLlama?.hostLayers, 20);
  for (const offloadMode of ['moe_cache', 'moe_cpu_offload'] as const) {
    const sim = simulateRigRun(rig, llama, { ...config, contextLength: 8192, offloadMode });
    assert.equal(sim.engineCompatible, false);
    assert.match(sim.runCommand, /^# /);
  }
});

test('fixes use runnable precisions and price exactly the CPU blocks named in the CLI', () => {
  const base = { ...state, gpuId: 'rtx-4090-24', contextLength: 81920 };
  const overflow = calculateVramBreakdown(base);
  assert.equal(overflow.status, 'oom');
  for (const id of ['quant-q8_0', 'kv-q8', 'offload-2']) {
    const fix = overflow.smartFixes.find((f) => f.id === id);
    assert.ok(fix, id);
    const next = calculateVramBreakdown({ ...base, ...fix.patch });
    assert.equal(next.unsupportedReason, null);
    assert.notEqual(next.status, 'oom');
    if (id.startsWith('offload')) {
      assert.match(fix.detail, /-ngl 31/);
      assert.match(next.runCommand, /-ngl 31 /);
    }
  }
});

test('a host-only OOM offers a rechecked redistribution with the same card and model', () => {
  const base = {
    ...state,
    gpuId: 'rtx-4060-8',
    hostRamGB: 16,
    hostReserveGiB: undefined,
    offloadLayers: 31,
    contextLength: 32768,
  };
  const bad = calculateVramBreakdown(base);
  assert.equal(bad.status, 'oom');
  assert.equal(bad.hostMemory?.status, 'oom');
  assert.equal(bad.overflowGB, 0);
  const action = bad.smartFixes.find((x) => x.patch.offloadLayers !== undefined);
  assert.ok(action);
  const corrected = calculateVramBreakdown({ ...base, ...action.patch });
  assert.equal(corrected.unsupportedReason, null);
  assert.notEqual(corrected.status, 'oom');
  assert.ok(corrected.hostMemory!.marginBytes! >= 0);
  assert.ok(corrected.residentMemory!.marginBytes >= 0);
});

test('a transfer cannot silently replace a fitting IQ4_XS with Q4_K_M', () => {
  const small = { ...rig, gpus: [{ gpuId: 'rtx-4060-8' }] };
  const sim = simulateRigRun(small, llama, {
    ...config,
    quantId: 'iq4_xs',
    contextLength: 24576,
    offloadMode: 'vram_only',
  });
  assert.equal(sim.status, 'tight');
  assert.equal(buildRigCalculatorLink(sim, small, llama.id).url, null);
});

test('fully moving a tied model to the host removes its extra output copy and GPU allocations', () => {
  const result = calc(8193, { modelId: 'llama-3.2-3b', offloadLayers: 28 });
  assert.equal(result.residentMemory?.requiredBytes, 0);
  assert.equal(result.hostMemory?.weightsBytes, 6420000000);
  assert.equal(result.hostMemory?.cacheBytes, 28 * 2 * 8 * 128 * 2 * 8448);
  assert.ok(result.hostMemory!.workspaceBytes > 0);
  assert.equal(result.estimatedTokPerSec, null);
  assert.match(result.runCommand, /-ngl 0 /);
});

test('Q4 cache requires complete blocks of 32 values in each head', () => {
  const invalid = simulateRigRun(
    rig,
    { ...llama, headDim: 80 },
    { ...config, kvPrecisionId: 'q4', contextLength: 4096 },
  );
  assert.equal(invalid.engineCompatible, false);
  assert.match(invalid.unsupportedReason ?? '', /32/);
  const valid = simulateRigRun(
    rig,
    { ...llama, headDim: 96 },
    { ...config, kvPrecisionId: 'q4', contextLength: 4096 },
  );
  assert.equal(valid.engineCompatible, true);
  assert.equal(valid.hostMemory?.cacheBytes, 0);
  // One 768-wide K and V per layer. Their 256-value tails occupy 144 bytes
  // each, rounded to a 256-byte increment on CUDA.
  const stored = 4096 * 2 * 8 * 96 * 18;
  assert.equal(valid.residentMemory?.allocations.cacheBytes, stored + 32 * 2 * 256);
});

test('Auto with no GPU blocks reports CPU placement, preserves RAM and never invents SSD spill', () => {
  for (const hostRamGB of [16, 24, 64]) {
    const tiny = { ...rig, hostRamGB, gpus: [{ gpuId, customVramGB: 2 }] };
    const sim = simulateRigRun(tiny, llama, {
      ...config,
      offloadMode: 'auto',
      contextLength: 8192,
    });
    const hostBytes =
      16_060_000_000 + 8192 * kv + Math.round(0.506 * GiB + 512 * 4096 * 8 * 0.32) + 4 * (128256 * 2 + 2048);
    assert.equal(sim.status, hostRamGB === 16 ? 'oom' : 'fit');
    assert.equal(sim.resolvedOffloadMode, 'cpu_only');
    assert.equal(sim.parallelismMode, 'cpu_only');
    assert.deepEqual(sim.usedSlotIndices, []);
    assert.equal(sim.offloadLayersUsed, llama.layers);
    assert.equal(sim.totalVramUsedGB, 0);
    assert.equal(sim.hostMemory?.requiredBytes, hostBytes);
    assert.equal(sim.nvmeExpertSpillGB, 0);
    assert.match(sim.runCommand, /-ngl 0 --split-mode none --fit off -b 2048 -ub 512 /);
    const link = buildRigCalculatorLink(sim, tiny, llama.id);
    const setup = readCalculatorSetup(new URL(link.url!, 'https://seeingml.com').search);
    const result = calculateVramBreakdown(setup.state);
    assert.equal(setup.state.hostRamGB, hostRamGB);
    assert.equal(result.runCommand, sim.runCommand);
    assert.equal(result.status, sim.status);
    assert.equal(result.hostMemory?.requiredBytes, hostBytes);
    assert.equal(result.maxSafeContextTokens, sim.maxSafeContextTokens);
    if (hostRamGB === 16) {
      assert.equal(result.maxSafeContextTokens, 0);
      assert.doesNotMatch(result.verdict, /reduce context/i);
    }
  }
});

test('the CPU-only fix requires a known, sufficient host budget', () => {
  for (const hostRamGB of [0, 16, 64]) {
    const base = {
      ...state,
      gpuId: 'custom',
      contextLength: 8192,
      hostRamGB,
      customGpu: { ...state.customGpu, vramGB: 2, bandwidthGBs: 288 },
    };
    const result = calculateVramBreakdown(base);
    assert.equal(result.status, 'oom');
    const fix = result.smartFixes.find((f) => f.id === 'cpu-only');
    assert.equal(Boolean(fix), hostRamGB === 64);
    if (fix) {
      const next = calculateVramBreakdown({ ...base, ...fix.patch });
      assert.equal(next.status, 'fit');
      assert.match(next.runCommand, /-ngl 0 /);
      assert.equal(next.totalVramGB, 0);
    }
    for (const action of result.smartFixes) {
      assert.doesNotMatch(action.detail, /tensor-parallel/i);
    }
  }
});

test('a dual-GPU board cannot supply one contiguous VRAM pool or a no-split launch', () => {
  const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.3-70b')!;
  const gpuId = 'arc-pro-b60-dual-48';
  const request = {
    ...config,
    contextLength: 8192,
    quantId: 'q4_k_m',
    offloadMode: 'vram_only',
    forceAllGpus: true,
  } as const;
  const board = { ...rig, gpus: [{ gpuId }] };
  const lab = simulateRigRun(board, model, request);
  const calcBoard = calc(8192, { gpuId, modelId: model.id, quantId: 'q4_k_m' });
  for (const result of [lab, calcBoard]) {
    assert.match(result.unsupportedReason ?? '', /2 separate GPUs.*24 GB/);
    assert.equal(result.singleLlama, null);
    assert.doesNotMatch(result.runCommand, /llama-cli/);
    assert.equal(result.maxSafeContextTokens, 0);
  }
  assert.equal(calcBoard.verdict, calcBoard.unsupportedReason);
  assert.equal(lab.engineCompatible, false);
  assert.equal(buildRigCalculatorLink(lab, board, model.id).url, null);
  const paired = { ...rig, gpus: [{ gpuId: 'arc-pro-b60-24' }, { gpuId: 'arc-pro-b60-24' }] };
  const split = simulateRigRun(paired, model, request);
  assert.equal(split.engineCompatible, true);
  assert.equal(split.devicePlan?.devices.length, 2);
  assert.equal(split.devicePlan?.devices[0].memory.budget.physicalBytes, 24 * GiB);
  assert.equal(split.devicePlan?.devices[1].memory.budget.physicalBytes, 24 * GiB);
  assert.equal(split.maxSafeContextTokens, 19712);
  assert.match(split.runCommand, /--split-mode layer --fit off --tensor-split 41,40/);
  const overflow = simulateRigRun(paired, model, { ...request, contextLength: 19713 });
  assert.equal(overflow.status, 'oom');
  assert.equal(overflow.devicePlan?.marginBytes, -41_573_127);
});

test('the legacy B200 link resolves to the stated HGX budget and rejects a 186.73 GiB load', () => {
  const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-405b')!;
  const gpuId = 'b200-192';
  const request = {
    ...config,
    contextLength: 4096,
    quantId: 'q3_k_m',
    offloadMode: 'vram_only',
  } as const;
  const server: RigSpec = {
    ...rig,
    cpuFamilyId: 'amd_epyc_server',
    hostRamGB: 256,
    gpus: [{ gpuId }],
  };
  const lab = simulateRigRun(server, model, request);
  const link = buildRigCalculatorLink(lab, server, model.id);
  assert.match(link.url!, /gpu=b200-192/);
  const parsed = readCalculatorSetup(new URL(link.url!, 'https://seeingml.com').search);
  assert.deepEqual(parsed.unavailable, []);
  const calculator = calculateVramBreakdown(parsed.state);
  assert.match(calculator.resolvedGpu.name, /HGX B200.*180 GB/);
  for (const run of [lab, calculator]) {
    assert.equal(run.residentMemory?.budget.physicalBytes, 180 * GiB);
    assert.equal(run.status, 'oom');
    assert.equal(run.maxSafeContextTokens, 0);
  }
  assert.equal(calculator.totalVramGB, 186.73);
  assert.deepEqual(calculator.residentMemory, lab.residentMemory);
});

test('a generic device link cannot silently shed backend-specific KV padding', () => {
  const model = MODEL_PRESETS.find((m) => m.id === 'phi-4-14b')!;
  const modified = { ...rig, gpus: [{ gpuId: 'rtx-4090-24', customBandwidthGBs: 700 }] };
  const sim = simulateRigRun(modified, model, {
    ...config,
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 8192,
    offloadMode: 'vram_only',
  });
  assert.ok(sim.singleLlama?.gpuLayers);
  const link = buildRigCalculatorLink(sim, modified, model.id);
  assert.equal(link.url, null);
  assert.match(link.differences.join(' '), /padding/);
});

test('the last Q4 page, automatic CPU prefix and forced CPU use the same plan after sharing', () => {
  const card = 'rtx-4060-8';
  const machine = { ...rig, gpus: [{ gpuId: card }] };
  const workload = { ...config, quantId: 'q4_k_m', kvPrecisionId: 'q4' } as const;
  for (const contextLength of [78080, 78081]) {
    const full = calc(contextLength, { ...workload, gpuId: card });
    assert.equal(full.maxSafeContextTokens, 78080);
    assert.equal(full.residentMemory?.marginBytes, contextLength === 78080 ? 2833325 : -7914579);
    for (const offloadMode of ['vram_only', 'auto', 'layer_offload', 'cpu_only'] as const) {
      const sim = simulateRigRun(machine, llama, { ...workload, contextLength, offloadMode });
      const blocks = offloadMode === 'cpu_only' ? 32
        : offloadMode === 'vram_only' || contextLength === 78080 ? 0 : 1;
      assert.equal(sim.offloadLayersUsed, blocks);
      assert.equal(sim.status === 'oom', blocks === 0 && contextLength === 78081);
      const nextPage = contextLength === 78081;
      const expectedHost = blocks === 32 ? (nextPage ? 8307864260 : 8298427076)
        : blocks === 1 ? 751888715 + 8372288 : nextPage ? 432869203 : 432607059;
      assert.equal(sim.hostMemory?.requiredBytes, expectedHost + 4 * (128256 + 2048));
      const args = sim.runCommand.split('\n').at(-1)!.split(' ');
      assert.equal(args[args.indexOf('-ngl') + 1], blocks === 0 ? '999' : blocks === 1 ? '32' : '0');
      assert.equal(args.filter(x => x === '--no-op-offload').length, blocks === 32 ? 0 : 1);
      assert.equal(args.filter(x => x === '--device').length, 1);
      assert.equal(args[args.indexOf('--device') + 1], blocks === 32 ? 'none' : 'CUDA0');
      if (blocks === 32) {
        assert.equal(sim.totalVramUsedGB, 0);
        assert.deepEqual(sim.usedSlotIndices, []);
      }
      const link = buildRigCalculatorLink(sim, machine, llama.id);
      assert.ok(link.url, link.differences.join(' '));
      const setup = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
      assert.deepEqual(setup.unavailable, []);
      const replay = calculateVramBreakdown(setup.state);
      assert.deepEqual(replay.singleLlama, sim.singleLlama);
      assert.equal(replay.runCommand, sim.runCommand);
    }
  }
});
