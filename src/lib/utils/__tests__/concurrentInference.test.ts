// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  buildContextCliffSeries,
  calculateVramBreakdown as calculate,
  readCalculatorSetup,
  serializeStateToQuery,
} from '../llmVramEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { simulateRigRun, type RigRunConfig, type RigSpec } from '../rigPhysicsEngine';

const llama = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const gpu = { gpuId: 'rtx-4090-24' };
const rig: RigSpec = {
  gpus: [gpu],
  hostRamGB: 64,
  cpuFamilyId: 'ryzen_7000_9000',
  osEnv: 'linux_headless',
  storageTier: 'nvme4',
};
const request = {
  engineId: 'llamacpp',
  quantId: 'q4_k_m',
  kvPrecisionId: 'fp16',
  contextLength: 8192,
  batchSize: 4,
  offloadMode: 'vram_only',
  forceAllGpus: true,
  speculativeMode: 'off',
} as const;

function transfer(machine: RigSpec, config: RigRunConfig) {
  const lab = simulateRigRun(machine, llama, config);
  assert.equal(lab.engineCompatible, true);
  assert.notEqual(lab.status, 'oom');
  const link = buildRigCalculatorLink(lab, machine, llama.id);
  assert.ok(link.url, link.differences.join(' '));
  const setup = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
  assert.deepEqual(setup.unavailable, []);
  const state = readCalculatorSetup(serializeStateToQuery(setup.state)).state;
  assert.equal(state.contextLength, config.contextLength);
  assert.equal(state.batchSize, config.batchSize);
  const calc = calculate(state);
  assert.equal(calc.status, lab.status);
  assert.equal(calc.maxSafeContextTokens, lab.maxSafeContextTokens);
  assert.deepEqual(calc.hostMemory, lab.hostMemory);
  assert.deepEqual(calc.residentMemory, lab.residentMemory);
  assert.deepEqual(calc.devicePlan, lab.devicePlan);
  assert.equal(calc.runCommand, lab.runCommand);
  return { state, calc, lab };
}

function server(command: string, users: number, perUser: number) {
  const line = command.split('\n').find((s) => s.includes('llama-server '));
  assert.ok(line, command);
  const args = line.split(/\s+/);
  const value = (flag: string) => {
    assert.equal(args.filter((token) => token === flag).length, 1, command);
    return args[args.indexOf(flag) + 1];
  };
  assert.equal(value('-np'), String(users));
  assert.equal(value('-c'), String(perUser * users));
  assert.equal(value('--kv-unified-per-slot'), String(perUser));
  assert.equal(value('--fit'), 'off');
  assert.equal(value('-b'), '2048');
  assert.equal(value('-ub'), '512');
  assert.equal(value('--cache-ram'), '0');
  assert.ok(args.includes('--no-cache-idle-slots'));
  assert.ok(args.includes('--no-kv-unified'));
  assert.ok(!args.includes('--kv-unified'));
}

test('four 8K users receive four 8K slots on a 4090 and retain a per-user context limit', () => {
  const { state, calc, lab } = transfer(rig, request);
  assert.equal(state.gpuReserveGiB, 0.2);
  assert.equal(state.hostReserveGiB, 1.5);
  assert.equal(calc.residentMemory?.allocations.cacheBytes, 4 * 2 ** 30);
  assert.equal(calc.kvPer1kTokensGB, 0.5);
  server(calc.runCommand, 4, 8192);
  const limit = lab.maxSafeContextTokens;
  assert.ok(limit >= 8192 && limit < llama.maxContext);
  for (const contextLength of [limit, limit + 1]) {
    const next = simulateRigRun(rig, llama, { ...request, contextLength });
    const check = calculate({ ...state, contextLength });
    assert.equal(next.status === 'oom', contextLength > limit);
    assert.equal(check.status, next.status);
    assert.equal(check.maxSafeContextTokens, limit);
    if (contextLength === limit) server(next.runCommand, 4, limit);
    else {
      assert.doesNotMatch(next.runCommand, /llama-server|llama-cli/);
      assert.doesNotMatch(check.runCommand, /llama-server|llama-cli/);
    }
  }
  const series = buildContextCliffSeries(state, calc);
  assert.equal(series.activeCliffTokens, limit);
  assert.equal(
    series.points.find((p) => p.contextTokens === 8192)?.activeTotalGB,
    calc.totalVramGB,
  );
  const shared = simulateRigRun(rig, llama, { ...request, prefixCacheShare: 0.75 });
  assert.deepEqual(shared.residentMemory, lab.residentMemory);
  assert.equal(shared.maxSafeContextTokens, limit);
  const one = transfer(rig, { ...request, batchSize: 1 });
  assert.match(one.calc.runCommand, /llama-cli .* -np 1 -c 8192 /);
  assert.equal(one.calc.residentMemory?.allocations.cacheBytes, 2 ** 30);
});

test('quantized independent streams pad every slot but store rotations once on each block', () => {
  const pair = { ...rig, gpus: [gpu, gpu] };
  for (const [batchSize, kvPrecisionId, bytesPerBlock] of [
    [2, 'q8', 34],
    [8, 'q4', 18],
  ] as const) {
    const { state, calc } = transfer(pair, {
      ...request,
      batchSize,
      kvPrecisionId,
      contextLength: 8193,
    });
    assert.deepEqual(state.gpuReservesGiB, [0.2, 0.15]);
    assert.equal(state.hostReserveGiB, 1.5);
    server(calc.runCommand, batchSize, 8193);
    assert.match(calc.runCommand, /--device CUDA0,CUDA1 /);
    const plan = calc.devicePlan;
    assert.equal(plan?.kind, 'layer');
    assert.equal(plan.allocatedTokensPerSequence, 8448);
    const rotation = 4 * (128 ** 2 + 64 ** 2);
    const perLayer = (8448 * batchSize * 2 * 8 * 128 * bytesPerBlock) / 32 + rotation;
    assert.equal(plan.host?.cacheBytes, rotation);
    assert.equal(plan.cacheBytes, 32 * perLayer);
    assert.equal(plan.devices.length, 2);
    for (const { layerCount, memory } of plan.devices) {
      assert.equal(memory.allocations.cacheBytes, layerCount * perLayer);
    }
  }
});

test('CPU server links preserve the host reserve and allocate separate short contexts', () => {
  const { state, calc } = transfer(
    { ...rig, gpus: [] },
    { ...request, offloadMode: 'cpu_only', batchSize: 2, contextLength: 257 },
  );
  assert.equal(state.hostReserveGiB, 1.5);
  assert.equal(calc.hostMemory?.cacheBytes, 2 * 512 * 32 * 2 * 8 * 128 * 2);
  assert.match(calc.runCommand, /--device none /);
  server(calc.runCommand, 2, 257);
});

test('invalid server requests cannot become working launch templates or links', () => {
  for (const [batchSize, contextLength] of [
    [257, 256],
    [2, llama.maxContext + 1],
  ]) {
    const lab = simulateRigRun(rig, llama, { ...request, batchSize, contextLength });
    const calc = calculate({
      ...DEFAULT_CALCULATOR_STATE,
      modelId: llama.id,
      gpuId: gpu.gpuId,
      quantId: request.quantId,
      contextLength,
      batchSize,
    });
    assert.equal(lab.engineCompatible, false);
    assert.equal(buildRigCalculatorLink(lab, rig, llama.id).url, null);
    for (const result of [lab, calc]) {
      assert.ok(result.unsupportedReason);
      assert.doesNotMatch(result.runCommand, /llama-server|llama-cli/);
    }
  }
});
