// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculateVramBreakdown,
  readCalculatorSetup,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const recipe = {
  engineId: 'llamacpp',
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
  speculativeMode: 'off',
} as const;

function rig(hostRamGB: number, gpuId: string): RigSpec {
  return {
    osEnv: 'linux_headless',
    cpuFamilyId: 'modern_standard',
    hostRamGB,
    storageTier: 'nvme4',
    gpus: [{ gpuId }],
  };
}

function stream(hostRamGB: number, contextLength: number) {
  const gpuId = 'rtx-5090-32';
  const workload = { contextLength, batchSize: 2, kvStreaming: true };
  const lab = simulateRigRun(rig(hostRamGB, gpuId), model, {
    ...recipe,
    ...workload,
    offloadMode: 'vram_only',
  });
  const calc = calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    ...workload,
    modelId: model.id,
    runtime: recipe.engineId,
    quantId: recipe.quantId,
    kvPrecisionId: recipe.kvPrecisionId,
    gpuId,
    gpuReserveGiB: 0.2,
    hostRamGB,
  });
  return { lab, calc };
}

// K + V, 32 layers, 8 KV heads, 128 dimensions, 2-byte elements and two sequences.
// The first 32,768 positions stay on the card. Each subsequent position needs
// 262,144 host bytes. At 131,072 tokens the host alone therefore needs 24 GiB.
for (const host of [16, 32]) {
  test(`streamed KV must also fit the ${host} GiB host`, () => {
    const { lab, calc } = stream(host, 131072);
    assert.equal(lab.topology.usableHostRamGB, host - 1.5);
    for (const result of [lab, calc]) {
      assert.equal(result.vramKvGB, 8);
      assert.equal(result.requiredHostRamGB, 24);
      assert.equal(result.status === 'oom', host === 16);
    }
    // The calculator has no host OS selection. Its optimistic limit uses raw RAM.
    assert.equal(calc.maxSafeContextTokens, host === 16 ? 98304 : 131072);
    assert.equal(lab.maxSafeContextTokens, host === 16 ? 92160 : 131072);
  });
}

test('one extra streamed position exceeds each exact host limit before display rounding', () => {
  for (const [tool, limit] of [
    ['lab', 92160],
    ['calc', 98304],
  ] as const) {
    const exact = stream(16, limit)[tool];
    const above = stream(16, limit + 1)[tool];
    assert.notEqual(exact.status, 'oom', tool);
    assert.equal(above.status, 'oom', tool);
    assert.equal(exact.maxSafeContextTokens, limit, tool);
    assert.equal(above.maxSafeContextTokens, limit, tool);
  }
});

for (const host of [8, 64]) {
  test(`explicit CPU-only inference ignores the GPU with ${host} GiB host memory`, () => {
    for (const gpuId of ['rtx-4090-24', 'rtx-4060-8']) {
      const result = simulateRigRun(rig(host, gpuId), model, {
        ...recipe,
        contextLength: 32768,
        batchSize: 1,
        offloadMode: 'cpu_only',
      });
      assert.deepEqual(result.usedSlotIndices, []);
      // Nominal FP16 weights, 32 layers of FP16 KV, the larger fixed host
      // allowance (including a 512-row prompt) and one row of FP32 logits.
      const GiB = 2 ** 30;
      const hostBytes = 16_060_000_000 + 4 * GiB +
        Math.round(0.506 * GiB + 512 * 4096 * 8 * 0.32) + 4 * (128256 * 2 + 2048);
      assert.equal(result.hostMemory?.requiredBytes, hostBytes);
      assert.equal(result.hostMemory?.usableBytes, (host - 1.5) * GiB);
      assert.equal(result.totalVramUsedGB, 0);
      assert.equal(result.requiredHostRamGB, 19.47);
      assert.match(result.runCommand, /--device none/);
      assert.equal(result.status === 'oom', host === 8, gpuId);
    }
  });
}

test('a transfer preserves the OS share of host RAM at both sides of its last token', () => {
  for (const length of [92160, 92161]) {
    const { lab } = stream(16, length);
    const link = buildRigCalculatorLink(lab, rig(16, 'rtx-5090-32'), model.id);
    assert.ok(link.url);
    const { state, unavailable } = readCalculatorSetup(
      new URL(link.url, 'https://seeingml.com').search,
    );
    assert.deepEqual(unavailable, []);
    assert.equal(state.hostReserveGiB, 1.5);
    assert.equal(state.gpuReserveGiB, 0.2);
    const calc = calculateVramBreakdown(state);
    assert.deepEqual(calc.hostMemory, lab.hostMemory);
    assert.equal(calc.maxSafeContextTokens, 92160);
    assert.equal(calc.status, lab.status);
  }
  assert.ok(readCalculatorSetup('?hram=16&hreserve=18').unavailable.includes('host reserve'));
});

test('automatic host memory leaves the host margin unknown', () => {
  const { calc } = stream(0, 131072);
  assert.equal(calc.hostMemory?.status, 'unknown');
  assert.equal(calc.hostMemory?.requiredBytes, 24 * 2 ** 30);
  assert.equal(calc.hostMemory?.marginBytes, null);
});

test('a hypothetical 32K split cannot become an executable llama.cpp recipe', () => {
  const { lab, calc } = stream(32, 131072);
  assert.equal(lab.engineCompatible, false);
  for (const result of [lab, calc]) {
    assert.match(result.unsupportedReason ?? '', /32K/);
    assert.doesNotMatch(result.runCommand, /llama-cli|llama-server|--kv-offload/);
    assert.ok(result.runCommand.startsWith('#'));
    assert.equal(result.hostMemory?.requiredBytes, 24 * 2 ** 30);
  }
});
