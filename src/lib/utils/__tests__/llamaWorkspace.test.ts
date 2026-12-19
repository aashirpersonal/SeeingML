// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  buildContextCliffSeries,
  calculateVramBreakdown,
} from '../llmVramEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { simulateRigRun } from '../rigPhysicsEngine';

const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const GiB = 2 ** 30;
const state = {
  ...DEFAULT_CALCULATOR_STATE,
  modelId: model.id,
  gpuId: 'tesla-v100-32',
  quantId: 'q8_0',
  gpuReserveGiB: 0.2,
  hostRamGB: 64,
  hostReserveGiB: 1.5,
  contextLength: 16128,
} as const;
const input = (cells: number, rows: number) => 2 * cells * rows + rows * (4096 * 8 + 36) + 4;
const hostGraph = (cells: number, copies: number) =>
  copies * input(cells, 512) + 2 * 4096 * 512 * 4 - (copies === 1 ? 512 * 4 : 0);
const pipeline = (cells: number, i: number) => {
  const activation = 4096 * 512 * 4;
  const slots = 4 * (activation + 512 * (2 * cells + 20));
  return slots + (i === 0 ? 4 * (2 * activation + 8 * 512) + activation : 16);
};
// One FP32 row, int32 vocabulary IDs and int32 logical batch IDs.
const output = (2 * 128256 + 2048) * 4;

test('fixed CLI at 16,128 cells separates one host output, graph and runtime in both tools', () => {
  const calc = calculateVramBreakdown(state);
  const lab = simulateRigRun(
    {
      gpus: [{ gpuId: state.gpuId }],
      hostRamGB: 64,
      cpuFamilyId: 'ryzen_7000_9000',
      osEnv: 'linux_headless',
      storageTier: 'nvme4',
    },
    model,
    {
      engineId: 'llamacpp',
      quantId: 'q8_0',
      kvPrecisionId: 'fp16',
      contextLength: 16128,
      batchSize: 1,
      speculativeMode: 'off',
      offloadMode: 'vram_only',
    },
  );
  const p = calc.singleLlama!;
  assert.deepEqual(lab.singleLlama, p);
  assert.equal(p.host.workspaceBytes, hostGraph(16128, 1) + output);
  const w = p.workspace;
  assert.equal(w.hostOutputBytes, 513024);
  assert.equal(w.hostIdBytes, 521216);
  assert.equal(w.projectionBytes, 529408);
  assert.equal(w.maskBytes, 16515072);
  assert.equal(w.devices[0].graphFloorBytes, 16515072 + 512 * (20 + 4 * (2 * 4096 + 3 * 14336)));
  assert.equal(w.devices[0].runtimeReserveBytes, 483183821);
  assert.equal(w.devices[0].graphEstimateBytes, 280246616);
  assert.equal(w.devices[0].totalBytes, 763430437);
  assert.equal(p.memory.allocations.workspaceBytes, w.devices[0].totalBytes);
  assert.equal(p.host.stagingBytes, null);
});

test('the host mask grows on a new page, including when all blocks fit on the GPU', () => {
  for (const gpuCount of [1, 2]) {
    const base = { ...state, contextLength: 8192, gpuCount };
    const host = calculateVramBreakdown(base).hostMemory!;
    const copies = gpuCount === 1 ? 1 : 4;
    const required = host.weightsBytes + hostGraph(8192, copies) + output;
    for (const margin of [-1, 0, 1]) {
      const setup = { ...base, hostRamGB: 16, hostReserveGiB: 16 - (required + margin) / GiB };
      const exact = calculateVramBreakdown(setup);
      const over = calculateVramBreakdown({ ...setup, contextLength: 8193 });
      assert.equal(exact.hostMemory?.marginBytes, margin);
      assert.equal(exact.status, margin < 0 ? 'oom' : 'tight');
      assert.equal(over.hostMemory?.marginBytes, margin - copies * 262144);
      assert.equal(over.maxSafeContextTokens, margin < 0 ? 7936 : 8192);
      assert.doesNotMatch(over.verdict, /regardless of context/);
      const fix = over.smartFixes.find((x) => x.id === 'host-context');
      assert.equal(fix?.patch.contextLength, over.maxSafeContextTokens);
      assert.equal(calculateVramBreakdown({ ...setup, ...fix!.patch }).status, 'tight');
    }
  }
});

test('the causal batch cap precedes padding and graph tensors grow beyond the legacy allowance', () => {
  for (const n of [256, 257, 511, 512, 513, 2047, 2048, 2049, 131072]) {
    const p = calculateVramBreakdown({ ...state, contextLength: n, hostRamGB: 0 }).singleLlama!;
    const w = p.workspace;
    assert.equal(w.batchTokens, Math.min(n, 2048));
    assert.equal(w.hostIdBytes, 4 * (128256 + Math.min(n, 2048)));
    assert.equal(w.microbatchTokens, Math.min(n, 512));
    assert.equal(w.hostInputBytes, input(Math.ceil(n / 256) * 256, Math.min(n, 512)));
    assert.equal(p.host.status, 'unknown');
    assert.equal(p.host.marginBytes, null);
  }
  const setup = { ...state, gpuCount: 2, contextLength: 131072 };
  const calc = calculateVramBreakdown(setup);
  const plan = calc.devicePlan!;
  const ffn = 4 * 512 * (4096 + 3 * 14336);
  const floors = pipeline(131072, 0) + pipeline(131072, 1) + 2 * ffn;
  assert.equal(plan.workspaceBytes, Math.round(0.9 * GiB) + floors);
  assert.equal(plan.host?.workspaceBytes, hostGraph(131072, 4) + output);
  assert.equal(plan.workspace?.devices.length, 2);
  assert.equal(
    plan.devices.reduce((s, d) => s + d.memory.allocations.workspaceBytes, 0),
    plan.workspaceBytes,
  );
  const point = buildContextCliffSeries(setup, calc).points.find(
    (p) => p.contextTokens === 131072,
  )!;
  assert.equal(point.activeTotalGB, Number((plan.requiredBytes / GiB).toFixed(2)));
});

test('a long custom context prices the per-page graph growth at a single-GPU byte boundary', () => {
  // Deliberately extend this synthetic profile beyond the stock model limit.
  const contextLength = 262144;
  const cfg = {
    ...state,
    modelId: 'custom',
    customModel: { ...model, maxContext: 524288 },
    gpuId: 'rtx-a6000-48',
    contextLength,
  };
  const graph = 512 * (contextLength * 2 + 20 + 4 * (2 * 4096 + 3 * 14336));
  const needed = 7973704888 + 131072 * contextLength + Math.round(0.45 * GiB) + graph;
  for (const margin of [-1, 0, 1]) {
    const candidate = { ...cfg, gpuReserveGiB: 48 - (needed + margin) / GiB };
    const b = calculateVramBreakdown(candidate);
    const p = b.singleLlama!;
    assert.equal(p.workspace.devices[0].graphEstimateBytes, graph);
    assert.equal(p.memory.marginBytes, margin);
    assert.equal(p.minimumHostLayers, margin < 0 ? 1 : 0);
    assert.equal(p.maxContext, margin < 0 ? contextLength - 256 : contextLength);
    assert.equal(b.status, margin < 0 ? 'oom' : 'tight');
    const over = calculateVramBreakdown({ ...candidate, contextLength: contextLength + 1 });
    assert.equal(over.residentMemory?.marginBytes, margin - 256 * (131072 + 2 * 512));
  }
});

test('invalid custom output and feed-forward sizes cannot produce a fixed llama.cpp command', () => {
  for (const field of ['intermediateSize', 'vocabSize'])
    for (const width of [
      ...(field === 'vocabSize' ? [2 ** 31] : []),
      2 ** 32,
      Number.MAX_SAFE_INTEGER,
    ]) {
      const b = calculateVramBreakdown({
        ...state,
        modelId: 'custom',
        customModel: { ...model, [field]: width },
      });
      assert.equal(b.singleLlama, null);
      assert.match(b.unsupportedReason ?? '', /dimensions/);
      assert.doesNotMatch(b.runCommand, /llama-cli /);
    }
});

test('quantized CUDA prompt attention reserves one temporary FP16 pair per executing device', () => {
  const contextLength = 131072;
  const conversion = contextLength * 2 * 8 * 128 * 2;
  const hidden = 4 * 512 * 4096;
  for (const kvPrecisionId of ['q4', 'q8'] as const)
    for (const gpuCount of [1, 2]) {
      const setup = { ...state, kvPrecisionId, gpuCount, contextLength };
      const calc = calculateVramBreakdown(setup);
      const w = calc.singleLlama?.workspace ?? calc.devicePlan!.workspace!;
      const floors = w.devices.map((device, i) => {
        const persistent =
          gpuCount === 1 ? hidden + 2 * contextLength * 512 : pipeline(contextLength, i);
        const expected = persistent + 3 * hidden + conversion;
        assert.equal(device.kvConversionBytes, 536870912);
        assert.equal(device.graphFloorBytes, expected);
        return expected;
      });
      assert.equal(
        w.deviceBytes,
        Math.round(gpuCount * 0.45 * GiB) + floors.reduce((a, b) => a + b),
      );
      assert.equal(w.host.totalBytes, hostGraph(contextLength, gpuCount === 1 ? 1 : 4) + output);
      const curve = buildContextCliffSeries(setup, calc);
      const bytes = calc.devicePlan?.requiredBytes ?? calc.residentMemory!.requiredBytes;
      assert.equal(curve.points.at(-1)?.activeTotalGB, Number((bytes / GiB).toFixed(2)));
      const fp16 = calculateVramBreakdown({ ...setup, kvPrecisionId: 'fp16' });
      const fw = fp16.singleLlama?.workspace ?? fp16.devicePlan!.workspace!;
      assert.ok(fw.devices.every((d) => d.kvConversionBytes === 0));
    }
});

test('CUDA conversion is local to the attention phase and disappears on CPU fallback', () => {
  const base = { ...state, kvPrecisionId: 'q8' as const, contextLength: 8192 };
  const mixed = calculateVramBreakdown({ ...base, offloadLayers: 31 }).singleLlama!.workspace;
  assert.equal(mixed.devices[0].graphFloorBytes, 8192 * 512 * 2 + 512 * 4 * 3 * 4096 + 8192 * 4096);
  assert.equal(
    mixed.host.graphFloorBytes,
    8192 * 512 * 2 + 512 * (4 * (3 * 4096 + 3 * 14336) + 20) + 4,
  );
  const cpu = calculateVramBreakdown({ ...base, offloadLayers: 32 }).singleLlama!.workspace;
  assert.equal(cpu.deviceBytes, 0);
  assert.equal(cpu.host.graphFloorBytes, mixed.host.graphFloorBytes);
  for (const gpuId of ['gtx-1080-ti-11', 'rx-7900-xtx-24', 'arc-a770-16', 'custom']) {
    const w = calculateVramBreakdown({ ...base, gpuId }).singleLlama!.workspace;
    assert.equal(w.devices[0].kvConversionBytes, 0);
  }
});

test('Q4 conversion changes the last safe page for an 8 GiB RTX 4060', () => {
  const setup = {
    ...state,
    gpuId: 'rtx-4060-8',
    quantId: 'q4_k_m' as const,
    kvPrecisionId: 'q4' as const,
  };
  const exact = calculateVramBreakdown({ ...setup, contextLength: 78080 });
  const over = calculateVramBreakdown({ ...setup, contextLength: 78081 });
  assert.equal(exact.maxSafeContextTokens, 78080);
  assert.equal(exact.status, 'tight');
  assert.equal(over.maxSafeContextTokens, 78080);
  assert.equal(over.status, 'oom');
  // Per page: 32 packed Q4 K/V pairs, one FP16 mask, one FP16 conversion pair.
  const delta = 256 * ((32 * 2 * 8 * 128 * 18) / 32 + 2 * 512 + 4 * 8 * 128);
  assert.equal(exact.residentMemory!.marginBytes, 2833325);
  assert.equal(over.residentMemory!.marginBytes, 2833325 - delta);
  assert.equal(over.singleLlama?.minimumHostLayers, 1);
});

test('a generic GPU link cannot silently lose CUDA conversion memory', () => {
  const rig = {
    gpus: [{ gpuId: 'rtx-4060-8', customBandwidthGBs: 300 }],
    hostRamGB: 64,
    cpuFamilyId: 'ryzen_7000_9000',
    osEnv: 'linux_headless',
    storageTier: 'nvme4',
  } as const;
  const lab = simulateRigRun(rig, model, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q4',
    batchSize: 1,
    contextLength: 78080,
    offloadMode: 'vram_only',
    speculativeMode: 'off',
  });
  assert.equal(lab.singleLlama!.devicePaddingBytes, 0);
  assert.equal(lab.maxSafeContextTokens, 78080);
  const link = buildRigCalculatorLink(lab, rig, model.id);
  assert.equal(link.url, null);
  assert.match(link.differences.join(' '), /conversion/);
});
