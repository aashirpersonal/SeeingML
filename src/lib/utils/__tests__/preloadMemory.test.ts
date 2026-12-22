// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  resolvePreloadMemory,
  type PreloadRequest,
  type PreloadReading,
} from '../../inference/preloadMemory';
import { GIB } from '../../inference/residentMemory';
import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  calculatePreloadCapacity,
  calculateVramBreakdown,
  type CalculatorState,
} from '../llmVramEngine';
import {
  simulatePreloadCapacity,
  simulateRigRun,
  type RigSpec,
  type RigRunConfig,
} from '../rigPhysicsEngine';

const gpuId = 'rtx-4090-24';
const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const target = { gpuId, vramGiB: 24, hostGiB: 64, usableHostGiB: 62.5 };
const reading: PreloadReading = {
  gpuId,
  source: 'cudaMemGetInfo',
  phase: 'before-load',
  deviceKey: 'session/device-0',
  capturedAtMs: 1000,
  totalBytes: 24 * GIB - 1,
  freeBytes: 8 * GIB + 1,
  hostAvailableBytes: 60 * GIB,
};
const request: PreloadRequest = {
  deviceKey: reading.deviceKey,
  nowMs: 1050,
  maxAgeMs: 50,
  reading,
};
const sample = (patch: Partial<PreloadReading>) => ({
  ...request,
  reading: { ...reading, ...patch },
});
const rig: RigSpec = {
  gpus: [{ gpuId }],
  osEnv: 'linux_headless',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
};
const settings = {
  quantId: 'q4_k_m',
  kvPrecisionId: 'fp16',
  contextLength: 8192,
  batchSize: 1,
} as const;
const config: RigRunConfig = { ...settings, engineId: 'llamacpp', offloadMode: 'auto' };
const state: CalculatorState = {
  ...DEFAULT_CALCULATOR_STATE,
  ...settings,
  modelId: model.id,
  gpuId,
  hostRamGB: 64,
  hostReserveGiB: 1.5,
  gpuReserveGiB: 0.2,
};
function calc(req: PreloadRequest, placement: 'auto' | 'fixed' = 'auto') {
  const result = calculatePreloadCapacity(state, req, placement);
  assert.equal(result.status, 'planned');
  return result;
}

test('measured free bytes replace the OS allowance once and retain the separate device total', () => {
  const req = {
    ...request,
    extraDeviceReserveBytes: 2,
    extraHostReserveBytes: 1,
    deviceLimitBytes: 8 * GIB,
  };
  const result = calc(req);
  const b = result.plan.memory.budget;
  assert.equal(b.physicalBytes, 24 * GIB - 1);
  assert.equal(b.usableBytes, 8 * GIB - 1);
  assert.equal(b.reservedBytes, 16 * GIB);
  assert.equal(result.plan.host.usableBytes, 60 * GIB - 1);
  assert.equal(result.evidence.hostSource, 'observed');
  assert.equal(result.evidence.nominalBytes, 24 * GIB);
  assert.equal(result.evidence.ageMs, 50);
  assert.equal(result.plan.memory.evidence, 'estimated');
  assert.equal(result.maxSafeContextTokens, Math.min(result.plan.maxContext, model.maxContext));
  assert.deepEqual(simulatePreloadCapacity(rig, model, config, req), result);
  assert.equal(calc({ ...req, deviceLimitBytes: 7 * GIB }).plan.memory.budget.usableBytes, 7 * GIB);
});

test('absent host evidence uses the configured budget, unknown host RAM cannot establish fit', () => {
  const req = sample({ hostAvailableBytes: undefined });
  const result = calc(req);
  assert.equal(result.evidence.hostSource, 'configured');
  assert.equal(result.plan.host.usableBytes, 62.5 * GIB);
  assert.deepEqual(simulatePreloadCapacity(rig, model, config, req), result);
  const automatic = { ...state, hostRamGB: 0, hostReserveGiB: undefined };
  assert.deepEqual(calculatePreloadCapacity(automatic, req), {
    status: 'unavailable',
    reason: 'missing-host',
  });
  assert.deepEqual(resolvePreloadMemory({ ...target, hostGiB: 0 }, req), {
    status: 'unavailable',
    reason: 'missing-host',
  });
  assert.equal(calculatePreloadCapacity(automatic, request).status, 'planned');
  assert.equal(calc(sample({ hostAvailableBytes: 0 })).plan.status, 'oom');
});

test('an empty device can run a host-only plan and cannot serve a fixed GPU placement', () => {
  for (const req of [
    sample({ freeBytes: 0 }),
    { ...request, deviceLimitBytes: 0 },
    { ...request, extraDeviceReserveBytes: 9 * GIB },
  ]) {
    const result = calc(req);
    assert.deepEqual(simulatePreloadCapacity(rig, model, config, req), result);
    assert.equal(result.plan.hostLayers, model.layers);
    assert.equal(result.plan.gpuLayerFlag, 0);
    assert.equal(result.plan.memory.marginBytes, 0);
    assert.equal(result.plan.status, 'fit');
    const fixed = calc(req, 'fixed');
    assert.equal(fixed.plan.status, 'oom');
    assert.equal(fixed.maxSafeContextTokens, 0);
    assert.deepEqual(
      simulatePreloadCapacity(rig, model, { ...config, offloadMode: 'vram_only' }, req),
      fixed,
    );
  }
  assert.equal(calc(sample({ freeBytes: 1 })).plan.memory.budget.usableBytes, 1);
  assert.equal(calc({ ...request, extraHostReserveBytes: 61 * GIB }).plan.host.usableBytes, 0);
});

test('a single byte selects the split, host feasibility and last complete context page', () => {
  const fixed = calc(request, 'fixed').plan;
  const exact = calc(
    sample({ freeBytes: fixed.memory.requiredBytes, hostAvailableBytes: fixed.host.requiredBytes }),
  );
  assert.equal(exact.plan.hostLayers, 0);
  assert.equal(exact.plan.status, 'tight');
  assert.equal(exact.maxSafeContextTokens, 8192);
  const short = sample({ freeBytes: fixed.memory.requiredBytes - 1 });
  assert.equal(calc(short, 'fixed').maxSafeContextTokens, 8192 - 256);
  const moved = calc(short);
  assert.equal(moved.plan.hostLayers, 1);
  assert.deepEqual(simulatePreloadCapacity(rig, model, config, short), moved);
  assert.equal(
    calc(
      sample({
        freeBytes: fixed.memory.requiredBytes - 1,
        hostAvailableBytes: moved.plan.host.requiredBytes - 1,
      }),
    ).plan.status,
    'oom',
  );
  assert.equal(
    calc(
      sample({
        freeBytes: fixed.memory.requiredBytes - 1,
        hostAvailableBytes: moved.plan.host.requiredBytes,
      }),
    ).plan.status,
    'tight',
  );
});

test('only a fresh pre-load reading for the selected card and session is eligible', () => {
  const missing = { ...request, reading: undefined } as unknown as PreloadRequest;
  const failures: [PreloadRequest, string][] = [
    [missing, 'missing-reading'],
    [sample({ source: 'nvml' } as unknown as PreloadReading), 'invalid-source'],
    [sample({ phase: 'decode' } as unknown as PreloadReading), 'invalid-source'],
    [sample({ gpuId: 'rtx-4080-16' }), 'device-mismatch'],
    [sample({ deviceKey: 'session/device-1' }), 'device-mismatch'],
    [{ ...sample({ deviceKey: ' ' }), deviceKey: ' ' }, 'device-mismatch'],
    [sample({ capturedAtMs: 999 }), 'stale-reading'],
    [sample({ capturedAtMs: 1051 }), 'invalid-time'],
    [{ ...request, maxAgeMs: -1 }, 'invalid-time'],
    [{ ...request, nowMs: NaN }, 'invalid-time'],
    [sample({ totalBytes: 24 * GIB + 1 }), 'invalid-capacity'],
    [sample({ totalBytes: 0, freeBytes: 0 }), 'invalid-capacity'],
    [sample({ freeBytes: reading.totalBytes + 1 }), 'invalid-capacity'],
    [sample({ hostAvailableBytes: 64 * GIB + 1 }), 'invalid-host'],
  ];
  for (const bad of [-1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1, null, '1'] as number[]) {
    failures.push(
      [sample({ freeBytes: bad }), 'invalid-capacity'],
      [sample({ hostAvailableBytes: bad }), 'invalid-host'],
      [{ ...request, deviceLimitBytes: bad }, 'invalid-policy'],
      [{ ...request, extraDeviceReserveBytes: bad }, 'invalid-policy'],
      [{ ...request, extraHostReserveBytes: bad }, 'invalid-policy'],
    );
  }
  for (const [input, reason] of failures) {
    const expected = { status: 'unavailable', reason };
    assert.deepEqual(calculatePreloadCapacity(state, input), expected);
    assert.deepEqual(simulatePreloadCapacity(rig, model, config, input), expected);
  }
  assert.equal(calc({ ...request, nowMs: 1000, maxAgeMs: 0 }).evidence.ageMs, 0);
});

test('catalog fallbacks, incompatible runtimes and unsupported placements never borrow a reading', () => {
  const unsupported = { status: 'unavailable', reason: 'unsupported-profile' };
  const calcCases: Partial<CalculatorState>[] = [
    { gpuCount: 0 },
    { gpuCount: 2 },
    { gpuId: 'custom' },
    { gpuId: 'unknown' },
    { modelId: 'unknown' },
    { quantId: 'missing' as CalculatorState['quantId'] },
    { kvPrecisionId: 'fp8' },
    { runtime: 'ollama' },
    { mode: 'full_ft' },
    { kvStreaming: true },
    { batchSize: 2 },
    { offloadLayers: 0.5 },
    { offloadLayers: model.layers + 1 },
    { contextLength: 255 },
    { modelId: 'qwen-3-30b-a3b' },
    { contextLength: model.maxContext + 1 },
  ];
  for (const patch of calcCases)
    assert.deepEqual(
      calculatePreloadCapacity({ ...state, ...patch }, request),
      unsupported,
      JSON.stringify(patch),
    );
  const labCases: Partial<RigSpec>[] = [
    { gpus: [] },
    { gpus: [{ gpuId }, { gpuId }] },
    { gpus: [{ gpuId, customVramGB: 24 }] },
    { gpus: [{ gpuId: 'custom' }] },
    { gpus: [{ gpuId: 'missing' }] },
    { osEnv: 'macos_metal' },
    { osEnv: 'bad' as RigSpec['osEnv'] },
  ];
  for (const patch of labCases)
    assert.deepEqual(
      simulatePreloadCapacity({ ...rig, ...patch }, model, config, request),
      unsupported,
    );
  const configs: Partial<RigRunConfig>[] = [
    { engineId: 'ollama' },
    { speculativeMode: 'mtp' },
    { kvStreaming: true },
    { batchSize: 2 },
    { offloadMode: 'moe_cache' },
    { contextLength: NaN },
  ];
  for (const patch of configs)
    assert.deepEqual(
      simulatePreloadCapacity(rig, model, { ...config, ...patch }, request),
      unsupported,
    );
  assert.deepEqual(
    simulatePreloadCapacity(rig, { ...model, maxContext: NaN }, config, request),
    unsupported,
  );
  const other = 'rx-7800-xt-16';
  assert.deepEqual(
    calculatePreloadCapacity(
      { ...state, gpuId: other },
      sample({ gpuId: other, totalBytes: 16 * GIB }),
    ),
    unsupported,
  );
});

test('the per-run result owns its evidence and leaves nominal capacity and settings unchanged', () => {
  const req = sample({ freeBytes: 0 });
  const baseline = calculateVramBreakdown(state);
  const before = simulateRigRun(rig, model, config);
  const result = calc(req);
  req.reading.freeBytes = 8 * GIB;
  assert.equal(result.evidence.freeBytes, 0);
  assert.equal(result.plan.gpuLayerFlag, 0);
  assert.equal(calc(req).plan.gpuLayerFlag, 999);
  assert.deepEqual(calculateVramBreakdown(state).singleLlama, baseline.singleLlama);
  assert.deepEqual(simulateRigRun(rig, model, config).singleLlama, before.singleLlama);
  assert.equal('reading' in state, false);
  assert.equal('reading' in config, false);
  assert.equal('runCommand' in result, false);
});

test('a truncated or decreasing GGUF layer directory cannot masquerade as a CPU fit', () => {
  const offsets = Array.from({ length: model.layers + 1 }, (_, i) => i * 100_000_000);
  const padding = { blockOffsets: offsets.map(() => 0), sharedBytes: 0, outputBytes: 0 };
  const file = {
    revision: 'test',
    filename: 'test.gguf',
    quantId: settings.quantId,
    fileSize: 4_100_000_000,
    dataStart: 1024,
    payloadBytes: 4_000_000_000,
    tensorCount: 291,
    inputBytes: 300_000_000,
    sharedBytes: 0,
    blockOffsets: offsets,
    blockParameters: 7_000_000_000,
    devicePadding: padding,
  };
  const run = (gguf: typeof file) =>
    simulatePreloadCapacity(rig, { ...model, gguf }, config, request);
  assert.equal(run(file).status, 'planned');
  for (const broken of [
    { ...file, blockOffsets: [0, 2] },
    { ...file, blockOffsets: offsets.with(5, 1) },
    { ...file, blockOffsets: offsets.with(4, NaN) },
    { ...file, devicePadding: { ...padding, blockOffsets: [0] } },
    { ...file, devicePadding: { ...padding, sharedBytes: -1 } },
    { ...file, payloadBytes: 1 },
  ])
    assert.deepEqual(run(broken), { status: 'unavailable', reason: 'unsupported-profile' });
});
