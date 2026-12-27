// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { GPU_PRESETS } from '../../data/hardwareCatalog';
import { MODEL_PRESETS } from '../../data/llmModels';
import { arcHybridDecode, arcKvReadSeconds, validArcBuild } from '../../inference/arcPerformance';
import {
  calculateVramBreakdown,
  computeDecodeAttentionComputeSec,
  computeKvCacheGB,
  DEFAULT_CALCULATOR_STATE,
} from '../llmVramEngine';
import { type RigSpec, simulateRigRun } from '../rigPhysicsEngine';

const gpu = GPU_PRESETS.find((g) => g.id === 'arc-pro-b60-24')!;
const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const input = {
  gpu,
  model,
  engine: 'llamacpp',
  precision: 'q8',
  backend: 'sycl',
  vramKvReadGB: 2.125,
  effectiveGpuBWGiBs: 320,
  attentionComputeSec: 0.0007,
};

test('Arc B60 reproduces intermediate tg128 depth without changing weight time', () => {
  // Previous B60 measurements. The slope used 8K and 64K only. Start at the
  // measured 8K token time, then test against the unused 32K observation.
  for (const [backend, precision, at8k, at32k] of [
    ['sycl_legacy', 'q4', 42.24, 19.3],
    ['sycl_legacy', 'q8', 44.37, 21.55],
    ['sycl', 'q4', 63.93, 48.54],
    ['sycl', 'q8', 50.63, 30.12],
  ] as const) {
    function scanSec(contextLength: number) {
      const attentionComputeSec = computeDecodeAttentionComputeSec({
        model,
        contextLength,
        batchSize: 1,
        totalFp16Tflops: gpu.fp16Tflops,
        sparseAttnActive: false,
      });
      return (
        attentionComputeSec +
        arcKvReadSeconds({
          ...input,
          backend,
          precision,
          attentionComputeSec,
          vramKvReadGB: computeKvCacheGB(model, contextLength, 1, precision),
        })
      );
    }
    const predicted = 1 / (1 / at8k + scanSec(32768) - scanSec(8192));
    assert.ok(Math.abs(predicted / at32k - 1) < 0.02, `${backend} ${precision} ${predicted}`);
  }
});

test('Arc B580 Q4 KV at 16K shows the observed native to DPAS improvement', () => {
  // Upstream PR 31125, 31.3 vs 54.2 tok/s. Compare time saved per step so
  // this remains independent of either simulator's weight-read estimate.
  const b580 = {
    ...input,
    gpu: GPU_PRESETS.find((g) => g.id === 'arc-b580-12')!,
    precision: 'q4',
    vramKvReadGB: computeKvCacheGB(model, 16384, 1, 'q4'),
  };
  const saved = arcKvReadSeconds({ ...b580, backend: 'sycl_legacy' }) - arcKvReadSeconds(b580);
  assert.ok(Math.abs(saved / (1 / 31.3 - 1 / 54.2) - 1) < 0.15);
});

test('Arc GQA5 uses the measured native Q4 slope and leaves Q8 alone', () => {
  const qwen = { ...model, numHeads: 40, hiddenDim: 5120, layers: 40 };
  const native = {
    ...input,
    backend: 'sycl_legacy',
    model: qwen,
    precision: 'q4',
    vramKvReadGB: computeKvCacheGB(qwen, 32768 - 8192, 1, 'q4'),
  };
  const delta = arcKvReadSeconds(native) + native.attentionComputeSec;
  assert.ok(Math.abs(delta / (1 / 6.19 - 1 / 17.25) - 1) < 0.02);
  assert.equal(
    arcKvReadSeconds({ ...input, model: qwen }),
    input.vramKvReadGB / input.effectiveGpuBWGiBs,
  );
});

test('Arc scan preserves generic read-time floor and does not charge attention twice', () => {
  const generic = input.vramKvReadGB / input.effectiveGpuBWGiBs;
  const raw = arcKvReadSeconds({ ...input, attentionComputeSec: 0 });
  assert.ok(raw > generic);
  assert.equal(arcKvReadSeconds(input), raw - input.attentionComputeSec);
  assert.equal(arcKvReadSeconds({ ...input, attentionComputeSec: 1 }), generic);
  assert.equal(arcKvReadSeconds({ ...input, vramKvReadGB: 0 }), 0);
});

test('Unmeasured devices, backends, layouts and precisions preserve normal bandwidth', () => {
  const otherPaths: Partial<Parameters<typeof arcKvReadSeconds>[0]>[] = [
    { backend: 'vulkan' },
    { backend: undefined },
    { engine: 'vllm' },
    { engine: undefined },
    { precision: 'fp16' },
    { precision: 'fp8' },
    { precision: undefined },
    { gpu: { ...gpu, id: 'arc-pro-b70-32' } },
    { gpu: { ...gpu, gpusPerBoard: 2 } },
    { gpu: { ...gpu, arch: 'ada' } },
    { gpu: { ...gpu, vendor: 'amd' } },
    { model: { ...model, numHeads: 64 } },
    { model: { ...model, headDim: 64 } },
    { model: { ...model, numKvHeads: 4 } },
    { model: { ...model, attentionType: 'mla' } },
    { model: { ...model, isMoE: true } },
    { model: { ...model, swaWindow: 4096 } },
    { model: { ...model, attentionLayerRatio: 0.25 } },
    { model: { ...model, sparseAttnTopK: 96 } },
  ];
  for (const patch of otherPaths) {
    assert.equal(
      arcKvReadSeconds({ ...input, ...patch }),
      input.vramKvReadGB / input.effectiveGpuBWGiBs,
    );
  }
});

function lab(
  contextLength: number,
  llamaBackend?: RigSpec['llamaBackend'],
  gpuId = gpu.id,
  kvPrecisionId: 'q4' | 'q8' = 'q8',
) {
  return simulateRigRun(
    {
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      osEnv: 'linux_desktop',
      gpus: [{ gpuId, linkType: 'pcie4_x8' }],
      llamaBackend,
    },
    model,
    {
      engineId: 'llamacpp',
      quantId: 'q4_k_m',
      kvPrecisionId,
      contextLength,
      speculativeMode: 'off',
    },
  );
}

function near(actual: number | null, measured: number) {
  assert.ok(
    actual !== null && Math.abs(actual / measured - 1) < 0.12,
    `Expected a result within 12% of ${measured} tok/s, got ${actual}`,
  );
}

test('B60 Lab and Calculator default to current SYCL and preserve the legacy Lab option', () => {
  for (const [depth, native, dpas] of [
    [8192, 44.37, 50.63],
    [65536, 12.78, 19.23],
  ]) {
    const current = lab(depth);
    const legacy = lab(depth, 'sycl_legacy');
    const calculator = calculateVramBreakdown({
      ...DEFAULT_CALCULATOR_STATE,
      modelId: model.id,
      gpuId: gpu.id,
      runtime: 'llamacpp',
      contextLength: depth,
      quantId: 'q4_k_m',
      kvPrecisionId: 'q8',
    });
    near(current.estimatedTokPerSec, dpas);
    near(calculator.estimatedTokPerSec, dpas);
    near(legacy.estimatedTokPerSec, native);
    assert.equal(current.topology.backendMode, 'sycl');
    assert.equal(legacy.topology.backendMode, 'sycl');
    assert.match(legacy.runCommand, /GGML_SYCL_FA_DPAS=0 llama-cli/);
    assert.doesNotMatch(current.runCommand, /GGML_SYCL_FA_DPAS=0/);
    assert.doesNotMatch(calculator.runCommand, /GGML_SYCL_FA_DPAS=0/);
    for (const run of [current, legacy, calculator]) {
      assert.match(run.runCommand, /-ctk q8_0 -ctv q8_0/);
    }
  }
});

test('Vulkan override on Arc B60 leaves the SYCL scan and launcher disabled', () => {
  const vulkan = lab(65536, 'vulkan');
  assert.equal(vulkan.topology.backendMode, 'vulkan');
  assert.match(vulkan.runCommand, /Vulkan/);
  assert.doesNotMatch(vulkan.runCommand, /GGML_SYCL_FA_DPAS/);
  // Regression guard against accidentally applying either SYCL curve to Vulkan.
  assert.notEqual(vulkan.estimatedTokPerSec, lab(65536).estimatedTokPerSec);
  assert.notEqual(vulkan.estimatedTokPerSec, lab(65536, 'sycl_legacy').estimatedTokPerSec);
});

test('B580 reproduces both upstream tg128 Q4 KV cases at 16K depth in the Lab', () => {
  near(lab(16384, 'sycl_legacy', 'arc-b580-12', 'q4').estimatedTokPerSec, 31.3);
  near(lab(16384, undefined, 'arc-b580-12', 'q4').estimatedTokPerSec, 54.2);
});

const hybridModel = MODEL_PRESETS.find((m) => m.id === 'qwen-3.6-35b-a3b')!;
const b70 = GPU_PRESETS.find((g) => g.id === 'arc-pro-b70-32')!;
const hybrid = {
  gpu: b70,
  model: hybridModel,
  engine: 'llamacpp',
  backend: 'sycl',
  precision: 'q8',
  quant: 'q4_k_m',
  depth: 8192,
};

test('Arc hybrid profiles exclude sparse, ordinary attention and unmeasured configurations', () => {
  assert.ok(arcHybridDecode(hybrid));
  for (const patch of [
    { model },
    { model: { ...hybridModel, sparseTableParamsB: 20 } },
    { model: { ...hybridModel, sparseAttnTopK: 1024 } },
    { model: { ...hybridModel, recurrentLayers: 20 } },
    { model: { ...hybridModel, attentionLayerRatio: 0.5 } },
    { model: { ...hybridModel, numExperts: 128 } },
    { gpu },
    { gpu: { ...b70, gpusPerBoard: 2 } },
    { gpu: { ...b70, arch: 'ada' as const } },
    { engine: 'ollama' },
    { backend: 'cuda' },
    { precision: 'fp8' },
    { quant: 'mxfp4' },
    { depth: NaN },
    { build: 9.5 },
  ]) assert.equal(arcHybridDecode({ ...hybrid, ...patch }), undefined);
  for (const value of [7999, 8000.1, '10066', NaN, 100000]) assert.equal(validArcBuild(value), false);
  for (const value of [8000, 10066, 99999]) assert.equal(validArcBuild(value), true);
});

test('Arc expert launch and Q8 cache kernel changes have independent costs', () => {
  const profile = (build: number, depth = 32768, backend = 'sycl') =>
    arcHybridDecode({ ...hybrid, build, depth, backend })!;
  const before = profile(8895);
  const after = profile(8896);
  assert.equal(before.weightGiBs, after.weightGiBs);
  assert.equal(before.scanFloorSec, after.scanFloorSec);
  // llama.cpp #21920 measured the effect of fusing expert launches.
  const saved = 40 * (before.extraPerLayerOhMs - after.extraPerLayerOhMs) / 1000;
  assert.ok(Math.abs(saved / (1 / 33.31 - 1 / 45.95) - 1) < 0.01);
  // #26689 quantized cache scan slopes from matched depths.
  for (const [build, at32k, at116k] of [[10669, 32.41, 12.90], [10670, 54.91, 31.80]]) {
    const delta = profile(build, 118784).scanFloorSec - profile(build).scanFloorSec;
    assert.ok(Math.abs(delta / (1 / at116k - 1 / at32k) - 1) < 0.06);
  }
  assert.deepEqual(profile(10670), profile(11980, 32768, 'sycl_legacy'));
  assert.equal(profile(11980).scanFloorSec, 0);
  assert.deepEqual(profile(8895, 8192, 'vulkan'), profile(8896, 8192, 'vulkan'));
});

function hybridLab(
  modelId: string,
  gpuId: string,
  quantId: 'q4_k_m' | 'q6_k' | 'q8_0',
  depth: number,
  patch: Partial<RigSpec> = {},
) {
  return simulateRigRun(
    {
      cpuFamilyId: 'modern_standard',
      hostRamGB: 64,
      storageTier: 'nvme4',
      osEnv: 'linux_headless',
      gpus: [{ gpuId, isDisplayPrimary: false }],
      ...patch,
    },
    MODEL_PRESETS.find((m) => m.id === modelId)!,
    {
      engineId: 'llamacpp',
      quantId,
      kvPrecisionId: 'fp16',
      contextLength: 65536,
      promptTokens: depth,
      batchSize: 1,
      speculativeMode: 'off',
    },
  );
}

test('early B70 Vulkan pays for occupied depth while memory reserves the same window', () => {
  const run = (depth: number, llamaBackend?: RigSpec['llamaBackend'], arcBuild = 10066) =>
    hybridLab('qwen-3.6-27b', b70.id, 'q6_k', depth, { llamaBackend, arcBuild });
  const short = run(128, 'vulkan');
  const deep = run(65536, 'vulkan');
  assert.equal(short.totalVramUsedGB, deep.totalVramUsedGB);
  assert.equal(short.runCommand, deep.runCommand);
  near(deep.estimatedTokPerSec, 6.29);
  near(run(65536).estimatedTokPerSec, 12.67);
  assert.ok(run(65536, 'vulkan', 11111).estimatedTokPerSec > deep.estimatedTokPerSec);
  assert.ok(run(8192, 'vulkan').estimatedTokPerSec > deep.estimatedTokPerSec);
  assert.ok(short.estimatedTokPerSec > run(8192, 'vulkan').estimatedTokPerSec);
});

test('B580 old Q8 weights are slow even with short prompts and current SYCL is separate', () => {
  const run = (arcBuild?: number, llamaBackend?: RigSpec['llamaBackend']) =>
    hybridLab('qwen-3.5-9b', 'arc-b580-12', 'q8_0', 128, { arcBuild, llamaBackend });
  near(run(8184).estimatedTokPerSec, 9.85);
  near(run(8184, 'vulkan').estimatedTokPerSec, 12.27);
  assert.ok(run(8685).estimatedTokPerSec > run(8684).estimatedTokPerSec * 2.5);
  assert.equal(run().estimatedTokPerSec, run(undefined, 'sycl_legacy').estimatedTokPerSec);
  assert.equal(run().totalVramUsedGB, run(8184).totalVramUsedGB);
  assert.doesNotMatch(run(8184, 'sycl_legacy').runCommand ?? '', /GGML_SYCL_FA_DPAS/);
});

test('current Arc hybrids have comparable single-stream Lab and Calculator estimates', () => {
  for (const [modelId, gpuId, quantId] of [
    ['qwen-3.5-9b', 'arc-pro-b60-24', 'q8_0'],
    ['qwen-3.6-27b', b70.id, 'q6_k'],
    ['qwen-3.6-35b-a3b', b70.id, 'q4_k_m'],
  ] as const) {
    const labRun = hybridLab(modelId, gpuId, quantId, 65536);
    const calculator = calculateVramBreakdown({
      ...DEFAULT_CALCULATOR_STATE, modelId, gpuId, runtime: 'llamacpp', quantId,
      contextLength: 65536, kvPrecisionId: 'fp16',
    });
    assert.ok(calculator.estimatedTokPerSec && labRun.estimatedTokPerSec > 0);
    assert.ok(Math.abs(labRun.estimatedTokPerSec / calculator.estimatedTokPerSec - 1) < 0.03);
  }
});

test('the Mesa MoE dispatch penalty does not apply to the Windows Vulkan driver', () => {
  const linux = arcHybridDecode({ ...hybrid, build: 9007, backend: 'vulkan' })!;
  const windows = arcHybridDecode({ ...hybrid, build: 8996, backend: 'vulkan', windows: true })!;
  assert.ok(windows.extraPerLayerOhMs < linux.extraPerLayerOhMs);
  assert.equal(windows.scanFloorSec, linux.scanFloorSec);
  assert.equal(windows.weightGiBs, linux.weightGiBs);
  assert.deepEqual(arcHybridDecode(hybrid), arcHybridDecode({ ...hybrid, windows: true }));
});
