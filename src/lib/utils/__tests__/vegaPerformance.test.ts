// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';

import { GPU_PRESETS } from '../../data/hardwareCatalog';
import { vegaDecodeCalibration } from '../../inference/vegaPerformance';
import { calculateVramBreakdown, DEFAULT_CALCULATOR_STATE, MODEL_PRESETS } from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';

type Input = Parameters<typeof vegaDecodeCalibration>[0];
const card = (id: string) => {
  const gpu = GPU_PRESETS.find((row) => row.id === id);
  assert.ok(gpu, id);
  return gpu;
};

const defaults = {
  gpu: card('mi60-32'),
  model: { isMoE: false },
  engineId: 'llamacpp',
  backend: 'rocm',
  bpw: 4.5,
  batchSize: 1,
} satisfies Input;

// Approximate the short tg128 weight read and dispatch terms in isolation.
// Full Lab replay additionally accounts for active KV reads and tensor layout.
type Run = Partial<Omit<Input, 'gpu'>> & { gpu?: ReturnType<typeof card> };
function shortDecode(gib: number, layers: number, overrides: Run) {
  const input = { ...defaults, ...overrides };
  const cal = vegaDecodeCalibration(input);
  assert.ok(cal);
  const peak = (input.gpu.bandwidthGBs * 1e9) / 2 ** 30;
  const unpack = input.bpw < 3.5 ? 0.76 : 1;
  const weightTime = gib / (peak * 0.78 * cal.bwEfficiencyScale * unpack);
  const kernelMs = 0.016 + (input.model.isMoE ? 0.026 : 0) + cal.extraPerLayerOhMs;
  return 1 / (weightTime + (layers * kernelMs) / 1000);
}

test('Vega 20 decode covers single-card ROCm and Vulkan tg128 measurements', () => {
  const cases: [number, number, number, Run][] = [
    [85.19, 3.56, 32, { gpu: card('mi50-32') }],
    [91.46, 3.56, 32, {}],
    [27.37, 13.34, 40, { bpw: 4.85 }],
    [20.13, 17.41, 64, { gpu: card('mi50-32'), backend: 'vulkan' }],
    [52.94, 7.95, 32, { bpw: 8.5 }],
    [17.65, 8.15, 40, { bpw: 2.7 }],
    [68.26, 1.73, 48, { model: { isMoE: true, numExperts: 128, expertsPerTok: 8 } }],
  ];
  for (const [observed, gib, layers, overrides] of cases) {
    const predicted = shortDecode(gib, layers, overrides);
    assert.ok(Math.abs(predicted / observed - 1) < 0.15, `${predicted} vs ${observed}`);
  }
});

test('Vega limits additional router latency to known high fanout', () => {
  const dense = vegaDecodeCalibration(defaults);
  assert.ok(dense);
  const sparse = (experts: number, active?: number) =>
    vegaDecodeCalibration({
      ...defaults,
      model: { isMoE: true, numExperts: experts, expertsPerTok: active },
    });
  assert.deepEqual(sparse(8, 2), dense);
  assert.deepEqual(sparse(128), dense);
  assert.deepEqual(sparse(128, 4), dense);
  const high = sparse(128, 8);
  assert.ok(high);
  assert.equal(high.bwEfficiencyScale, dense.bwEfficiencyScale);
  assert.ok(high.extraPerLayerOhMs > dense.extraPerLayerOhMs);
});

test('other architectures, engines, precisions and batched decode keep their defaults', () => {
  const excluded: Partial<Input>[] = [
    { gpu: { ...defaults.gpu, computeCapability: 'gfx900' } },
    { gpu: { ...defaults.gpu, arch: 'rdna3' } },
    { gpu: { ...defaults.gpu, vendor: 'nvidia' } },
    { backend: 'vulkan_mixed' },
    { backend: 'cuda' },
    { engineId: 'vllm' },
    { batchSize: 2 },
    { bpw: 16 },
    { bpw: 1.5 },
    { bpw: Number.NaN },
  ];
  for (const override of excluded) {
    assert.equal(vegaDecodeCalibration({ ...defaults, ...override }), undefined);
  }
});

// The preset comparison uses Q4_K_M in both tools. Exact artifact replays
// are tracked separately, including the Q4_0 variants from D25 and R11.
for (const [gpuId, modelId, backend, low, high] of [
  ['mi60-32', 'mistral-small-24b', 'rocm', 23, 34],
  ['mi60-32', 'qwen-3-30b-a3b', 'rocm', 55, 80],
  ['mi50-32', 'qwen-3-32b', 'vulkan', 16, 25],
] as const) {
  test(`${gpuId} ${modelId} applies the resident decode fit in both tools`, () => {
    const rig: RigSpec = {
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId }],
      ...(backend === 'vulkan' ? { llamaBackend: 'vulkan' } : {}),
    };
    const model = MODEL_PRESETS.find((row) => row.id === modelId);
    assert.ok(model);
    let previous = Infinity;
    for (const contextLength of [1024, 8192]) {
      const settings = {
        contextLength,
        batchSize: 1,
        quantId: 'q4_k_m',
        kvPrecisionId: 'fp16',
      } as const;
      const lab = simulateRigRun(rig, model, {
        ...settings,
        promptTokens: contextLength,
        engineId: 'llamacpp',
        speculativeMode: 'off',
        offloadMode: 'auto',
      });
      const calculator = calculateVramBreakdown({
        ...DEFAULT_CALCULATOR_STATE,
        ...settings,
        modelId,
        gpuId,
        runtime: 'llamacpp',
      });
      assert.equal(lab.topology.backendMode, backend);
      assert.equal(lab.resolvedOffloadMode, 'vram_only');
      assert.equal(lab.status, 'fit');
      assert.equal(calculator.status, 'fit');
      const speed = lab.estimatedTokPerSec;
      const calcSpeed = calculator.estimatedTokPerSec;
      assert.ok(calcSpeed !== null && Math.abs(speed / calcSpeed - 1) < 0.02);
      if (contextLength === 1024) assert.ok(speed > low && speed < high, String(speed));
      assert.ok(speed > 0 && speed < previous, 'active KV reads must still cost time');
      previous = speed;
    }
  });
}

test('a homogeneous Vega pipeline prices the local layers once and pays the interconnect cost', () => {
  const gpu = { gpuId: 'mi50-32' };
  const card = {
    osEnv: 'linux_headless',
    hostRamGB: 64,
    storageTier: 'nvme4',
    cpuFamilyId: 'modern_standard',
  } as const;
  const config = {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 4096,
    promptTokens: 128,
  } as const;
  const dense = MODEL_PRESETS.find((m) => m.id === 'qwen-3-32b')!;
  const a = simulateRigRun({ ...card, gpus: [gpu] }, dense, config);
  const b = simulateRigRun({ ...card, gpus: [gpu, gpu] }, dense, { ...config, forceAllGpus: true });
  assert.equal(b.parallelismMode, 'pipeline_split');
  assert.ok(b.latencyWaterfall.interGpuXferMs > 0);
  assert.equal(a.latencyWaterfall.gpuReadMs, b.latencyWaterfall.gpuReadMs);
  // Attention compute is accounted for separately and may differ with GPU count.
  const dispatch = ({ overheadMs, computeMs }: typeof a.latencyWaterfall) => overheadMs - computeMs;
  assert.ok(Math.abs(dispatch(a.latencyWaterfall) - dispatch(b.latencyWaterfall)) < 0.02);
});
