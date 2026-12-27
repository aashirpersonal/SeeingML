// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { formatIssue } from '../../inference/compatibility';
import { modelFromGguf } from '../../inference/ggufModel';
import { readGgufHeader } from '../../inference/ggufReader';
import { compatibleCalculatorChoices } from '../calculatorChoices';
import {
  calculateVramBreakdown,
  computeInferenceWeightBuckets,
  DEFAULT_CALCULATOR_STATE,
  getInferenceEngine,
  getLabQuantFormat,
  MODEL_PRESETS,
  resolveModel,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { getAllowedQuantsForEngineOnRig } from '../rigSolver';
import { file } from './llamaOperationFixture';

const model = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;
const config = {
  engineId: 'llamacpp',
  contextLength: 1024,
  promptTokens: 128,
  kvPrecisionId: 'fp16',
  speculativeMode: 'off',
  offloadMode: 'auto',
} as const;

function rig(gpuId: string): RigSpec {
  return {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 128,
    storageTier: 'nvme4',
    gpus: gpuId.startsWith('cpu-') ? [] : [{ gpuId }],
  };
}

test('GPT-OSS MXFP4 GGUF runs on CPU, Radeon and CUDA without substituting Q4_K_M', () => {
  for (const [modelId, gpuId] of [
    ['gpt-oss-20b', 'cpu-ram-64'],
    ['gpt-oss-20b', 'rx-7900-xtx-24'],
    ['gpt-oss-20b', 'rtx-4060-laptop-8'],
    ['gpt-oss-120b', 'dgx-spark-128'],
  ]) {
    const sim = simulateRigRun(rig(gpuId), model(modelId), { ...config, quantId: 'mxfp4' });
    assert.equal(sim.unsupportedReason, null, gpuId);
    assert.ok(sim.estimatedTokPerSec > 0);
    assert.ok(
      getAllowedQuantsForEngineOnRig(sim.topology, sim.engine, sim.model).includes('mxfp4'),
    );
    const state = {
      ...DEFAULT_CALCULATOR_STATE,
      modelId,
      gpuId,
      runtime: 'llamacpp',
      quantId: 'mxfp4',
      contextLength: 1024,
    } as const;
    assert.ok(compatibleCalculatorChoices(state).quantIds.includes('mxfp4'));
    const calc = calculateVramBreakdown(state);
    assert.equal(calc.unsupportedReason, null);
    assert.equal(calc.hardwarePrecisionWarning, null);
    for (const target of [sim.runCommand, calc.runCommand]) {
      assert.match(target, /-m "path\/to\/gpt-oss-(?:20|120)b-MXFP4\.gguf"/);
      assert.doesNotMatch(target, /-hf|Q4_K_M/);
    }
  }
});

test('llama.cpp NVFP4 requires a matching Qwen model, CUDA and Blackwell hardware', () => {
  const qwen = model('qwen-3.6-27b');
  const quant = getLabQuantFormat('nvfp4');
  const engine = getInferenceEngine('llamacpp');
  assert.match(formatIssue(engine, quant, 'fp16', qwen, 'vulkan')!, /CUDA/);
  assert.equal(formatIssue(engine, quant, 'fp16', qwen, 'cuda'), null);
  for (const gpuId of ['rtx-5090-32', 'rtx-4090-24', 'cpu-ram-64']) {
    const allowed = gpuId === 'rtx-5090-32';
    const sim = simulateRigRun(rig(gpuId), qwen, { ...config, quantId: 'nvfp4' });
    const state = {
      ...DEFAULT_CALCULATOR_STATE,
      modelId: qwen.id,
      gpuId,
      quantId: 'nvfp4',
      runtime: 'llamacpp',
      contextLength: 1024,
    } as const;
    const calc = calculateVramBreakdown(state);
    assert.equal(sim.engineCompatible, allowed);
    assert.equal(calc.unsupportedReason === null, allowed);
    assert.equal(
      getAllowedQuantsForEngineOnRig(sim.topology, engine, qwen).includes('nvfp4'),
      allowed,
    );
    assert.equal(compatibleCalculatorChoices(state).quantIds.includes('nvfp4'), allowed);
    for (const target of [sim.runCommand, calc.runCommand]) {
      if (allowed) assert.match(target, /-m "path\/to\/qwen-3.6-27b-NVFP4\.gguf"/);
      else assert.doesNotMatch(target, /llama-cli|llama-server/);
    }
  }
  for (const quantId of ['nvfp4', 'mxfp4', 'native'] as const) {
    const sim = simulateRigRun(rig('rtx-5090-32'), model('llama-3.1-8b'), { ...config, quantId });
    assert.equal(sim.engineCompatible, false);
    assert.doesNotMatch(sim.runCommand, /llama-cli|llama-server/);
  }
});

test('installing a Blackwell GPU does not enable the NVFP4 profile on CPU or Vulkan', () => {
  const qwen = model('qwen-3.6-27b');
  const gpuId = 'rtx-5090-32';
  const system = rig(gpuId);
  const run = { ...config, quantId: 'nvfp4' } as const;
  const forced = simulateRigRun(system, qwen, { ...run, offloadMode: 'cpu_only' });
  const spilled = simulateRigRun({ ...system, gpus: [{ gpuId, customVramGB: 2 }] }, qwen, {
    ...run,
    contextLength: 8192,
    offloadMode: 'layer_offload',
  });
  assert.equal(spilled.offloadLayersUsed, qwen.layers);
  const vulkan = simulateRigRun({ ...system, llamaBackend: 'vulkan' }, qwen, run);
  const state = {
    ...DEFAULT_CALCULATOR_STATE,
    gpuId,
    modelId: qwen.id,
    runtime: 'llamacpp',
    quantId: 'nvfp4',
    offloadLayers: qwen.layers,
  } as const;
  assert.ok(!compatibleCalculatorChoices(state).quantIds.includes('nvfp4'));
  for (const result of [forced, spilled, vulkan, calculateVramBreakdown(state)]) {
    assert.match(result.unsupportedReason ?? '', /NVFP4/);
    assert.doesNotMatch(result.runCommand, /llama-cli|llama-server/);
  }
});

test('a file-only GGUF recipe keeps its byte inventory and all shard instructions', () => {
  const source = file();
  const header = readGgufHeader(source.headerBytes, source.fileSize);
  const parsed = modelFromGguf(source.repoId, source.revision, { ...source, header });
  const gguf = {
    ...parsed.gguf!,
    quantId: 'native',
    quantLabel: 'Q4_0',
    shardCount: 2,
    filename: 'model-00001-of-00002.gguf',
  } as const;
  const customModel = { ...parsed, gguf, nativeQuantId: 'native' } as const;
  const imported = resolveModel('custom', customModel);
  assert.equal(computeInferenceWeightBuckets(imported, 'native').gguf, gguf);
  const sim = simulateRigRun(rig('rtx-5090-32'), imported, { ...config, quantId: 'native' });
  const calc = calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    modelId: 'custom',
    customModel,
    quantId: 'native',
    contextLength: 1024,
  });
  for (const result of [sim, calc]) {
    assert.equal(result.unsupportedReason, null);
    assert.match(result.effectiveQuantLabel, /Q4_0/);
    assert.match(result.runCommand, /place all parts in the same directory/);
    assert.match(result.runCommand, /-m "path\/to\/model-00001-of-00002\.gguf"/);
  }
});
