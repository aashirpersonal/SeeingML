// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { moeLayerUnits, planResidentMoe } from '../../inference/llamaMoe';
import { moeWeightLayout, residentMoeProfile } from '../../inference/moeWeights';
import { layerSplitUnits } from '../../inference/devicePlan';
import { MODEL_PRESETS, calculateVramBreakdown, readCalculatorSetup } from '../llmVramEngine';
import { simulateRigRun, type RigSpec, classifyRigPlacement } from '../rigPhysicsEngine';
import { buildRigCalculatorLink } from '../rigCalculatorLink';

const mix = MODEL_PRESETS.find((m) => m.id === 'mixtral-8x7b')!;
const qwen = MODEL_PRESETS.find((m) => m.id === 'qwen-3-30b-a3b')!;
const rig: RigSpec = {
  gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-4080-16' }],
  hostRamGB: 64,
  cpuFamilyId: 'ryzen_7000_9000',
  osEnv: 'linux_headless',
  storageTier: 'nvme4',
};
const config = {
  engineId: 'llamacpp',
  quantId: 'q6_k',
  offloadMode: 'vram_only',
  contextLength: 16384,
  kvPrecisionId: 'fp16',
  batchSize: 1,
  forceAllGpus: true,
  speculativeMode: 'off',
} as const;

test('native default recipes price all expert banks, per-tensor tail and router', () => {
  const quants = ['fp16', 'q8_0', 'q6_k', 'q4_k_m'];
  for (const [model, payloads, padding] of [
    [mix, [93408215040, 49625579520, 38380077056, 28447727616], [0, 0, 0, 0]],
    [qwen, [61089832960, 32477962240, 25086562304, 18550716416], [0, 18432, 12288, 12288]],
  ] as const) {
    for (const [i, quant] of quants.entries()) {
      const p = residentMoeProfile(model, quant, 'fp16')!;
      const w = moeWeightLayout(p);
      assert.equal(w.payloadBytes, payloads[i]);
      assert.equal(w.paddingBytes, padding[i]);
      assert.equal(w.routerBytesPerBlock, model.hiddenDim * model.numExperts! * 4);
      assert.equal(
        w.activeExpertBytes * model.numExperts!,
        w.storedExpertBytes * model.expertsPerTok!,
      );
      assert.equal(w.expertWidth, model === mix ? 14336 : 768);
      assert.equal(new Set(w.blocks.map((b) => b.bytes)).size, quant === 'q4_k_m' ? 2 : 1);
    }
  }
});

test('the reported pooled Mixtral fit exceeds the first GPU even before scratch', () => {
  for (const offloadMode of ['vram_only', 'layer_offload', 'auto', 'moe_cpu_offload'] as const) {
    const s = simulateRigRun(rig, mix, { ...config, offloadMode });
    const p = s.devicePlan!;
    assert.ok(p.moe);
    assert.equal(s.status, 'oom');
    assert.ok(s.engineCompatible);
    assert.equal(classifyRigPlacement(s).kind, 'oom');
    assert.equal(p.limitingSlot, 0);
    assert.ok(p.requiredBytes < p.usableBytes);
    assert.deepEqual(layerSplitUnits(p), [21, 12]);
    const first = p.devices[0].memory;
    assert.ok(
      first.allocations.weightsBytes + first.allocations.cacheBytes > first.budget.usableBytes,
    );
    assert.equal(first.allocations.cacheBytes, 21 * 16384 * 8 * 128 * 4);
    assert.equal(p.hostWeightsBytes, 107520000);
    assert.equal(s.maxSafeContextTokens, 0);
    assert.equal(buildRigCalculatorLink(s, rig, mix.id).url, null);
    assert.doesNotMatch(s.runCommand, /llama-cli| -hf /);
  }
});

test('idle CUDA card retains its ordinal when a fixed MoE plan masks it', () => {
  const gap = { ...rig, gpus: [rig.gpus[0], { gpuId: 'rtx-2060-6' }, rig.gpus[0]] };
  const s = simulateRigRun(gap, mix, { ...config, forceAllGpus: false });
  assert.deepEqual(s.usedSlotIndices, [0, 2]);
  assert.equal(s.slotAllocations[1].allocatedGB, 0);
  assert.match(s.runCommand, /CUDA_VISIBLE_DEVICES=0,2 llama-cli -m /);
  assert.match(s.runCommand, /--tensor-split 17,16 .*--device CUDA0,CUDA1/);
  assert.equal(buildRigCalculatorLink(s, gap, mix.id).url, null);
});

test('rounded percentages cannot discard a selected GPU or the output', () => {
  assert.deepEqual(moeLayerUnits(32, [0, 80, 20, 0]), [1, 26, 5, 1]);
  assert.deepEqual(moeLayerUnits(32, [61, 39]), [21, 12]);
  assert.equal(moeLayerUnits(32, [0, 0]), null);
  assert.equal(moeLayerUnits(32, [-1, 101]), null);
  const r = { ...rig, gpus: [{ gpuId: 'rtx-pro-6000-96' }, rig.gpus[1]] };
  const s = simulateRigRun(r, qwen, config);
  const req = {
    model: qwen,
    quantId: 'q6_k',
    precision: 'fp16' as const,
    contextLength: 16384,
    engine: s.engine,
    devices: s.topology.activeGpuSlots,
    hostGiB: s.topology.usableHostRamGB,
    ratios: [48, 1],
  };
  const p = planResidentMoe(req)!;
  assert.deepEqual(layerSplitUnits(p), [48, 1]);
  assert.equal(p.devices[1].memory.allocations.weightsBytes, p.moe!.outputBytes);
  assert.equal(p.devices[1].memory.allocations.cacheBytes, 0);
  assert.equal(p.devices[1].layerCount, 0);
  assert.equal(planResidentMoe({ ...req, devices: req.devices.toReversed() }), null);
  assert.equal(planResidentMoe({ ...req, contextLength: 40961 }), null);
});

test('a split change can save the request while leaving the original command limit intact', () => {
  const pair = { ...rig, gpus: [rig.gpus[1], rig.gpus[1]] };
  const cfg = { ...config, quantId: 'q4_k_m' } as const;
  const s = simulateRigRun(pair, mix, { ...cfg, contextLength: 8192 });
  const next = { ...cfg, contextLength: s.maxSafeContextTokens + 1 };
  const repaired = simulateRigRun(pair, mix, next);
  assert.equal(s.tensorSplitArg, '17,16');
  assert.equal(repaired.tensorSplitArg, '16,17');
  assert.notEqual(repaired.status, 'oom');
  assert.ok(repaired.maxSafeContextTokens > s.maxSafeContextTokens);
  const frozen = planResidentMoe({
    model: mix,
    quantId: cfg.quantId,
    engine: s.engine,
    contextLength: next.contextLength,
    precision: 'fp16',
    hostGiB: s.topology.usableHostRamGB,
    devices: s.topology.activeGpuSlots,
    ratios: [17, 16],
  })!;
  assert.equal(frozen.status, 'oom');
  assert.equal(frozen.maxContext, s.maxSafeContextTokens);
  const link = buildRigCalculatorLink(repaired, pair, mix.id);
  assert.ok(link.url);
  const setup = readCalculatorSetup(new URL(link.url, 'https://seeingml.com').search);
  const calc = calculateVramBreakdown(setup.state);
  assert.deepEqual(calc.devicePlan, repaired.devicePlan);
  assert.equal(calc.runCommand, repaired.runCommand);
  assert.equal(buildRigCalculatorLink(repaired, pair, qwen.id).url, null);
});

test('reject unsupported profile shapes and keep speculative or real CPU offload separate', () => {
  assert.equal(residentMoeProfile({ ...qwen, numExperts: 64 }, 'q6_k', 'fp16'), null);
  assert.equal(residentMoeProfile({ ...qwen, tieWordEmbeddings: true }, 'q6_k', 'fp16'), null);
  assert.equal(residentMoeProfile(qwen, 'q6_k', 'fp8'), null);
  const large = simulateRigRun(rig, qwen, { ...config, contextLength: 40961 });
  assert.equal(large.engineCompatible, false);
  assert.equal(large.maxSafeContextTokens, 0);
  assert.doesNotMatch(large.runCommand, /llama-cli/);
  const cpu = simulateRigRun(rig, mix, {
    ...config,
    quantId: 'fp16',
    offloadMode: 'moe_cpu_offload',
  });
  assert.ok(cpu.moeOffloadLayersUsed > 0);
  assert.equal(cpu.devicePlan, null);
  const draft = simulateRigRun(rig, qwen, { ...config, speculativeMode: 'dflash' });
  assert.equal(draft.devicePlan, null);
});
