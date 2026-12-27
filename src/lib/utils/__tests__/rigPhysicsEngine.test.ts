// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  DEFAULT_CALCULATOR_STATE,
  INFERENCE_ENGINE_CATALOG,
  MODEL_PRESETS,
  calculateVramBreakdown,
  type InferenceEngineId,
  type ModelPreset,
} from '../llmVramEngine';
import {
  classifyRigPlacement,
  computeLabWeightBuckets,
  evaluateEngineEligibility,
  pcieEffectiveDmaGBs,
  resolveRigTopology,
  simulateRigRun,
  type LabQuantId,
  type RigSpec,
} from '../rigPhysicsEngine';

const EM_DASH = '\u2014';

function getModel(id: string): ModelPreset {
  const found = MODEL_PRESETS.find((m) => m.id === id);
  assert.ok(found, `Expected model preset "${id}" in MODEL_PRESETS`);
  return found;
}

// ─── Test 1: Homogeneous 1x RTX 4090 Baseline Parity with llmVramEngine.ts ───

test('1. Homogeneous 1x RTX 4090 matches llmVramEngine.ts baseline closely', () => {
  const rig: RigSpec = {
    label: 'Single RTX 4090 Linux Server',
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4090-24' }],
  };
  const model = getModel('llama-3.1-8b');
  const rigRes = simulateRigRun(rig, model, {
    engineId: 'llamacpp',
    quantId: 'fp16',
    kvPrecisionId: 'fp16',
    contextLength: 16384,
    promptTokens: 16384, // Compare both tools at a full window.
    batchSize: 1,
    offloadMode: 'auto',
    offloadTables: false,
    kvStreaming: false,
    speculativeMode: 'off',
  });
  const baseRes = calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    modelId: 'llama-3.1-8b',
    quantId: 'fp16',
    kvPrecisionId: 'fp16',
    contextLength: 16384,
    gpuId: 'rtx-4090-24',
    gpuCount: 1,
    runtime: 'llamacpp',
  });

  assert.equal(rigRes.status, 'fit');
  assert.equal(rigRes.parallelismMode, 'single_gpu');
  assert.equal(rigRes.resolvedOffloadMode, 'vram_only');
  // Usable VRAM = 24 - 0.20 (linux_headless reserve) = 23.80 GiB
  assert.equal(rigRes.usableVramPoolGB, 23.8);
  // Exact weight, KV, runtime, and total VRAM parity with llmVramEngine.ts
  assert.ok(
    Math.abs(rigRes.gpuWeightsGB - baseRes.gpuWeightsGB) <= 0.02,
    `gpuWeightsGB ${rigRes.gpuWeightsGB} vs ${baseRes.gpuWeightsGB}`,
  );
  assert.ok(
    Math.abs(rigRes.kvCacheGB - baseRes.kvCacheGB) <= 0.02,
    `kvCacheGB ${rigRes.kvCacheGB} vs ${baseRes.kvCacheGB}`,
  );
  assert.ok(
    Math.abs(rigRes.totalVramUsedGB - baseRes.totalVramGB) <= 0.05,
    `totalVramUsedGB ${rigRes.totalVramUsedGB} vs ${baseRes.totalVramGB}`,
  );
  // Decode throughput parity within 2%
  assert.ok(
    baseRes.estimatedTokPerSec !== null &&
      Math.abs(rigRes.estimatedTokPerSec - baseRes.estimatedTokPerSec) /
        baseRes.estimatedTokPerSec <=
        0.02,
    `tok/s ${rigRes.estimatedTokPerSec} vs baseline ${baseRes.estimatedTokPerSec}`,
  );
  // Latency waterfall must sum to totalStepMs cleanly
  const wf = rigRes.latencyWaterfall;
  const wfSum =
    wf.gpuReadMs +
    wf.interGpuXferMs +
    wf.cpuRamMs +
    wf.pcieDmaMs +
    wf.ssdSpillMs +
    wf.overheadMs;
  assert.ok(Math.abs(wfSum - wf.totalStepMs) <= 0.05, `waterfall sum ${wfSum} vs ${wf.totalStepMs}`);
  assert.equal(wf.primaryBottleneck, 'gpu_vram_bandwidth');

  // Verify OS reserve differences (Windows WDDM vs Linux Desktop vs Linux Headless)
  const winTop = resolveRigTopology({ ...rig, osEnv: 'windows_wddm' });
  const linDeskTop = resolveRigTopology({ ...rig, osEnv: 'linux_desktop' });
  assert.equal(winTop.slots[0].usableVramGB, 22.9);
  assert.equal(winTop.usableHostRamGB, 58.5);
  assert.equal(linDeskTop.slots[0].usableVramGB, 23.5);
  assert.equal(linDeskTop.usableHostRamGB, 61);
  assert.ok(winTop.power.loadWatts > winTop.power.idleWatts);
  assert.ok(winTop.power.monthlyLoadUsd > winTop.power.monthlyIdleUsd);
});

// ─── Test 2: Frankenstein 1x RTX 4090 + 1x RTX 3060 ──────────────────────────

test('2a. Frankenstein 4090 + 3060 on ~27 GB workload uses fastest-GPU-first packing (~775 GB/s, --tensor-split near 83,17)', () => {
  const rig: RigSpec = {
    label: 'Frankenstein 4090 + 3060',
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-3060-12' }],
  };

  // Qwen 3 32B Q4_K_M (18.52 GB) + 28K FP16 KV (~7.0 GB) + runtime (~1.5 GB) = ~27.0 GB total
  const model32B = getModel('qwen-3-32b');
  const res27 = simulateRigRun(rig, model32B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 28672,
    offloadMode: 'auto',
    offloadTables: false,
    kvStreaming: false,
    speculativeMode: 'off',
  });

  // The fast card is 94.7% full even though the two-card pool is below 86%.
  assert.equal(res27.status, 'tight');
  assert.equal(res27.devicePlan?.devices[0].memory.status, 'tight');
  assert.equal(res27.devicePlan?.devices[1].memory.status, 'fit');
  assert.equal(res27.fastSubsetActive, false);
  assert.equal(res27.tpEligibleForModel, false);
  assert.equal(res27.topology.isHomogeneous, false);
  assert.equal(res27.topology.tpTopologyEligible, false);
  assert.equal(res27.parallelismMode, 'pipeline_split');
  assert.equal(res27.usedPrecision.supportsFp8, false);
  assert.ok(
    res27.warnings.some((w) => /FP8/i.test(w) && /3060/i.test(w)),
    `Expected mixed-arch FP8 downgrade warning, got: ${res27.warnings.join(' | ')}`,
  );

  // Verify fastest-GPU-first fill (~22.8 GB on 4090, ~4.2 GB on 3060 -> ~84/16 or 83/17 & ~760-795 GB/s harmonic BW)
  assert.ok(
    res27.rawHarmonicBandwidthGBs >= 745 && res27.rawHarmonicBandwidthGBs <= 805,
    `Expected raw harmonic BW near 775 GB/s, got ${res27.rawHarmonicBandwidthGBs} GB/s`,
  );
  assert.ok(
    res27.tensorSplitPcts[0] >= 80 && res27.tensorSplitPcts[0] <= 86,
    `Expected 4090 tensor-split pct near 83, got ${res27.tensorSplitPcts.join(',')}`,
  );
  assert.equal(res27.tensorSplitPcts[0] + res27.tensorSplitPcts[1], 100);
  assert.ok(
    res27.runCommand.includes(`--tensor-split ${res27.tensorSplitArg}`),
    `CLI missing --tensor-split: ${res27.runCommand}`,
  );

  // Also check 32K context (~28 GB) and reversed slot order ([3060, 4090] -> split reverses to ~18,82!)
  const res32k = simulateRigRun(rig, model32B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 32768,
  });
  assert.ok(res32k.rawHarmonicBandwidthGBs >= 740 && res32k.rawHarmonicBandwidthGBs <= 795);
  assert.ok(res32k.tensorSplitPcts[0] >= 80 && res32k.tensorSplitPcts[0] <= 85);

  const reversedRig: RigSpec = {
    ...rig,
    gpus: [{ gpuId: 'rtx-3060-12' }, { gpuId: 'rtx-4090-24' }],
  };
  const resRev = simulateRigRun(reversedRig, model32B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 28672,
  });
  // Original slot 0 is now 3060 (~16-18%), slot 1 is 4090 (~82-84%)
  assert.ok(
    resRev.tensorSplitPcts[1] >= 80 && resRev.tensorSplitPcts[0] <= 20,
    `Expected reversed split (~17,83), got ${resRev.tensorSplitArg}`,
  );
  assert.ok(
    Math.abs(resRev.rawHarmonicBandwidthGBs - res27.rawHarmonicBandwidthGBs) <= 20,
    `Harmonic BW should stay fast regardless of PCIe slot order`,
  );
});

test('2b. Frankenstein 4090 + 3060 on ~10 GB workload enforces fast-subset dominance (4090-only + advisory)', () => {
  const rig: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-3060-12' }],
  };
  const model8B = getModel('llama-3.1-8b');

  const fastRes = simulateRigRun(rig, model8B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 16384,
    forceAllGpus: false,
  });
  const forcedRes = simulateRigRun(rig, model8B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 16384,
    forceAllGpus: true,
  });

  assert.equal(fastRes.fastSubsetActive, true);
  assert.deepEqual(fastRes.usedSlotIndices, [0]);
  assert.deepEqual(fastRes.excludedSlotIndices, [1]);
  assert.equal(fastRes.rawHarmonicBandwidthGBs, 1008);
  assert.ok(
    fastRes.estimatedTokPerSec > forcedRes.estimatedTokPerSec * 1.25,
    `4090-only (${fastRes.estimatedTokPerSec}) must clearly beat forced 4090+3060 (${forcedRes.estimatedTokPerSec})`,
  );
  assert.ok(
    fastRes.advisories.some((a) => /hurts decode throughput|fast-subset/i.test(a)),
    `Expected fast-subset advisory, got: ${fastRes.advisories.join(' | ')}`,
  );
  assert.ok(fastRes.runCommand.includes('CUDA_VISIBLE_DEVICES=0'));
  assert.ok(fastRes.runCommand.includes('--main-gpu 0'));
});

// ─── Test 3: Mixed Vendor (NVIDIA + AMD) Vulkan Fallback & CUDA Exclusion ────

test('3. Mixed vendor 1x RTX 4090 + 1x RX 7900 XTX triggers Vulkan fallback and excludes CUDA engines for full span', () => {
  const rig: RigSpec = {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rx-7900-xtx-24' }],
  };
  const top = resolveRigTopology(rig);

  assert.equal(top.isMixedVendor, true);
  assert.deepEqual([...top.vendors].sort(), ['amd', 'nvidia']);
  assert.equal(top.backendMode, 'vulkan_mixed');
  assert.equal(top.backendDecodeEfficiency, 0.84);
  assert.equal(top.backendPrefillEfficiency, 0.78);
  assert.equal(top.tpTopologyEligible, false);

  // Only llama.cpp supports mixed-vendor Vulkan full span; CUDA/ROCm-only engines must be ineligible
  assert.equal(top.engineEligibility.llamacpp.fullMultiGpuSpanEligible, true);
  for (const cudaEngine of [
    'vllm',
    'sglang',
    'trtllm',
    'strata',
    'basalt',
    'exllamav3',
    'ktransformers',
    'ik_llamacpp',
    'ollama',
  ] as const) {
    assert.equal(
      top.engineEligibility[cudaEngine].fullMultiGpuSpanEligible,
      false,
      `${cudaEngine} should not be eligible for full mixed-vendor multi-GPU span`,
    );
  }

  // Simulate a 32B Q4 + 32K FP16 workload spanning both GPUs: llama.cpp works via Vulkan, vLLM flags incompatible
  const model32B = getModel('qwen-3-32b');
  const llamaRes = simulateRigRun(rig, model32B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 32768,
  });
  const vllmRes = simulateRigRun(rig, model32B, {
    engineId: 'vllm',
    quantId: 'fp8',
    kvPrecisionId: 'fp16',
    contextLength: 32768,
    forceAllGpus: true,
  });

  assert.equal(llamaRes.engineCompatible, true);
  assert.equal(llamaRes.status, 'fit');
  assert.equal(vllmRes.engineCompatible, false);
  // Vulkan decode speed should reflect the 0.84x penalty vs homogeneous 2x RTX 4090 pipeline split
  const homoRig: RigSpec = {
    ...rig,
    gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-4090-24' }],
  };
  const homoRes = simulateRigRun(homoRig, model32B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 32768,
  });
  assert.ok(
    llamaRes.estimatedTokPerSec < homoRes.estimatedTokPerSec * 0.9,
    `Mixed-vendor Vulkan (${llamaRes.estimatedTokPerSec}) should be slower than native CUDA 2x 4090 (${homoRes.estimatedTokPerSec})`,
  );
});

// ─── Test 4: Laptop + TB4 eGPU & Physical PCIe Lane Clamping ─────────────────

test('4. Laptop + TB4 eGPU runs full speed in-VRAM but throttles sharply on spill (plus PCIe x8 card clamping)', () => {
  const tb4Rig: RigSpec = {
    osEnv: 'windows_wddm',
    cpuFamilyId: 'intel_core_12_14_ultra',
    hostRamGB: 32,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4090-24', linkType: 'tb4_egpu' }],
  };
  const internalRig: RigSpec = {
    ...tb4Rig,
    gpus: [{ gpuId: 'rtx-4090-24', linkType: 'pcie4_x16' }],
  };

  // In-VRAM workload: Llama 3.1 8B Q4 fits completely inside 24 GB VRAM
  const model8B = getModel('llama-3.1-8b');
  const inVramTb4 = simulateRigRun(tb4Rig, model8B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
  });
  const inVramPcie = simulateRigRun(internalRig, model8B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
  });
  assert.equal(inVramTb4.hostToGpuDmaBwGBs, 3.2);
  assert.equal(inVramTb4.resolvedOffloadMode, 'vram_only');
  assert.ok(
    inVramTb4.estimatedTokPerSec >= inVramPcie.estimatedTokPerSec * 0.95,
    `TB4 in-VRAM (${inVramTb4.estimatedTokPerSec}) should stay >=95% of internal PCIe (${inVramPcie.estimatedTokPerSec})`,
  );

  // Spilling workload: Llama 3.3 70B Q4 spills heavily into Host RAM -> TB4 throttles sharply!
  const model70B = getModel('llama-3.3-70b');
  const spillTb4 = simulateRigRun(tb4Rig, model70B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    offloadMode: 'layer_offload',
  });
  const spillPcie = simulateRigRun(internalRig, model70B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    offloadMode: 'layer_offload',
  });
  assert.ok(
    spillTb4.estimatedTokPerSec < spillPcie.estimatedTokPerSec * 0.3,
    `TB4 spill (${spillTb4.estimatedTokPerSec}) must throttle sharply vs internal PCIe (${spillPcie.estimatedTokPerSec})`,
  );
  assert.equal(spillTb4.latencyWaterfall.primaryBottleneck, 'pcie_dma');
  assert.ok(spillTb4.warnings.some((w) => /eGPU|DMA/i.test(w)));

  // Physical PCIe lane clamping check: RTX 4060 Ti (16 GB) is physically PCIe 4.0 x8 even in a PCIe 5.0 x16 slot!
  const clampedTop = resolveRigTopology({
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 32,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4060-ti-16', linkType: 'pcie5_x16' }],
  });
  assert.equal(clampedTop.slots[0].cardMaxPcieBwGBs, pcieEffectiveDmaGBs(4, 8));
  assert.equal(clampedTop.slots[0].effectiveLinkBwGBs, 13.5);
  assert.ok(clampedTop.slots[0].linkClampedReason !== null);
});

// ─── Test 5: 2-Socket EPYC / Xeon AMX Server (NUMA & KTransformers Boost) ───

test('5. 2-socket EPYC and Xeon AMX servers verify NUMA-aware vs NUMA-unaware BW and KTransformers AMX prefill boost', () => {
  const epycAwareRig: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    cpuOverrides: { sockets: 2, numaMode: 'numa_aware' },
    hostRamGB: 512,
    storageTier: 'nvme5',
    gpus: [],
  };
  const epycUnawareRig: RigSpec = {
    ...epycAwareRig,
    cpuOverrides: { sockets: 2, numaMode: 'numa_unaware' },
  };
  const deepseek = getModel('deepseek-r1-671b');

  const awareRes = simulateRigRun(epycAwareRig, deepseek, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
  });
  const unawareRes = simulateRigRun(epycUnawareRig, deepseek, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
  });

  assert.ok(
    awareRes.topology.effectiveHostRamBwGBs > unawareRes.topology.effectiveHostRamBwGBs * 1.35,
    `NUMA-aware BW (${awareRes.topology.effectiveHostRamBwGBs}) should exceed unaware (${unawareRes.topology.effectiveHostRamBwGBs})`,
  );
  assert.ok(
    awareRes.estimatedTokPerSec > unawareRes.estimatedTokPerSec * 1.25,
    `NUMA-aware decode (${awareRes.estimatedTokPerSec}) should beat NUMA-unaware (${unawareRes.estimatedTokPerSec})`,
  );
  assert.ok(awareRes.runCommand.includes('--numa distribute'));
  assert.ok(unawareRes.warnings.some((w) => /NUMA-unaware/i.test(w)));

  // KTransformers on 2S Intel Xeon AMX + RTX 4090 vs 2S AMD EPYC AVX-512 + RTX 4090
  const xeonKtRig: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'intel_xeon_server',
    cpuOverrides: { sockets: 2, numaMode: 'numa_aware' },
    hostRamGB: 512,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-4090-24' }],
  };
  const epycKtRig: RigSpec = {
    ...xeonKtRig,
    cpuFamilyId: 'amd_epyc_server',
  };
  const xeonKt = simulateRigRun(xeonKtRig, deepseek, {
    engineId: 'ktransformers',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    promptTokens: 2048,
  });
  const epycKt = simulateRigRun(epycKtRig, deepseek, {
    engineId: 'ktransformers',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    promptTokens: 2048,
  });
  const xeonLlamaMoe = simulateRigRun(xeonKtRig, deepseek, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    promptTokens: 2048,
    offloadMode: 'moe_cpu_offload',
  });

  assert.equal(xeonKt.engineCompatible, true);
  assert.equal(xeonKt.topology.cpuSimdClass, 'amx');
  assert.ok(
    xeonKt.prefillTokPerSec > epycKt.prefillTokPerSec * 1.5,
    `Xeon AMX KTransformers prefill (${xeonKt.prefillTokPerSec}) should strongly beat EPYC AVX-512 (${epycKt.prefillTokPerSec})`,
  );
  assert.ok(
    xeonKt.prefillTokPerSec > xeonLlamaMoe.prefillTokPerSec * 1.4,
    `KTransformers AMX prefill (${xeonKt.prefillTokPerSec}) should beat generic llama.cpp (${xeonLlamaMoe.prefillTokPerSec})`,
  );
  assert.ok(
    xeonKt.estimatedTokPerSec > xeonLlamaMoe.estimatedTokPerSec * 1.2,
    `KTransformers hybrid decode (${xeonKt.estimatedTokPerSec}) should beat generic llama.cpp (${xeonLlamaMoe.estimatedTokPerSec})`,
  );
  assert.ok(xeonKt.runCommand.includes('ktransformers'));
});

// ─── Test 6: Blackwell RTX 5090 (Basalt NVFP4 + MTP/DFlash2) & Apple M4/M5 Max ─

test('6. Blackwell RTX 5090 verifies Basalt NVFP4 + MTP/DFlash2; Apple M4/M5 Max verifies MLX + MTP', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const rig5090: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-5090-32' }],
  };

  const bOff = simulateRigRun(rig5090, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 32768,
    speculativeMode: 'off',
  });
  const bMtp = simulateRigRun(rig5090, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 32768,
    speculativeMode: 'mtp',
    speculativeWorkload: 'code',
  });
  const bDflash2 = simulateRigRun(rig5090, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 32768,
    speculativeMode: 'dflash',
    speculativeWorkload: 'code',
  });

  assert.equal(bOff.engineCompatible, true);
  assert.equal(bOff.status, 'fit');
  assert.equal(bOff.usedPrecision.supportsNvfp4, true);
  assert.ok(bMtp.estimatedTokPerSec > bOff.estimatedTokPerSec * 1.35);
  assert.ok(bDflash2.estimatedTokPerSec > bMtp.estimatedTokPerSec);
  assert.ok(bMtp.runCommand.includes('basalt serve') && bMtp.runCommand.includes('--drafter mtp --spec'));
  assert.ok(bMtp.runCommand.includes('--ple-io ram'));
  assert.ok(bDflash2.runCommand.includes('--drafter dflash2 --spec'));

  // Basalt must be marked ineligible on non-Blackwell RTX 4090
  const top4090 = resolveRigTopology({ ...rig5090, gpus: [{ gpuId: 'rtx-4090-24' }] });
  assert.equal(top4090.engineEligibility.basalt.eligible, false);

  // Apple M4 Max 128 GB & M5 Max 128 GB with MLX + MTP + unifiedOverride
  const m4Rig: RigSpec = {
    osEnv: 'macos_metal',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 128,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'm4-max-128' }],
    unifiedOverride: false,
  };
  const m5Rig: RigSpec = {
    ...m4Rig,
    gpus: [{ gpuId: 'm5-max-128' }],
    unifiedOverride: true,
  };

  const m4Off = simulateRigRun(m4Rig, qwen4, {
    engineId: 'mlx',
    quantId: 'mlx_4bit',
    kvPrecisionId: 'q8',
    contextLength: 32768,
    speculativeMode: 'off',
  });
  const m4Mtp = simulateRigRun(m4Rig, qwen4, {
    engineId: 'mlx',
    quantId: 'mlx_4bit',
    kvPrecisionId: 'q8',
    contextLength: 32768,
    speculativeMode: 'mtp',
    speculativeWorkload: 'code',
  });
  const m5Mtp = simulateRigRun(m5Rig, qwen4, {
    engineId: 'mlx',
    quantId: 'mxfp4',
    kvPrecisionId: 'q8',
    contextLength: 32768,
    speculativeMode: 'mtp',
    speculativeWorkload: 'code',
  });

  assert.equal(m4Off.engineCompatible, true);
  assert.equal(m4Off.usableVramPoolGB, 96);
  assert.equal(m5Mtp.usableVramPoolGB, 112.64);
  assert.equal(m5Mtp.usedPrecision.supportsMxfp4, true);
  assert.ok(
    m4Mtp.estimatedTokPerSec > m4Off.estimatedTokPerSec * 1.35,
    `M4 Max MLX MTP (${m4Mtp.estimatedTokPerSec}) should accelerate over OFF (${m4Off.estimatedTokPerSec})`,
  );
  assert.ok(
    m5Mtp.estimatedTokPerSec > m4Mtp.estimatedTokPerSec,
    `M5 Max (${m5Mtp.estimatedTokPerSec}) should outpace M4 Max (${m4Mtp.estimatedTokPerSec})`,
  );
  assert.ok(m4Mtp.runCommand.includes('mlx_lm.server'));
  assert.ok(m4Mtp.runCommand.includes('--draft-model auto'));
  assert.match(m5Mtp.runCommand, /Metal memory on each host/);
  assert.doesNotMatch(m5Mtp.runCommand, /sudo|wired_limit_mb=/);
});

// ─── Test 7: REAL-HARDWARE MTP CALIBRATION #1 (RTX 5060 Ti 16GB + Basalt) ───

test('7. REAL-HARDWARE MTP CALIBRATION #1: Qwen4-35B-A3B NVFP4 on RTX 5060 Ti 16GB + 128GB DDR4 (Basalt, 64K Q4 KV, Batch 4, MTP Code)', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const rig5060Ti: RigSpec = {
    label: 'RTX 5060 Ti 16GB + 128GB DDR4',
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_3000_5000',
    cpuOverrides: { ramGen: 'ddr4', channels: 2 },
    hostRamGB: 128,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-5060-ti-16' }],
  };

  const res = simulateRigRun(rig5060Ti, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 65536,
    promptTokens: 2048, // Short-prompt streaming with the remaining context reserved.
    batchSize: 4,
    offloadMode: 'auto',
    offloadTables: true,
    kvStreaming: false,
    speculativeMode: 'mtp',
    speculativeWorkload: 'code',
  });

  // Never double-count Basalt base kernel efficiency (stays ~1.12x)
  assert.ok(
    res.engine.baseDecodeEfficiency >= 1.05 && res.engine.baseDecodeEfficiency <= 1.15,
    `Basalt baseDecodeEfficiency (${res.engine.baseDecodeEfficiency}) must not double-count MTP`,
  );
  assert.equal(res.status, 'fit');
  assert.equal(res.resolvedOffloadMode, 'moe_cache');
  assert.equal(res.nvmeExpertSpillGB, 0);
  assert.equal(res.mtpHeadVramGB, 0.26); // Packaged MTP sections including the three HC pairs

  // Calibrated real-hardware assertion: ~80-100 tok/s/stream (~320-400 tok/s aggregate across Batch 4)
  assert.ok(
    res.estimatedTokPerSec >= 80 && res.estimatedTokPerSec <= 100,
    `Expected ~80-100 tok/s/stream, got ${res.estimatedTokPerSec} tok/s/stream`,
  );
  assert.ok(
    res.batchedTokPerSec >= 320 && res.batchedTokPerSec <= 400,
    `Expected ~320-400 tok/s total, got ${res.batchedTokPerSec} tok/s total`,
  );
  assert.ok(
    res.speculative.netMultiplier > 1.2 && res.speculative.netMultiplier < 2.2,
    `Realistic MTP multiplier on 16GB MoE streaming Batch 4 should be 1.2x-2.2x, got ${res.speculative.netMultiplier}x`,
  );
  assert.ok(res.runCommand.includes('--ple-io ram'));
  assert.ok(res.runCommand.includes('--drafter mtp --spec 4'));

  // Verify Windows WDDM variant also stays in calibrated envelope
  const resWin = simulateRigRun(
    { ...rig5060Ti, osEnv: 'windows_wddm' },
    qwen4,
    {
      engineId: 'basalt',
      quantId: 'nvfp4',
      kvPrecisionId: 'q4',
      contextLength: 65536,
      promptTokens: 2048, // Short-prompt streaming with the remaining context reserved.
      batchSize: 4,
      offloadMode: 'auto',
      offloadTables: true,
      speculativeMode: 'mtp',
      speculativeWorkload: 'code',
    },
  );
  assert.ok(
    resWin.estimatedTokPerSec >= 78 && resWin.estimatedTokPerSec <= 100,
    `Windows 5060 Ti calibrated speed out of range: ${resWin.estimatedTokPerSec}`,
  );
});

// ─── Test 8: REAL-HARDWARE MTP CALIBRATION #2 (RTX 4070 Laptop 8GB) ──────────

test('8. REAL-HARDWARE MTP CALIBRATION #2: Qwen4-35B-A3B IQ2_S on RTX 4070 Laptop 8GB + 16GB RAM (ClassLRU & Strata, MTP ON vs OFF)', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const laptopWin: RigSpec = {
    label: 'RTX 4070 Laptop 8GB + 16GB RAM (Windows)',
    osEnv: 'windows_wddm',
    cpuFamilyId: 'intel_core_12_14_ultra',
    hostRamGB: 16,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4070-laptop-8' }],
  };
  const laptopLin: RigSpec = { ...laptopWin, osEnv: 'linux_desktop' };

  for (const [label, rig, engineId] of [
    ['Windows ClassLRU', laptopWin, 'llamacpp'],
    ['Linux ClassLRU', laptopLin, 'llamacpp'],
    ['Windows Strata', laptopWin, 'strata'],
    ['Linux Strata', laptopLin, 'strata'],
  ] as const) {
    const offRes = simulateRigRun(rig, qwen4, {
      engineId,
      quantId: 'iq2_s',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      offloadMode: 'moe_cache',
      offloadTables: true,
      speculativeMode: 'off',
    });
    const onRes = simulateRigRun(rig, qwen4, {
      engineId,
      quantId: 'iq2_s',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      offloadMode: 'moe_cache',
      offloadTables: true,
      speculativeMode: 'mtp',
      speculativeWorkload: 'code',
    });

    // 1. MTP head VRAM MUST be deducted directly from hotExpertCacheGB BEFORE sizing cache
    // On IQ2_S, quantized 1-head MoE MTP footprint is realistically ~0.45-0.80 GB (not inflated to 4.8 bpw)
    assert.ok(
      onRes.mtpHeadVramGB >= 0.45 && onRes.mtpHeadVramGB <= 0.80,
      `${label}: expected IQ2_S mtpHeadVramGB in 0.45-0.80 GB, got ${onRes.mtpHeadVramGB} GB`,
    );
    assert.ok(
      onRes.hotExpertCacheGB < offRes.hotExpertCacheGB - 0.4,
      `${label}: MTP ON hotExpertCacheGB (${onRes.hotExpertCacheGB}) must be strictly smaller than OFF (${offRes.hotExpertCacheGB})`,
    );
    assert.ok(
      Math.abs(offRes.hotExpertCacheGB - onRes.hotExpertCacheGB - onRes.mtpHeadVramGB) <= 0.05,
      `${label}: hot cache drop (${offRes.hotExpertCacheGB - onRes.hotExpertCacheGB}) should match mtpHeadVramGB (${onRes.mtpHeadVramGB})`,
    );

    // 2. Coupon-collector verification amplifies unique experts & cold misses without runaway triple-compounding
    assert.ok(
      onRes.speculative.verifyStepUniqueExperts > onRes.speculative.singleStepUniqueExperts * 3,
      `${label}: verifyStepUniqueExperts (${onRes.speculative.verifyStepUniqueExperts}) must amplify over singleStep (${onRes.speculative.singleStepUniqueExperts})`,
    );
    assert.ok(
      onRes.speculative.missAmplificationRatio >= 3.0 && onRes.speculative.missAmplificationRatio <= 6.5,
      `${label}: expected non-compounded cold-miss amplification in 3.0x-6.5x, got ${onRes.speculative.missAmplificationRatio}x`,
    );

    // 3. Net MTP multiplier on VRAM-starved 8 GB streaming rig MUST be realistically flat or slightly slower (~0.70x-1.00x)
    assert.ok(
      onRes.speculative.netMultiplier >= 0.70 && onRes.speculative.netMultiplier <= 1.0,
      `${label}: expected netMultiplier in 0.70x-1.00x on 8GB tight cache, got ${onRes.speculative.netMultiplier}x (OFF=${offRes.estimatedTokPerSec}, ON=${onRes.estimatedTokPerSec})`,
    );

    // 4. Explicit tight-cache MTP warning MUST be emitted
    assert.equal(onRes.speculative.isTightCacheDegraded, true);
    assert.ok(
      onRes.warnings.some((w) => /tight-cache/i.test(w) && /MTP/i.test(w)),
      `${label}: expected explicit tight-cache MTP warning, got: ${onRes.warnings.join(' | ')}`,
    );
  }
});

// ─── Test 9: Prose (~0.60) vs Code (~0.80) Acceptance Rate Difference ────────

test('9. Speculative decoding verifies Prose (alpha ~0.60) vs Code (alpha ~0.80) acceptance rate and speed gap', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const rig5090: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-5090-32' }],
  };

  const codeRes = simulateRigRun(rig5090, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 32768,
    speculativeMode: 'mtp',
    speculativeWorkload: 'code',
  });
  const proseRes = simulateRigRun(rig5090, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 32768,
    speculativeMode: 'mtp',
    speculativeWorkload: 'prose',
  });

  assert.ok(Math.abs(codeRes.speculative.acceptanceRate - 0.8) <= 0.02);
  assert.ok(Math.abs(proseRes.speculative.acceptanceRate - 0.6) <= 0.02);
  assert.ok(codeRes.speculative.expectedAcceptedTokens > proseRes.speculative.expectedAcceptedTokens * 1.35);
  assert.ok(
    codeRes.estimatedTokPerSec > proseRes.estimatedTokPerSec * 1.3,
    `Code MTP (${codeRes.estimatedTokPerSec}) should strongly outpace Prose MTP (${proseRes.estimatedTokPerSec})`,
  );
});

// ─── Test 10: Prefill / TTFT Monotonicity & SWA/Hybrid/DSA FLOP Savings ──────

test('10. Prefill / TTFT is strictly monotonic with prompt length and captures SWA/Hybrid/DSA FLOP savings', () => {
  const rig4090: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-4090-24' }],
  };
  const llama8B = getModel('llama-3.1-8b');
  const promptSizes = [512, 2048, 8192, 32768];
  const ttfts = promptSizes.map(
    (p) =>
      simulateRigRun(rig4090, llama8B, {
        engineId: 'llamacpp',
        quantId: 'q4_k_m',
        kvPrecisionId: 'fp16',
        contextLength: 65536,
        promptTokens: p,
      }).ttftSeconds,
  );
  for (let i = 1; i < ttfts.length; i++) {
    assert.ok(
      ttfts[i] > ttfts[i - 1],
      `TTFT must be strictly increasing with prompt length: ${ttfts.join(' -> ')}`,
    );
  }

  // SWA (Gemma 4 26B-A4B, 5:1 local@1024) at 32K prompt must show major attention FLOP savings
  const gemmaSwa = getModel('gemma-4-26b-a4b');
  const swaRes = simulateRigRun(rig4090, gemmaSwa, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 65536,
    promptTokens: 32768,
  });
  assert.ok(
    swaRes.prefillAttentionFlopsSavedPct >= 65,
    `Expected SWA attention FLOP savings >= 65% at 32K, got ${swaRes.prefillAttentionFlopsSavedPct}%`,
  );

  // Hybrid 3:1 DeltaNet + DSA (Qwen4 35B-A3B, attnRatio=0.25, topK=2048) at 32K prompt
  const qwen4 = getModel('qwen-4-35b-a3b');
  const hybridDsaRes = simulateRigRun(rig4090, qwen4, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q4',
    contextLength: 65536,
    promptTokens: 32768,
    offloadTables: true,
  });
  assert.ok(
    hybridDsaRes.prefillAttentionFlopsSavedPct >= 75,
    `Expected Hybrid+DSA attention FLOP savings >= 75% at 32K, got ${hybridDsaRes.prefillAttentionFlopsSavedPct}%`,
  );

  // Dense full-attention baseline (Llama 3.1 8B) has 0% attention FLOP savings
  const denseRes = simulateRigRun(rig4090, llama8B, {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 65536,
    promptTokens: 32768,
  });
  assert.equal(denseRes.prefillAttentionFlopsSavedPct, 0);
});

// ─── Test 11: All 11 Engines CLI Generation, LabQuants & Zero Em Dashes ──────

test('11. All 11 engines produce command templates for supported formats, LabQuantIds size cleanly, and zero em dashes exist anywhere', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const llama8B = getModel('llama-3.1-8b');

  // Verify extended LabQuantIds produce ordered weight footprints
  const labQuants: readonly LabQuantId[] = [
    'exl3_6bpw',
    'exl3_4bpw',
    'exl3_3bpw',
    'mlx_8bit',
    'mlx_6bit',
    'mlx_4bit',
    'iq4_xs',
    'iq3_xxs',
  ];
  for (const q of labQuants) {
    const b = computeLabWeightBuckets(llama8B, q);
    assert.ok(b.totalWeightsGB > 2 && b.totalWeightsGB < 10, `Unexpected size for ${q}: ${b.totalWeightsGB}`);
  }
  assert.ok(
    computeLabWeightBuckets(llama8B, 'exl3_6bpw').totalWeightsGB >
      computeLabWeightBuckets(llama8B, 'exl3_4bpw').totalWeightsGB,
  );
  assert.ok(
    computeLabWeightBuckets(llama8B, 'iq4_xs').totalWeightsGB >
      computeLabWeightBuckets(llama8B, 'iq3_xxs').totalWeightsGB,
  );

  // Verify vCPU share derating for shared VPS
  const vpsDed = resolveRigTopology({
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    cpuOverrides: { vcpuShareDerating: 1.0 },
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [],
  });
  const vpsShared = resolveRigTopology({
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    cpuOverrides: { vcpuShareDerating: 0.45 },
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [],
  });
  assert.ok(vpsShared.effectiveHostRamBwGBs < vpsDed.effectiveHostRamBwGBs * 0.5);
  assert.ok(vpsShared.cpuPrefillGflops < vpsDed.cpuPrefillGflops * 0.5);

  // Exercise CLI generation across ALL 11 engines
  const scenarios: ReadonlyArray<{
    engineId: InferenceEngineId;
    rig: RigSpec;
    model: ModelPreset;
    quantId: LabQuantId;
    expectedToken: string;
  }> = [
    {
      engineId: 'llamacpp',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', gpus: [{ gpuId: 'rtx-4090-24' }] },
      model: llama8B,
      quantId: 'q4_k_m',
      expectedToken: 'llama-cli',
    },
    {
      engineId: 'ollama',
      rig: { osEnv: 'linux_desktop', cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 32, storageTier: 'nvme4', gpus: [{ gpuId: 'rtx-4090-24' }] },
      model: llama8B,
      quantId: 'q4_k_m',
      expectedToken: 'ollama run',
    },
    {
      engineId: 'ik_llamacpp',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'amd_epyc_server', cpuOverrides: { sockets: 2, numaMode: 'numa_aware' }, hostRamGB: 256, storageTier: 'nvme5', gpus: [{ gpuId: 'rtx-4090-24' }] },
      model: qwen4,
      quantId: 'iq4_xs',
      expectedToken: '-rtr',
    },
    {
      engineId: 'strata',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', gpus: [{ gpuId: 'rtx-4090-24' }] },
      model: qwen4,
      quantId: 'q4_k_m',
      expectedToken: 'strata launch',
    },
    {
      engineId: 'basalt',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme5', gpus: [{ gpuId: 'rtx-5090-32' }] },
      model: qwen4,
      quantId: 'nvfp4',
      expectedToken: 'basalt serve',
    },
    {
      engineId: 'mlx',
      rig: { osEnv: 'macos_metal', cpuFamilyId: 'modern_standard', hostRamGB: 128, storageTier: 'nvme5', gpus: [{ gpuId: 'm4-max-128' }] },
      model: qwen4,
      quantId: 'mlx_4bit',
      expectedToken: 'mlx_lm.server',
    },
    {
      engineId: 'exllamav3',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-3060-12' }] },
      model: getModel('qwen-3-32b'),
      quantId: 'exl3_4bpw',
      expectedToken: 'tabbyapi',
    },
    {
      engineId: 'ktransformers',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'intel_xeon_server', cpuOverrides: { sockets: 2, numaMode: 'numa_aware' }, hostRamGB: 512, storageTier: 'nvme5', gpus: [{ gpuId: 'rtx-4090-24' }] },
      model: getModel('deepseek-r1-671b'),
      quantId: 'q4_k_m',
      expectedToken: 'ktransformers',
    },
    {
      engineId: 'vllm',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'amd_epyc_server', hostRamGB: 256, storageTier: 'nvme5', gpus: [{ gpuId: 'h100-80' }, { gpuId: 'h100-80' }] },
      model: getModel('llama-3.3-70b'),
      quantId: 'fp8',
      expectedToken: 'vllm serve',
    },
    {
      engineId: 'sglang',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'amd_epyc_server', hostRamGB: 256, storageTier: 'nvme5', gpus: [{ gpuId: 'h100-80' }, { gpuId: 'h100-80' }] },
      model: getModel('llama-3.3-70b'),
      quantId: 'fp8',
      expectedToken: 'sglang.launch_server',
    },
    {
      engineId: 'trtllm',
      rig: { osEnv: 'linux_headless', cpuFamilyId: 'amd_epyc_server', hostRamGB: 256, storageTier: 'nvme5', gpus: [{ gpuId: 'b200-192' }, { gpuId: 'b200-192' }] },
      model: getModel('llama-3.3-70b'),
      quantId: 'nvfp4',
      expectedToken: 'trtllm-serve',
    },
  ];

  assert.equal(scenarios.length, INFERENCE_ENGINE_CATALOG.length);

  for (const sc of scenarios) {
    const res = simulateRigRun(sc.rig, sc.model, {
      engineId: sc.engineId,
      quantId: sc.quantId,
      kvPrecisionId: sc.engineId === 'ktransformers' ? 'q8' : sc.engineId === 'vllm' || sc.engineId === 'sglang' || sc.engineId === 'trtllm' ? 'fp8' : 'q4',
      contextLength: 16384,
      speculativeMode: sc.model.mtpHeads > 0 ? 'mtp' : 'off',
      offloadTables: false,
    });

    assert.equal(res.engineCompatible, true, sc.engineId);
    assert.ok(
      res.runCommand.includes(sc.expectedToken),
      `Engine ${sc.engineId} CLI missing "${sc.expectedToken}": ${res.runCommand}`,
    );

    // Zero em dashes across every generated string
    const stringsToAudit = [
      res.runCommandLabel,
      res.runCommand,
      res.speculative.label,
      res.latencyWaterfall.bottleneckLabel,
      ...res.warnings,
      ...res.advisories,
      ...Object.values(res.topology.engineEligibility).flatMap((e) => e.reasons),
    ];
    for (const s of stringsToAudit) {
      assert.ok(
        !s.includes(EM_DASH),
        `Found forbidden em dash (U+2014) in ${sc.engineId} output: "${s}"`,
      );
    }
  }

  // Also check evaluateEngineEligibility export directly
  const top2xH100 = resolveRigTopology({
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    hostRamGB: 256,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'h100-80' }, { gpuId: 'h100-80' }],
  });
  assert.equal(evaluateEngineEligibility(top2xH100, 'vllm').eligible, true);
  assert.equal(evaluateEngineEligibility(top2xH100, 'mlx').eligible, false);

  // Static source audit: zero em dashes anywhere in rigPhysicsEngine.ts
  const engineSourcePath = path.resolve(import.meta.dirname, '../rigPhysicsEngine.ts');
  const engineSource = fs.readFileSync(engineSourcePath, 'utf8');
  assert.ok(
    !engineSource.includes(EM_DASH),
    'rigPhysicsEngine.ts source must contain zero em dashes (U+2014)',
  );
});

// ─── Test 12: Verifier Regression - Host RAM OOM in layer_offload & moe_cpu_offload ─

test('12. Dense RAM shortfalls are hard failures. Only the expert spill model adds SSD swap.', () => {
  const lowRamRig: RigSpec = {
    osEnv: 'windows_wddm',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 16, // usableHostRamGB = 10.5 GB on Windows WDDM
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4060-8' }],
  };

  // Dense 405B Q4 (~229 GB) via layer_offload on 8 GB VRAM + 16 GB RAM must OOM
  const res405 = simulateRigRun(lowRamRig, getModel('llama-3.1-405b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 4096,
    offloadMode: 'layer_offload',
  });
  assert.equal(res405.status, 'oom');
  assert.equal(res405.maxSafeContextTokens, 0);
  // Input + 124/126 of the repeating weights at 4.85 bpw + 124 KV blocks of 16 MiB.
  assert.equal(res405.offloadLayersUsed, 124);
  const buffers = (h: number, f: number) => 512 * (2 * 4096 + 36 + 4 * (5 * h + 3 * f)) + 32 + 4 * (2 * 128256 + 2048) + (f * 512 * 292) / 256 + 64;
  assert.equal(res405.hostMemory?.marginBytes, -231_683_817_171 - buffers(16384, 53248));
  assert.equal(res405.nvmeExpertSpillGB, 0);
  assert.equal(res405.latencyWaterfall.ssdSpillMs, 0);
  assert.ok(res405.warnings.some((w) => /Host RAM overflow/i.test(w)));

  // Dense 70B Q4 (~35 GB offloaded) on 8 GB VRAM + 16 GB RAM must also OOM
  const res70 = simulateRigRun(lowRamRig, getModel('llama-3.3-70b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 4096,
    offloadMode: 'auto',
  });
  assert.equal(res70.status, 'oom');
  assert.equal(res70.offloadLayersUsed, 70);
  assert.equal(res70.hostMemory?.marginBytes, -26_846_958_331 - buffers(8192, 28672));
  assert.equal(res70.nvmeExpertSpillGB, 0);
  assert.equal(res70.latencyWaterfall.ssdSpillMs, 0);

  // Giant 400B MoE via moe_cpu_offload on 24 GB VRAM + 16 GB RAM must OOM with SSD swap penalty
  const lowRam4090: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 16,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4090-24' }],
  };
  const res400Moe = simulateRigRun(lowRam4090, getModel('llama-4-maverick-400b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 4096,
    offloadMode: 'moe_cpu_offload',
  });
  assert.equal(res400Moe.status, 'oom');
  assert.equal(res400Moe.maxSafeContextTokens, 0);
  assert.ok(res400Moe.nvmeExpertSpillGB > 150);
  assert.ok(res400Moe.latencyWaterfall.ssdSpillMs > 0);
  assert.ok(res400Moe.warnings.some((w) => /Host RAM overflow/i.test(w)));

  for (const w of [...res405.warnings, ...res70.warnings, ...res400Moe.warnings]) {
    assert.ok(!w.includes(EM_DASH), `Em dash in warning: ${w}`);
  }
});

// ─── Test 13: Verifier Regression - TP Fast-Subset Even 50/50 Sharding ───────

test('13. Verifier regression: homogeneous TP fast-subset shards evenly 50/50 when dropping slower third GPU', () => {
  const rig: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 128,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-4090-24' }, { gpuId: 'rtx-3060-12' }],
  };

  const res = simulateRigRun(rig, getModel('qwen-3-32b'), {
    engineId: 'vllm',
    quantId: 'fp8',
    kvPrecisionId: 'fp8',
    contextLength: 16384,
  });

  assert.equal(res.status, 'fit');
  assert.equal(res.fastSubsetActive, true);
  assert.deepEqual(res.usedSlotIndices, [0, 1]);
  assert.deepEqual(res.excludedSlotIndices, [2]);
  assert.equal(res.parallelismMode, 'tensor_parallel');
  assert.equal(res.tpEligibleForModel, true);
  // Both 4090s must receive equal 50%/50% VRAM allocations (within 0.05 GB)
  assert.ok(
    Math.abs(res.slotAllocations[0].allocatedGB - res.slotAllocations[1].allocatedGB) <= 0.05,
    `Expected even 50/50 TP split, got ${res.slotAllocations[0].allocatedGB} GB vs ${res.slotAllocations[1].allocatedGB} GB`,
  );
  assert.equal(res.tensorSplitPcts[0], 50);
  assert.equal(res.tensorSplitPcts[1], 50);
  assert.equal(res.tensorSplitPcts[2], 0);
  assert.ok(res.runCommand.includes('CUDA_VISIBLE_DEVICES=0,1'));
  assert.ok(res.runCommand.includes('--tensor-parallel-size 2'));
});

// ─── Test 14: Verifier Regression - Fast-Subset CLI Indices & Mixed 3-GPU Split ─

test('14. Verifier regression: fast-subset CLI emits valid vendor-local device IDs, logical --main-gpu 0, and full 3-slot Vulkan --tensor-split', () => {
  const model8B = getModel('llama-3.1-8b');
  const model32B = getModel('qwen-3-32b');

  // Case A: Reversed NVIDIA slots [3060 (0), 4090 (1)] fast-subsetting to 4090 -> CUDA_VISIBLE_DEVICES=1 + --main-gpu 0
  const revNvidiaRes = simulateRigRun(
    {
      osEnv: 'linux_headless',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-3060-12' }, { gpuId: 'rtx-4090-24' }],
    },
    model8B,
    { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 16384 },
  );
  assert.equal(revNvidiaRes.fastSubsetActive, true);
  assert.deepEqual(revNvidiaRes.usedSlotIndices, [1]);
  assert.ok(
    revNvidiaRes.runCommand.includes('CUDA_VISIBLE_DEVICES=1 '),
    `Expected CUDA_VISIBLE_DEVICES=1, got: ${revNvidiaRes.runCommand}`,
  );
  assert.ok(
    revNvidiaRes.runCommand.includes('--main-gpu 0'),
    `Expected logical --main-gpu 0 after CUDA_VISIBLE_DEVICES=1, got: ${revNvidiaRes.runCommand}`,
  );

  // Case B: Mixed-vendor [RX 7900 XTX (0, AMD), RTX 4090 (1, NVIDIA)] fast-subsetting to 4090 -> CUDA_VISIBLE_DEVICES=0 (vendor-local!) + --main-gpu 0
  const mixedFastRes = simulateRigRun(
    {
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rx-7900-xtx-24' }, { gpuId: 'rtx-4090-24' }],
    },
    model8B,
    { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 16384 },
  );
  assert.equal(mixedFastRes.fastSubsetActive, true);
  assert.deepEqual(mixedFastRes.usedSlotIndices, [1]);
  assert.ok(
    mixedFastRes.runCommand.includes('CUDA_VISIBLE_DEVICES=0 '),
    `Expected vendor-local CUDA_VISIBLE_DEVICES=0 for sole NVIDIA card, got: ${mixedFastRes.runCommand}`,
  );
  assert.ok(mixedFastRes.runCommand.includes('--main-gpu 0'));

  // Case C: 3-GPU mixed rig [4090 (0), 7900 XTX (1), 3060 (2)] fast-subsetting to [0, 1] -> unmasked Vulkan + 3-slot --tensor-split with trailing ,0 + vulkanNote
  const mixed3GpuRes = simulateRigRun(
    {
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-4090-24' }, { gpuId: 'rx-7900-xtx-24' }, { gpuId: 'rtx-3060-12' }],
    },
    model32B,
    { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 32768 },
  );
  assert.equal(mixed3GpuRes.fastSubsetActive, true);
  assert.deepEqual(mixed3GpuRes.usedSlotIndices, [0, 1]);
  assert.deepEqual(mixed3GpuRes.excludedSlotIndices, [2]);
  assert.ok(
    !mixed3GpuRes.runCommand.includes('CUDA_VISIBLE_DEVICES') &&
      !mixed3GpuRes.runCommand.includes('ROCR_VISIBLE_DEVICES'),
    `Mixed-vendor Vulkan subset must not emit CUDA/ROCR mask: ${mixed3GpuRes.runCommand}`,
  );
  assert.ok(
    mixed3GpuRes.tensorSplitArg !== null && mixed3GpuRes.tensorSplitArg.split(',').length === 3 && mixed3GpuRes.tensorSplitArg.endsWith(',0'),
    `Expected 3-slot --tensor-split ending in ,0, got: ${mixed3GpuRes.tensorSplitArg}`,
  );
  assert.ok(
    mixed3GpuRes.runCommand.includes(`--tensor-split ${mixed3GpuRes.tensorSplitArg}`),
    `CLI missing full 3-slot --tensor-split: ${mixed3GpuRes.runCommand}`,
  );
  assert.ok(
    mixed3GpuRes.runCommand.includes('GGML_VULKAN=1'),
    `Mixed-vendor subset must keep Vulkan build note: ${mixed3GpuRes.runCommand}`,
  );
});

// ─── Test 15: Verifier Regression - Preserve nvmeTableGB on Unified SSD Table Offload ─

test('15. Verifier regression: unified rig SSD sparse-table offload preserves nvmeTableGB and emits --ple-io direct on Basalt', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const macMini24: RigSpec = {
    osEnv: 'macos_metal',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 24,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'mac-mini-m4-24' }],
  };

  const resMac = simulateRigRun(macMini24, qwen4, {
    engineId: 'llamacpp',
    quantId: 'iq2_s',
    kvPrecisionId: 'q4',
    contextLength: 8192,
    offloadTables: true,
  });
  assert.ok(resMac.ssdOffloadedTableGB > 6.5, `Expected ~6.92 GB SSD table, got ${resMac.ssdOffloadedTableGB}`);
  assert.equal(
    resMac.nvmeTableGB,
    resMac.ssdOffloadedTableGB,
    `nvmeTableGB (${resMac.nvmeTableGB}) must preserve ssdOffloadedTableGB (${resMac.ssdOffloadedTableGB})`,
  );
  assert.ok(resMac.runCommand.includes('--load-mode dio --lazy-mode on'));

  // Unified Blackwell (DGX Spark) with offloadTables: true must preserve nvmeTableGB and emit --ple-io direct on Basalt
  const sparkRig: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 128,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'dgx-spark-128' }],
  };
  const resSpark = simulateRigRun(sparkRig, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 32768,
    offloadTables: true,
  });
  assert.ok(Math.abs(resSpark.ssdOffloadedTableGB - 10.73) < 0.01);
  assert.equal(resSpark.nvmeTableGB, resSpark.ssdOffloadedTableGB);
  assert.ok(resSpark.runCommand.includes('--ple-io direct'));
});

// ─── Test 16: Sparse Lookup Table Placement & Speculative Latency Reconciliation ───

test('16. Qwen4 35B-A3B on RTX 5090 + 32 GB DDR5 classifies as Fits in VRAM (+ RAM Lookup Table) and reconciles effectiveMsPerTok', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const rig5090: RigSpec = {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 32,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16', isDisplayPrimary: true }],
  };

  const sim = simulateRigRun(rig5090, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 16384,
    offloadMode: 'auto',
    speculativeMode: 'dflash',
    speculativeWorkload: 'code',
  });

  const placement = classifyRigPlacement(sim);
  assert.equal(sim.resolvedOffloadMode, 'vram_only');
  assert.equal(sim.coldExpertsGB, 0);
  assert.equal(sim.ramResidentTableGB, 10.73); // IQ4_NL table in the published pack
  assert.equal(placement.kind, 'vram_plus_ram_table');
  assert.equal(placement.badgeLabel, 'Fits in VRAM (+ RAM Lookup Table)');
  assert.equal(placement.isCoreInVram, true);
  assert.equal(placement.isWeightOrExpertStreaming, false);
  assert.equal(placement.isSparseTableOnlyInRam, true);
  assert.ok(placement.shortSummary.includes('100% in VRAM'));
  assert.ok(placement.shortSummary.includes('N-gram table'));
  assert.ok(!placement.shortSummary.includes(EM_DASH));

  // Verify exact latency waterfall reconciliation with displayed tok/s under DFlash2
  const wf = sim.latencyWaterfall;
  assert.ok(wf.expectedAcceptedTokens > 1.5, `Expected DFlash2 > 1.5 accepted tokens/step, got ${wf.expectedAcceptedTokens}`);
  assert.ok(wf.effectiveMsPerTok < wf.totalStepMs, 'effectiveMsPerTok must amortize over accepted tokens');
  const impliedTokPerSec = 1000 / wf.effectiveMsPerTok;
  const relDiff = Math.abs(impliedTokPerSec - sim.estimatedTokPerSec) / sim.estimatedTokPerSec;
  assert.ok(
    relDiff < 0.015,
    `1000 / effectiveMsPerTok (${impliedTokPerSec.toFixed(1)}) must match estimatedTokPerSec (${sim.estimatedTokPerSec}) within 1.5%`,
  );

  // Verify true MoE streaming on a smaller 16 GB GPU STILL classifies as moe_streaming (not vram_plus_ram_table)
  const rig5060Ti: RigSpec = {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-5060-ti-16', linkType: 'pcie5_x8', isDisplayPrimary: true }],
  };
  const simStream = simulateRigRun(rig5060Ti, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 16384,
    offloadMode: 'auto',
    speculativeMode: 'off',
  });
  const streamPlacement = classifyRigPlacement(simStream);
  assert.equal(streamPlacement.kind, 'moe_streaming');
  assert.equal(streamPlacement.isWeightOrExpertStreaming, true);
  assert.equal(streamPlacement.isSparseTableOnlyInRam, false);
  assert.equal(simStream.latencyWaterfall.expectedAcceptedTokens, 1);
  assert.equal(simStream.latencyWaterfall.effectiveMsPerTok, simStream.latencyWaterfall.totalStepMs);
});

// ─── Test 17: DFlash2 Streaming-MoE Calibration on RTX 5060 Ti 16GB + DDR4 ───

test('17. DFlash2 streaming-MoE calibration: RTX 5060 Ti 16GB + 128GB DDR4 + Qwen4 stays 125-175 tok/s at Batch 1 and 85-98 tok/s/stream at Batch 4', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const rig5060TiDdr4: RigSpec = {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_3000_5000',
    cpuOverrides: { ramGen: 'ddr4', channels: 2 },
    hostRamGB: 128,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-5060-ti-16' }],
  };

  const b1Dflash = simulateRigRun(rig5060TiDdr4, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 65536,
    promptTokens: 2048, // Short-prompt streaming with the remaining context reserved.
    batchSize: 1,
    offloadMode: 'auto',
    speculativeMode: 'dflash',
    speculativeWorkload: 'code',
  });
  assert.equal(b1Dflash.resolvedOffloadMode, 'moe_cache');
  assert.ok(b1Dflash.coldExpertsGB > 0.5, 'Must stream cold experts on 16 GB VRAM');
  assert.ok(
    b1Dflash.estimatedTokPerSec >= 125 && b1Dflash.estimatedTokPerSec <= 175,
    `Expected Batch 1 DFlash2 streaming in 125-175 tok/s (no runaway 250+), got ${b1Dflash.estimatedTokPerSec}`,
  );

  const b4Dflash = simulateRigRun(rig5060TiDdr4, qwen4, {
    engineId: 'basalt',
    quantId: 'nvfp4',
    kvPrecisionId: 'q4',
    contextLength: 65536,
    promptTokens: 2048, // Short-prompt streaming with the remaining context reserved.
    batchSize: 4,
    offloadMode: 'auto',
    speculativeMode: 'dflash',
    speculativeWorkload: 'code',
  });
  assert.ok(
    b4Dflash.estimatedTokPerSec >= 85 && b4Dflash.estimatedTokPerSec <= 98,
    `Expected Batch 4 DFlash2 streaming in 85-98 tok/s/stream, got ${b4Dflash.estimatedTokPerSec}`,
  );
  assert.ok(
    b4Dflash.batchedTokPerSec >= 340 && b4Dflash.batchedTokPerSec <= 392,
    `Expected Batch 4 aggregate throughput in 340-392 tok/s, got ${b4Dflash.batchedTokPerSec}`,
  );
});
