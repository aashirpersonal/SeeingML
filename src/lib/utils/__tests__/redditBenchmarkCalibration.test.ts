// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  DEFAULT_CALCULATOR_STATE,
  MODEL_PRESETS,
  buildContextCliffSeries,
  calculateVramBreakdown,
  parseStateFromSearch,
  type CalculatorState,
  type ModelPreset,
} from '../llmVramEngine';
import {
  simulateRigRun,
  type RigRunConfig,
  type RigSpec,
} from '../rigPhysicsEngine';
import {
  RIG_ARCHETYPE_PRESETS,
  solveOptimalRecipes,
} from '../rigSolver';

function getModel(id: string): ModelPreset {
  const m = MODEL_PRESETS.find((x) => x.id === id);
  assert.ok(m, `Expected catalog model ${id}`);
  return m;
}

function runCalc(modelId: string, patch: Partial<CalculatorState>) {
  return calculateVramBreakdown({
    ...DEFAULT_CALCULATOR_STATE,
    modelId,
    mode: 'inference',
    ...patch,
  });
}

test('Reddit calibration: NVIDIA single consumer & workstation benchmarks (including DFlash2, MTP & prefill)', () => {
  // #1a: RTX 4090 + 48GB RAM, Qwen4-35B-A3B IQ4_XS, 128K Q8 KV, llama.cpp + RadixArk DFlash2 -> Reddit 359-378 tok/s
  const r1a = simulateRigRun(
    {
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 48,
      storageTier: 'nvme4',
      osEnv: 'linux_desktop',
      gpus: [{ gpuId: 'rtx-4090-24', linkType: 'pcie4_x16' }],
    },
    getModel('qwen-4-35b-a3b'),
    {
      engineId: 'llamacpp',
      quantId: 'iq4_xs',
      kvPrecisionId: 'q8',
      contextLength: 131072,
      offloadTables: true,
      speculativeMode: 'dflash',
      speculativeWorkload: 'code',
    },
  );
  assert.equal(r1a.speculative.effectiveMode, 'dflash');
  assert.ok(
    r1a.estimatedTokPerSec >= 330 && r1a.estimatedTokPerSec <= 410,
    `#1a RTX 4090 DFlash2 expected 330-410 tok/s, got ${r1a.estimatedTokPerSec}`,
  );
  assert.match(r1a.runCommand, /--spec-type draft-dflash2 --spec-draft-n-max 6/);
  assert.match(r1a.runCommand, /--spec-draft-model/);

  // #3: RTX 5090 Qwen4-35B-A3B Basalt MTP + realistic MoE FP4 prefill (~29.6K PP on Reddit)
  const r3 = simulateRigRun(
    {
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme5',
      osEnv: 'linux_desktop',
      gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' }],
    },
    getModel('qwen-4-35b-a3b'),
    {
      engineId: 'basalt',
      quantId: 'nvfp4',
      kvPrecisionId: 'q8',
      contextLength: 262144,
      promptTokens: 8192,
      offloadTables: true,
      speculativeMode: 'mtp',
      speculativeWorkload: 'code',
    },
  );
  assert.ok(
    r3.prefillTokPerSec >= 22000 && r3.prefillTokPerSec <= 55000,
    `#3 RTX 5090 Qwen4 FP4 MoE prefill expected 22K-55K tok/s, got ${r3.prefillTokPerSec}`,
  );

  // #8a / #8b: RTX 3090 + Qwen3.6-27B Q4_K_M 128K Q8 KV -> Reddit ~33 raw / 80-100+ MTP (code)
  const rig3090: RigSpec = {
    cpuFamilyId: 'intel_core_12_14_ultra',
    hostRamGB: 128,
    storageTier: 'nvme4',
    osEnv: 'linux_desktop',
    gpus: [{ gpuId: 'rtx-3090-24', linkType: 'pcie4_x16' }],
  };
  const r8Raw = simulateRigRun(rig3090, getModel('qwen-3.6-27b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 131072,
    speculativeMode: 'off',
  });
  const r8Mtp = simulateRigRun(rig3090, getModel('qwen-3.6-27b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 131072,
    speculativeMode: 'mtp',
    speculativeWorkload: 'code',
  });
  assert.ok(r8Raw.estimatedTokPerSec >= 28 && r8Raw.estimatedTokPerSec <= 37, `#8a raw expected 28-37, got ${r8Raw.estimatedTokPerSec}`);
  assert.ok(r8Mtp.estimatedTokPerSec >= 75 && r8Mtp.estimatedTokPerSec <= 105, `#8b MTP expected 75-105, got ${r8Mtp.estimatedTokPerSec}`);

  // #11b / #11c: RTX PRO 6000 Qwen3.6-27B FP8 vLLM -> Reddit 51 raw / 88 +MTP
  const rigPro6000: RigSpec = {
    cpuFamilyId: 'workstation_hedt',
    hostRamGB: 128,
    storageTier: 'nvme5',
    osEnv: 'linux_headless',
    gpus: [{ gpuId: 'rtx-pro-6000-96', linkType: 'pcie5_x16' }],
  };
  const r11Raw = simulateRigRun(rigPro6000, getModel('qwen-3.6-27b'), {
    engineId: 'vllm',
    quantId: 'fp8',
    kvPrecisionId: 'fp8',
    contextLength: 32768,
    speculativeMode: 'off',
  });
  const r11Mtp = simulateRigRun(rigPro6000, getModel('qwen-3.6-27b'), {
    engineId: 'vllm',
    quantId: 'fp8',
    kvPrecisionId: 'fp8',
    contextLength: 32768,
    speculativeMode: 'mtp',
    speculativeWorkload: 'prose',
  });
  assert.ok(r11Raw.estimatedTokPerSec >= 44 && r11Raw.estimatedTokPerSec <= 56, `#11b raw expected 44-56, got ${r11Raw.estimatedTokPerSec}`);
  assert.ok(r11Mtp.estimatedTokPerSec >= 80 && r11Mtp.estimatedTokPerSec <= 102, `#11c MTP expected 80-102, got ${r11Mtp.estimatedTokPerSec}`);
});

test('Reddit calibration: Apple Silicon MLX vs llama.cpp Metal gap (#19, #20, #21, #22, #23)', () => {
  // #19a / #19b: M4 Max 64GB, Qwen3.6-35B-A3B -> Reddit ~50 llama.cpp vs 75-110 MLX
  const rigM4: RigSpec = {
    cpuFamilyId: 'modern_standard',
    hostRamGB: 64,
    storageTier: 'nvme4',
    osEnv: 'macos_metal',
    gpus: [{ gpuId: 'm4-max-64', linkType: 'unified_soc' }],
  };
  // Compare the two backends on the same Lab default prompt. The 16K
  // window is the reservation, and the source does not report occupancy.
  const r19Llama = simulateRigRun(rigM4, getModel('qwen-3.6-35b-a3b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 16384,
    promptTokens: 2048,
    speculativeMode: 'off',
  });
  const r19Mlx = simulateRigRun(rigM4, getModel('qwen-3.6-35b-a3b'), {
    engineId: 'mlx',
    quantId: 'mlx_4bit',
    kvPrecisionId: 'fp16',
    contextLength: 16384,
    promptTokens: 2048,
    speculativeMode: 'off',
  });
  assert.ok(r19Llama.estimatedTokPerSec >= 42 && r19Llama.estimatedTokPerSec <= 60, `#19a llama.cpp expected 42-60, got ${r19Llama.estimatedTokPerSec}`);
  assert.ok(r19Mlx.estimatedTokPerSec >= 74 && r19Mlx.estimatedTokPerSec <= 108, `#19b MLX expected 74-108, got ${r19Mlx.estimatedTokPerSec}`);
  assert.ok(r19Mlx.estimatedTokPerSec > r19Llama.estimatedTokPerSec * 1.45, 'MLX must significantly outperform llama.cpp Metal on 35B MoE');

  // #21a / #21b: M3 Ultra (37 tok/s) vs M5 Max (28 tok/s) on Dense 27B 4-bit MLX
  const r21M3u = simulateRigRun(
    { cpuFamilyId: 'modern_standard', hostRamGB: 96, storageTier: 'nvme4', osEnv: 'macos_metal', gpus: [{ gpuId: 'm3-ultra-96', linkType: 'unified_soc' }] },
    getModel('qwen-3.6-27b'),
    { engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 2048, speculativeMode: 'off' },
  );
  const r21M5m = simulateRigRun(
    { cpuFamilyId: 'modern_standard', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'macos_metal', gpus: [{ gpuId: 'm5-max-64', linkType: 'unified_soc' }] },
    getModel('qwen-3.6-27b'),
    { engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 2048, speculativeMode: 'off' },
  );
  assert.ok(r21M3u.estimatedTokPerSec >= 33 && r21M3u.estimatedTokPerSec <= 41, `#21a M3 Ultra expected 33-41, got ${r21M3u.estimatedTokPerSec}`);
  assert.ok(r21M5m.estimatedTokPerSec >= 25 && r21M5m.estimatedTokPerSec <= 32, `#21b M5 Max expected 25-32, got ${r21M5m.estimatedTokPerSec}`);

  // #22a / #22b: M1 Max 32GB Qwen3.6-27B -> Reddit 15.8 MLX vs 9.7 llama.cpp
  const rigM1: RigSpec = {
    cpuFamilyId: 'modern_standard',
    hostRamGB: 32,
    storageTier: 'nvme4',
    osEnv: 'macos_metal',
    gpus: [{ gpuId: 'm1-max-64', customVramGB: 32, linkType: 'unified_soc' }],
  };
  const r22Mlx = simulateRigRun(rigM1, getModel('qwen-3.6-27b'), {
    engineId: 'mlx',
    quantId: 'mlx_4bit',
    kvPrecisionId: 'q8',
    contextLength: 8192,
    speculativeMode: 'off',
  });
  const r22Llama = simulateRigRun(rigM1, getModel('qwen-3.6-27b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 8192,
    speculativeMode: 'off',
  });
  assert.ok(r22Mlx.estimatedTokPerSec >= 14 && r22Mlx.estimatedTokPerSec <= 19, `#22a M1 Max MLX expected 14-19, got ${r22Mlx.estimatedTokPerSec}`);
  assert.ok(r22Llama.estimatedTokPerSec >= 8.5 && r22Llama.estimatedTokPerSec <= 13, `#22b M1 Max llama.cpp expected 8.5-13, got ${r22Llama.estimatedTokPerSec}`);
});

test('Reddit calibration: AMD RDNA 3/4 MoE (#15), Strix Halo 60GB (#18), 8GB streaming (#24) & CPU-only (#25)', () => {
  // #15a / #15b: 2x RX 7900 XTX Qwen4-35B -> Reddit 127 plain / ~175 MTP
  const rig7900: RigSpec = {
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    osEnv: 'linux_headless',
    gpus: [
      { gpuId: 'rx-7900-xtx-24', linkType: 'pcie4_x8' },
      { gpuId: 'rx-7900-xtx-24', linkType: 'pcie4_x8' },
    ],
  };
  const r15Plain = simulateRigRun(rig7900, getModel('qwen-4-35b-a3b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 65536,
    offloadTables: true,
    speculativeMode: 'off',
    forceAllGpus: true,
  });
  assert.ok(r15Plain.estimatedTokPerSec >= 105 && r15Plain.estimatedTokPerSec <= 145, `#15a 2x 7900 XTX plain expected 105-145, got ${r15Plain.estimatedTokPerSec}`);

  // #18: Strix Halo 64GB with tuned 60GB allocation fits Llama 4 Scout IQ4_XS at ~19 tok/s (Reddit: 20 tok/s)
  const r18 = simulateRigRun(
    {
      cpuFamilyId: 'modern_standard',
      hostRamGB: 64,
      storageTier: 'nvme4',
      osEnv: 'linux_desktop',
      unifiedOverride: true,
      gpus: [{ gpuId: 'strix-halo-64', linkType: 'unified_soc' }],
    },
    getModel('llama-4-scout-109b'),
    {
      engineId: 'llamacpp',
      quantId: 'iq4_xs',
      kvPrecisionId: 'q4',
      contextLength: 8192,
      speculativeMode: 'off',
    },
  );
  assert.notEqual(r18.status, 'oom', 'Strix Halo 64GB tuned (60GB) should fit Llama 4 Scout IQ4_XS');
  assert.ok(r18.estimatedTokPerSec >= 16 && r18.estimatedTokPerSec <= 23, `#18 Strix Halo expected 16-23, got ${r18.estimatedTokPerSec}`);

  // #16: llama.cpp kvStreaming allows RX 9070 XT 16GB + Qwen3.6-27B IQ4_XS @ 262K to fit in VRAM
  const r16 = simulateRigRun(
    {
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      osEnv: 'linux_desktop',
      gpus: [{ gpuId: 'rx-9070-xt-16', linkType: 'pcie5_x16' }],
    },
    getModel('qwen-3.6-27b'),
    {
      engineId: 'llamacpp',
      quantId: 'iq4_xs',
      kvPrecisionId: 'q4',
      contextLength: 262144,
      kvStreaming: true,
      speculativeMode: 'off',
    },
  );
  assert.equal(r16.resolvedOffloadMode, 'vram_only');
  assert.notEqual(r16.status, 'oom');
  assert.ok(r16.ramStreamedKvGB > 1.5, 'Expected cold KV beyond 32K to stream from Host RAM');
  assert.equal(r16.engineCompatible, false);
  assert.doesNotMatch(r16.runCommand, /--kv-offload|llama-cli/);

  // #24: RTX 3070 8GB + DDR4, Qwen4-35B 64K -> Reddit ~35 tok/s
  const r24 = simulateRigRun(
    {
      cpuFamilyId: 'older_pc',
      hostRamGB: 64,
      storageTier: 'nvme4',
      osEnv: 'windows_wddm',
      gpus: [{ gpuId: 'rtx-3070-8', linkType: 'pcie3_x16' }],
    },
    getModel('qwen-4-35b-a3b'),
    {
      engineId: 'llamacpp',
      quantId: 'q4_k_m',
      kvPrecisionId: 'q4',
      contextLength: 65536,
      offloadMode: 'moe_cache',
      offloadTables: true,
      speculativeMode: 'off',
    },
  );
  assert.ok(r24.estimatedTokPerSec >= 28 && r24.estimatedTokPerSec <= 42, `#24 RTX 3070 8GB expected 28-42, got ${r24.estimatedTokPerSec}`);

  // #25a / #25b: CPU-only Mixtral 8x7B Q4_K_M -> Reddit 6.3 (7950X3D DDR5) vs 3.0 (i5-8400 DDR4-2666)
  const r25Ddr5 = simulateRigRun(
    { cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [] },
    getModel('mixtral-8x7b'),
    { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, offloadMode: 'cpu_only', speculativeMode: 'off' },
  );
  const r25Ddr4 = simulateRigRun(
    { cpuFamilyId: 'older_pc', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'windows_wddm', gpus: [] },
    getModel('mixtral-8x7b'),
    { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, offloadMode: 'cpu_only', speculativeMode: 'off' },
  );
  assert.ok(r25Ddr5.estimatedTokPerSec >= 5.5 && r25Ddr5.estimatedTokPerSec <= 7.2, `#25a DDR5 expected 5.5-7.2, got ${r25Ddr5.estimatedTokPerSec}`);
  assert.ok(r25Ddr4.estimatedTokPerSec >= 2.4 && r25Ddr4.estimatedTokPerSec <= 3.6, `#25b DDR4 expected 2.4-3.6, got ${r25Ddr4.estimatedTokPerSec}`);
});

test('Strict Simulation Lab vs VRAM Calculator parity across all hardware classes (<= 8% TG delta)', () => {
  const parityMatrix: Array<{
    readonly name: string;
    readonly modelId: string;
    readonly rig: RigSpec;
    readonly labCfg: RigRunConfig;
    readonly calcPatch: Partial<CalculatorState>;
  }> = [
    {
      name: 'RTX 5090 | Qwen4 35B Q4_K_M | 32K llama.cpp',
      modelId: 'qwen-4-35b-a3b',
      rig: { cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme5', osEnv: 'linux_headless', gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' }] },
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 32768, offloadTables: true, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-5090-32', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 32768, hostRamGB: 64, offloadTables: true, runtime: 'llamacpp' },
    },
    {
      name: 'RTX 5090 | Qwen3.6 35B Q5_K_M | 120K Q8 llama.cpp',
      modelId: 'qwen-3.6-35b-a3b',
      rig: { cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme5', osEnv: 'linux_headless', gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' }] },
      labCfg: { engineId: 'llamacpp', quantId: 'q5_k_m', kvPrecisionId: 'q8', contextLength: 122880, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-5090-32', quantId: 'q5_k_m', kvPrecisionId: 'q8', contextLength: 122880, runtime: 'llamacpp' },
    },
    {
      name: 'RTX 3090 | Qwen3.6 27B Q4_K_M | 128K Q8 llama.cpp',
      modelId: 'qwen-3.6-27b',
      rig: { cpuFamilyId: 'intel_core_12_14_ultra', hostRamGB: 128, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [{ gpuId: 'rtx-3090-24', linkType: 'pcie4_x16' }] },
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 131072, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-3090-24', quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 131072, runtime: 'llamacpp' },
    },
    {
      name: 'RTX PRO 6000 | Qwen3.6 27B FP8 | 32K FP8 vLLM',
      modelId: 'qwen-3.6-27b',
      rig: { cpuFamilyId: 'workstation_hedt', hostRamGB: 128, storageTier: 'nvme5', osEnv: 'linux_headless', gpus: [{ gpuId: 'rtx-pro-6000-96', linkType: 'pcie5_x16' }] },
      labCfg: { engineId: 'vllm', quantId: 'fp8', kvPrecisionId: 'fp8', contextLength: 32768, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-pro-6000-96', quantId: 'fp8', kvPrecisionId: 'fp8', contextLength: 32768, runtime: 'vllm' },
    },
    {
      name: '2x RTX 5070 Ti | Qwen3.6 35B Q4_K_M | 32K llama.cpp',
      modelId: 'qwen-3.6-35b-a3b',
      rig: { cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [{ gpuId: 'rtx-5070-ti-16', linkType: 'pcie5_x8' }, { gpuId: 'rtx-5070-ti-16', linkType: 'pcie5_x8' }] },
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 32768, forceAllGpus: true, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-5070-ti-16', gpuCount: 2, quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 32768, runtime: 'llamacpp' },
    },
    {
      name: '2x RX 7900 XTX | Qwen4 35B Q4_K_M | 64K llama.cpp',
      modelId: 'qwen-4-35b-a3b',
      rig: { cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [{ gpuId: 'rx-7900-xtx-24', linkType: 'pcie4_x8' }, { gpuId: 'rx-7900-xtx-24', linkType: 'pcie4_x8' }] },
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 65536, offloadTables: true, forceAllGpus: true, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rx-7900-xtx-24', gpuCount: 2, quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 65536, hostRamGB: 64, offloadTables: true, runtime: 'llamacpp' },
    },
    {
      name: 'RX 9070 XT 16G | Qwen4 35B Q4_K_M | 32K Q4 Strata',
      modelId: 'qwen-4-35b-a3b',
      rig: { cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [{ gpuId: 'rx-9070-xt-16', linkType: 'pcie5_x16' }] },
      labCfg: { engineId: 'strata', quantId: 'q4_k_m', kvPrecisionId: 'q4', contextLength: 32768, offloadMode: 'moe_cache', offloadTables: true, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rx-9070-xt-16', quantId: 'q4_k_m', kvPrecisionId: 'q4', contextLength: 32768, hostRamGB: 64, offloadTables: true, runtime: 'strata' },
    },
    {
      name: 'RTX 3070 8G DDR4 | Qwen4 35B Q4_K_M | 64K Q4 llama.cpp MoE cache',
      modelId: 'qwen-4-35b-a3b',
      rig: { cpuFamilyId: 'older_pc', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [{ gpuId: 'rtx-3070-8', linkType: 'pcie3_x16' }] },
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'q4', contextLength: 65536, offloadMode: 'moe_cache', offloadTables: true, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-3070-8', quantId: 'q4_k_m', kvPrecisionId: 'q4', contextLength: 65536, hostRamGB: 64, ramType: 'ddr4', offloadTables: true, runtime: 'llamacpp', llamaMoeCache: true },
    },
    {
      name: 'RTX 3070 8G DDR4 | Qwen4 35B Q4_K_M | 64K Q4 Strata',
      modelId: 'qwen-4-35b-a3b',
      rig: { cpuFamilyId: 'older_pc', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [{ gpuId: 'rtx-3070-8', linkType: 'pcie3_x16' }] },
      labCfg: { engineId: 'strata', quantId: 'q4_k_m', kvPrecisionId: 'q4', contextLength: 65536, offloadMode: 'moe_cache', offloadTables: true, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-3070-8', quantId: 'q4_k_m', kvPrecisionId: 'q4', contextLength: 65536, hostRamGB: 64, ramType: 'ddr4', offloadTables: true, runtime: 'strata' },
    },
    {
      name: 'M4 Max 64G | Qwen3.6 35B Q4_K_M | 16K llama.cpp Metal',
      modelId: 'qwen-3.6-35b-a3b',
      rig: { cpuFamilyId: 'modern_standard', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'macos_metal', gpus: [{ gpuId: 'm4-max-64', linkType: 'unified_soc' }] },
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 16384, speculativeMode: 'off' },
      calcPatch: { gpuId: 'm4-max-64', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 16384, runtime: 'llamacpp' },
    },
    {
      name: 'M1 Max 64G | Qwen2.5 72B Q4_K_M | 8K Ollama',
      modelId: 'qwen-2.5-72b',
      rig: { cpuFamilyId: 'modern_standard', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'macos_metal', gpus: [{ gpuId: 'm1-max-64', linkType: 'unified_soc' }] },
      labCfg: { engineId: 'ollama', quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 8192, speculativeMode: 'off' },
      calcPatch: { gpuId: 'm1-max-64', quantId: 'q4_k_m', kvPrecisionId: 'q8', contextLength: 8192, runtime: 'ollama' },
    },
    {
      name: 'CPU DDR5 64G | Mixtral 8x7B Q4_K_M | 4K llama.cpp',
      modelId: 'mixtral-8x7b',
      rig: { cpuFamilyId: 'ryzen_7000_9000', hostRamGB: 64, storageTier: 'nvme4', osEnv: 'linux_headless', gpus: [] },
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, offloadMode: 'cpu_only', speculativeMode: 'off' },
      calcPatch: { gpuId: 'cpu-ram-64', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, ramType: 'ddr5', runtime: 'llamacpp' },
    },
  ];

  for (const tc of parityMatrix) {
    const lab = simulateRigRun(tc.rig, getModel(tc.modelId), tc.labCfg);
    const calc = runCalc(tc.modelId, tc.calcPatch);
    // Strata in this catalog targets NVIDIA only. Keep the original AMD case
    // as a compatibility regression and still compare its memory arithmetic.
    if (tc.calcPatch.runtime === 'strata' && tc.calcPatch.gpuId === 'rx-9070-xt-16') {
      assert.equal(lab.engineCompatible, false);
      assert.ok(calc.unsupportedReason);
      assert.equal(calc.estimatedTokPerSec, null);
      assert.ok(Math.abs(lab.totalVramUsedGB - calc.totalVramGB) <= 0.35);
      continue;
    }
    assert.ok(calc.estimatedTokPerSec && calc.estimatedTokPerSec > 0, `${tc.name}: Calc must return positive speed`);
    const tgDeltaPct = Math.abs((lab.estimatedTokPerSec - calc.estimatedTokPerSec) / calc.estimatedTokPerSec) * 100;
    const vramDeltaGB = Math.abs(lab.totalVramUsedGB - calc.totalVramGB);
    assert.ok(
      tgDeltaPct <= 8.0,
      `${tc.name}: Lab (${lab.estimatedTokPerSec}) vs Calc (${calc.estimatedTokPerSec}) diverged by ${tgDeltaPct.toFixed(1)}% (> 8%)`,
    );
    assert.ok(
      vramDeltaGB <= 0.35,
      `${tc.name}: Lab VRAM (${lab.totalVramUsedGB}G) vs Calc VRAM (${calc.totalVramGB}G) diverged by ${vramDeltaGB.toFixed(2)}G`,
    );
  }
});

test('Reddit Batch 2 calibration: long-context decay, multi-GPU topology, hybrid EPYC & SSD n-gram penalty', () => {
  // #4b: RTX 5090 Qwen3.6-35B-A3B Q6_K -> Reddit 205.36 tok/s
  const r4b = simulateRigRun(
    {
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme5',
      osEnv: 'linux_headless',
      gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' }],
    },
    getModel('qwen-3.6-35b-a3b'),
    { engineId: 'llamacpp', quantId: 'q6_k', kvPrecisionId: 'fp16', contextLength: 2048, speculativeMode: 'off' },
  );
  assert.ok(r4b.estimatedTokPerSec >= 185 && r4b.estimatedTokPerSec <= 225, `#4b expected 185-225, got ${r4b.estimatedTokPerSec}`);

  // #9: RTX A6000 48GB Qwen4-35B Q6_K monotonic long-context decay (4K -> 139K -> 1M)
  const rigA6000: RigSpec = {
    cpuFamilyId: 'amd_epyc_server',
    cpuOverrides: { ramGen: 'ddr4', channels: 8 },
    hostRamGB: 256,
    storageTier: 'nvme4',
    osEnv: 'linux_headless',
    gpus: [{ gpuId: 'rtx-a6000-48', linkType: 'pcie4_x16' }],
  };
  const r9Short = simulateRigRun(rigA6000, getModel('qwen-4-35b-a3b'), {
    engineId: 'llamacpp', quantId: 'q6_k', kvPrecisionId: 'q8', contextLength: 4096, offloadTables: true, speculativeMode: 'off',
  });
  const r9Mid = simulateRigRun(rigA6000, getModel('qwen-4-35b-a3b'), {
    engineId: 'llamacpp', quantId: 'q6_k', kvPrecisionId: 'q8', contextLength: 142336, offloadTables: true, speculativeMode: 'off',
  });
  const r9Long = simulateRigRun(rigA6000, getModel('qwen-4-35b-a3b'), {
    engineId: 'llamacpp', quantId: 'q6_k', kvPrecisionId: 'q8', contextLength: 1048576, offloadTables: true, speculativeMode: 'off',
  });
  assert.ok(r9Short.estimatedTokPerSec > r9Mid.estimatedTokPerSec && r9Mid.estimatedTokPerSec > r9Long.estimatedTokPerSec * 2,
    `#9 expected steep monotonic decay, got ${r9Short.estimatedTokPerSec} -> ${r9Mid.estimatedTokPerSec} -> ${r9Long.estimatedTokPerSec}`);

  // #12b: 4x RTX 3090 Mistral Medium 3.5 128B TP=4 over PCIe (NOT false 4-way NVSwitch!) -> Reddit 24.7 tok/s
  const r12b = simulateRigRun(
    {
      cpuFamilyId: 'workstation_hedt',
      cpuOverrides: { ramGen: 'ddr4', hostPcieGen: 3 },
      hostRamGB: 128,
      storageTier: 'nvme3',
      osEnv: 'linux_headless',
      gpus: Array.from({ length: 4 }, () => ({ gpuId: 'rtx-3090-24', linkType: 'pcie3_x8' as const })),
    },
    getModel('mistral-medium-3.5'),
    { engineId: 'vllm', quantId: 'awq', kvPrecisionId: 'fp16', contextLength: 8192, speculativeMode: 'off', forceAllGpus: true },
  );
  assert.equal(r12b.topology.hasNvlinkFabric, false, '4x RTX 3090 must NOT claim 4-way NVSwitch fabric');
  assert.ok(r12b.estimatedTokPerSec >= 20 && r12b.estimatedTokPerSec <= 28, `#12b expected 20-28, got ${r12b.estimatedTokPerSec}`);

  // #16 & #19: Hybrid EPYC + GPU ultra-large MoE stays physically bounded below DRAM ceiling
  const r16 = simulateRigRun(
    {
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: { ramGen: 'ddr5', channels: 12, sockets: 1 },
      hostRamGB: 1024,
      storageTier: 'nvme5',
      osEnv: 'linux_headless',
      gpus: [{ gpuId: 'rtx-pro-6000-maxq-96', linkType: 'pcie5_x16' }],
    },
    getModel('kimi-k2.7-code'),
    { engineId: 'ktransformers', quantId: 'iq4_xs', kvPrecisionId: 'fp8', contextLength: 32768, speculativeMode: 'off' },
  );
  assert.ok(r16.estimatedTokPerSec >= 13 && r16.estimatedTokPerSec <= 22, `#16 Kimi-K2.5 KT expected 13-22, got ${r16.estimatedTokPerSec}`);

  const r19 = simulateRigRun(
    {
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: { ramGen: 'ddr4', channels: 8, sockets: 1 },
      hostRamGB: 1024,
      storageTier: 'nvme4',
      osEnv: 'linux_headless',
      gpus: Array.from({ length: 4 }, () => ({ gpuId: 'rtx-3090-24', linkType: 'pcie4_x16' as const })),
    },
    getModel('deepseek-r1-671b'),
    { engineId: 'ik_llamacpp', quantId: 'iq4_xs', kvPrecisionId: 'q8', contextLength: 16384, speculativeMode: 'off', forceAllGpus: true },
  );
  assert.ok(r19.estimatedTokPerSec >= 6 && r19.estimatedTokPerSec <= 11, `#19 DeepSeek-R1 ik_llama expected 6-11, got ${r19.estimatedTokPerSec}`);

  // #21c: 2x R9700 Qwen2.5-72B Q4_K_M matches Reddit ~11 tok/s on both Lab and Calculator
  const r21c = simulateRigRun(
    {
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme5',
      osEnv: 'linux_headless',
      gpus: [
        { gpuId: 'radeon-ai-pro-r9700-32', linkType: 'pcie5_x8' },
        { gpuId: 'radeon-ai-pro-r9700-32', linkType: 'pcie5_x8' },
      ],
    },
    getModel('qwen-2.5-72b'),
    { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 2048, speculativeMode: 'off', forceAllGpus: true },
  );
  const c21c = runCalc('qwen-2.5-72b', { gpuId: 'radeon-ai-pro-r9700-32', gpuCount: 2, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 2048, runtime: 'llamacpp' });
  assert.ok(r21c.estimatedTokPerSec >= 9.5 && r21c.estimatedTokPerSec <= 13, `#21c expected 9.5-13, got ${r21c.estimatedTokPerSec}`);
  assert.ok(c21c.estimatedTokPerSec !== null && Math.abs(r21c.estimatedTokPerSec - c21c.estimatedTokPerSec) <= 0.5, `#21c Lab (${r21c.estimatedTokPerSec}) vs Calc (${c21c.estimatedTokPerSec}) parity`);

  // #23: Newly added Qwen3 235B-A22B preset on Strix Halo 128GB matches ~11.1 tok/s
  const r23 = simulateRigRun(
    {
      cpuFamilyId: 'modern_standard',
      hostRamGB: 128,
      storageTier: 'nvme4',
      osEnv: 'windows_wddm',
      gpus: [{ gpuId: 'strix-halo-128', linkType: 'unified_soc' }],
    },
    getModel('qwen-3-235b-a22b'),
    { engineId: 'llamacpp', quantId: 'q2_k', kvPrecisionId: 'q8', contextLength: 12288, speculativeMode: 'off' },
  );
  assert.ok(r23.estimatedTokPerSec >= 9 && r23.estimatedTokPerSec <= 14, `#23 Qwen3-235B Strix Halo expected 9-14, got ${r23.estimatedTokPerSec}`);

  // #24b vs #24c: M5 Max Qwen4 MLX+MTP SSD n-gram offload imposes ~10-18% penalty (Reddit: -14.9%)
  const rigM5: RigSpec = {
    cpuFamilyId: 'modern_standard',
    hostRamGB: 64,
    storageTier: 'nvme4',
    osEnv: 'macos_metal',
    gpus: [{ gpuId: 'm5-max-64', linkType: 'unified_soc' }],
  };
  const r24Ram = simulateRigRun(rigM5, getModel('qwen-4-35b-a3b'), {
    engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 4096, offloadTables: false, speculativeMode: 'mtp', speculativeWorkload: 'code',
  });
  const r24Ssd = simulateRigRun(rigM5, getModel('qwen-4-35b-a3b'), {
    engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 4096, offloadTables: true, speculativeMode: 'mtp', speculativeWorkload: 'code',
  });
  // Keep the old timing formula as a diagnostic only. The MLX command
  // cannot express separate SSD placement and must not be recommended.
  assert.equal(r24Ram.engineCompatible, true);
  assert.equal(r24Ssd.engineCompatible, false);
  assert.match(r24Ssd.unsupportedReason ?? '', /sparse table/);
  const ssdDropPct = ((r24Ram.estimatedTokPerSec - r24Ssd.estimatedTokPerSec) / r24Ram.estimatedTokPerSec) * 100;
  assert.ok(ssdDropPct >= 9 && ssdDropPct <= 20, `#24 SSD n-gram drop expected 9-20%, got ${ssdDropPct.toFixed(1)}%`);
});

test('Multi-node connected AI Boxes & Unified Macs: VRAM pooling, real interconnect fabric, CLI & Calc parity', () => {
  // 2x DGX Spark GB10 (256 GB pooled) over ConnectX-7 200GbE running Qwen3-235B-A22B Q4_K_M (~132 GB, won't fit on 1x!)
  const rig2xSpark: RigSpec = {
    cpuFamilyId: 'modern_standard',
    hostRamGB: 256,
    storageTier: 'nvme5',
    osEnv: 'linux_headless',
    clusterInterconnect: 'nic_200g',
    gpus: [
      { gpuId: 'dgx-spark-128', linkType: 'unified_soc', isDisplayPrimary: true },
      { gpuId: 'dgx-spark-128', linkType: 'unified_soc' },
    ],
  };
  const sparkLlama = simulateRigRun(rig2xSpark, getModel('qwen-3-235b-a22b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 16384,
    speculativeMode: 'off',
    forceAllGpus: true,
  });
  assert.equal(sparkLlama.topology.isUnifiedRig, true);
  assert.equal(sparkLlama.topology.totalRawVramGB, 256);
  assert.equal(sparkLlama.status, 'fit');
  assert.equal(sparkLlama.interGpuPeerBwGBs, 22, '2x DGX Spark must use ConnectX-7 200GbE (22 GB/s), NOT 177 GB/s PCIe P2P');
  assert.ok(sparkLlama.runCommand.includes('--rpc node2:50052'), `Expected llama.cpp --rpc flag, got: ${sparkLlama.runCommand}`);

  // Verify Lab vs Calculator parity on 2x DGX Spark cluster!
  const calc2xSpark = runCalc('qwen-3-235b-a22b', {
    gpuId: 'dgx-spark-128',
    gpuCount: 2,
    clusterInterconnect: 'nic_200g',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 16384,
    runtime: 'llamacpp',
  });
  assert.ok(calc2xSpark.estimatedTokPerSec !== null);
  const sparkDeltaPct = Math.abs((sparkLlama.estimatedTokPerSec - calc2xSpark.estimatedTokPerSec) / calc2xSpark.estimatedTokPerSec) * 100;
  assert.ok(sparkDeltaPct <= 6, `2x DGX Spark Lab (${sparkLlama.estimatedTokPerSec}) vs Calc (${calc2xSpark.estimatedTokPerSec}) delta ${sparkDeltaPct.toFixed(1)}%`);

  // Verify 4x DGX Spark vLLM TP=4 and llama.cpp PP parity between Lab and Calculator (<= 8%)
  const rig4xSpark: RigSpec = {
    ...rig2xSpark,
    hostRamGB: 512,
    gpus: Array.from({ length: 4 }, () => ({ gpuId: 'dgx-spark-128', linkType: 'unified_soc' as const })),
  };
  // Compare supported formats. vLLM cannot apply the llama.cpp Q4_0 KV
  // selection, and the llama.cpp command cannot silently substitute GGUF for NVFP4.
  const spark4VllmLab = simulateRigRun(rig4xSpark, getModel('qwen-3-235b-a22b'), {
    engineId: 'vllm',
    quantId: 'nvfp4',
    kvPrecisionId: 'fp8',
    contextLength: 16384,
    speculativeMode: 'off',
    forceAllGpus: true,
  });
  const spark4VllmCalc = runCalc('qwen-3-235b-a22b', {
    gpuId: 'dgx-spark-128',
    gpuCount: 4,
    clusterInterconnect: 'nic_200g',
    quantId: 'nvfp4',
    kvPrecisionId: 'fp8',
    contextLength: 16384,
    runtime: 'vllm',
    hostRamGB: 512,
  });
  assert.ok(spark4VllmCalc.estimatedTokPerSec !== null);
  const spark4VllmDeltaPct = Math.abs((spark4VllmLab.estimatedTokPerSec - spark4VllmCalc.estimatedTokPerSec) / spark4VllmCalc.estimatedTokPerSec) * 100;
  assert.ok(spark4VllmDeltaPct <= 8, `4x DGX Spark vLLM Lab (${spark4VllmLab.estimatedTokPerSec}) vs Calc (${spark4VllmCalc.estimatedTokPerSec}) delta ${spark4VllmDeltaPct.toFixed(1)}%`);

  const spark4LlamaLab = simulateRigRun(rig4xSpark, getModel('qwen-3-235b-a22b'), {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q4',
    contextLength: 16384,
    speculativeMode: 'off',
    forceAllGpus: true,
  });
  const spark4LlamaCalc = runCalc('qwen-3-235b-a22b', {
    gpuId: 'dgx-spark-128',
    gpuCount: 4,
    clusterInterconnect: 'nic_200g',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q4',
    contextLength: 16384,
    runtime: 'llamacpp',
    hostRamGB: 512,
  });
  assert.ok(spark4LlamaCalc.estimatedTokPerSec !== null);
  const spark4LlamaDeltaPct = Math.abs((spark4LlamaLab.estimatedTokPerSec - spark4LlamaCalc.estimatedTokPerSec) / spark4LlamaCalc.estimatedTokPerSec) * 100;
  assert.ok(spark4LlamaDeltaPct <= 6, `4x DGX Spark llama.cpp Lab (${spark4LlamaLab.estimatedTokPerSec}) vs Calc (${spark4LlamaCalc.estimatedTokPerSec}) delta ${spark4LlamaDeltaPct.toFixed(1)}%`);

  // Interconnect sensitivity on 2x DGX Spark vLLM TP=2: 200GbE ConnectX-7 must clearly beat 1GbE LAN!
  const sparkVllmFast = simulateRigRun(rig2xSpark, getModel('qwen-3-235b-a22b'), {
    engineId: 'vllm',
    quantId: 'awq',
    kvPrecisionId: 'fp8',
    contextLength: 16384,
    speculativeMode: 'off',
    forceAllGpus: true,
  });
  const sparkVllmSlow = simulateRigRun({ ...rig2xSpark, clusterInterconnect: 'eth_1g' }, getModel('qwen-3-235b-a22b'), {
    engineId: 'vllm',
    quantId: 'awq',
    kvPrecisionId: 'fp8',
    contextLength: 16384,
    speculativeMode: 'off',
    forceAllGpus: true,
  });
  assert.ok(
    sparkVllmFast.estimatedTokPerSec > sparkVllmSlow.estimatedTokPerSec * 1.5,
    `200GbE (${sparkVllmFast.estimatedTokPerSec}) must clearly beat 1GbE (${sparkVllmSlow.estimatedTokPerSec}) on TP=2`,
  );

  // 2x Mac Studio M3 Ultra (1024 GB pooled) over TB5 RDMA running DeepSeek-R1 671B MLX 4-bit
  const rig2xMac: RigSpec = {
    cpuFamilyId: 'modern_standard',
    hostRamGB: 1024,
    storageTier: 'nvme4',
    osEnv: 'macos_metal',
    gpus: [
      { gpuId: 'm3-ultra-512', linkType: 'unified_soc', isDisplayPrimary: true },
      { gpuId: 'm3-ultra-512', linkType: 'unified_soc' },
    ],
  };
  const macCluster = simulateRigRun(rig2xMac, getModel('deepseek-r1-671b'), {
    engineId: 'mlx',
    quantId: 'mlx_4bit',
    kvPrecisionId: 'fp16',
    contextLength: 32768,
    speculativeMode: 'off',
    forceAllGpus: true,
  });
  assert.equal(macCluster.status, 'fit');
  assert.equal(macCluster.interGpuPeerBwGBs, 10.5, '2x M3 Ultra auto interconnect must resolve to TB5 120G RDMA (10.5 GB/s)');
  assert.ok(macCluster.runCommand.includes('mlx.launch --hostfile hosts.json'), `Expected mlx.launch CLI, got: ${macCluster.runCommand}`);
});

test('Reddit Batch 3 final audit: 18 independent r/LocalLLaMA benchmarks & strict Lab-vs-Calc parity', () => {
  interface Batch3Case {
    readonly id: string;
    readonly modelId: string;
    readonly rig: RigSpec;
    readonly labCfg: RigRunConfig;
    readonly calcPatch: Partial<CalculatorState>;
    readonly sameEngine: boolean;
    readonly redditMin: number;
    readonly redditMax: number;
  }

  const makeDiscreteRig = (
    gpuId: string,
    count: number,
    osEnv: RigSpec['osEnv'] = 'linux_headless',
    linkType: RigSpec['gpus'][number]['linkType'] = 'pcie4_x16',
  ): RigSpec => ({
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    osEnv,
    gpus: Array.from({ length: count }, () => ({ gpuId, linkType })),
  });

  const makeUnifiedRig = (
    gpuId: string,
    ramGB: number,
    osEnv: RigSpec['osEnv'] = 'macos_metal',
    count = 1,
  ): RigSpec => ({
    cpuFamilyId: 'modern_standard',
    hostRamGB: ramGB * count,
    storageTier: 'nvme4',
    osEnv,
    gpus: Array.from({ length: count }, (_, idx) => ({
      gpuId,
      linkType: 'unified_soc' as const,
      isDisplayPrimary: idx === 0,
    })),
  });

  const cases: Batch3Case[] = [
    {
      id: 'R1 RTX 4090 Llama-3.1-8B Q4',
      modelId: 'llama-3.1-8b',
      rig: makeDiscreteRig('rtx-4090-24', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-4090-24', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 115,
      redditMax: 140,
    },
    {
      id: 'R2 RTX 4090 Phi-4-14B Q4',
      modelId: 'phi-4-14b',
      rig: makeDiscreteRig('rtx-4090-24', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-4090-24', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 65,
      redditMax: 95,
    },
    {
      id: 'R3 RTX 4090 Qwen3-32B Q4',
      modelId: 'qwen-3-32b',
      rig: makeDiscreteRig('rtx-4090-24', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-4090-24', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 33,
      redditMax: 50,
    },
    {
      id: 'R4 RTX 3090 Gemma-3-27B Q4',
      modelId: 'gemma-3-27b',
      rig: makeDiscreteRig('rtx-3090-24', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-3090-24', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 25,
      redditMax: 39,
    },
    {
      id: 'R5 RTX 5090 Gemma-3-27B Q4',
      modelId: 'gemma-3-27b',
      rig: makeDiscreteRig('rtx-5090-32', 1, 'linux_headless', 'pcie5_x16'),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-5090-32', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 65,
      redditMax: 85,
    },
    {
      id: 'R6 RTX 3060 12G Llama-3.1-8B Q4',
      modelId: 'llama-3.1-8b',
      rig: makeDiscreteRig('rtx-3060-12', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-3060-12', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 42,
      redditMax: 60,
    },
    {
      id: 'R7 RTX 3060 12G Phi-4-14B Q4',
      modelId: 'phi-4-14b',
      rig: makeDiscreteRig('rtx-3060-12', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-3060-12', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 20,
      redditMax: 28,
    },
    {
      id: 'R8 RTX 4060 8G Llama-3.1-8B Q4',
      modelId: 'llama-3.1-8b',
      rig: makeDiscreteRig('rtx-4060-8', 1, 'windows_wddm'),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-4060-8', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 30,
      redditMax: 45,
    },
    {
      id: 'R9 RX 7900 XTX Llama-3.1-8B Q4',
      modelId: 'llama-3.1-8b',
      rig: makeDiscreteRig('rx-7900-xtx-24', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rx-7900-xtx-24', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 66,
      redditMax: 114,
    },
    {
      id: 'R10 RX 7900 XTX Qwen3-32B Q4',
      modelId: 'qwen-3-32b',
      rig: makeDiscreteRig('rx-7900-xtx-24', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rx-7900-xtx-24', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 32,
      redditMax: 42,
    },
    {
      id: 'R11 2x RTX 3090 Llama-3.3-70B Q4',
      modelId: 'llama-3.3-70b',
      rig: makeDiscreteRig('rtx-3090-24', 2),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, speculativeMode: 'off', forceAllGpus: true },
      calcPatch: { gpuId: 'rtx-3090-24', gpuCount: 2, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 14,
      redditMax: 18.5,
    },
    {
      id: 'R12 RTX 3090 Qwen3-30B-A3B Q4',
      modelId: 'qwen-3-30b-a3b',
      rig: makeDiscreteRig('rtx-3090-24', 1),
      labCfg: { engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, speculativeMode: 'off' },
      calcPatch: { gpuId: 'rtx-3090-24', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 8192, runtime: 'llamacpp' },
      sameEngine: true,
      redditMin: 85,
      redditMax: 130,
    },
    {
      id: 'R13 M4 Max 128G Llama-3.1-8B MLX',
      modelId: 'llama-3.1-8b',
      rig: makeUnifiedRig('m4-max-128', 128),
      labCfg: { engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'm4-max-128', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: false,
      redditMin: 90,
      redditMax: 110,
    },
    {
      id: 'R14 M4 Max 128G Phi-4-14B MLX',
      modelId: 'phi-4-14b',
      rig: makeUnifiedRig('m4-max-128', 128),
      labCfg: { engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'm4-max-128', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: false,
      redditMin: 46,
      redditMax: 58,
    },
    {
      id: 'R15 M4 Max 128G Qwen3-32B MLX',
      modelId: 'qwen-3-32b',
      rig: makeUnifiedRig('m4-max-128', 128),
      labCfg: { engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'm4-max-128', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: false,
      redditMin: 20,
      redditMax: 26,
    },
    {
      id: 'R16 M4 Max 128G Llama-3.3-70B MLX',
      modelId: 'llama-3.3-70b',
      rig: makeUnifiedRig('m4-max-128', 128),
      labCfg: { engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'm4-max-128', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: false,
      redditMin: 9.5,
      redditMax: 13,
    },
    {
      id: 'R17 M3 Ultra 256G Llama-3.3-70B MLX',
      modelId: 'llama-3.3-70b',
      rig: makeUnifiedRig('m3-ultra-256', 256),
      labCfg: { engineId: 'mlx', quantId: 'mlx_4bit', kvPrecisionId: 'fp16', contextLength: 4096, speculativeMode: 'off' },
      calcPatch: { gpuId: 'm3-ultra-256', gpuCount: 1, quantId: 'q4_k_m', kvPrecisionId: 'fp16', contextLength: 4096, runtime: 'llamacpp' },
      sameEngine: false,
      redditMin: 15,
      redditMax: 19,
    },
    {
      id: 'R18 2x DGX Spark gpt-oss-120b vLLM TP=2',
      modelId: 'gpt-oss-120b',
      rig: {
        ...makeUnifiedRig('dgx-spark-128', 128, 'linux_headless', 2),
        clusterInterconnect: 'nic_200g',
      },
      labCfg: { engineId: 'vllm', quantId: 'mxfp4', kvPrecisionId: 'fp16', contextLength: 32768, speculativeMode: 'off', forceAllGpus: true },
      calcPatch: { gpuId: 'dgx-spark-128', gpuCount: 2, clusterInterconnect: 'nic_200g', quantId: 'mxfp4', kvPrecisionId: 'fp16', contextLength: 32768, runtime: 'vllm' },
      sameEngine: true,
      redditMin: 30,
      redditMax: 55,
    },
  ];

  for (const c of cases) {
    const lab = simulateRigRun(c.rig, getModel(c.modelId), c.labCfg);
    const calc = runCalc(c.modelId, c.calcPatch);
    assert.notEqual(lab.status, 'oom', `${c.id}: Lab must fit`);
    assert.notEqual(calc.status, 'oom', `${c.id}: Calc must fit`);
    assert.ok(
      lab.estimatedTokPerSec >= c.redditMin * 0.85 && lab.estimatedTokPerSec <= c.redditMax * 1.15,
      `${c.id}: Lab ${lab.estimatedTokPerSec} tok/s outside +/-15% of Reddit ${c.redditMin}-${c.redditMax}`,
    );
    if (c.sameEngine) {
      assert.ok(calc.estimatedTokPerSec !== null, `${c.id}: Calc tok/s missing`);
      const deltaPct = Math.abs((lab.estimatedTokPerSec - calc.estimatedTokPerSec) / calc.estimatedTokPerSec) * 100;
      assert.ok(
        deltaPct <= 7,
        `${c.id}: Lab (${lab.estimatedTokPerSec}) vs Calc (${calc.estimatedTokPerSec}) parity delta ${deltaPct.toFixed(1)}% > 7%`,
      );
    }
  }
});

test('Final audit invariants: slot-order symmetry, KV replication, --kv-offload, unified auto link, MLX quant gating, URL aliases & zero em dashes', () => {
  // 1. Mixed-vendor GPU slot order invariance
  const mixedAB: RigSpec = {
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    osEnv: 'linux_headless',
    gpus: [
      { gpuId: 'rtx-4090-24', linkType: 'pcie4_x16' },
      { gpuId: 'rx-7900-xtx-24', linkType: 'pcie4_x8' },
    ],
  };
  const mixedBA: RigSpec = {
    ...mixedAB,
    gpus: [
      { gpuId: 'rx-7900-xtx-24', linkType: 'pcie4_x8' },
      { gpuId: 'rtx-4090-24', linkType: 'pcie4_x16' },
    ],
  };
  const cfgMixed: RigRunConfig = {
    engineId: 'llamacpp',
    quantId: 'q4_k_m',
    kvPrecisionId: 'fp16',
    contextLength: 8192,
    speculativeMode: 'off',
    forceAllGpus: true,
  };
  const simAB = simulateRigRun(mixedAB, getModel('qwen-3-32b'), cfgMixed);
  const simBA = simulateRigRun(mixedBA, getModel('qwen-3-32b'), cfgMixed);
  assert.equal(simAB.estimatedTokPerSec, simBA.estimatedTokPerSec, 'Mixed-vendor tok/s must be slot-order invariant');
  assert.equal(simAB.totalVramUsedGB, simBA.totalVramUsedGB, 'Mixed-vendor VRAM must be slot-order invariant');

  // 2. Calculator llama.cpp multi-GPU pipeline split does NOT replicate KV heads; vLLM TP does
  const calcLlama4x = runCalc('qwen-4-35b-a3b', {
    gpuId: 'rtx-4090-24',
    gpuCount: 4,
    quantId: 'q8_0',
    kvPrecisionId: 'fp16',
    contextLength: 131072,
    runtime: 'llamacpp',
    offloadTables: true,
  });
  const calcVllm4x = runCalc('qwen-4-35b-a3b', {
    gpuId: 'rtx-4090-24',
    gpuCount: 4,
    quantId: 'q8_0',
    kvPrecisionId: 'fp16',
    contextLength: 131072,
    runtime: 'vllm',
    offloadTables: true,
  });
  assert.equal(calcLlama4x.tpKvReplicationFactor, 1, 'llama.cpp pipeline split must not replicate KV heads');
  assert.equal(calcVllm4x.tpKvReplicationFactor, 2, 'vLLM TP=4 with 2 KV heads must replicate KV 2x');

  // 3. Hypothetical cache placement keeps its arithmetic without inventing a CLI flag
  const denseKvRig: RigSpec = {
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    osEnv: 'linux_desktop',
    gpus: [{ gpuId: 'rx-9070-xt-16', linkType: 'pcie5_x16' }],
  };
  const labDenseKv = simulateRigRun(denseKvRig, getModel('qwen-3.6-27b'), {
    engineId: 'llamacpp',
    quantId: 'iq4_xs',
    kvPrecisionId: 'q4',
    contextLength: 262144,
    kvStreaming: true,
    speculativeMode: 'off',
  });
  assert.notEqual(labDenseKv.status, 'oom');
  assert.ok(labDenseKv.maxSafeContextTokens >= 262144, `Lab dense --kv-offload maxSafeContextTokens (${labDenseKv.maxSafeContextTokens}) must cover 262K`);

  const calcDenseKvState: CalculatorState = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: 'qwen-3.6-27b',
    mode: 'inference',
    gpuId: 'rx-9070-xt-16',
    gpuCount: 1,
    quantId: 'q3_k_m',
    kvPrecisionId: 'q4',
    contextLength: 262144,
    runtime: 'llamacpp',
    kvStreaming: true,
    hostRamGB: 64,
  };
  const calcDenseKv = calculateVramBreakdown(calcDenseKvState);
  assert.notEqual(calcDenseKv.status, 'oom');
  assert.ok(calcDenseKv.maxSafeContextTokens >= 262144, `Calc dense --kv-offload maxSafeContextTokens (${calcDenseKv.maxSafeContextTokens}) must cover 262K`);
  assert.match(calcDenseKv.unsupportedReason ?? '', /hypothetical/);
  assert.doesNotMatch(calcDenseKv.runCommand, /--kv-offload|llama-cli/);

  // 4. Multi-node 2x DGX Spark auto interconnect resolves to 200G ConnectX-7
  const sparkAuto = runCalc('gpt-oss-120b', {
    gpuId: 'dgx-spark-128',
    gpuCount: 2,
    clusterInterconnect: 'auto',
    quantId: 'mxfp4',
    kvPrecisionId: 'fp8',
    contextLength: 8192,
    runtime: 'vllm',
  });
  assert.equal(sparkAuto.resolvedInterconnect?.id, 'nic_200g');

  // 5. Apple Silicon QLoRA Context Cliff parity with breakdown
  const macQloraState: CalculatorState = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: 'llama-3.1-8b',
    mode: 'qlora',
    gpuId: 'm4-pro-48',
    gpuCount: 1,
    contextLength: 4096,
    batchSize: 1,
    loraRank: 16,
    gradCheckpointing: true,
    flashAttnChunkedCe: true,
  };
  const macQloraBd = calculateVramBreakdown(macQloraState);
  const macQloraCliff = buildContextCliffSeries(macQloraState, macQloraBd);
  const cliff4k = macQloraCliff.points.find((p) => p.contextTokens === 4096);
  assert.ok(cliff4k, 'Expected 4096 point in Context Cliff');
  assert.ok(
    Math.abs(macQloraBd.totalVramGB - cliff4k.activeTotalGB) <= 0.05,
    `Apple Silicon QLoRA breakdown (${macQloraBd.totalVramGB}) vs Context Cliff (${cliff4k.activeTotalGB}) must match`,
  );

  // 6. MLX solver only recommends mxfp4 on native MXFP4 models
  const macStudio = RIG_ARCHETYPE_PRESETS.find((p) => p.id === 'mac-studio-m4-max-128')!.rig;
  const macLlama = solveOptimalRecipes(macStudio, getModel('llama-3.3-70b'), { targetContext: 16384 });
  assert.ok(
    macLlama.recipes.every((r) => !(r.simulation.engine.id === 'mlx' && r.simulation.config.quantId === 'mxfp4')),
    'MLX must never recommend non-existent mxfp4 repos for non-MXFP4 models like Llama 3.3 70B',
  );
  assert.equal(macLlama.recipes[0].simulation.config.quantId, 'mlx_4bit');
  const macGptOss = solveOptimalRecipes(macStudio, getModel('gpt-oss-120b'), { targetContext: 16384 });
  assert.equal(macGptOss.recipes[0].simulation.config.quantId, 'mxfp4');

  // 7. Calculator URL parser supports short query aliases (m, q, b, n)
  const shortParsed = parseStateFromSearch('?m=llama-3.3-70b&q=q4_k_m&ctx=8192&gpu=rtx-3090-24&n=2&b=4');
  assert.equal(shortParsed.modelId, 'llama-3.3-70b');
  assert.equal(shortParsed.quantId, 'q4_k_m');
  assert.equal(shortParsed.contextLength, 8192);
  assert.equal(shortParsed.gpuId, 'rtx-3090-24');
  assert.equal(shortParsed.gpuCount, 2);
  assert.equal(shortParsed.batchSize, 4);

  // 8. Zero em dashes across both tools' engines and React UI components
  const repoRoot = process.cwd();
  const checkedFiles = [
    'src/components/tools/LlmVramCalculator.tsx',
    'src/components/tools/LlmRigLab.tsx',
    'src/components/tools/rig-lab/RigSetupWizard.tsx',
    'src/components/tools/rig-lab/RigWorkbenchCanvas.tsx',
    'src/components/tools/rig-lab/ComponentInspector.tsx',
    'src/components/tools/rig-lab/Mode2CatalogRankerView.tsx',
    'src/components/tools/rig-lab/Mode3CostComparisonView.tsx',
    'src/lib/utils/llmVramEngine.ts',
    'src/lib/utils/rigPhysicsEngine.ts',
    'src/lib/utils/rigSolver.ts',
    'src/lib/utils/rigCostSolver.ts',
  ];
  for (const rel of checkedFiles) {
    const content = fs.readFileSync(path.join(repoRoot, rel), 'utf8');
    assert.ok(!content.includes('\u2014'), `Found forbidden em dash (U+2014) in ${rel}`);
  }
});

test('256GB frontier MoE rig calibration: hybrid DDR4 EPYC, 2x DGX Spark MTP, M5 Ultra 1M CSA2 TTFT & 4x R9700', () => {
  const ds41 = getModel('deepseek-v4.1-flash');
  const qwen38 = getModel('qwen-3.8-flash-next');

  // 1. 1x RTX 3090 (24GB) + 256GB 8-ch DDR4 EPYC running DeepSeek V4.1 Flash (real: ~26 tok/s 1u, ~41 tok/s 4u)
  const rig3090Ddr4: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    cpuOverrides: { ramGen: 'ddr4', channels: 8, sockets: 1 },
    hostRamGB: 256,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-3090-24', linkType: 'pcie4_x16' }],
  };
  const r3090Q3 = simulateRigRun(rig3090Ddr4, ds41, {
    engineId: 'strata',
    quantId: 'q3_k_m',
    kvPrecisionId: 'q8',
    contextLength: 262144,
    batchSize: 1,
    offloadTables: true,
    speculativeMode: 'off',
  });
  const r3090Q3Batch4 = simulateRigRun(rig3090Ddr4, ds41, {
    engineId: 'strata',
    quantId: 'q3_k_m',
    kvPrecisionId: 'q8',
    contextLength: 262144,
    batchSize: 4,
    offloadTables: true,
    speculativeMode: 'off',
  });
  const c3090Q3 = runCalc('deepseek-v4.1-flash', {
    gpuId: 'rtx-3090-24',
    quantId: 'q3_k_m',
    kvPrecisionId: 'q8',
    contextLength: 262144,
    runtime: 'strata',
    hostRamGB: 256,
    ramType: 'ddr4_8ch',
    offloadTables: true,
  });
  const solved3090 = solveOptimalRecipes(rig3090Ddr4, ds41, { targetContext: 262144, batchSize: 1 });
  assert.ok(r3090Q3.estimatedTokPerSec >= 18 && r3090Q3.estimatedTokPerSec <= 30, `3090+DDR4 1u expected 18-30, got ${r3090Q3.estimatedTokPerSec}`);
  assert.ok(r3090Q3Batch4.batchedTokPerSec >= 30 && r3090Q3Batch4.batchedTokPerSec <= 50, `3090+DDR4 4u expected 30-50, got ${r3090Q3Batch4.batchedTokPerSec}`);
  assert.ok(c3090Q3.estimatedTokPerSec !== null && c3090Q3.estimatedTokPerSec >= 18 && c3090Q3.estimatedTokPerSec <= 30, `Calc 3090+DDR4 expected 18-30, got ${c3090Q3.estimatedTokPerSec}`);
  assert.ok(solved3090.recipes[0].simulation.estimatedTokPerSec >= 18, `Solver max_speed on 3090+DDR4 must not trap on SSD-spilling Q4, got ${solved3090.recipes[0].simulation.estimatedTokPerSec}`);

  // 2. 1x RTX PRO 6000 (96GB) + 512GB 8-ch DDR4 running native DeepSeek V4.1 Flash (real: ~65 tok/s 1u, ~143 tok/s 8u)
  const rigPro6000Ddr4: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    cpuOverrides: { ramGen: 'ddr4', channels: 8, sockets: 1 },
    hostRamGB: 512,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-pro-6000-96', linkType: 'pcie5_x16' }],
  };
  const rPro60001u = simulateRigRun(rigPro6000Ddr4, ds41, {
    engineId: 'basalt',
    quantId: 'native',
    kvPrecisionId: 'fp8',
    contextLength: 65536,
    batchSize: 1,
    offloadTables: true,
    speculativeMode: 'off',
  });
  const rPro60008u = simulateRigRun(rigPro6000Ddr4, ds41, {
    engineId: 'strata',
    quantId: 'native',
    kvPrecisionId: 'fp8',
    contextLength: 65536,
    batchSize: 8,
    offloadTables: true,
    speculativeMode: 'off',
  });
  assert.ok(rPro60001u.estimatedTokPerSec >= 52 && rPro60001u.estimatedTokPerSec <= 78, `PRO 6000+DDR4 1u expected 52-78, got ${rPro60001u.estimatedTokPerSec}`);
  assert.ok(rPro60008u.batchedTokPerSec >= 110 && rPro60008u.batchedTokPerSec <= 170, `PRO 6000+DDR4 8u expected 110-170, got ${rPro60008u.batchedTokPerSec}`);

  // 3. 2x DGX Spark 128GB (256GB pooled, 200GbE) MTP code boost & prefill (real: ~31 base, ~87 code MTP, ~2100 pp)
  const rig2xSpark: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 256,
    storageTier: 'nvme4',
    clusterInterconnect: 'nic_200g',
    unifiedOverride: true,
    gpus: [
      { gpuId: 'dgx-spark-128', linkType: 'unified_soc', isDisplayPrimary: true },
      { gpuId: 'dgx-spark-128', linkType: 'unified_soc' },
    ],
  };
  const sparkSolved = solveOptimalRecipes(rig2xSpark, ds41, { targetContext: 65536, batchSize: 1 });
  const sparkBest = sparkSolved.recipes[0].simulation;
  assert.ok(sparkBest.usableVramPoolGB >= 240, `2x DGX Spark override pool expected >= 240 GB, got ${sparkBest.usableVramPoolGB}`);
  assert.ok(sparkBest.estimatedTokPerSec >= 65 && sparkBest.estimatedTokPerSec <= 115, `2x DGX Spark MTP expected 65-115 tok/s, got ${sparkBest.estimatedTokPerSec}`);
  assert.ok(sparkBest.prefillTokPerSec >= 1500 && sparkBest.prefillTokPerSec <= 2600, `2x DGX Spark prefill expected 1500-2600 tok/s, got ${sparkBest.prefillTokPerSec}`);

  // 4. Mac Studio M5 Ultra 256GB (sysctl 248GB) 1M-context CSA2 TTFT & KV cache (real: ~0.93GB KV, ~740s TTFT)
  const rigM5Ultra: RigSpec = {
    osEnv: 'macos_metal',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 256,
    storageTier: 'nvme5',
    unifiedOverride: true,
    gpus: [{ gpuId: 'm5-ultra-256', linkType: 'unified_soc' }],
  };
  const m51m = simulateRigRun(rigM5Ultra, ds41, {
    engineId: 'llamacpp',
    quantId: 'q2_k',
    kvPrecisionId: 'fp8',
    contextLength: 1048576,
    promptTokens: 1048576,
    offloadTables: true,
    speculativeMode: 'off',
  });
  assert.equal(m51m.usableVramPoolGB, 248, 'M5 Ultra 256GB sysctl override must unlock 248 GB');
  assert.ok(m51m.kvCacheGB >= 0.8 && m51m.kvCacheGB <= 1.05, `1M KV expected 0.8-1.05 GB, got ${m51m.kvCacheGB}`);
  assert.ok(m51m.ttftSeconds >= 550 && m51m.ttftSeconds <= 950, `M5 Ultra 1M CSA2 TTFT expected 550-950s (real ~740s), got ${m51m.ttftSeconds}s`);

  // 5. The reported ~236 tok/s lacks a matched artifact and placement.
  // The previous winner silently removed 47.68 GiB without a launch option.
  const rig4xR9700: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'amd_epyc_server',
    hostRamGB: 128,
    storageTier: 'nvme5',
    gpus: Array.from({ length: 4 }, () => ({ gpuId: 'radeon-ai-pro-r9700-32', linkType: 'pcie5_x16' as const })),
  };
  const workload = {
    engineId: 'sglang', quantId: 'awq', kvPrecisionId: 'fp16', speculativeMode: 'mtp',
    contextLength: 32768, batchSize: 1, offloadMode: 'auto',
  } as const;
  const resident = simulateRigRun(rig4xR9700, qwen38, workload);
  const hypothetical = simulateRigRun(rig4xR9700, qwen38, { ...workload, offloadTables: true });
  assert.equal(resident.engineCompatible, true);
  assert.equal(resident.status, 'oom');
  assert.equal(resident.offloadedTableGB, 0);
  assert.equal(hypothetical.engineCompatible, false);
  assert.equal(hypothetical.offloadedTableGB, 47.68);
  assert.match(hypothetical.unsupportedReason ?? '', /sparse table/);
  const { recipes, allCandidates } = solveOptimalRecipes(rig4xR9700, qwen38, {
    targetContext: 32768, batchSize: 1, includeAllCandidates: true,
  });
  assert.ok(recipes.length);
  assert.ok(allCandidates.every((s) => s.engineCompatible && s.status !== 'oom'));
  assert.ok(!allCandidates.some((s) => s.engine.id === 'sglang' && s.offloadedTableGB > 0));
  const winner = recipes[0].simulation;
  assert.ok(winner.totalVramUsedGB <= winner.usableVramPoolGB);
  const replay = simulateRigRun(rig4xR9700, qwen38, winner.config);
  assert.equal(replay.estimatedTokPerSec, winner.estimatedTokPerSec);
  assert.equal(replay.runCommand, winner.runCommand);
});

test('Reddit Strata consumer & dual-GPU PCIe x4 audit: RTX 2060, 2080, 3060, mixed-gen & 256K limits', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const makeRig = (gpus: RigSpec['gpus']): RigSpec => ({
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_3000_5000',
    cpuOverrides: { ramGen: 'ddr4', channels: 2, hostPcieGen: 3 },
    hostRamGB: 64,
    storageTier: 'nvme3',
    gpus,
  });
  const cfg128: RigRunConfig = {
    engineId: 'strata',
    quantId: 'iq4_xs',
    kvPrecisionId: 'q8',
    contextLength: 131072,
    promptTokens: 910,
    offloadMode: 'moe_cache',
    offloadTables: true,
    kvStreaming: true,
    speculativeMode: 'mtp',
    speculativeWorkload: 'prose',
    forceAllGpus: true,
  };

  // 1. RTX 2060 6GB: ~51 tok/s at 128K, ~24-27 GB RAM (including N-gram table), OOM at 256K, ~196W load
  const r2060 = simulateRigRun(makeRig([{ gpuId: 'rtx-2060-6', linkType: 'pcie3_x16', isDisplayPrimary: true }]), qwen4, cfg128);
  const r2060_256 = simulateRigRun(makeRig([{ gpuId: 'rtx-2060-6', linkType: 'pcie3_x16', isDisplayPrimary: true }]), qwen4, { ...cfg128, contextLength: 262144 });
  assert.ok(r2060.estimatedTokPerSec >= 44 && r2060.estimatedTokPerSec <= 65, `RTX 2060 expected 44-65, got ${r2060.estimatedTokPerSec}`);
  assert.ok(r2060.requiredHostRamGB >= 24 && r2060.requiredHostRamGB <= 29, `RTX 2060 RAM expected 24-29 GB, got ${r2060.requiredHostRamGB}`);
  assert.equal(r2060_256.status, 'oom', 'RTX 2060 6GB must fail 256K Strata launch');
  assert.ok(r2060.topology.power.loadWatts >= 175 && r2060.topology.power.loadWatts <= 225, `RTX 2060 watts expected 175-225W, got ${r2060.topology.power.loadWatts}W`);

  // 2. RTX 2080 8GB: ~68 tok/s at 128K, OOM at 256K; adding 2060 on PCIe 3.0 x4 slows it down (64 vs 68)
  const r2080 = simulateRigRun(makeRig([{ gpuId: 'rtx-2080-8', linkType: 'pcie3_x16', isDisplayPrimary: true }]), qwen4, cfg128);
  const r2080_256 = simulateRigRun(makeRig([{ gpuId: 'rtx-2080-8', linkType: 'pcie3_x16', isDisplayPrimary: true }]), qwen4, { ...cfg128, contextLength: 262144 });
  const r2080_2060 = simulateRigRun(
    makeRig([
      { gpuId: 'rtx-2080-8', linkType: 'pcie3_x16', isDisplayPrimary: true },
      { gpuId: 'rtx-2060-6', linkType: 'pcie3_x4' },
    ]),
    qwen4,
    cfg128,
  );
  assert.equal(r2080_256.status, 'oom', 'RTX 2080 8GB must fail 256K Strata launch');
  assert.ok(r2080_2060.estimatedTokPerSec < r2080.estimatedTokPerSec, `2080+2060(x4) (${r2080_2060.estimatedTokPerSec}) must be slower than 2080 alone (${r2080.estimatedTokPerSec}) due to x4 penalty`);

  // 3. Primary x16 slot placement: 3060(x16)+2080(x4) loads more experts and beats 2080(x16)+3060(x4)
  const r2080_3060 = simulateRigRun(
    makeRig([
      { gpuId: 'rtx-2080-8', linkType: 'pcie3_x16', isDisplayPrimary: true },
      { gpuId: 'rtx-3060-12', linkType: 'pcie3_x4' },
    ]),
    qwen4,
    cfg128,
  );
  const r3060_2080 = simulateRigRun(
    makeRig([
      { gpuId: 'rtx-3060-12', linkType: 'pcie3_x16', isDisplayPrimary: true },
      { gpuId: 'rtx-2080-8', linkType: 'pcie3_x4' },
    ]),
    qwen4,
    cfg128,
  );
  assert.ok(r3060_2080.hotExpertCacheGB > r2080_3060.hotExpertCacheGB + 1.0, `3060(x16)+2080(x4) experts (${r3060_2080.hotExpertCacheGB}G) must exceed 2080(x16)+3060(x4) (${r2080_3060.hotExpertCacheGB}G)`);
  assert.ok(r3060_2080.estimatedTokPerSec > r2080_3060.estimatedTokPerSec, `3060(x16)+2080(x4) (${r3060_2080.estimatedTokPerSec}) must beat 2080(x16)+3060(x4) (${r2080_3060.estimatedTokPerSec})`);

  // 4. Dual RTX 3060 (x16 + x4): ~92 tok/s, ~10-12 GB experts in VRAM, fits 256K, Lab OFF matches Calculator within 6%
  const r2x3060 = simulateRigRun(
    makeRig([
      { gpuId: 'rtx-3060-12', linkType: 'pcie3_x16', isDisplayPrimary: true },
      { gpuId: 'rtx-3060-12', linkType: 'pcie3_x4' },
    ]),
    qwen4,
    cfg128,
  );
  const r2x3060Off = simulateRigRun(
    makeRig([
      { gpuId: 'rtx-3060-12', linkType: 'pcie3_x16', isDisplayPrimary: true },
      { gpuId: 'rtx-3060-12', linkType: 'pcie3_x4' },
    ]),
    qwen4,
    { ...cfg128, speculativeMode: 'off' },
  );
  const c2x3060 = runCalc('qwen-4-35b-a3b', {
    gpuId: 'rtx-3060-12',
    gpuCount: 2,
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: 131072,
    runtime: 'strata',
    hostRamGB: 64,
    ramType: 'ddr4',
    storageType: 'nvme3',
    kvStreaming: true,
    offloadTables: true,
  });
  assert.ok(r2x3060.estimatedTokPerSec >= 80 && r2x3060.estimatedTokPerSec <= 104, `2x 3060 expected 80-104 tok/s, got ${r2x3060.estimatedTokPerSec}`);
  assert.ok(r2x3060.hotExpertCacheGB >= 9 && r2x3060.hotExpertCacheGB <= 12.5, `2x 3060 experts in VRAM expected 9-12.5 GB, got ${r2x3060.hotExpertCacheGB}`);
  assert.ok(c2x3060.estimatedTokPerSec !== null && Math.abs(r2x3060Off.estimatedTokPerSec - c2x3060.estimatedTokPerSec) / c2x3060.estimatedTokPerSec <= 0.08, `2x 3060 Lab OFF (${r2x3060Off.estimatedTokPerSec}) vs Calc (${c2x3060.estimatedTokPerSec}) parity`);

  // 5. Dec-2026 blind Reddit audit regressions:
  //    (a) Strata 0.2.29 DFlash2 on RTX 5070 Laptop 8GB + 32GB RAM (real: 76-96 chat / 108 code)
  const rig5070L: RigSpec = {
    osEnv: 'windows_wddm',
    cpuFamilyId: 'intel_core_12_14_ultra',
    hostRamGB: 32,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-5070-laptop-8', linkType: 'pcie4_x8' }],
  };
  const s5070DfCode = simulateRigRun(rig5070L, qwen4, {
    engineId: 'strata',
    quantId: 'iq3_xxs',
    kvPrecisionId: 'q8',
    contextLength: 65536,
    promptTokens: 6700,
    offloadMode: 'moe_cache',
    offloadTables: true,
    speculativeMode: 'dflash',
    speculativeWorkload: 'code',
  });
  assert.equal(s5070DfCode.speculative.effectiveMode, 'dflash');
  assert.equal(s5070DfCode.engineCompatible, false);
  assert.doesNotMatch(s5070DfCode.runCommand, /strata launch/);
  const supportedDflash = simulateRigRun(rig5070L, qwen4, { ...s5070DfCode.config, quantId: 'q3_k_m' });
  assert.ok(supportedDflash.runCommand.includes('--dflash2'));
  assert.ok(s5070DfCode.estimatedTokPerSec >= 80 && s5070DfCode.estimatedTokPerSec <= 135, `RTX 5070 Laptop Strata DFlash2 code expected 80-135, got ${s5070DfCode.estimatedTokPerSec}`);

  //    (b) SGLang FP8 + DFlash2 prose on RTX PRO 6000 (real: ~312 tok/s)
  const rigPro6000: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 128,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-pro-6000-96', linkType: 'pcie5_x16' }],
  };
  const sglDfProse = simulateRigRun(rigPro6000, qwen4, {
    engineId: 'sglang',
    quantId: 'fp8',
    kvPrecisionId: 'fp8',
    contextLength: 65536,
    offloadTables: false,
    speculativeMode: 'dflash',
    speculativeWorkload: 'prose',
  });
  assert.ok(sglDfProse.estimatedTokPerSec >= 275 && sglDfProse.estimatedTokPerSec <= 370, `SGLang FP8 DFlash2 prose expected 275-370 (real 312), got ${sglDfProse.estimatedTokPerSec}`);

  //    (c) RTX 4070 SUPER 12GB + 32GB DDR5 Q5_K_M 262K partial N-gram NVMe spill must NOT crash MTP (real: 72-102 tok/s)
  const rig4070S: RigSpec = {
    osEnv: 'windows_wddm',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 32,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4070-super-12', linkType: 'pcie4_x16' }],
  };
  const s4070S = simulateRigRun(rig4070S, qwen4, {
    engineId: 'strata',
    quantId: 'q5_k_m',
    kvPrecisionId: 'q8',
    contextLength: 262144,
    promptTokens: 16384,
    offloadMode: 'moe_cache',
    offloadTables: true,
    kvStreaming: true,
    speculativeMode: 'mtp',
    speculativeWorkload: 'code',
  });
  assert.ok(s4070S.estimatedTokPerSec >= 65 && s4070S.estimatedTokPerSec <= 135, `RTX 4070 SUPER 12GB Strata Q5 MTP expected 65-135, got ${s4070S.estimatedTokPerSec}`);
});
