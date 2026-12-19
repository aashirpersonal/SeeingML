// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import {
  DEFAULT_CALCULATOR_STATE,
  RUNTIME_ENGINES,
  getLabQuantFormat,
  getRamGenSpec,
  round1,
  serializeStateToQuery,
  type CalculatorState,
  type InferenceEngineId,
  type LabQuantId,
  type QuantId,
  type RuntimeEngine,
} from './llmVramEngine';
import type { RigSimulationResult, RigSpec } from './rigPhysicsEngine';

export interface RigCalculatorLink {
  url: string | null;
  differences: readonly string[];
}

function mapLabQuantToCalculatorQuant(quantId: LabQuantId): QuantId {
  switch (quantId) {
    case 'iq4_xs':
    case 'exl3_4bpw':
    case 'mlx_4bit':
      return 'q4_k_m';
    case 'exl3_6bpw':
    case 'mlx_6bit':
      return 'q6_k';
    case 'mlx_8bit':
      return 'q8_0';
    case 'iq3_xxs':
    case 'exl3_3bpw':
      return 'q3_k_m';
    default:
      return quantId;
  }
}

function mapEngineToCalculatorRuntime(engineId: InferenceEngineId): RuntimeEngine {
  switch (engineId) {
    case 'vllm':
      return 'vllm';
    case 'sglang':
      return 'sglang';
    case 'trtllm':
      return 'trtllm';
    case 'ollama':
      return 'ollama';
    case 'strata':
    case 'basalt':
      return 'strata';
    default:
      return 'llamacpp';
  }
}

export function buildRigCalculatorLink(
  sim: RigSimulationResult | null,
  rig: RigSpec,
  selectedModelId: string,
): RigCalculatorLink {
  if (!sim) return { url: null, differences: [] };
  if (selectedModelId === 'custom') {
    return {
      url: null,
      differences: [
        'Imported models stay local. Import the same config directly in the calculator.',
      ],
    };
  }
  const topo = sim.topology;
  if (sim.resolvedOffloadMode === 'cpu_only' && !topo.isCpuOnlyRig) {
    return { url: null, differences: ['A forced CPU-only run cannot be transferred as a GPU setup.'] };
  }
  const differences: string[] = [];
  const runtime = mapEngineToCalculatorRuntime(sim.config.engineId);
  const quantId = mapLabQuantToCalculatorQuant(sim.config.quantId);
  const prefix = sim.config.prefixCacheShare ?? 0;
  const canSharePrefix = runtime === 'vllm' || runtime === 'sglang';
  if (prefix > 0 && (!canSharePrefix || prefix > 0.75)) {
    differences.push(
      canSharePrefix
        ? 'The calculator limits shared prefixes to 75%.'
        : 'The calculator counts independent sequences for this runtime. Cache usage can increase.',
    );
  }
  if (runtime !== sim.config.engineId) {
    const label = RUNTIME_ENGINES.find((r) => r.id === runtime)?.shortLabel;
    differences.push(`${sim.engine.shortLabel} changes to ${label}.`);
  }
  if (quantId !== sim.config.quantId) {
    differences.push(
      `${getLabQuantFormat(sim.config.quantId).shortLabel} changes to ${getLabQuantFormat(quantId).shortLabel}.`,
    );
  }
  const slots = topo.activeGpuSlots;
  const standard =
    slots.length > 0 &&
    slots.every(
      (s) =>
        s.gpu.id === slots[0].gpu.id &&
        s.rawVramGB === s.gpu.vramGB &&
        s.bandwidthGBs === s.gpu.bandwidthGBs,
    );
  const gpuId = standard ? slots[0].gpu.id : 'custom';
  const gpuCount = standard ? slots.length : 1;
  const customGpu = {
    name: topo.isCpuOnlyRig ? topo.cpuFamily.shortLabel : 'Custom rig',
    vramGB: topo.isCpuOnlyRig ? rig.hostRamGB : round1(topo.totalRawVramGB),
    bandwidthGBs: Math.round(sim.rawHarmonicBandwidthGBs || topo.effectiveHostRamBwGBs),
    isUnified: topo.isUnifiedRig,
    isCpuOnly: topo.isCpuOnlyRig,
  };
  if (gpuId === 'custom') {
    if (
      customGpu.vramGB < 2 ||
      customGpu.vramGB > 4096 ||
      customGpu.bandwidthGBs < 15 ||
      customGpu.bandwidthGBs > 20000
    ) {
      return {
        url: null,
        differences: [
          'This hardware exceeds the calculator’s supported memory or bandwidth range.',
        ],
      };
    }
    if (topo.isCpuOnlyRig) differences.push('The CPU and RAM transfer as one custom CPU device.');
    else if (slots.length > 1)
      differences.push(
        `${slots.length} GPUs become one custom device with ${customGpu.vramGB} GiB. Individual limits and links are lost.`,
      );
    else differences.push('Custom memory or bandwidth transfers as a generic GPU.');
  }
  if (gpuCount > 1 && sim.tensorSplitArg)
    differences.push('The calculator does not preserve the per-card tensor split.');
  if (runtime === 'strata')
    differences.push('Strata reserves are recalculated, so the launch flags can change.');
  if (sim.fastSubsetActive)
    differences.push('The calculator includes cards that the Lab left idle.');
  if (sim.speculative.effectiveMode !== 'off')
    differences.push('Speculative decoding is turned off.');
  const explicitRam = Number.isInteger(rig.hostRamGB) && rig.hostRamGB >= 16 && rig.hostRamGB <= 2048;
  const transferHost = Boolean(sim.hostMemory && explicitRam && standard && gpuCount === 1);
  if (transferHost) {
    differences.push('Both GPU and host memory reserves carry over. Speed estimates can change.');
  } else if (topo.isUnifiedRig && standard && gpuCount === 1) {
    differences.push('CPU and GPU share one memory budget. The selected pool setting carries over.');
  } else if (!sim.residentMemory) {
    differences.push(
      'The calculator uses its own memory reserves and host assumptions. Fit and speed may change.',
    );
  } else {
    differences.push(
      'The GPU reserve carries over. Host and speed estimates use calculator assumptions.',
    );
  }

  if (!explicitRam && !topo.isUnifiedRig) differences.push('Host RAM is outside the calculator range and will use Auto.');
  const calcState: CalculatorState = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: selectedModelId,
    quantId,
    kvPrecisionId: sim.config.kvPrecisionId,
    contextLength: sim.config.contextLength,
    batchSize: sim.config.batchSize ?? 1,
    mode: 'inference',
    runtime,
    gpuReserveGiB: transferHost || sim.residentMemory?.budget.pool === 'discrete' ? slots[0].osReserveGB : undefined,
    hostReserveGiB: transferHost ? topo.rawHostRamGB - topo.usableHostRamGB : undefined,
    gpuMemUtil: sim.config.gpuMemUtil ?? DEFAULT_CALCULATOR_STATE.gpuMemUtil,
    prefixCacheShare: canSharePrefix ? Math.min(prefix, 0.75) : 0,
    gpuId,
    customGpu,
    gpuCount,
    clusterInterconnect: rig.clusterInterconnect ?? 'auto',
    unifiedOverride: Boolean(rig.unifiedOverride),
    offloadLayers: sim.offloadLayersUsed,
    moeOffloadLayers: sim.moeOffloadLayersUsed,
    llamaMoeCache: sim.config.engineId === 'llamacpp' && sim.resolvedOffloadMode === 'moe_cache',
    offloadTables:
      sim.offloadedTableGB > 0.05 ||
      sim.ssdOffloadedTableGB > 0.05 ||
      Boolean(sim.config.offloadTables),
    hostRamGB: explicitRam && !topo.isUnifiedRig ? rig.hostRamGB : 0,
    ramType:
      topo.effectiveHostRamBwGBs >= 260
        ? 'ddr5_12ch'
        : topo.effectiveHostRamBwGBs >= 115
          ? 'ddr4_8ch'
          : getRamGenSpec(topo.ramGen).legacySystemRamType,
    storageType: topo.storageSpec.legacyStorageId,
    kvStreaming: Boolean(sim.config.kvStreaming),
  };

  return { url: `/tools/llm-vram-calculator/?${serializeStateToQuery(calcState)}`, differences };
}
