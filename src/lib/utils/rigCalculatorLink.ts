// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { HYPOTHETICAL_KV_SPLIT } from '../inference/compatibility';
import {
  DEFAULT_CALCULATOR_STATE,
  RUNTIME_ENGINES,
  canShareServingPrefix,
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
  if (
    sim.resolvedOffloadMode === 'cpu_only' &&
    !topo.isCpuOnlyRig &&
    !sim.singleLlama &&
    !sim.devicePlan?.host
  ) {
    return {
      url: null,
      differences: ['A forced CPU-only run cannot be transferred as a GPU setup.'],
    };
  }
  // The legacy token split is a diagnostic in both tools. Other invalid
  // setups could look runnable after changing the runtime or hardware.
  if (!sim.engineCompatible && sim.unsupportedReason !== HYPOTHETICAL_KV_SPLIT) {
    return {
      url: null,
      differences: [sim.unsupportedReason ?? 'This setup cannot run on the selected hardware.'],
    };
  }
  const differences: string[] = [];
  if (sim.engine.id === 'llamacpp' && topo.rig.cpuExpertLayers === 'gate' &&
      sim.resolvedOffloadMode === 'moe_cpu_offload') {
    return { url: null, differences: ['Gate-only expert offload is available in the Lab only.'] };
  }
  if (sim.engine.id === 'llamacpp' && topo.rig.arcBuild !== undefined)
    differences.push(`The Calculator estimates the current llama.cpp build. This Lab run uses b${topo.rig.arcBuild}.`);
  if (sim.engine.id === 'llamacpp' && topo.rig.llamaBackend === 'sycl_legacy')
    differences.push('The Calculator uses the default SYCL attention kernels.');
  if (topo.backendMode === 'vulkan')
    differences.push('The Calculator uses the default GPU backend for this hardware instead of Vulkan.');
  if (sim.config.promptTokens !== undefined && sim.config.promptTokens < sim.config.contextLength)
    differences.push('Calculator speed assumes the full context. The Lab estimates speed at your prompt length.');
  if (sim.unsupportedReason) differences.push(sim.unsupportedReason);
  const runtime = mapEngineToCalculatorRuntime(sim.config.engineId);
  const quantId = mapLabQuantToCalculatorQuant(sim.config.quantId);
  // Explicit server slots already reserve independent KV in the Lab.
  const separateSlots = sim.config.engineId === 'llamacpp' && (sim.config.batchSize ?? 1) > 1;
  if (separateSlots && (sim.config.prefixCacheShare ?? 0) > 0)
    differences.push('Both tools reserve independent sequences, including any shared prefix.');
  const prefix = separateSlots ? 0 : sim.config.prefixCacheShare ?? 0;
  const canSharePrefix = canShareServingPrefix(runtime);
  const changesPrefix = prefix > 0 && (!canSharePrefix || prefix > 0.75);
  const gpuMemUtil = sim.config.gpuMemUtil ?? DEFAULT_CALCULATOR_STATE.gpuMemUtil;
  if (changesPrefix) {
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
  const singleSubset = Boolean(
    sim.residentMemory && sim.usedSlotIndices.length === 1 && topo.activeGpuSlots.length > 1,
  );
  const slots = singleSubset
    ? topo.activeGpuSlots.filter((s) => s.slotIndex === sim.usedSlotIndices[0])
    : topo.activeGpuSlots;
  // A single-card Calculator template uses CUDA0 without a visibility mask.
  // Another NVIDIA card can have a different OS reserve even on identical hardware.
  if (singleSubset && sim.singleLlama?.gpuLayers && slots[0]?.gpu.vendor === 'nvidia' &&
      topo.activeGpuSlots.find(s => s.gpu.vendor === 'nvidia')?.slotIndex !== slots[0].slotIndex) {
    return {
      url: null,
      differences: [
        'Keep this setup in the Lab. The calculator would drop the device mask and target a different NVIDIA GPU.',
      ],
    };
  }
  const standard =
    slots.length > 0 &&
    slots.every(
      (s) =>
        s.gpu.id === slots[0].gpu.id &&
        s.rawVramGB === s.gpu.vramGB &&
        s.bandwidthGBs === s.gpu.bandwidthGBs,
    );
  const hostRam = sim.cpuLlama ? topo.totalRawVramGB : rig.hostRamGB;
  const explicitRam = Number.isInteger(hostRam) && hostRam >= 16 && hostRam <= 2048;
  if (sim.cpuLlama || sim.devicePlan || sim.singleLlama) {
    if (sim.runCommand.includes(' --numa distribute')) {
      differences.push(
        'The calculator omits --numa distribute. Keep the Lab command for this multi-socket host.',
      );
    }
    if (sim.devicePlan?.moe && selectedModelId !== sim.model.id) {
      return {
        url: null,
        differences: ['Keep the selected MoE model to preserve its layer assignments.'],
      };
    }
    if (!standard && sim.singleLlama?.devicePaddingBytes) {
      return {
        url: null,
        differences: [
          'Keep this setup in the Lab. A generic GPU link would lose the buffer padding used by this backend.',
        ],
      };
    }
    if (!standard && sim.singleLlama?.workspace.devices[0]?.kvConversionBytes) {
      return {
        url: null,
        differences: [
          'Keep this setup in the Lab. A generic GPU link would lose the CUDA cache conversion budget.',
        ],
      };
    }
    if (!standard && sim.singleLlama?.workspace.devices[0]?.cuda) {
      return {
        url: null,
        differences: [
          'Keep this setup in the Lab. A generic GPU link would lose the CUDA graph reservation used to calculate the context limit.',
        ],
      };
    }
    if (
      sim.devicePlan &&
      (!standard || (sim.excludedSlotIndices.length && sim.resolvedOffloadMode !== 'cpu_only'))
    ) {
      return {
        url: null,
        differences: [
          'Keep this setup in the Lab. The calculator cannot preserve these individual GPU limits and device assignments.',
        ],
      };
    }
    if (sim.hostMemory && !explicitRam) {
      return {
        url: null,
        differences: [
          'Keep this setup in the Lab. The calculator cannot represent the host RAM budget for this placement.',
        ],
      };
    }
    if (sim.devicePlan?.kind === 'tensor' && Math.round(gpuMemUtil * 100) / 100 !== gpuMemUtil) {
      return {
        url: null,
        differences: [
          'Keep this setup in the Lab. Calculator links round GPU utilization to whole percentages, which can change the fit.',
        ],
      };
    }
    if (
      runtime !== sim.config.engineId ||
      quantId !== sim.config.quantId ||
      (changesPrefix && !sim.singleLlama)
    ) {
      return {
        url: null,
        differences: [
          ...differences,
          'Keep this setup in the Lab to retain the per-device allocations.',
        ],
      };
    }
  }
  const gpuId = standard ? slots[0].gpu.id : 'custom';
  const gpuCount = standard ? slots.length : 1;
  const customGpu = {
    name: topo.isCpuOnlyRig ? topo.cpuFamily.shortLabel : 'Custom rig',
    vramGB: topo.isCpuOnlyRig
      ? hostRam
      : singleSubset || sim.singleLlama
        ? slots[0].rawVramGB
        : round1(topo.totalRawVramGB),
    bandwidthGBs: Math.round(
      sim.singleLlama
        ? slots[0].bandwidthGBs
        : sim.rawHarmonicBandwidthGBs || topo.effectiveHostRamBwGBs,
    ),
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
  if (!sim.devicePlan && gpuCount > 1 && sim.tensorSplitArg)
    differences.push('The calculator does not preserve the per-card tensor split.');
  if (runtime === 'strata')
    differences.push('Strata reserves are recalculated, so the launch flags can change.');
  if (singleSubset)
    differences.push(
      'Only the active GPU transfers. The calculator omits the device mask, OS settings and hardware links. Check the device number before launching.',
    );
  else if (sim.fastSubsetActive)
    differences.push('The calculator includes cards that the Lab left idle.');
  if (sim.speculative.effectiveMode !== 'off')
    differences.push('Speculative decoding is turned off.');
  const transferHost = Boolean(
    sim.hostMemory &&
    explicitRam &&
    (standard || sim.singleLlama) &&
    (gpuCount === 1 || sim.devicePlan),
  );
  if (sim.cpuLlama) {
    differences.push('The CPU RAM reserve carries over. Speed estimates can change.');
  } else if (sim.devicePlan) {
    differences.push(
      transferHost
        ? 'Each GPU reserve and the host RAM reserve carry over. Link and speed estimates can change.'
        : 'Each GPU reserve carries over. Link and speed estimates can change.',
    );
  } else if (transferHost) {
    differences.push('Both GPU and host memory reserves carry over. Speed estimates can change.');
  } else if (topo.isUnifiedRig && standard && gpuCount === 1) {
    differences.push(
      'CPU and GPU share one memory budget. The selected pool setting carries over.',
    );
  } else if (!sim.residentMemory) {
    differences.push(
      'The calculator uses its own memory reserves and host assumptions. Fit and speed may change.',
    );
  } else {
    differences.push(
      'The GPU reserve carries over. Host and speed estimates use calculator assumptions.',
    );
  }

  if (!explicitRam && !topo.isUnifiedRig)
    differences.push('Host RAM is outside the calculator range and will use Auto.');
  const calcState: CalculatorState = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: selectedModelId,
    quantId,
    kvPrecisionId: sim.config.kvPrecisionId,
    contextLength: sim.config.contextLength,
    batchSize: sim.config.batchSize ?? 1,
    mode: 'inference',
    runtime,
    gpuReserveGiB:
      (transferHost && gpuCount === 1) || sim.residentMemory?.budget.pool === 'discrete'
        ? slots[0].osReserveGB
        : undefined,
    gpuReservesGiB: sim.devicePlan && gpuCount > 1 ? slots.map((s) => s.osReserveGB) : undefined,
    hostReserveGiB: sim.cpuLlama
      ? Math.round((hostRam - topo.totalUsableVramGB) * 100) / 100
      : transferHost
        ? topo.rawHostRamGB - topo.usableHostRamGB
        : undefined,
    gpuMemUtil,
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
    hostRamGB: explicitRam && !topo.isUnifiedRig ? hostRam : 0,
    ramType:
      topo.effectiveHostRamBwGBs >= 260
        ? 'ddr5_12ch'
        : topo.effectiveHostRamBwGBs >= 115
          ? 'ddr4_8ch'
          : getRamGenSpec(topo.ramGen).legacySystemRamType,
    storageType: topo.storageSpec.legacyStorageId,
    // A CPU-only recipe has no GPU cache. Replaying a stale manual switch
    // would turn an executable CPU plan into a hypothetical split.
    kvStreaming: sim.resolvedOffloadMode !== 'cpu_only' && Boolean(sim.config.kvStreaming),
  };

  return { url: `/tools/llm-vram-calculator/?${serializeStateToQuery(calcState)}`, differences };
}
