// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Pure deterministic multi-GPU / heterogeneous / hybrid CPU+GPU LLM Rig Physics Engine.
// Zero React or DOM imports so Node SSR, tests, and browser hydration stay identical.
// Reuses every Phase 0 catalog & weight/KV/Zipfian primitive from llmVramEngine.ts as single source of truth.

import { basaltCacheBytes, basaltIssue, basaltPack, isQwenBasalt, qwenBasaltLaunch } from './rigBasalt';
import { platformDeviceIssue } from './rigPlatform';
import {
  deviceBudget,
  runtimeBudget,
  runtimeFractionFlag,
  unifiedBudget,
  unifiedShare,
  residentContextLimit,
  residentMemoryFromGiB,
  type ResidentMemory,
} from '../inference/residentMemory';
import type { PreloadGroupRequest, PreloadRequest } from '../inference/preloadMemory';
import type { PreloadPlacement } from '../inference/devicePlan';
import { staticExpertSplit } from '../inference/staticExpertSplit';
import { ARC_DPAS_BUILD, arcHybridDecode, arcKvReadSeconds, validArcBuild } from '../inference/arcPerformance';
import { vegaDecodeCalibration } from '../inference/vegaPerformance';
import { CPU_EXPERT_STREAM_EFFICIENCY, cpuExpertFraction, staticExpertMemory, validCpuExperts, type CpuExpertPlacement } from '../inference/cpuExperts';
import { autoLlamaSplit, planDenseDevices, layerSplitUnits, llamaSplitIssue, tensorIssue, type DevicePlan } from '../inference/devicePlan';
import { llamaGpuLayerFlag, llamaPlanIssue, planCpuLlama, type CpuLlamaPlan, planSingleLlama, type SingleLlamaPlan } from '../inference/llamaLayers';
import { llamaCudaAttentionIssue } from '../inference/llamaCudaAttention';
import { planResidentMoe, residentMoeProfile } from '../inference/llamaMoe';
import { llamaParallelIssue, llamaCacheLength, llamaRequestLength } from '../inference/llamaContext';
import { llamaFrontend, serverMemoryFailure, moeMemoryFailure, fixedLlamaFlags, llamaCacheFlags, llamaExecutionFlag, fixedLlamaModel, llamaModelArgs } from './llamaLaunch';
import { estimateCacheBytes, uniformAttention } from '../inference/cache';
import { evaluateHostMemory, splitContextLimit, type HostMemory } from '../inference/hostMemory';
import { boardIssue, ggufIssue, precisionIssue, formatIssue, HYPOTHETICAL_KV_SPLIT, modelIssue, placementIssue, unavailableCommand } from '../inference/compatibility';
import { estimateWorkspaceBytes } from '../inference/workspace';
import {
  CLUSTER_INTERCONNECTS,
  GB_TO_GIB,
  GIB,
  GPU_PRESETS,
  INFERENCE_ENGINE_CATALOG,
  LAB_QUANT_FORMATS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  STRATA_KV_RESIDENT_TOKENS,
  STRATA_VRAM_RESERVE_GB,
  computeDecodeAttentionComputeSec,
  computeEffectiveSystemRamBwGBs,
  computeFixedSsmStateGB,
  computeHardwareDecodeCalibration,
  computeInferenceWeightBuckets,
  computeZipfianExpertHitRate,
  formatContextLabel,
  formatLlamaCppOtFlag,
  getCpuFamily,
  getGpuPreset,
  getHostLinkSpec,
  getInferenceEngine,
  getInterconnectSpec,
  getKvPrecision,
  getLabQuantFormat,
  getLabStorageTierSpec,
  getModelNativeQuantId,
  getOsEnvSpec,
  hasNativeSparseAttnKernel,
  planPreloadCapacity,
  planPreloadSplit,
  planSplitLimit,
  planGpuSubset,
  round1,
  round2,
  round3,
  type ClusterInterconnectId,
  type ClusterInterconnectSpec,
  type CpuFamilyId,
  type CpuFamilySpec,
  type CpuSimdClass,
  type FitStatus,
  type GpuPreset,
  type HardwareVendor,
  type HostLinkId,
  type HostLinkSpec,
  type InferenceEngineId,
  type InferenceEngineSpec,
  type KvPrecisionId,
  type LabQuantId,
  type LabStorageTierId,
  type LabStorageTierSpec,
  type ModelPreset,
  type NumaModeId,
  type OsEnvId,
  type OsEnvSpec,
  type QuantFormatFamily,
  type RamGenId,
  type WeightBuckets,
} from './llmVramEngine';

// ─── Canonical Shared Rig Contract ────────────────────────────────────────────

export interface RigGpuSlot {
  readonly gpuId: string;
  readonly linkType?: HostLinkId;
  readonly isDisplayPrimary?: boolean;
  readonly customVramGB?: number;
  readonly customBandwidthGBs?: number;
}

export interface RigCpuOverrides {
  readonly ramGen?: RamGenId;
  readonly channels?: number;
  readonly sockets?: number;
  readonly numaMode?: NumaModeId;
  readonly hostPcieGen?: 3 | 4 | 5;
  readonly customRamBwGBs?: number;
  readonly vcpuShareDerating?: number; // 1.0 dedicated; 0.35-0.65 shared VPS
}

export interface RigSpec {
  readonly label?: string;
  readonly osEnv: OsEnvId;
  /** Explicit llama.cpp build override. Other runtimes use their native backend. */
  readonly llamaBackend?: 'vulkan' | 'sycl_legacy';
  /** Optional upstream llama.cpp build for replaying measured Intel Arc kernels. */
  readonly arcBuild?: number;
  /** llama.cpp only. Omit to let the solver choose placement. */
  readonly cpuExpertLayers?: CpuExpertPlacement;
  readonly cpuFamilyId: CpuFamilyId;
  readonly cpuOverrides?: RigCpuOverrides;
  readonly hostRamGB: number;
  readonly storageTier: LabStorageTierId;
  readonly gpus: readonly RigGpuSlot[];
  readonly clusterInterconnect?: ClusterInterconnectId;
  readonly unifiedOverride?: boolean;
  readonly electricityUsdPerKwh?: number;
}

// ─── Topology & Simulation Output Types ───────────────────────────────────────

export type BackendMode =
  | 'cuda'
  | 'rocm'
  | 'sycl'
  | 'metal'
  | 'vulkan'
  | 'vulkan_mixed'
  | 'cpu';

export type ParallelismMode =
  | 'single_gpu'
  | 'tensor_parallel'
  | 'pipeline_split'
  | 'cpu_only'
  | 'distributed_cluster';

export type OffloadMode =
  | 'auto'
  | 'vram_only'
  | 'moe_cache'
  | 'moe_cpu_offload'
  | 'layer_offload'
  | 'cpu_only';

export type SpeculativeMode = 'off' | 'mtp' | 'dflash';
export type SpeculativeWorkload = 'code' | 'prose';

export type PrimaryBottleneck =
  | 'gpu_vram_bandwidth'
  | 'inter_gpu_link'
  | 'host_ram_bandwidth'
  | 'pcie_dma'
  | 'ssd_spill'
  | 'compute_roofline'
  | 'runtime_overhead';

export interface PrecisionCapabilities {
  readonly supportsBf16: boolean;
  readonly supportsFp8: boolean;
  readonly supportsNvfp4: boolean;
  readonly supportsMxfp4: boolean;
}

export interface EngineEligibility {
  readonly engineId: InferenceEngineId;
  readonly eligible: boolean;
  readonly fullMultiGpuSpanEligible: boolean;
  readonly reasons: readonly string[];
}

export interface ResolvedGpuSlot {
  readonly slotIndex: number;
  readonly gpu: GpuPreset;
  readonly rawVramGB: number;
  readonly osReserveGB: number;
  readonly usableVramGB: number;
  readonly bandwidthGBs: number;
  readonly hostLink: HostLinkSpec;
  readonly cardMaxPcieBwGBs: number;
  readonly hostPcieGenCapGBs: number;
  readonly effectiveLinkBwGBs: number;
  readonly linkClampedReason: string | null;
  readonly isDisplayPrimary: boolean;
  readonly isExternalEgpu: boolean;
  readonly isUnified: boolean;
  readonly isCpuOnly: boolean;
}

export interface PowerEstimate {
  readonly idleWatts: number;
  readonly loadWatts: number;
  readonly electricityUsdPerKwh: number;
  readonly monthlyIdleUsd: number;
  readonly monthlyLoadUsd: number;
  readonly monthlyBlendedUsd: number;
}

export interface ResolvedRigTopology {
  readonly rig: RigSpec;
  readonly osSpec: OsEnvSpec;
  readonly cpuFamily: CpuFamilySpec;
  readonly storageSpec: LabStorageTierSpec;
  readonly ramGen: RamGenId;
  readonly channels: number;
  readonly sockets: number;
  readonly numaMode: NumaModeId;
  readonly hostPcieGen: 3 | 4 | 5;
  readonly vcpuShareDerating: number;
  readonly rawHostRamGB: number;
  readonly usableHostRamGB: number;
  readonly effectiveHostRamBwGBs: number;
  readonly cpuSimdClass: CpuSimdClass;
  readonly cpuPrefillGflops: number;
  readonly slots: readonly ResolvedGpuSlot[];
  readonly activeGpuSlots: readonly ResolvedGpuSlot[];
  readonly isCpuOnlyRig: boolean;
  readonly isUnifiedRig: boolean;
  readonly isDistributedCpuCluster: boolean;
  readonly totalRawVramGB: number;
  readonly totalUsableVramGB: number;
  readonly vendors: readonly HardwareVendor[];
  readonly isMixedVendor: boolean;
  readonly backendMode: BackendMode;
  readonly backendDecodeEfficiency: number;
  readonly backendPrefillEfficiency: number;
  readonly precision: PrecisionCapabilities;
  readonly isHomogeneous: boolean;
  readonly minUsableVramRatio: number;
  readonly minBandwidthRatio: number;
  readonly tpTopologyEligible: boolean;
  readonly ppTopologyEligible: boolean;
  readonly hasNvlinkFabric: boolean;
  readonly power: PowerEstimate;
  readonly engineEligibility: Readonly<Record<InferenceEngineId, EngineEligibility>>;
  readonly warnings: readonly string[];
}

export interface RigRunConfig {
  readonly engineId: InferenceEngineId;
  readonly quantId: LabQuantId;
  readonly kvPrecisionId: KvPrecisionId;
  readonly contextLength: number;
  /** Occupied tokens per user. Direct full-window benchmarks may omit this.
   * The Lab and solver supply an explicit prompt, initially 2,048 tokens. */
  readonly promptTokens?: number;
  readonly batchSize?: number;
  readonly offloadMode?: OffloadMode;
  readonly offloadTables?: boolean;
  readonly kvStreaming?: boolean;
  readonly speculativeMode?: SpeculativeMode;
  readonly speculativeWorkload?: SpeculativeWorkload;
  readonly mtpDraftTokens?: number;
  readonly gpuMemUtil?: number;
  readonly prefixCacheShare?: number;
  readonly forceAllGpus?: boolean;
}

export interface GpuSlotAllocation {
  readonly slotIndex: number;
  readonly gpuId: string;
  readonly gpuName: string;
  readonly allocatedGB: number;
  readonly usableVramGB: number;
  readonly utilizationPct: number;
  readonly weightShare: number;
  readonly tensorSplitPct: number;
  readonly bandwidthGBs: number;
  readonly effectiveLinkBwGBs: number;
  readonly isUsed: boolean;
}

export interface LatencyWaterfall {
  readonly gpuReadMs: number;
  readonly interGpuXferMs: number;
  readonly cpuRamMs: number;
  readonly pcieDmaMs: number;
  readonly ssdSpillMs: number;
  readonly overheadMs: number;
  readonly computeMs: number;
  readonly speculativeDraftMs: number;
  readonly totalStepMs: number;
  readonly expectedAcceptedTokens: number;
  readonly effectiveMsPerTok: number;
  readonly primaryBottleneck: PrimaryBottleneck;
  readonly bottleneckLabel: string;
}

export type RigPlacementKind =
  | 'vram_resident'
  | 'vram_plus_ram_table'
  | 'vram_plus_ssd_table'
  | 'unified'
  | 'unified_plus_ssd_table'
  | 'cpu_only'
  | 'moe_streaming'
  | 'ram_offload'
  | 'ssd_spill'
  | 'unsupported'
  | 'oom';

export interface RigPlacementClassification {
  readonly kind: RigPlacementKind;
  readonly badgeLabel: string;
  readonly shortSummary: string;
  readonly tableShortName: string;
  readonly isCoreInVram: boolean;
  readonly isWeightOrExpertStreaming: boolean;
  readonly isSparseTableOnlyInRam: boolean;
  readonly isSparseTableInSsd: boolean;
  readonly hasWeightOrExpertSsdSpill: boolean;
  readonly ramUsedGB: number;
  readonly ssdUsedGB: number;
}

export interface SpeculativeResult {
  readonly requestedMode: SpeculativeMode;
  readonly effectiveMode: SpeculativeMode;
  readonly label: string;
  readonly workload: SpeculativeWorkload;
  readonly acceptanceRate: number;
  readonly draftTokens: number;
  readonly expectedAcceptedTokens: number;
  readonly mtpHeadVramGB: number;
  readonly singleStepUniqueExperts: number;
  readonly verifyStepUniqueExperts: number;
  readonly missAmplificationRatio: number;
  readonly baselineTokPerSec: number;
  readonly netMultiplier: number;
  readonly isTightCacheDegraded: boolean;
}

export interface RigSimulationResult {
  readonly cpuLlama: CpuLlamaPlan | null;
  readonly singleLlama: SingleLlamaPlan | null;
  readonly devicePlan: DevicePlan | null;
  readonly residentMemory: ResidentMemory | null;
  readonly hostMemory: HostMemory | null;
  readonly topology: ResolvedRigTopology;
  readonly model: ModelPreset;
  readonly engine: InferenceEngineSpec;
  readonly config: RigRunConfig;
  readonly status: FitStatus;
  readonly engineCompatible: boolean;
  readonly unsupportedReason: string | null;
  readonly parallelismMode: ParallelismMode;
  readonly resolvedOffloadMode: Exclude<OffloadMode, 'auto'>;
  readonly fastSubsetActive: boolean;
  readonly usedSlotIndices: readonly number[];
  readonly excludedSlotIndices: readonly number[];
  readonly slotAllocations: readonly GpuSlotAllocation[];
  readonly tensorSplitPcts: readonly number[];
  readonly tensorSplitArg: string | null;
  readonly usedPrecision: PrecisionCapabilities;
  readonly tpEligibleForModel: boolean;
  readonly rawHarmonicBandwidthGBs: number;
  readonly effectiveHarmonicBandwidthGiBs: number;
  readonly hostToGpuDmaBwGBs: number;
  readonly interGpuPeerBwGBs: number;
  readonly effectiveQuantLabel: string;
  readonly effectiveBpw: number;
  readonly activeDecodeBpw: number;
  readonly totalWeightsGB: number;
  readonly gpuWeightsGB: number;
  readonly nonExpertWeightsGB: number;
  readonly routedExpertsGB: number;
  readonly sparseTableGB: number;
  readonly offloadedTableGB: number;
  readonly ssdOffloadedTableGB: number;
  readonly kvCacheGB: number;
  readonly vramKvGB: number;
  readonly ramStreamedKvGB: number;
  readonly fixedSsmStateGB: number;
  readonly runtimeOverheadGB: number;
  readonly mtpHeadVramGB: number;
  readonly vramReserveGB: number;
  readonly hotExpertCacheGB: number;
  readonly coldExpertsGB: number;
  readonly hotExpertFraction: number;
  readonly expertCacheHitRate: number;
  readonly effectiveVerifyHitRate: number;
  readonly offloadLayersUsed: number;
  readonly moeOffloadLayersUsed: number;
  readonly totalVramUsedGB: number;
  readonly usableVramPoolGB: number;
  readonly utilizationPct: number;
  readonly overflowGB: number;
  readonly headroomGB: number;
  readonly requiredHostRamGB: number;
  readonly ramResidentTableGB: number;
  readonly nvmeTableGB: number;
  readonly nvmeExpertSpillGB: number;
  readonly maxSafeContextTokens: number;
  readonly estimatedTokPerSec: number;
  readonly batchedTokPerSec: number;
  readonly baselineDecodeTokPerSec: number;
  readonly prefillTokPerSec: number;
  readonly ttftSeconds: number;
  readonly prefillAttentionFlopsSavedPct: number;
  readonly effectivePrefillTflops: number;
  readonly speculative: SpeculativeResult;
  readonly latencyWaterfall: LatencyWaterfall;
  readonly warnings: readonly string[];
  readonly advisories: readonly string[];
  readonly runCommandLabel: string;
  readonly runCommand: string;
}

// ─── Physics Constants ────────────────────────────────────────────────────────

const BASE_GPU_STREAM_EFFICIENCY = 0.78;
const BASE_CPU_STREAM_EFFICIENCY = 0.72;
const DEFAULT_ELECTRICITY_USD_PER_KWH = 0.16;
const HOURS_PER_MONTH = 730;
const TP_MIN_VRAM_RATIO = 0.95;
const TP_MIN_BW_RATIO = 0.85;
function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

// ─── PCIe Link Physics ────────────────────────────────────────────────────────

/**
 * Returns realistic unidirectional effective PCIe DMA throughput (GB/s) for a given PCIe generation and lane width.
 * Matches PCIE_HOST_LINKS in hardwareCatalog.ts.
 */
export function pcieEffectiveDmaGBs(gen: 3 | 4 | 5, lanes: 4 | 8 | 16): number {
  if (gen === 5) {
    if (lanes === 16) return 56.0;
    if (lanes === 8) return 28.0;
    return 14.0;
  }
  if (gen === 4) {
    if (lanes === 16) return 26.0;
    if (lanes === 8) return 13.5;
    return 6.8;
  }
  if (lanes === 16) return 12.8;
  if (lanes === 8) return 6.5;
  return 3.3;
}

function parsePcieLinkGenLanes(linkId: HostLinkId): { gen: 3 | 4 | 5; lanes: 4 | 8 | 16 } | null {
  if (linkId === 'pcie5_x16') return { gen: 5, lanes: 16 };
  if (linkId === 'pcie5_x8') return { gen: 5, lanes: 8 };
  if (linkId === 'pcie4_x16') return { gen: 4, lanes: 16 };
  if (linkId === 'pcie4_x8') return { gen: 4, lanes: 8 };
  if (linkId === 'pcie4_x4') return { gen: 4, lanes: 4 };
  if (linkId === 'pcie3_x16') return { gen: 3, lanes: 16 };
  if (linkId === 'pcie3_x8') return { gen: 3, lanes: 8 };
  if (linkId === 'pcie3_x4') return { gen: 3, lanes: 4 };
  return null;
}

function defaultHostLinkForSlot(gpu: GpuPreset, hostPcieGen: 3 | 4 | 5): HostLinkId {
  if (gpu.isUnified || gpu.isCpuOnly) return 'unified_soc';
  if (gpu.id === 'dgx-station-gb300') return 'nvlink_c2c';
  if (hostPcieGen === 5) return 'pcie5_x16';
  if (hostPcieGen === 4) return 'pcie4_x16';
  return 'pcie3_x16';
}

// ─── LabQuantId Weight Bucket Sizing (Single Source of Truth) ─────────────────

// Both tools share the same parameter partition and format-specific storage rules.
export function computeLabWeightBuckets(
  model: ModelPreset,
  quant: LabQuantId,
  engine?: InferenceEngineId,
): WeightBuckets {
  const pack = engine && basaltPack(model, engine, quant);
  return pack ? computeInferenceWeightBuckets(pack, 'native') : computeInferenceWeightBuckets(model, quant);
}

// ─── Precision Intersection & Engine Eligibility ──────────────────────────────

function computePrecisionIntersection(slots: readonly ResolvedGpuSlot[]): PrecisionCapabilities {
  if (slots.length === 0) {
    return {
      supportsBf16: true,
      supportsFp8: false,
      supportsNvfp4: false,
      supportsMxfp4: false,
    };
  }
  return {
    supportsBf16: slots.every((s) => s.gpu.supportsBf16),
    supportsFp8: slots.every((s) => s.gpu.supportsFp8),
    supportsNvfp4: slots.every((s) => s.gpu.supportsNvfp4),
    supportsMxfp4: slots.every((s) => s.gpu.supportsMxfp4),
  };
}

function buildPrecisionDowngradeWarnings(slots: readonly ResolvedGpuSlot[]): string[] {
  if (slots.length <= 1) return [];
  const warnings: string[] = [];

  const checkCap = (
    capName: string,
    selector: (g: GpuPreset) => boolean,
    note: string,
  ) => {
    const supporting = slots.filter((s) => selector(s.gpu));
    const lacking = slots.filter((s) => !selector(s.gpu));
    if (supporting.length > 0 && lacking.length > 0) {
      const lackingNames = [...new Set(lacking.map((s) => s.gpu.shortName))].join(', ');
      const supportingNames = [...new Set(supporting.map((s) => s.gpu.shortName))].join(', ');
      warnings.push(
        `Mixed GPU precision downgrade: ${capName} is disabled across the full multi-GPU rig because ${lackingNames} lacks hardware ${capName} support (${supportingNames} supports it; ${note}).`,
      );
    }
  };

  checkCap('NVFP4', (g) => g.supportsNvfp4, 'requires Blackwell across all spanned GPUs');
  checkCap('MXFP4', (g) => g.supportsMxfp4, 'requires OCP FP4 hardware across all spanned GPUs');
  checkCap('FP8', (g) => g.supportsFp8, 'requires Ada/Hopper/Blackwell or CDNA3 across all spanned GPUs');
  checkCap('BF16', (g) => g.supportsBf16, 'falls back to FP16 on older Pascal/Turing GPUs');

  return warnings;
}

function evaluateSingleEngineEligibility(
  engine: InferenceEngineSpec,
  osId: OsEnvId,
  cpuSimdClass: CpuSimdClass,
  activeGpuSlots: readonly ResolvedGpuSlot[],
  isCpuOnlyRig: boolean,
  isMixedVendor: boolean,
  isHomogeneous: boolean,
): EngineEligibility {
  const reasons: string[] = [];

  if (!engine.supportedOs.includes(osId)) {
    reasons.push(`${engine.shortLabel} does not support ${getOsEnvSpec(osId).shortLabel}.`);
  }

  if (isCpuOnlyRig) {
    if (engine.requiresDiscreteGpu || engine.requiresBlackwell || engine.requiresAppleSilicon) {
      reasons.push(`${engine.shortLabel} requires a compatible GPU and cannot run CPU-only.`);
    } else if (!engine.supportedVendors.includes('cpu')) {
      reasons.push(`${engine.shortLabel} does not support pure CPU inference.`);
    }
    return {
      engineId: engine.id,
      eligible: reasons.length === 0,
      fullMultiGpuSpanEligible: reasons.length === 0,
      reasons,
    };
  }

  for (const slot of activeGpuSlots) {
    const issue = boardIssue(slot.gpu);
    if (issue && !reasons.includes(issue)) reasons.push(issue);
  }
  const hasUnifiedOnly = activeGpuSlots.every((s) => s.isUnified);
  if (!hasUnifiedOnly && activeGpuSlots.some(s => s.isUnified)) {
    reasons.push('A unified memory pool and discrete GPUs cannot share this local split estimate.');
  }
  for (const slot of activeGpuSlots) {
    const issue = platformDeviceIssue(osId, slot.gpu);
    if (issue && !reasons.includes(issue)) reasons.push(issue);
  }
  const hasApple = activeGpuSlots.every((s) => Boolean(s.gpu.isAppleSilicon));
  const hasBlackwell = activeGpuSlots.every(
    (s) => s.gpu.arch === 'blackwell' || s.gpu.arch === 'grace_blackwell',
  );
  const vendors = [...new Set(activeGpuSlots.map((s) => s.gpu.vendor))];

  if (engine.requiresAppleSilicon && !hasApple) {
    reasons.push(`${engine.shortLabel} requires Apple Silicon (macOS Metal).`);
  }
  if (engine.requiresBlackwell && !hasBlackwell) {
    reasons.push(`${engine.shortLabel} requires NVIDIA Blackwell GPUs (sm_120 / sm_100).`);
  }
  if (engine.requiresDiscreteGpu && hasUnifiedOnly) {
    reasons.push(`${engine.shortLabel} targets discrete GPUs with separate Host RAM rather than unified SoCs.`);
  }
  if (
    engine.requiresX86Avx512OrAmx &&
    cpuSimdClass !== 'avx512' &&
    cpuSimdClass !== 'amx'
  ) {
    reasons.push(`${engine.shortLabel} requires an x86 CPU with AVX-512 or Intel AMX.`);
  }

  const supportedOnAnySlot = activeGpuSlots.some((s) =>
    engine.supportedVendors.includes(s.gpu.vendor),
  );
  const unsupportedVendors = vendors.filter((v) => !engine.supportedVendors.includes(v));

  if (!supportedOnAnySlot) {
    reasons.push(
      `${engine.shortLabel} does not support GPU vendor(s): ${unsupportedVendors.join(', ')}.`,
    );
  }

  let fullMultiGpuSpanEligible = reasons.length === 0;

  if (activeGpuSlots.length > 1) {
    if (isMixedVendor) {
      if (!engine.supportsMixedVendorVulkan) {
        fullMultiGpuSpanEligible = false;
        reasons.push(
          `${engine.shortLabel} cannot span mixed-vendor GPUs (${vendors.join(' + ')}); use llama.cpp Vulkan for full multi-GPU span.`,
        );
      }
    } else if (!isHomogeneous && !engine.supportsHeterogeneousSameVendor) {
      fullMultiGpuSpanEligible = false;
      reasons.push(
        `${engine.shortLabel} requires homogeneous GPUs for multi-GPU serving and cannot split unevenly across mismatched cards.`,
      );
    }
    if (unsupportedVendors.length > 0 && !engine.supportsMixedVendorVulkan) {
      fullMultiGpuSpanEligible = false;
    }
  }

  return {
    engineId: engine.id,
    eligible: reasons.length === 0 && (!isMixedVendor || engine.supportsMixedVendorVulkan),
    fullMultiGpuSpanEligible,
    reasons,
  };
}

/**
 * Evaluates whether a specific inference engine can run on the resolved rig (or a GPU subset).
 */
export function evaluateEngineEligibility(
  topology: ResolvedRigTopology,
  engineId: InferenceEngineId,
  subsetSlots?: readonly ResolvedGpuSlot[],
): EngineEligibility {
  const engine = getInferenceEngine(engineId);
  const slotsToCheck = subsetSlots ?? topology.activeGpuSlots;
  const isCpuOnly = slotsToCheck.length === 0;
  const vendors = [...new Set(slotsToCheck.map((s) => s.gpu.vendor))];
  const isMixedVendor = vendors.length > 1;
  let isHomogeneous = true;
  if (slotsToCheck.length > 1) {
    const minU = Math.min(...slotsToCheck.map((s) => s.usableVramGB));
    const maxU = Math.max(...slotsToCheck.map((s) => s.usableVramGB));
    const minB = Math.min(...slotsToCheck.map((s) => s.bandwidthGBs));
    const maxB = Math.max(...slotsToCheck.map((s) => s.bandwidthGBs));
    isHomogeneous =
      !isMixedVendor && minU / Math.max(0.01, maxU) >= TP_MIN_VRAM_RATIO && minB / Math.max(1, maxB) >= TP_MIN_BW_RATIO;
  }

  return evaluateSingleEngineEligibility(
    engine,
    topology.osSpec.id,
    topology.cpuSimdClass,
    slotsToCheck,
    isCpuOnly,
    isMixedVendor,
    isHomogeneous,
  );
}

// ─── 1. resolveRigTopology ────────────────────────────────────────────────────

export function llamaBackendChoice(rig: RigSpec): 'CUDA' | 'ROCm' | 'SYCL' | null {
  if (rig.osEnv === 'macos_metal' || !rig.gpus.length) return null;
  const cards = rig.gpus.map(slot => getGpuPreset(slot.gpuId));
  const vendor = cards[0].vendor;
  if (cards.some(g => g.vendor !== vendor || g.isCpuOnly || g.isAppleSilicon ||
      g.arch === 'grace_blackwell' || g.id === 'custom')) return null;
  return vendor === 'amd' ? 'ROCm' : vendor === 'nvidia' ? 'CUDA' : vendor === 'intel' ? 'SYCL' : null;
}

export function supportsLegacySycl(rig: RigSpec) {
  return llamaBackendChoice(rig) === 'SYCL' && rig.gpus.every(g => getGpuPreset(g.gpuId).arch === 'xe2');
}

export function supportsCpuExperts(rig: RigSpec) {
  return !!rig.gpus.length && rig.gpus.every(({ gpuId }) => {
    const gpu = getGpuPreset(gpuId);
    return !gpu.isUnified && !gpu.isCpuOnly;
  });
}

export function resolveRigTopology(rig: RigSpec, engineId: InferenceEngineId = 'llamacpp'): ResolvedRigTopology {
  const osSpec = getOsEnvSpec(rig.osEnv);
  const cpuFamily = getCpuFamily(rig.cpuFamilyId);
  const storageSpec = getLabStorageTierSpec(rig.storageTier);

  const ramGen = rig.cpuOverrides?.ramGen ?? cpuFamily.defaultRamGen;
  const channels = Math.max(1, Math.round(rig.cpuOverrides?.channels ?? cpuFamily.defaultChannels));
  const sockets = clamp(
    Math.round(rig.cpuOverrides?.sockets ?? cpuFamily.defaultSockets),
    1,
    4,
  );
  const numaMode: NumaModeId =
    sockets === 1 ? 'single' : (rig.cpuOverrides?.numaMode ?? 'numa_aware');
  const hostPcieGen: 3 | 4 | 5 = rig.cpuOverrides?.hostPcieGen ?? cpuFamily.defaultHostPcieGen;
  const vcpuShareDerating = clamp(rig.cpuOverrides?.vcpuShareDerating ?? 1.0, 0.15, 1.0);

  const baseRamBwGBs =
    rig.cpuOverrides?.customRamBwGBs && rig.cpuOverrides.customRamBwGBs > 0
      ? rig.cpuOverrides.customRamBwGBs
      : computeEffectiveSystemRamBwGBs({
          family: cpuFamily,
          ramGen,
          channels,
          sockets,
          numaMode,
        });
  const effectiveHostRamBwGBs = round1(Math.max(4, baseRamBwGBs * vcpuShareDerating));

  const numaComputeFactor =
    sockets === 1
      ? 1.0
      : sockets === 2
        ? numaMode === 'numa_aware'
          ? 0.92
          : 0.72
        : numaMode === 'numa_aware'
          ? 0.85
          : 0.58;
  const cpuPrefillGflops = round1(
    Math.max(10, cpuFamily.prefillGflopsPerSocket * sockets * numaComputeFactor * vcpuShareDerating),
  );

  const rawHostRamGB = Math.max(4, rig.hostRamGB || cpuFamily.defaultRamGB);
  const usableHostRamGB =
    osSpec.id === 'macos_metal'
      ? round2(rawHostRamGB * (rig.unifiedOverride ? 0.88 : 0.75))
      : round2(Math.max(rawHostRamGB * 0.5, rawHostRamGB - osSpec.hostRamReserveGB));

  const warnings: string[] = [];

  // Determine which discrete GPU slot is display primary (default slot 0 if none specified)
  const hasExplicitDisplayPrimary = rig.gpus.some((g) => g.isDisplayPrimary === true);

  const slots: ResolvedGpuSlot[] = rig.gpus.map((slot, slotIndex) => {
    const gpu = getGpuPreset(slot.gpuId);
    const isUnified = Boolean(gpu.isUnified);
    const isCpuOnly = Boolean(gpu.isCpuOnly);
    const rawVramGB =
      slot.customVramGB && slot.customVramGB > 0 ? round2(slot.customVramGB) : gpu.vramGB;
    const bandwidthGBs =
      slot.customBandwidthGBs && slot.customBandwidthGBs > 0
        ? Math.round(slot.customBandwidthGBs)
        : gpu.bandwidthGBs;

    const isDisplayPrimary =
      !isUnified && !isCpuOnly
        ? hasExplicitDisplayPrimary
          ? slot.isDisplayPrimary === true
          : slotIndex === 0 && slot.isDisplayPrimary !== false
        : false;

    let osReserveGB = 0;
    let usableVramGB = rawVramGB;

    if (isUnified) {
      const ratio = unifiedShare(gpu, Boolean(rig.unifiedOverride));
      usableVramGB = unifiedBudget(rawVramGB, ratio).usableBytes / GIB;
      osReserveGB = round2(rawVramGB - usableVramGB);
    } else if (isCpuOnly) {
      const ratio = rig.unifiedOverride
        ? (gpu.maxUsableRatio ?? 0.9)
        : (gpu.defaultUsableRatio ?? 0.8);
      usableVramGB = round2(
        Math.min(rawVramGB * ratio, Math.max(rawVramGB * 0.5, rawVramGB - osSpec.hostRamReserveGB)),
      );
      osReserveGB = round2(rawVramGB - usableVramGB);
    } else {
      const reserve = isDisplayPrimary
        ? osSpec.displayGpuVramReserveGB
        : osSpec.secondaryGpuVramReserveGB;
      osReserveGB = round2(reserve);
      usableVramGB = round2(Math.max(0.5, rawVramGB - reserve));
    }

    // Physical host link clamping: effectiveLinkBw = min(slotLinkBw, cardMaxPcieBw, hostPcieGenCap, combined gen+lane cap)
    const linkId: HostLinkId = slot.linkType ?? defaultHostLinkForSlot(gpu, hostPcieGen);
    const hostLink = getHostLinkSpec(linkId);
    const cardMaxPcieBwGBs = isUnified || isCpuOnly ? hostLink.effectiveDmaGBs : pcieEffectiveDmaGBs(gpu.pcieGen, gpu.pcieMaxLanes);
    const parsedSlot = parsePcieLinkGenLanes(linkId);
    const hostPcieGenCapGBs =
      hostLink.isDirectFabric || hostLink.isExternalEgpu
        ? hostLink.effectiveDmaGBs
        : pcieEffectiveDmaGBs(hostPcieGen, parsedSlot?.lanes ?? 16);

    let effectiveLinkBwGBs = hostLink.effectiveDmaGBs;
    let linkClampedReason: string | null = null;

    if (!hostLink.isDirectFabric) {
      if (hostLink.isExternalEgpu) {
        effectiveLinkBwGBs = round2(Math.min(hostLink.effectiveDmaGBs, cardMaxPcieBwGBs));
      } else {
        const slotGen = parsedSlot?.gen ?? hostPcieGen;
        const slotLanes = parsedSlot?.lanes ?? 16;
        const effectiveGen = Math.min(slotGen, gpu.pcieGen, hostPcieGen) as 3 | 4 | 5;
        const effectiveLanes = Math.min(slotLanes, gpu.pcieMaxLanes) as 4 | 8 | 16;
        const combinedCap = pcieEffectiveDmaGBs(effectiveGen, effectiveLanes);
        effectiveLinkBwGBs = round2(
          Math.min(hostLink.effectiveDmaGBs, cardMaxPcieBwGBs, hostPcieGenCapGBs, combinedCap),
        );

        if (effectiveLinkBwGBs < hostLink.effectiveDmaGBs - 0.1) {
          const clampDrivers: string[] = [];
          if (gpu.pcieMaxLanes < slotLanes) {
            clampDrivers.push(`card physically wired for x${gpu.pcieMaxLanes} lanes`);
          }
          if (gpu.pcieGen < slotGen) {
            clampDrivers.push(`card supports up to PCIe ${gpu.pcieGen}.0`);
          }
          if (hostPcieGen < slotGen) {
            clampDrivers.push(`host platform caps at PCIe ${hostPcieGen}.0`);
          }
          linkClampedReason = `${gpu.shortName} in ${hostLink.shortLabel} slot is clamped to PCIe ${effectiveGen}.0 x${effectiveLanes} (${effectiveLinkBwGBs} GB/s effective DMA: ${clampDrivers.join(', ')}).`;
          warnings.push(linkClampedReason);
        }
      }
    }

    return {
      slotIndex,
      gpu,
      rawVramGB,
      osReserveGB,
      usableVramGB,
      bandwidthGBs,
      hostLink,
      cardMaxPcieBwGBs,
      hostPcieGenCapGBs,
      effectiveLinkBwGBs,
      linkClampedReason,
      isDisplayPrimary,
      isExternalEgpu: hostLink.isExternalEgpu,
      isUnified,
      isCpuOnly,
    };
  });

  const activeGpuSlots = slots.filter((s) => !s.isCpuOnly);
  const cpuPresetSlots = slots.filter((s) => s.isCpuOnly);
  const isCpuOnlyRig = activeGpuSlots.length === 0;
  const isUnifiedRig = activeGpuSlots.length > 0 && activeGpuSlots.every((s) => s.isUnified);
  const isDistributedCpuCluster =
    isCpuOnlyRig && cpuPresetSlots.length > 1 && cpuPresetSlots.every((s) => Boolean(s.gpu.isClusterableCpu));

  const totalRawVramGB = isCpuOnlyRig
    ? cpuPresetSlots.length > 0
      ? round2(cpuPresetSlots.reduce((acc, s) => acc + s.rawVramGB, 0))
      : round2(rawHostRamGB)
    : round2(activeGpuSlots.reduce((acc, s) => acc + s.rawVramGB, 0));

  const totalUsableVramGB = isCpuOnlyRig
    ? cpuPresetSlots.length > 0
      ? round2(cpuPresetSlots.reduce((acc, s) => acc + s.usableVramGB, 0))
      : usableHostRamGB
    : round2(activeGpuSlots.reduce((acc, s) => acc + s.usableVramGB, 0));

  const vendors: HardwareVendor[] = isCpuOnlyRig
    ? ['cpu']
    : ([...new Set(activeGpuSlots.map((s) => s.gpu.vendor))] as HardwareVendor[]);
  const isMixedVendor = !isCpuOnlyRig && vendors.length > 1;

  // Backend mode & efficiency
  let backendMode: BackendMode = 'cpu';
  let backendDecodeEfficiency = 1.0;
  let backendPrefillEfficiency = 1.0;

  if (isCpuOnlyRig) {
    backendMode = 'cpu';
    backendDecodeEfficiency = 1.0;
    backendPrefillEfficiency = 1.0;
  } else if (isMixedVendor) {
    backendMode = 'vulkan_mixed';
    backendDecodeEfficiency = 0.84;
    backendPrefillEfficiency = 0.78;
    warnings.push(
      `Mixed GPU vendors detected (${vendors.join(' + ')}): spanning all GPUs requires Vulkan fallback (0.84x decode efficiency, 0.78x prefill efficiency). CUDA-only and ROCm-only engines cannot span across mismatched vendors.`,
    );
  } else if (engineId === 'llamacpp' && rig.llamaBackend === 'vulkan' && llamaBackendChoice(rig)) {
    backendMode = 'vulkan';
  } else if (vendors[0] === 'nvidia') {
    backendMode = 'cuda';
    backendDecodeEfficiency = 1.0;
    backendPrefillEfficiency = 1.0;
  } else if (vendors[0] === 'apple') {
    backendMode = 'metal';
    backendDecodeEfficiency = 1.0;
    backendPrefillEfficiency = 1.0;
  } else if (vendors[0] === 'amd') {
    backendMode = 'rocm';
    backendDecodeEfficiency = 0.95;
    backendPrefillEfficiency = 0.90;
  } else {
    backendMode = 'sycl';
    backendDecodeEfficiency = 0.90;
    backendPrefillEfficiency = 0.85;
  }

  const precision = computePrecisionIntersection(activeGpuSlots);
  warnings.push(...buildPrecisionDowngradeWarnings(activeGpuSlots));

  // Homogeneous & TP/PP eligibility checks
  let minUsableVramRatio = 1.0;
  let minBandwidthRatio = 1.0;
  let isHomogeneous = true;
  if (activeGpuSlots.length > 1) {
    const minU = Math.min(...activeGpuSlots.map((s) => s.usableVramGB));
    const maxU = Math.max(...activeGpuSlots.map((s) => s.usableVramGB));
    const minB = Math.min(...activeGpuSlots.map((s) => s.bandwidthGBs));
    const maxB = Math.max(...activeGpuSlots.map((s) => s.bandwidthGBs));
    minUsableVramRatio = round3(minU / Math.max(0.01, maxU));
    minBandwidthRatio = round3(minB / Math.max(1, maxB));
    isHomogeneous =
      !isMixedVendor &&
      minUsableVramRatio >= TP_MIN_VRAM_RATIO &&
      minBandwidthRatio >= TP_MIN_BW_RATIO;
  }

  const tpTopologyEligible = activeGpuSlots.length > 1 && isHomogeneous && !isMixedVendor;
  const ppTopologyEligible = activeGpuSlots.length > 1;
  const allDatacenterSxmNvlink = activeGpuSlots.every(
    (s) => s.gpu.supportsNvlink && s.gpu.category === 'Data Center' && !s.gpu.id.includes('pcie'),
  );
  const hasNvlinkFabric =
    activeGpuSlots.length > 1 &&
    activeGpuSlots.every((s) => s.gpu.supportsNvlink) &&
    (activeGpuSlots.length === 2 || allDatacenterSxmNvlink) &&
    (rig.clusterInterconnect === undefined ||
      rig.clusterInterconnect === 'auto' ||
      rig.clusterInterconnect === 'nvlink');

  if (sockets > 1 && numaMode === 'numa_unaware') {
    warnings.push(
      `Multi-socket CPU (${sockets} sockets) is configured as NUMA-unaware: cross-socket memory traffic reduces effective RAM bandwidth to ${effectiveHostRamBwGBs} GB/s. Enable NUMA-aware scheduling (--numa distribute) to recover bandwidth.`,
    );
  }

  if (vcpuShareDerating < 0.99) {
    warnings.push(
      `Shared VPS vCPU derating (${Math.round(vcpuShareDerating * 100)}%): host CPU prefill and RAM streaming bandwidth reflect shared-host contention.`,
    );
  }

  // Power & monthly 24/7 electricity estimate
  // LLM token decode is memory-bandwidth bound (~83% TDP on primary GPU, ~55% TDP per pipeline/helper GPU).
  const electricityUsdPerKwh = Math.max(
    0,
    rig.electricityUsdPerKwh ?? DEFAULT_ELECTRICITY_USD_PER_KWH,
  );
  const gpuIdleW = activeGpuSlots.reduce((acc, s) => acc + s.gpu.idleWatts, 0);
  const sortedTdps = activeGpuSlots.map((s) => s.gpu.tdpWatts).sort((a, b) => b - a);
  const gpuLoadW = isUnifiedRig
    ? sortedTdps.reduce((acc, w) => acc + w, 0)
    : sortedTdps.reduce((acc, w, idx) => acc + w * (idx === 0 ? 0.83 : 0.55), 0);
  const cpuPresetIdleW = cpuPresetSlots.reduce((acc, s) => acc + s.gpu.idleWatts, 0);
  const cpuPresetLoadW = cpuPresetSlots.reduce((acc, s) => acc + s.gpu.tdpWatts, 0);

  let idleWatts: number;
  let loadWatts: number;
  if (isUnifiedRig) {
    idleWatts = Math.round(gpuIdleW);
    loadWatts = Math.round(gpuLoadW);
  } else if (isCpuOnlyRig && cpuPresetSlots.length > 0) {
    idleWatts = Math.round(cpuPresetIdleW);
    loadWatts = Math.round(cpuPresetLoadW);
  } else {
    const cpuIdleW = Math.round(cpuFamily.tdpWattsPerSocket * sockets * 0.18);
    const cpuLoadW = Math.round(
      cpuFamily.tdpWattsPerSocket * sockets * (isCpuOnlyRig ? 0.85 : 0.35),
    );
    const platformIdleW = 22;
    const platformLoadW = 30;
    idleWatts = Math.round(gpuIdleW + cpuIdleW + platformIdleW);
    loadWatts = Math.round(gpuLoadW + cpuLoadW + platformLoadW);
  }

  const monthlyIdleUsd = round2((idleWatts / 1000) * HOURS_PER_MONTH * electricityUsdPerKwh);
  const monthlyLoadUsd = round2((loadWatts / 1000) * HOURS_PER_MONTH * electricityUsdPerKwh);
  const blendedWatts = idleWatts * 0.7 + loadWatts * 0.3;
  const monthlyBlendedUsd = round2((blendedWatts / 1000) * HOURS_PER_MONTH * electricityUsdPerKwh);

  const power: PowerEstimate = {
    idleWatts,
    loadWatts,
    electricityUsdPerKwh,
    monthlyIdleUsd,
    monthlyLoadUsd,
    monthlyBlendedUsd,
  };

  // Pre-compute engine eligibility across all 11 engines
  const eligibilityEntries = INFERENCE_ENGINE_CATALOG.map((eng) => [
    eng.id,
    evaluateSingleEngineEligibility(
      eng,
      osSpec.id,
      cpuFamily.simdClass,
      activeGpuSlots,
      isCpuOnlyRig,
      isMixedVendor,
      isHomogeneous,
    ),
  ] as const);
  const engineEligibility = Object.fromEntries(eligibilityEntries) as Record<
    InferenceEngineId,
    EngineEligibility
  >;

  return {
    rig,
    osSpec,
    cpuFamily,
    storageSpec,
    ramGen,
    channels,
    sockets,
    numaMode,
    hostPcieGen,
    vcpuShareDerating,
    // A single SoC has one physical pool. Ignore a stale discrete-machine RAM input.
    rawHostRamGB: isUnifiedRig && activeGpuSlots.length === 1 ? totalRawVramGB : round2(rawHostRamGB),
    usableHostRamGB: isUnifiedRig && activeGpuSlots.length === 1 ? totalUsableVramGB : usableHostRamGB,
    effectiveHostRamBwGBs,
    cpuSimdClass: cpuFamily.simdClass,
    cpuPrefillGflops,
    slots,
    activeGpuSlots,
    isCpuOnlyRig,
    isUnifiedRig,
    isDistributedCpuCluster,
    totalRawVramGB,
    totalUsableVramGB,
    vendors,
    isMixedVendor,
    backendMode,
    backendDecodeEfficiency,
    backendPrefillEfficiency,
    precision,
    isHomogeneous,
    minUsableVramRatio,
    minBandwidthRatio,
    tpTopologyEligible,
    ppTopologyEligible,
    hasNvlinkFabric,
    power,
    engineEligibility,
    warnings,
  };
}

// ─── Runtime Overhead & Packing Helpers ───────────────────────────────────────

function computeRuntimeOverheadGB(
  model: ModelPreset,
  engine: InferenceEngineSpec,
  contextLength: number,
  batchSize: number,
  usedGpuCount: number,
  isUnified: boolean,
  isCpuOnly: boolean,
): number {
  const basePerGpu = isCpuOnly
    ? 0.25
    : isUnified
      ? engine.id === 'mlx'
        ? 0.3
        : 0.35
      : engine.vramRuntimeOverheadGB;
  return (
    estimateWorkspaceBytes({
      layers: model.layers,
      hiddenDim: model.hiddenDim,
      contextLength,
      batchSize,
      executors: isCpuOnly ? 1 : Math.max(1, usedGpuCount),
      baseBytes: basePerGpu * GIB,
      serving: engine.isServing,
    }) / GIB
  );
}

function getSlotEffectiveCapGB(
  slot: ResolvedGpuSlot,
  engine: InferenceEngineSpec,
  gpuMemUtil?: number,
): number {
  if (engine.id === 'vllm' && !slot.isCpuOnly) {
    return Math.min(slot.usableVramGB, slot.rawVramGB * clamp(gpuMemUtil ?? 0.9, 0.7, 0.98));
  }
  if (slot.isUnified || slot.isCpuOnly) return slot.usableVramGB;
  if (engine.isServing) {
    const util = clamp(gpuMemUtil ?? 0.9, 0.7, 0.98);
    return round2(slot.usableVramGB * util);
  }
  return slot.usableVramGB;
}

interface PackedPlacement {
  readonly usedSlots: readonly ResolvedGpuSlot[];
  readonly excludedSlots: readonly ResolvedGpuSlot[];
  readonly fastSubsetActive: boolean;
  readonly allocations: readonly GpuSlotAllocation[];
  readonly tensorSplitPcts: readonly number[];
  readonly tensorSplitArg: string | null;
  readonly rawHarmonicBwGBs: number;
  readonly effectiveHarmonicBwGiBs: number;
}

function byGpuSpeed(a: ResolvedGpuSlot, b: ResolvedGpuSlot) {
  return b.bandwidthGBs - a.bandwidthGBs || b.usableVramGB - a.usableVramGB || a.slotIndex - b.slotIndex;
}

/**
 * Fastest-GPU-first greedy packing with fast-subset dominance rule.
 * - Sorts GPUs descending by effective bandwidth (preserving original slotIndex for --tensor-split).
 * - Checks fast-subset dominance when !forceAllGpus: if a strictly faster prefix fits the entire workload
 *   and adding slower cards would reduce decode throughput (pipeline split or heterogeneous), uses ONLY that faster subset.
 * - Packs greedily onto fastest GPU(s) up to safe headroom cap, spilling ONLY overflow onto slower GPU(s).
 * - Computes weighted harmonic mean bandwidth and --tensor-split percentages in original slot order.
 */
function packWorkloadFastestFirst(
  allActiveSlots: readonly ResolvedGpuSlot[],
  totalGpuWorkloadGB: number,
  engine: InferenceEngineSpec,
  gpuMemUtil: number | undefined,
  forceAllGpus: boolean,
  isTensorParallelCandidate: boolean,
  backendDecodeEfficiency: number,
  participants: readonly ResolvedGpuSlot[] = allActiveSlots,
): PackedPlacement {
  if (allActiveSlots.length === 0) {
    return {
      usedSlots: [],
      excludedSlots: [],
      fastSubsetActive: false,
      allocations: [],
      tensorSplitPcts: [],
      tensorSplitArg: null,
      rawHarmonicBwGBs: 0,
      effectiveHarmonicBwGiBs: 0,
    };
  }

  // Sort descending by bandwidth (tie-break by usable VRAM descending, then original slotIndex ascending)
  const sorted = [...participants].sort(byGpuSpeed);

  const capOf = (s: ResolvedGpuSlot) => getSlotEffectiveCapGB(s, engine, gpuMemUtil);

  // Fast-subset dominance check:
  // If workload fits cleanly on a strictly faster prefix subset S (when !forceAllGpus):
  // - Always drop strictly slower GPUs (B_next < B_subset_min * 0.95) when workload already fits in S.
  // - Also drop extra GPUs when engine is pipeline-only (not TP) and a smaller prefix already fits, because
  //   adding pipeline hops without TP bandwidth aggregation never helps single-stream decode speed.
  let chosenSorted = sorted;
  let fastSubsetActive = false;

  if (!forceAllGpus && sorted.length > 1) {
    for (let k = 1; k < sorted.length; k++) {
      const prefix = sorted.slice(0, k);
      const rest = sorted.slice(k);
      const prefixCap = prefix.reduce((acc, s) => acc + capOf(s), 0);
      const slowestInPrefix = Math.min(...prefix.map((s) => s.bandwidthGBs));
      const fastestInRest = Math.max(...rest.map((s) => s.bandwidthGBs));
      const restIsStrictlySlower = fastestInRest < slowestInPrefix * 0.95;

      // Require workload to fit in prefix with realistic headroom (<= 98% of prefix capacity)
      if (totalGpuWorkloadGB <= prefixCap * 0.985) {
        if (restIsStrictlySlower || !isTensorParallelCandidate) {
          chosenSorted = prefix;
          fastSubsetActive = true;
          break;
        }
      }
    }
  }

  const chosenSet = new Set(chosenSorted.map((s) => s.slotIndex));
  const excludedSlots = allActiveSlots.filter((s) => !chosenSet.has(s.slotIndex));

  // Allocate VRAM across chosenSorted GPUs
  const allocBySlot = new Map<number, number>();
  for (const s of allActiveSlots) allocBySlot.set(s.slotIndex, 0);

  const chosenVendors = new Set(chosenSorted.map((s) => s.gpu.vendor));
  const chosenHomogeneous =
    chosenSorted.length > 1 &&
    chosenVendors.size === 1 &&
    Math.min(...chosenSorted.map((s) => s.usableVramGB)) /
      Math.max(0.01, Math.max(...chosenSorted.map((s) => s.usableVramGB))) >=
      TP_MIN_VRAM_RATIO &&
    Math.min(...chosenSorted.map((s) => s.bandwidthGBs)) /
      Math.max(1, Math.max(...chosenSorted.map((s) => s.bandwidthGBs))) >=
      TP_MIN_BW_RATIO;
  const useEvenTpShard =
    chosenSorted.length > 1 && isTensorParallelCandidate && chosenHomogeneous;

  if (chosenSorted.length === 1) {
    allocBySlot.set(chosenSorted[0].slotIndex, totalGpuWorkloadGB);
  } else if (useEvenTpShard) {
    // Homogeneous Tensor Parallel shards weights & KV evenly across participating GPUs (even when fast-subsetting drops slower extra cards)
    const perGpu = totalGpuWorkloadGB / chosenSorted.length;
    for (const s of chosenSorted) {
      allocBySlot.set(s.slotIndex, perGpu);
    }
  } else if (forceAllGpus) {
    // If user explicitly forced all GPUs on a small workload, pack fastest-first with a small floor on forced cards
    const totalCap = chosenSorted.reduce((acc, s) => acc + capOf(s), 0);
    if (engine.id === 'basalt' || totalGpuWorkloadGB <= capOf(chosenSorted[0]) * 0.95) {
      // Distribute proportionally to usable capacity so every forced GPU actually participates
      for (const s of chosenSorted) {
        allocBySlot.set(s.slotIndex, totalGpuWorkloadGB * (capOf(s) / Math.max(0.01, totalCap)));
      }
    } else {
      let remaining = totalGpuWorkloadGB;
      // Pass 1: greedy fastest-first up to safe headroom cap (96% of usable)
      for (const s of chosenSorted) {
        const safeCap = Math.max(0.25, Math.min(capOf(s) * 0.96, capOf(s) - 0.45));
        const take = Math.min(remaining, safeCap);
        allocBySlot.set(s.slotIndex, take);
        remaining = Math.max(0, remaining - take);
      }
      // Pass 2: fill remaining headroom fastest-first if tight
      if (remaining > 0.001) {
        for (const s of chosenSorted) {
          const cur = allocBySlot.get(s.slotIndex) ?? 0;
          const room = Math.max(0, capOf(s) - cur);
          const take = Math.min(remaining, room);
          allocBySlot.set(s.slotIndex, cur + take);
          remaining = Math.max(0, remaining - take);
        }
      }
      // Pass 3: any overflow above total rig capacity attaches proportionally so utilization > 100% is visible
      if (remaining > 0.001) {
        const last = chosenSorted[chosenSorted.length - 1];
        allocBySlot.set(last.slotIndex, (allocBySlot.get(last.slotIndex) ?? 0) + remaining);
      }
    }
  } else {
    // Greedy fastest-GPU-first packing up to safe headroom cap (~96% of usable VRAM, spilling ONLY overflow to slower cards)
    let remaining = totalGpuWorkloadGB;
    for (const s of chosenSorted) {
      const cap = capOf(s);
      const safeCap = Math.max(0.25, Math.min(cap * 0.96, cap - 0.45));
      const take = Math.min(remaining, safeCap);
      allocBySlot.set(s.slotIndex, take);
      remaining = Math.max(0, remaining - take);
    }
    // Second pass: if workload fits within total usable capacity but slightly above safeCap, fill remaining headroom fastest-first
    if (remaining > 0.001) {
      for (const s of chosenSorted) {
        const cur = allocBySlot.get(s.slotIndex) ?? 0;
        const room = Math.max(0, capOf(s) - cur);
        const take = Math.min(remaining, room);
        allocBySlot.set(s.slotIndex, cur + take);
        remaining = Math.max(0, remaining - take);
      }
    }
    // Overflow beyond total capacity stays accounted on the last slot so overflow is transparent
    if (remaining > 0.001) {
      const last = chosenSorted[chosenSorted.length - 1];
      allocBySlot.set(last.slotIndex, (allocBySlot.get(last.slotIndex) ?? 0) + remaining);
    }
  }

  // Filter out any GPU that received ~0 allocation (unless forced)
  const actuallyUsedSlots = allActiveSlots.filter(
    (s) => forceAllGpus || (allocBySlot.get(s.slotIndex) ?? 0) > 0.01,
  );
  const finalUsedSlots = actuallyUsedSlots.length > 0 ? actuallyUsedSlots : [chosenSorted[0]];
  const finalUsedSet = new Set(finalUsedSlots.map((s) => s.slotIndex));
  const finalExcluded = allActiveSlots.filter((s) => !finalUsedSet.has(s.slotIndex));

  const totalAllocated = Math.max(
    0.001,
    finalUsedSlots.reduce((acc, s) => acc + (allocBySlot.get(s.slotIndex) ?? 0), 0),
  );

  // Build integer --tensor-split percentages in ORIGINAL slot order summing to 100 across used slots
  const rawShares = allActiveSlots.map((s) =>
    finalUsedSet.has(s.slotIndex) ? (allocBySlot.get(s.slotIndex) ?? 0) / totalAllocated : 0,
  );
  const roundedPcts = rawShares.map((sh) => (sh > 0 ? Math.max(1, Math.round(sh * 100)) : 0));
  const pctSum = roundedPcts.reduce((a, b) => a + b, 0);
  if (pctSum !== 100 && finalUsedSlots.length > 0) {
    // Adjust the largest slot so percentages sum cleanly to 100
    let maxIdx = 0;
    let maxVal = -1;
    for (let i = 0; i < roundedPcts.length; i++) {
      if (roundedPcts[i] > maxVal) {
        maxVal = roundedPcts[i];
        maxIdx = i;
      }
    }
    roundedPcts[maxIdx] = Math.max(1, roundedPcts[maxIdx] + (100 - pctSum));
  }

  // Re-evaluate backend efficiency strictly on the actually used subset!
  // (e.g., if fast-subset dropped an AMD secondary card, the remaining NVIDIA card runs native CUDA!)
  // Note: single-vendor AMD RDNA 3/4 MoE efficiency is modeled via shared computeHardwareDecodeCalibration.
  const usedVendors = [...new Set(finalUsedSlots.map((s) => s.gpu.vendor))];
  const subsetBackendEff =
    usedVendors.length > 1
      ? 0.84
      : usedVendors[0] === 'nvidia' || usedVendors[0] === 'apple' || usedVendors[0] === 'amd'
        ? 1.0
        : 0.9;
  const effectiveBackendEff = subsetBackendEff;

  // Weighted harmonic mean bandwidth across used GPUs:
  // Raw harmonic BW (GB/s) = 1 / sum(w_i / B_i)
  // Effective harmonic BW (GiB/s) = 1 / sum(w_i / (B_i * GB_TO_GIB * BASE_GPU_STREAM_EFFICIENCY * eta_backend_i))
  let invRawBw = 0;
  let invEffBw = 0;
  for (const s of finalUsedSlots) {
    const w = (allocBySlot.get(s.slotIndex) ?? 0) / totalAllocated;
    if (w <= 0) continue;
    invRawBw += w / Math.max(1, s.bandwidthGBs);
    const slotEffGiBs =
      s.bandwidthGBs * GB_TO_GIB * BASE_GPU_STREAM_EFFICIENCY * effectiveBackendEff;
    invEffBw += w / Math.max(1, slotEffGiBs);
  }
  const rawHarmonicBwGBs = invRawBw > 0 ? round1(1 / invRawBw) : 0;
  const effectiveHarmonicBwGiBs = invEffBw > 0 ? round1(1 / invEffBw) : 0;

  const allocations: GpuSlotAllocation[] = allActiveSlots.map((s, idx) => {
    const allocatedGB = round2(allocBySlot.get(s.slotIndex) ?? 0);
    const cap = capOf(s);
    return {
      slotIndex: s.slotIndex,
      gpuId: s.gpu.id,
      gpuName: s.gpu.shortName,
      allocatedGB,
      usableVramGB: cap,
      utilizationPct: cap > 0 ? round1((allocatedGB / cap) * 100) : 0,
      weightShare: round3(rawShares[idx]),
      tensorSplitPct: roundedPcts[idx],
      bandwidthGBs: s.bandwidthGBs,
      effectiveLinkBwGBs: s.effectiveLinkBwGBs,
      isUsed: finalUsedSet.has(s.slotIndex),
    };
  });

  // When a mixed-vendor subset is active (unmasked Vulkan), keep all slots in --tensor-split (with 0 for excluded GPUs);
  // when a single-vendor subset is isolated via CUDA_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES, emit only visible devices.
  const isMaskedSingleVendorSubset =
    finalExcluded.length > 0 &&
    usedVendors.length === 1 &&
    (usedVendors[0] === 'nvidia' || usedVendors[0] === 'amd');
  const tensorSplitArg =
    finalUsedSlots.length > 1
      ? isMaskedSingleVendorSubset
        ? allocations
            .filter((a) => a.isUsed)
            .map((a) => a.tensorSplitPct)
            .join(',')
        : roundedPcts.join(',')
      : null;

  return {
    usedSlots: finalUsedSlots,
    excludedSlots: finalExcluded,
    fastSubsetActive: fastSubsetActive || finalExcluded.length > 0,
    allocations,
    tensorSplitPcts: roundedPcts,
    tensorSplitArg,
    rawHarmonicBwGBs,
    effectiveHarmonicBwGiBs,
  };
}

/** Preserve the selected ordinals and leave excluded slots at zero. A
 * multi-card plan gets its exact shares and rates in applyDevicePlan. */
function selectedCudaPlacement(
  slots: readonly ResolvedGpuSlot[], indices: readonly number[],
): PackedPlacement {
  const usedSlots = slots.filter(s => indices.includes(s.slotIndex));
  const excludedSlots = slots.filter(s => !indices.includes(s.slotIndex));
  const single = usedSlots.length === 1;
  const allocations = slots.map(s => {
    const isUsed = indices.includes(s.slotIndex);
    const weightShare = Number(single && isUsed);
    return {
      slotIndex: s.slotIndex, gpuId: s.gpu.id, gpuName: s.gpu.shortName, allocatedGB: 0,
      usableVramGB: s.usableVramGB, utilizationPct: 0, weightShare, tensorSplitPct: weightShare * 100,
      bandwidthGBs: s.bandwidthGBs, effectiveLinkBwGBs: s.effectiveLinkBwGBs, isUsed,
    };
  });
  const bandwidth = single ? usedSlots[0].bandwidthGBs : 0;
  return {
    usedSlots, excludedSlots, fastSubsetActive: excludedSlots.length > 0, allocations,
    tensorSplitPcts: allocations.map(s => s.tensorSplitPct), tensorSplitArg: null,
    rawHarmonicBwGBs: round1(bandwidth),
    effectiveHarmonicBwGiBs: round1(bandwidth * GB_TO_GIB * BASE_GPU_STREAM_EFFICIENCY),
  };
}

/** Preserve slot identity, including idle slots, when converting the exact
 * rank ledger into the older Lab view and bandwidth inputs. */
function applyDevicePlan(placement: PackedPlacement, plan: DevicePlan): PackedPlacement {
  const units = plan.kind === 'layer' ? layerSplitUnits(plan) : plan.devices.map(() => 1);
  const totalUnits = units.reduce((a, b) => a + b, 0);
  let cumulative = 0;
  let inverse = 0;
  const allocations = placement.allocations.map(slot => {
    const i = plan.devices.findIndex(d => d.slotIndex === slot.slotIndex);
    if (i < 0) return slot;
    const memory = plan.devices[i].memory;
    const share = memory.allocations.weightsBytes / plan.weightsBytes;
    inverse += share / Math.max(1, slot.bandwidthGBs);
    const previous = Math.round(100 * cumulative / totalUnits);
    cumulative += units[i];
    return {
      ...slot,
      allocatedGB: round2(memory.requiredBytes / GIB),
      usableVramGB: round2(memory.budget.usableBytes / GIB),
      utilizationPct: round1(100 * memory.requiredBytes / memory.budget.usableBytes),
      weightShare: share,
      tensorSplitPct: Math.round(100 * cumulative / totalUnits) - previous,
    };
  });
  const vendors = new Set(placement.usedSlots.map(slot => slot.gpu.vendor));
  const masked = vendors.size === 1 && (vendors.has('nvidia') || vendors.has('amd'));
  const visibleUnits = masked ? units : allocations.map(a => {
    const i = plan.devices.findIndex(d => d.slotIndex === a.slotIndex);
    return i < 0 ? 0 : units[i];
  });
  const efficiency = vendors.size > 1 ? 0.84 : vendors.has('intel') ? 0.9 : 1;
  return {
    ...placement,
    allocations,
    tensorSplitArg: plan.kind === 'layer' ? visibleUnits.join(',') : null,
    tensorSplitPcts: allocations.map(a => a.tensorSplitPct),
    rawHarmonicBwGBs: round1(1 / inverse),
    effectiveHarmonicBwGiBs: round1(GB_TO_GIB * BASE_GPU_STREAM_EFFICIENCY * efficiency / inverse),
  };
}

// ─── MTP / DFlash Footprint & Acceptance Helpers ──────────────────────────────

function computeSpeculativeHeadVramGB(
  model: ModelPreset,
  mode: SpeculativeMode,
  activeBpw: number,
  nonExpertBpw: number,
): number {
  if (mode === 'off') return 0;
  if (mode === 'mtp') {
    const mtpParamsB =
      model.mtpParamsB && model.mtpParamsB > 0
        ? model.mtpParamsB
        : 0.45 * Math.max(1, model.mtpHeads);
    // On MoE checkpoints (e.g., Qwen4 2.0B MTP block), ~88% of MTP params are quantized routed experts at activeBpw
    // while ~12% are attention/router weights at nonExpertBpw (avoiding inflating IQ2_S MTP head to 4.8 bpw).
    const mtpEffectiveBpw = model.isMoE
      ? activeBpw * 0.88 + nonExpertBpw * 0.12
      : activeBpw;
    return round2(clamp((mtpParamsB * mtpEffectiveBpw) / (8 * 1.073741824), 0.35, 2.4));
  }
  // DFlash / DFlash2 compact block-diffusion drafter head (~0.6B-1.2B params)
  const dflashParamsB = clamp(0.45 + model.hiddenDim / 10240, 0.5, 1.35);
  return round2(clamp((dflashParamsB * Math.max(4.5, Math.min(8, nonExpertBpw))) / (8 * 1.073741824), 0.35, 1.8));
}

function getSpeculativeAcceptanceRate(
  mode: SpeculativeMode,
  workload: SpeculativeWorkload,
  isDflash2: boolean,
): number {
  if (mode === 'off') return 0;
  if (mode === 'dflash') {
    if (isDflash2) return workload === 'code' ? 0.84 : 0.72;
    return workload === 'code' ? 0.81 : 0.66;
  }
  // MTP workload-aware acceptance rate: Code ~0.80, Prose ~0.60
  return workload === 'code' ? 0.80 : 0.60;
}

// ─── Inter-GPU Link Bandwidth Helper ──────────────────────────────────────────

function computeInterGpuPeerLink(
  usedSlots: readonly ResolvedGpuSlot[],
  clusterInterconnect: ClusterInterconnectId | undefined,
): { peerBwGBs: number; hopLatencyMs: number; isNvlink: boolean; linkLabel: string } {
  if (usedSlots.length <= 1) {
    return { peerBwGBs: 0, hopLatencyMs: 0, isNvlink: false, linkLabel: 'Single GPU' };
  }

  const allNvlink = usedSlots.every((s) => s.gpu.supportsNvlink);
  const allDatacenterSxm = usedSlots.every(
    (s) => s.gpu.supportsNvlink && s.gpu.category === 'Data Center' && !s.gpu.id.includes('pcie'),
  );
  // Consumer/workstation cards (RTX 3090, RTX A6000) only support 2-way NVLink bridges, never 4/8-way NVSwitch
  const validNvlinkTopology =
    allNvlink && (usedSlots.length === 2 || allDatacenterSxm || clusterInterconnect === 'nvlink');
  if (
    validNvlinkTopology &&
    (clusterInterconnect === undefined ||
      clusterInterconnect === 'auto' ||
      clusterInterconnect === 'nvlink')
  ) {
    const minNvlinkBw = Math.min(...usedSlots.map((s) => s.gpu.nvlinkBwGBs ?? 450));
    return {
      peerBwGBs: minNvlinkBw,
      hopLatencyMs: 0.0015,
      isNvlink: true,
      linkLabel: 'NVLink / NVSwitch',
    };
  }

  if (clusterInterconnect && clusterInterconnect !== 'auto') {
    const spec: ClusterInterconnectSpec = getInterconnectSpec(clusterInterconnect);
    return {
      peerBwGBs: spec.bandwidthGBs,
      hopLatencyMs: spec.hopLatencyMs,
      isNvlink: spec.id === 'nvlink',
      linkLabel: spec.shortLabel,
    };
  }

  if (usedSlots.every((s) => s.isUnified)) {
    const defaultLinkId: ClusterInterconnectId =
      usedSlots[0].gpu.defaultInterconnect ??
      (usedSlots.every((s) => Boolean(s.gpu.isAppleSilicon)) ? 'tb5_120g' : 'nic_200g');
    const spec = getInterconnectSpec(defaultLinkId);
    return {
      peerBwGBs: spec.bandwidthGBs,
      hopLatencyMs: spec.hopLatencyMs,
      isNvlink: false,
      linkLabel: spec.shortLabel,
    };
  }

  // Standard intra-host PCIe multi-GPU: P_pair = 0.65 * min(P_i, P_j)
  const sortedLinks = [...usedSlots].map((s) => s.effectiveLinkBwGBs).sort((a, b) => a - b);
  const minPairBw = Math.max(0.5, 0.65 * sortedLinks[0]);
  const maxHopLat = Math.max(...usedSlots.map((s) => s.hostLink.hopLatencyMs));
  return {
    peerBwGBs: round2(minPairBw),
    hopLatencyMs: round4(maxHopLat * 2 + 0.012),
    isNvlink: false,
    linkLabel: 'PCIe P2P / Host Bridge',
  };
}

function round4(v: number): number {
  return Number(v.toFixed(4));
}

// ─── Prefill & TTFT Physics (Linear + SWA / Hybrid / DSA Attention FLOPs) ────

function computePrefillMetrics(opts: {
  readonly topology: ResolvedRigTopology;
  readonly model: ModelPreset;
  readonly engine: InferenceEngineSpec;
  readonly quantId: LabQuantId;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly usedSlots: readonly ResolvedGpuSlot[];
  readonly slotAllocations: readonly GpuSlotAllocation[];
  readonly usedPrecision: PrecisionCapabilities;
  readonly parallelismMode: ParallelismMode;
  readonly resolvedOffloadMode: Exclude<OffloadMode, 'auto'>;
  readonly offloadLayersUsed: number;
  readonly gpuWeightsGB: number;
  readonly coldExpertsGB: number;
  readonly activeRoutedShare: number;
  readonly effectiveGpuBwGiBs: number;
  readonly hostToGpuDmaBwGBs: number;
  readonly nvmeExpertSpillGB: number;
  readonly backendPrefillEfficiency: number;
}): {
  prefillTokPerSec: number;
  ttftSeconds: number;
  prefillAttentionFlopsSavedPct: number;
  effectivePrefillTflops: number;
} {
  const {
    topology,
    model,
    engine,
    quantId,
    promptTokens: P,
    batchSize: B,
    usedSlots,
    slotAllocations,
    usedPrecision,
    parallelismMode,
    resolvedOffloadMode,
    offloadLayersUsed,
    gpuWeightsGB,
    coldExpertsGB,
    activeRoutedShare,
    effectiveGpuBwGiBs,
    hostToGpuDmaBwGBs,
    nvmeExpertSpillGB,
    backendPrefillEfficiency,
  } = opts;

  // 1. Exact Linear + Attention FLOPs
  const linearFlops = 2 * model.activeParamsB * 1e9 * P * B;
  let fullCausalAttnFlops =
    2 * model.layers * P * P * model.numHeads * model.headDim * B;

  let actualAttnFlops = fullCausalAttnFlops;

  if (model.kvGlobalLayers !== undefined && model.kvLocalLayers !== undefined) {
    // Explicit global + local SWA layer split (e.g., Gemma 4)
    const gHeadDim = model.globalHeadDim ?? model.headDim;
    const W = model.swaWindow ? Math.min(P, model.swaWindow) : P;
    const localTotalLayers = Math.max(0, model.layers - model.kvGlobalLayers);
    fullCausalAttnFlops =
      2 *
      (model.kvGlobalLayers * gHeadDim + localTotalLayers * model.headDim) *
      P *
      P *
      model.numHeads *
      B;
    const globalFlops = 2 * model.kvGlobalLayers * P * P * model.numHeads * gHeadDim * B;
    const localPairs = P * W - (W * W) / 2;
    const localFlops = 4 * localTotalLayers * localPairs * model.numHeads * model.headDim * B;
    actualAttnFlops = globalFlops + localFlops;
  } else {
    const isHybrid =
      Boolean(model.attentionLayerRatio) &&
      (model.attentionLayerRatio ?? 1) > 0 &&
      (model.attentionLayerRatio ?? 1) < 1;
    const attnLayers = isHybrid
      ? Math.max(1, Math.round(model.layers * (model.attentionLayerRatio as number)))
      : model.layers;
    const recurrentLayers = Math.max(0, model.layers - attnLayers);

    // Recurrent SSM / DeltaNet / Mamba-2 layers scale linearly O(P), NOT O(P^2)
    const recurrentFlops =
      recurrentLayers * 16 * P * model.hiddenDim * model.headDim * B;

    let attnLayerFlops: number;
    if (model.sparseAttnTopK && P > model.sparseAttnTopK) {
      // DeepSeek Sparse Attention / QSA: attends to top-K tokens + compressed Lightning Indexer scan
      const K = model.sparseAttnTopK;
      const pool = model.sparseAttnIndexerPool ?? 4;
      const idxDim = model.sparseAttnIndexerDim ?? 128;
      const idxHeads = model.sparseAttnIndexerHeads ?? 32;
      const sparseMainFlops =
        Math.min(
          2 * P * P * model.numHeads * model.headDim,
          4 * P * K * model.numHeads * model.headDim,
        ) *
        attnLayers *
        B;
      const indexerFlops =
        attnLayers * (P * P / Math.max(1, pool)) * idxHeads * idxDim * B;
      attnLayerFlops = sparseMainFlops + indexerFlops;
    } else if (model.swaLocalRatio && model.swaWindow && model.swaLocalRatio > 0) {
      const localLayers = Math.round(attnLayers * model.swaLocalRatio);
      const globalLayers =
        model.swaLocalRatio >= 0.99 ? 0 : Math.max(1, attnLayers - localLayers);
      const W = Math.min(P, model.swaWindow);
      const localPairs = P * W - (W * W) / 2;
      attnLayerFlops =
        (2 * globalLayers * P * P + 4 * localLayers * localPairs) *
        model.numHeads *
        model.headDim *
        B;
    } else {
      const mlaScale = model.attentionType === 'mla' ? 0.88 : 1.0;
      attnLayerFlops = 2 * attnLayers * P * P * model.numHeads * model.headDim * B * mlaScale;
    }

    actualAttnFlops = attnLayerFlops + recurrentFlops;
  }

  const prefillAttentionFlopsSavedPct =
    fullCausalAttnFlops > 0
      ? Math.max(0, Math.min(99, Math.round(((fullCausalAttnFlops - actualAttnFlops) / fullCausalAttnFlops) * 100)))
      : 0;
  const totalPrefillFlops = linearFlops + actualAttnFlops;

  // 2. Effective CPU Prefill TFLOPS (with SIMD/AMX engine acceleration; KT-Kernel uses AVX-512/AMX INT4 + GPU pipelining)
  const cpuAmxBonus =
    engine.id === 'ktransformers'
      ? topology.cpuSimdClass === 'amx'
        ? 5.0
        : topology.cpuSimdClass === 'avx512'
          ? 3.8
          : 1.5
      : engine.id === 'ik_llamacpp'
        ? topology.cpuSimdClass === 'amx'
          ? 1.45
          : topology.cpuSimdClass === 'avx512'
            ? 1.25
            : 1.0
        : 1.0;
  const cpuPrefillTflops = Math.max(
    0.02,
    (topology.cpuPrefillGflops / 1000) * engine.basePrefillEfficiency * cpuAmxBonus,
  );

  // 3. Effective GPU Prefill TFLOPS (with sparse MoE token-routing scatter/gather utilization scaling)
  const moeFp4Fp8Scale = model.isMoE
    ? (model.numExperts ?? 64) >= 128
      ? 0.42
      : 0.56
    : 1.0;
  const moeFp16Scale = model.isMoE
    ? (model.numExperts ?? 64) >= 128
      ? 0.68
      : 0.80
    : 1.0;

  const isLowBitQuant =
    quantId !== 'fp16' &&
    quantId !== 'fp32' &&
    quantId !== 'q8_0' &&
    quantId !== 'mlx_8bit' &&
    quantId !== 'exl3_6bpw';
  const slotPrefillTflops = (slot: ResolvedGpuSlot): number => {
    const g = slot.gpu;
    let achievableTflops: number;
    if (
      (quantId === 'nvfp4' || quantId === 'mxfp4') &&
      g.fp4Tops &&
      ((quantId === 'nvfp4' && usedPrecision.supportsNvfp4) ||
        (quantId === 'mxfp4' && usedPrecision.supportsMxfp4))
    ) {
      achievableTflops = g.fp4Tops * 0.45 * moeFp4Fp8Scale;
    } else if (quantId === 'fp8' && g.fp8Tflops && usedPrecision.supportsFp8) {
      achievableTflops = g.fp8Tflops * 0.52 * moeFp4Fp8Scale;
    } else if (isLowBitQuant && g.fp8Tflops && usedPrecision.supportsFp8) {
      // Modern Blackwell/Hopper/Ada/RDNA4 MMQ/INT4 dequant kernels feed FP8/INT8 Tensor Cores during prefill
      achievableTflops = Math.max(g.fp16Tflops * 0.56, g.fp8Tflops * 0.40) * moeFp16Scale;
    } else if (g.arch === 'apple_m5') {
      // Apple M5 Metal 4 TensorOps accelerate low-bit quantized prefill
      achievableTflops = g.fp16Tflops * 0.72 * moeFp16Scale;
    } else {
      achievableTflops = g.fp16Tflops * 0.56 * moeFp16Scale;
    }
    return Math.max(
      1,
      (achievableTflops * engine.basePrefillEfficiency * backendPrefillEfficiency) /
        topology.osSpec.kernelOverheadMultiplier,
    );
  };

  let gpuPrefillTflops = 0;
  if (usedSlots.length === 1) {
    gpuPrefillTflops = slotPrefillTflops(usedSlots[0]);
  } else if (usedSlots.length > 1) {
    if (parallelismMode === 'tensor_parallel') {
      const tpScale = topology.hasNvlinkFabric ? 0.88 : 0.78;
      gpuPrefillTflops =
        usedSlots.reduce((acc, s) => acc + slotPrefillTflops(s), 0) * tpScale;
    } else {
      // Pipeline split: weighted harmonic mean of per-GPU TFLOPS by allocated layer share
      const allocMap = new Map(slotAllocations.map((a) => [a.slotIndex, a.weightShare]));
      let invTflops = 0;
      let totalW = 0;
      for (const s of usedSlots) {
        const w = allocMap.get(s.slotIndex) ?? 1 / usedSlots.length;
        invTflops += w / slotPrefillTflops(s);
        totalW += w;
      }
      gpuPrefillTflops = invTflops > 0 ? totalW / invTflops : slotPrefillTflops(usedSlots[0]);
    }
  }

  // 4. Split compute between GPU and CPU depending on offload mode
  let prefillComputeSec = 0;
  let prefillMemoryFloorSec = 0;
  let prefillDmaSec = 0;
  let effectivePrefillTflops = gpuPrefillTflops;

  if (resolvedOffloadMode === 'cpu_only' || usedSlots.length === 0) {
    effectivePrefillTflops = cpuPrefillTflops;
    prefillComputeSec = totalPrefillFlops / (cpuPrefillTflops * 1e12);
    const cpuBwGiBs = Math.max(
      2,
      topology.effectiveHostRamBwGBs * GB_TO_GIB * BASE_CPU_STREAM_EFFICIENCY,
    );
    prefillMemoryFloorSec = gpuWeightsGB / cpuBwGiBs;
  } else if (resolvedOffloadMode === 'layer_offload' && offloadLayersUsed > 0) {
    const cpuFrac = clamp(offloadLayersUsed / Math.max(1, model.layers), 0, 1);
    const gpuFrac = 1 - cpuFrac;
    const gpuTime = (totalPrefillFlops * gpuFrac) / (gpuPrefillTflops * 1e12);
    const cpuTime = (totalPrefillFlops * cpuFrac) / (cpuPrefillTflops * 1e12);
    prefillComputeSec = gpuTime + cpuTime;
    effectivePrefillTflops = totalPrefillFlops / Math.max(1e-6, prefillComputeSec) / 1e12;
    const actXferGB = (P * B * model.hiddenDim * 2 * 2) / GIB;
    prefillDmaSec = actXferGB / Math.max(0.5, hostToGpuDmaBwGBs * GB_TO_GIB);
    const cpuOffloadReadGB = coldExpertsGB;
    const ramOffloadReadGB = Math.max(0, cpuOffloadReadGB - nvmeExpertSpillGB);
    const ssdOffloadReadGB = Math.min(cpuOffloadReadGB, nvmeExpertSpillGB);
    prefillMemoryFloorSec =
      gpuWeightsGB / Math.max(1, effectiveGpuBwGiBs) +
      ramOffloadReadGB / Math.max(2, topology.effectiveHostRamBwGBs * GB_TO_GIB * 0.72) +
      ssdOffloadReadGB / Math.max(0.2, topology.storageSpec.spillReadBwGBs * GB_TO_GIB);
  } else if (
    (resolvedOffloadMode === 'moe_cache' || resolvedOffloadMode === 'moe_cpu_offload') &&
    coldExpertsGB > 0.05
  ) {
    // Non-expert attention + hot experts execute on GPU; cold experts execute on CPU (KTransformers/n-cpu-moe) or stream via DMA (Strata/Basalt/ClassLRU)
    const coldExpertShareOfLinear =
      model.isMoE && activeRoutedShare > 0
        ? activeRoutedShare * (coldExpertsGB / Math.max(0.05, coldExpertsGB + Math.max(0, gpuWeightsGB)))
        : 0;
    const gpuFlops = actualAttnFlops + linearFlops * (1 - coldExpertShareOfLinear);
    const coldLinearFlops = linearFlops * coldExpertShareOfLinear;

    const gpuComputeTime = gpuFlops / (gpuPrefillTflops * 1e12);
    if (resolvedOffloadMode === 'moe_cpu_offload') {
      // CPU computes cold routed experts directly in Host RAM (AMX / AVX-512 shines here!)
      const cpuComputeTime = coldLinearFlops / (cpuPrefillTflops * 1e12);
      const ramColdExpertsGB = Math.max(0, coldExpertsGB - nvmeExpertSpillGB);
      const ssdColdExpertsGB = Math.min(coldExpertsGB, nvmeExpertSpillGB);
      const cpuWeightScanSec =
        ramColdExpertsGB / Math.max(2, topology.effectiveHostRamBwGBs * GB_TO_GIB * 0.75) +
        ssdColdExpertsGB / Math.max(0.2, topology.storageSpec.spillReadBwGBs * GB_TO_GIB);
      const actXferGB = (P * B * model.hiddenDim * 2 * model.layers * 0.25) / GIB;
      prefillDmaSec = actXferGB / Math.max(0.5, hostToGpuDmaBwGBs * GB_TO_GIB);
      prefillComputeSec = gpuComputeTime + Math.max(cpuComputeTime, cpuWeightScanSec * 0.6);
    } else {
      // Dynamic MoE cache: during prefill of P tokens, cold experts stream over DMA or hybrid CPU+DMA
      const coldCoverage = 1 - Math.exp(-P / 256);
      const streamedColdGB = coldExpertsGB * coldCoverage;
      const ramColdGB = Math.max(0, streamedColdGB - nvmeExpertSpillGB * coldCoverage);
      const ssdColdGB = Math.min(streamedColdGB, nvmeExpertSpillGB * coldCoverage);
      const dmaTransferSec =
        ramColdGB / Math.max(0.5, hostToGpuDmaBwGBs * GB_TO_GIB) +
        ssdColdGB / Math.max(0.2, topology.storageSpec.spillReadBwGBs * GB_TO_GIB);
      const coldCpuAltSec = coldLinearFlops / (cpuPrefillTflops * 1e12);
      const isServerCpuPrefill = topology.effectiveHostRamBwGBs >= 100 && !usedSlots.some((s) => s.isExternalEgpu);
      const cpuRamScanSec =
        ramColdGB / Math.max(2, topology.effectiveHostRamBwGBs * GB_TO_GIB * 0.85) +
        ssdColdGB / Math.max(0.2, topology.storageSpec.spillReadBwGBs * GB_TO_GIB);
      // Basalt/Strata overlap GPU hot prefill with PCIe DMA or direct multi-channel server CPU cold execution
      const coldPrefillSec = isServerCpuPrefill
        ? Math.min(dmaTransferSec, Math.max(coldCpuAltSec * 0.78, cpuRamScanSec * 0.80))
        : Math.min(dmaTransferSec, Math.max(dmaTransferSec * 0.65, coldCpuAltSec * 0.85));
      prefillDmaSec = coldPrefillSec;
      prefillComputeSec = gpuComputeTime;
    }
    prefillMemoryFloorSec = gpuWeightsGB / Math.max(1, effectiveGpuBwGiBs);
    effectivePrefillTflops =
      totalPrefillFlops / Math.max(1e-6, prefillComputeSec + prefillDmaSec) / 1e12;
  } else {
    // Pure VRAM prefill
    prefillComputeSec = totalPrefillFlops / Math.max(1e9, gpuPrefillTflops * 1e12);
    prefillMemoryFloorSec = gpuWeightsGB / Math.max(1, effectiveGpuBwGiBs);
    // Input prompt token activation transfer over host link (tiny even on TB4!)
    const promptInputGB = (P * B * model.hiddenDim * 2) / GIB;
    prefillDmaSec = promptInputGB / Math.max(0.5, hostToGpuDmaBwGBs * GB_TO_GIB);
  }

  const prefillOverheadSec =
    (model.layers * 0.08 + (usedSlots.length > 1 ? (usedSlots.length - 1) * 0.45 : 0)) / 1000;
  // Combine compute roofline and weight-read floor smoothly
  const corePrefillSec =
    Math.max(prefillComputeSec, prefillMemoryFloorSec) +
    Math.min(prefillComputeSec, prefillMemoryFloorSec) * 0.18;
  const ttftSeconds = round3(
    Math.max(0.005, corePrefillSec + prefillDmaSec + prefillOverheadSec),
  );
  const prefillTokPerSec = round1((P * B) / Math.max(0.001, ttftSeconds));

  return {
    prefillTokPerSec,
    ttftSeconds,
    prefillAttentionFlopsSavedPct,
    effectivePrefillTflops: round1(effectivePrefillTflops),
  };
}

// ─── Exact Runnable CLI Command Generator (All 11 Engines) ────────────────────

export function buildRigCliCommand(opts: {
  readonly topology: ResolvedRigTopology;
  readonly model: ModelPreset;
  readonly engine: InferenceEngineSpec;
  readonly config: RigRunConfig;
  readonly resolvedOffloadMode: Exclude<OffloadMode, 'auto'>;
  readonly parallelismMode: ParallelismMode;
  readonly usedSlotIndices: readonly number[];
  readonly excludedSlotIndices: readonly number[];
  readonly slotAllocations: readonly GpuSlotAllocation[];
  readonly tensorSplitArg: string | null;
  readonly fixedLayerPlan?: boolean;
  readonly singleLlama?: SingleLlamaPlan | null;
  readonly offloadLayersUsed: number;
  readonly moeOffloadLayersUsed: number;
  readonly offloadedTableGB: number;
  readonly ssdOffloadedTableGB: number;
  readonly sparseTableGB: number;
  readonly hotExpertCacheGB: number;
  readonly hotExpertFraction: number;
  readonly expertCacheHitRate: number;
  readonly requiredHostRamGB: number;
  readonly nvmeTableGB: number;
  readonly nvmeExpertSpillGB: number;
  readonly vramReserveGB: number;
  readonly speculative: SpeculativeResult;
  readonly status: FitStatus;
}): { label: string; command: string } {
  const {
    topology,
    model,
    engine,
    config,
    resolvedOffloadMode,
    parallelismMode,
    usedSlotIndices,
    excludedSlotIndices,
    slotAllocations,
    tensorSplitArg,
    offloadLayersUsed,
    moeOffloadLayersUsed,
    offloadedTableGB,
    ssdOffloadedTableGB,
    sparseTableGB,
    hotExpertCacheGB,
    hotExpertFraction,
    expertCacheHitRate,
    requiredHostRamGB,
    nvmeTableGB,
    nvmeExpertSpillGB,
    vramReserveGB,
    speculative,
    status,
  } = opts;

  const repo = model.hfRepoId ?? `org/${model.id}`;
  const ollamaTag = model.ollamaTag ?? model.id;
  const batchSize = Math.max(1, config.batchSize ?? 1);
  const gpuMemUtil = clamp(config.gpuMemUtil ?? 0.9, 0.7, 0.98);
  const usedCount = Math.max(1, usedSlotIndices.length);

  // Fast-subset device isolation prefix using VENDOR-LOCAL device indices:
  // CUDA_VISIBLE_DEVICES enumerates only NVIDIA GPUs (0..N_nvidia-1); ROCR_VISIBLE_DEVICES enumerates only AMD GPUs.
  const usedGpuSlots = topology.activeGpuSlots.filter((s) =>
    usedSlotIndices.includes(s.slotIndex),
  );
  const usedVendors = [...new Set(usedGpuSlots.map((s) => s.gpu.vendor))];
  const isAllNvidiaUsed = usedGpuSlots.length > 0 && usedVendors.length === 1 && usedVendors[0] === 'nvidia';
  const isAllAmdUsed = usedGpuSlots.length > 0 && usedVendors.length === 1 && usedVendors[0] === 'amd';

  const nvidiaSlots = topology.activeGpuSlots.filter((s) => s.gpu.vendor === 'nvidia');
  const amdSlots = topology.activeGpuSlots.filter((s) => s.gpu.vendor === 'amd');
  const usedNvidiaLocalIndices = usedGpuSlots
    .map((s) => nvidiaSlots.findIndex((n) => n.slotIndex === s.slotIndex))
    .filter((i) => i >= 0);
  const usedAmdLocalIndices = usedGpuSlots
    .map((s) => amdSlots.findIndex((a) => a.slotIndex === s.slotIndex))
    .filter((i) => i >= 0);

  const vulkan = engine.id === 'llamacpp' && topology.backendMode === 'vulkan' && usedGpuSlots.length > 0;
  const visibleDevicesPrefix =
    engine.id === 'llamacpp' && topology.backendMode === 'sycl' && topology.rig.llamaBackend === 'sycl_legacy' &&
        !(validArcBuild(topology.rig.arcBuild) && topology.rig.arcBuild < ARC_DPAS_BUILD)
      ? topology.rig.osEnv === 'windows_wddm' ? '$env:GGML_SYCL_FA_DPAS="0"\n' : 'GGML_SYCL_FA_DPAS=0 '
      : !vulkan && excludedSlotIndices.length > 0 && usedSlotIndices.length > 0
      ? isAllNvidiaUsed && usedNvidiaLocalIndices.length > 0
        ? `CUDA_VISIBLE_DEVICES=${usedNvidiaLocalIndices.join(',')} `
        : isAllAmdUsed && usedAmdLocalIndices.length > 0
          ? `ROCR_VISIBLE_DEVICES=${usedAmdLocalIndices.join(',')} `
          : ''
      : '';

  const kvLlamaFlag = llamaCacheFlags(
    config.kvPrecisionId, Boolean(opts.singleLlama || opts.fixedLayerPlan),
  );
  const quantTag = config.quantId.toUpperCase();
  const numaFlag =
    topology.sockets > 1 && topology.numaMode === 'numa_aware'
      ? ' --numa distribute'
      : '';
  const otFlag =
    offloadedTableGB > 0 && !topology.isUnifiedRig && !topology.isCpuOnlyRig
      ? ` ${formatLlamaCppOtFlag(model.sparseTableCliPattern)}`
      : '';
  const fastSubsetComment =
    excludedSlotIndices.length > 0
      ? `# Fast-subset mode: pinned to GPU ${usedSlotIndices.join(',')} in original slot order\n`
      : '';

  // 1. Basalt (Blackwell Strata-derived C++ engine)
  if (engine.id === 'basalt') {
    if (isQwenBasalt(model, engine.id)) {
      const pack = basaltPack(model, engine.id, config.quantId)?.basalt;
      if (!pack) return unavailableCommand('Choose a verified Qwen4 Basalt pack for a launch command.');
      return qwenBasaltLaunch({
        pack, config, speculative, batchSize,
        devices: usedNvidiaLocalIndices,
        tensor: parallelismMode === 'tensor_parallel',
        direct: nvmeTableGB > 0,
        stream: !topology.isUnifiedRig && Boolean(config.kvStreaming),
      });
    }
    const kvFlag = config.kvPrecisionId !== 'fp16' ? ` --kv ${config.kvPrecisionId}` : '';
    const quantFlag = ` --quant ${config.quantId}`;
    const pleFlag =
      sparseTableGB > 0
        ? nvmeTableGB > 0.1
          ? ' --ple-io ssd'
          : ' --ple-io ram'
        : '';
    const moeFlag = resolvedOffloadMode === 'moe_cache' ? ' --expert-cache auto' : '';
    const kvStreamFlag =
      !topology.isUnifiedRig && config.kvStreaming && config.contextLength > STRATA_KV_RESIDENT_TOKENS
        ? ` --kv-streaming on --kv-resident ${STRATA_KV_RESIDENT_TOKENS}`
        : '';
    const specFlag =
      speculative.effectiveMode === 'dflash'
        ? ` --dflash2 --spec ${speculative.draftTokens}`
        : speculative.effectiveMode === 'mtp'
          ? ` --mtp --spec ${speculative.draftTokens}`
          : '';
    const tpFlag =
      parallelismMode === 'tensor_parallel' && usedCount > 1 ? ` --tp ${usedCount}` : '';
    const batchFlag = batchSize > 1 ? ` --max-batch-size ${batchSize}` : '';
    const reserveMib = Math.round(vramReserveGB * 1024);
    const header =
      resolvedOffloadMode === 'moe_cache'
        ? `# Basalt 3-tier MoE engine (${round1(hotExpertCacheGB)} GB VRAM hot cache, ${Math.round(expertCacheHitRate * 100)}% hit, ${round1(requiredHostRamGB)} GB RAM)\n`
        : '';
    return {
      label: 'Basalt Serve Command (Blackwell)',
      command: `${fastSubsetComment}${header}${visibleDevicesPrefix}basalt serve --model ${repo}${quantFlag} --max-context ${config.contextLength}${kvFlag}${pleFlag}${moeFlag}${kvStreamFlag}${specFlag}${tpFlag}${batchFlag} --vram-reserve-mib ${reserveMib}`,
    };
  }

  // 2. Strata (MoE)
  if (engine.id === 'strata') {
    const strataKvMap: Record<KvPrecisionId, string> = {
      fp16: 'f16',
      fp8: 'int8',
      q8: 'int8',
      q4: 'q4_0',
    };
    const kvFlag =
      config.kvPrecisionId !== 'fp16' ? ` --kv ${strataKvMap[config.kvPrecisionId]}` : '';
    const kvStreamFlag =
      !topology.isUnifiedRig && config.kvStreaming && config.contextLength > STRATA_KV_RESIDENT_TOKENS
        ? ` --kv-streaming on --kv-resident ${STRATA_KV_RESIDENT_TOKENS}`
        : '';
    const specFlag =
      speculative.effectiveMode === 'dflash'
        ? ` --dflash2 --spec ${speculative.draftTokens}`
        : speculative.effectiveMode === 'mtp'
          ? ` --mtp --spec ${speculative.draftTokens}`
          : '';
    const reserveMib = Math.round(vramReserveGB * 1024);
    const header =
      status === 'oom'
        ? `# OOM: pinned backbone + KV exceeds usable VRAM\n`
        : resolvedOffloadMode === 'moe_cache'
          ? `# Strata MoE streaming (${round1(hotExpertCacheGB)} GB hot cache, ${Math.round(expertCacheHitRate * 100)}% hit, ${round1(requiredHostRamGB)} GB RAM)\n`
          : '';
    return {
      label: 'Strata MoE Streaming Command',
      command: `${fastSubsetComment}${header}${visibleDevicesPrefix}strata launch --model ${repo} --max-context ${config.contextLength} --expert-cache auto --vram-reserve-mib ${reserveMib}${kvFlag}${kvStreamFlag}${specFlag}`,
    };
  }

  // 3. MLX (Apple Silicon)
  if (engine.id === 'mlx') {
    const shortSlug = repo.split('/').pop() ?? model.id;
    const mlxSuffix =
      config.quantId === 'mlx_8bit'
        ? '-8bit'
        : config.quantId === 'mlx_6bit'
          ? '-6bit'
          : config.quantId === 'mlx_4bit'
            ? '-4bit'
            : config.quantId === 'mxfp4'
              ? '-mxfp4'
              : '';
    const mlxRepo = repo.startsWith('mlx-community/')
      ? repo
      : `mlx-community/${shortSlug}${mlxSuffix}`;
    const kvBitsFlag =
      config.kvPrecisionId === 'q4'
        ? ' --kv-bits 4'
        : config.kvPrecisionId === 'q8' || config.kvPrecisionId === 'fp8'
          ? ' --kv-bits 8'
          : '';
    const specFlag =
      speculative.effectiveMode === 'mtp'
        ? ` --draft-model auto --num-draft-tokens ${speculative.draftTokens}`
        : '';
    const wiredNote = topology.rig.unifiedOverride
      ? '# Check available Metal memory on each host. The raised share is an estimate.\n'
      : '';
    const launcher =
      usedCount > 1
        ? `mlx.launch --hostfile hosts.json -- mlx_lm.server`
        : 'mlx_lm.server';
    return {
      label: 'MLX Server Command (macOS)',
      command: `${wiredNote}${launcher} --model ${mlxRepo} --max-tokens ${config.contextLength}${kvBitsFlag}${specFlag}`,
    };
  }

  // 4. ExLlamaV3 (TabbyAPI)
  if (engine.id === 'exllamav3') {
    const cacheMode =
      config.kvPrecisionId === 'q4'
        ? 'Q4'
        : config.kvPrecisionId === 'q8' || config.kvPrecisionId === 'fp8'
          ? 'Q8'
          : 'FP16';
    const gpuSplitFlag =
      usedCount > 1
        ? parallelismMode === 'tensor_parallel'
          ? ' --tensor-parallel'
          : ` --gpu-split ${slotAllocations
              .filter((a) => a.isUsed)
              .map((a) => round1(a.allocatedGB))
              .join(',')}`
        : '';
    const moeFlag = resolvedOffloadMode === 'moe_cache' ? ' --moe-cache' : '';
    return {
      label: 'ExLlamaV3 (TabbyAPI) Command',
      command: `${fastSubsetComment}${visibleDevicesPrefix}tabbyapi --model-dir ./models/${model.id}-${config.quantId} --max-seq-len ${config.contextLength} --cache-mode ${cacheMode}${gpuSplitFlag}${moeFlag}`,
    };
  }

  // 5. KTransformers
  if (engine.id === 'ktransformers') {
    const simdRule =
      topology.cpuSimdClass === 'amx'
        ? 'AMX-optimized BF16/INT8 kernels'
        : 'AVX-512 repacked kernels';
    const numaPrefix =
      topology.sockets > 1 && topology.numaMode === 'numa_aware'
        ? 'numactl --interleave=all '
        : '';
    const mtpFlag =
      speculative.effectiveMode === 'mtp' ? ' --speculative_method mtp' : '';
    const cpuThreads = topology.sockets * (topology.cpuFamily.id === 'amd_epyc_server' ? 64 : 48);
    return {
      label: 'KTransformers Hybrid MoE Command',
      command: `${fastSubsetComment}# KTransformers hybrid CPU+GPU MoE (${simdRule}, ${topology.sockets}S ${topology.numaMode})\n${visibleDevicesPrefix}${numaPrefix}ktransformers --model_path ${repo} --gguf_path ./gguf/${model.id} --cpu_infer ${cpuThreads} --max_new_tokens ${config.contextLength}${mtpFlag}`,
    };
  }

  // 6. vLLM
  if (engine.id === 'vllm') {
    const qFlag =
      config.quantId === 'fp8'
        ? ' --quantization fp8'
        : config.quantId === 'gptq'
          ? ' --quantization gptq'
          : config.quantId === 'awq'
            ? ' --quantization awq'
            : config.quantId === 'nvfp4' || config.quantId === 'mxfp4'
              ? ' --quantization fp4'
              : '';
    const kvFlag = config.kvPrecisionId !== 'fp16' ? ' --kv-cache-dtype fp8' : '';
    const prefixFlag = (config.prefixCacheShare ?? 0) > 0 ? ' --enable-prefix-caching' : '';
    const parallelFlag =
      parallelismMode === 'tensor_parallel'
        ? ` --tensor-parallel-size ${usedCount}`
        : usedCount > 1
          ? ` --pipeline-parallel-size ${usedCount}`
          : ' --tensor-parallel-size 1';
    const specFlag =
      speculative.effectiveMode === 'mtp'
        ? ` --speculative-config '{"method":"mtp","num_speculative_tokens":${speculative.draftTokens}}'`
        : speculative.effectiveMode === 'dflash'
          ? ` --speculative-config '{"method":"dflash","num_speculative_tokens":${speculative.draftTokens}}'`
          : '';
    return {
      label: 'vLLM Serve Command',
      command: `${fastSubsetComment}${visibleDevicesPrefix}vllm serve ${repo}${parallelFlag} --max-model-len ${config.contextLength} --gpu-memory-utilization ${runtimeFractionFlag(gpuMemUtil)}${qFlag}${kvFlag}${prefixFlag}${specFlag}`,
    };
  }

  // 7. SGLang
  if (engine.id === 'sglang') {
    const qFlag =
      config.quantId === 'fp8'
        ? ' --quantization fp8'
        : config.quantId === 'gptq'
          ? ' --quantization gptq'
          : config.quantId === 'awq'
            ? ' --quantization awq'
            : config.quantId === 'nvfp4' || config.quantId === 'mxfp4'
              ? ' --quantization fp4'
              : '';
    const kvFlag = config.kvPrecisionId !== 'fp16' ? ' --kv-cache-dtype fp8_e5m2' : '';
    const parallelFlag =
      parallelismMode === 'tensor_parallel'
        ? ` --tp ${usedCount}`
        : usedCount > 1
          ? ` --pp-size ${usedCount}`
          : ' --tp 1';
    const specFlag =
      speculative.effectiveMode === 'mtp'
        ? ` --speculative-algorithm NEXTN --speculative-num-steps ${speculative.draftTokens}`
        : speculative.effectiveMode === 'dflash'
          ? ` --speculative-algorithm DFLASH --speculative-num-steps ${speculative.draftTokens}`
          : '';
    return {
      label: 'SGLang Launch Command',
      command: `${fastSubsetComment}${visibleDevicesPrefix}python3 -m sglang.launch_server --model-path ${repo}${parallelFlag} --context-length ${config.contextLength} --mem-fraction-static ${runtimeFractionFlag(gpuMemUtil)}${qFlag}${kvFlag}${specFlag}`,
    };
  }

  // 8. TensorRT-LLM
  if (engine.id === 'trtllm') {
    const specFlag =
      speculative.effectiveMode === 'mtp' ? ' --speculative_decoding_mode mtp' : '';
    return {
      label: 'TensorRT-LLM Serve Command',
      command: `${fastSubsetComment}${visibleDevicesPrefix}trtllm-serve ${repo} --tp_size ${usedCount} --max_seq_len ${config.contextLength} --kv_cache_free_gpu_memory_fraction ${runtimeFractionFlag(gpuMemUtil)}${specFlag}`,
    };
  }

  // 9. Ollama
  if (engine.id === 'ollama') {
    const cpuEnv = resolvedOffloadMode === 'cpu_only' ? 'OLLAMA_NUM_GPU=0 ' : '';
    const kvEnv =
      config.kvPrecisionId === 'q4'
        ? 'OLLAMA_KV_CACHE_TYPE=q4_0 '
        : config.kvPrecisionId === 'q8' || config.kvPrecisionId === 'fp8'
          ? 'OLLAMA_KV_CACHE_TYPE=q8_0 '
          : '';
    return {
      label: 'Ollama Run Command',
      command: `${fastSubsetComment}${visibleDevicesPrefix}${cpuEnv}${kvEnv}OLLAMA_NUM_CTX=${config.contextLength} ollama run ${ollamaTag}`,
    };
  }

  // 10. ik_llama.cpp
  if (engine.id === 'ik_llamacpp') {
    const splitFlag = tensorSplitArg ? ` --tensor-split ${tensorSplitArg}` : '';
    // Once CUDA_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES exposes a single GPU, its logical index inside the process is 0
    const mainGpuIndex = visibleDevicesPrefix ? 0 : usedSlotIndices[0];
    const mainGpuFlag =
      excludedSlotIndices.length > 0 && usedSlotIndices.length === 1
        ? ` --main-gpu ${mainGpuIndex}`
        : '';
    const nglVal =
      resolvedOffloadMode === 'cpu_only'
        ? '0'
        : offloadLayersUsed > 0
          ? String(Math.max(0, model.layers - offloadLayersUsed))
          : '999';
    const ikOtFlag =
      resolvedOffloadMode === 'moe_cpu_offload' && moeOffloadLayersUsed > 0
        ? ` -ot ".ffn_.*_exps.=CPU"`
        : otFlag;
    const specFlag =
      speculative.effectiveMode === 'mtp' ? ` --draft-max ${speculative.draftTokens}` : '';
    return {
      label: 'ik_llama.cpp Hybrid Command',
      command: `${fastSubsetComment}${visibleDevicesPrefix}llama-server -hf ${repo}:${quantTag} -ngl ${nglVal} -rtr${ikOtFlag}${splitFlag}${mainGpuFlag}${numaFlag} -c ${config.contextLength}${kvLlamaFlag} -fa${specFlag}`,
    };
  }

  // 11. llama.cpp (default universal engine)
  const slots = engine.id === 'llamacpp' ? batchSize : 1;
  const launch = llamaFrontend(config.contextLength, slots, Boolean(opts.singleLlama || opts.fixedLayerPlan));
  const cudaCount = !vulkan && isAllNvidiaUsed && usedGpuSlots.every(s => s.gpu.id !== 'custom') ? usedCount : 0;
  const splitFlag = opts.singleLlama ? fixedLlamaFlags(opts.singleLlama.gpuLayers, undefined, cudaCount, slots)
    : opts.fixedLayerPlan ? fixedLlamaFlags(model.layers - offloadLayersUsed, usedCount > 1 ? tensorSplitArg ?? undefined : undefined, cudaCount, slots)
    : tensorSplitArg ? ` --tensor-split ${tensorSplitArg}` : '';
  const mainGpuIndex = visibleDevicesPrefix ? 0 : usedSlotIndices[0];
  const mainGpuFlag =
    !vulkan && !((opts.singleLlama || opts.fixedLayerPlan) && cudaCount === 1) &&
    excludedSlotIndices.length > 0 && usedSlotIndices.length === 1
      ? ` --main-gpu ${mainGpuIndex}`
      : '';
  const { note, target, flags: specFlag } = opts.singleLlama || opts.fixedLayerPlan || model.gguf
    ? fixedLlamaModel(model.id, quantTag, model.gguf?.filename, model.gguf?.shardCount)
    : llamaModelArgs(model.id, repo, quantTag, speculative);
  const deviceFlag = vulkan ? ' --device ' + usedSlotIndices.map(i => 'Vulkan' + i).join(',') : '';
  const vulkanNote = vulkan
    ? '# Vulkan build required. Verify the GPU order with llama-server --list-devices.\n'
    : usedVendors.length > 1
      ? `# Mixed-vendor Vulkan build (GGML_VULKAN=1) spanning ${usedVendors.join(' + ')}\n`
      : '';

  if (resolvedOffloadMode === 'cpu_only') {
    const dioFlag = ssdOffloadedTableGB > 0 ? ' --load-mode dio --lazy-mode on' : '';
    const cpuFlags = splitFlag || ` ${llamaExecutionFlag(0)} -t $(nproc)`;
    return {
      label: slots > 1 ? 'llama.cpp CPU Server' : 'llama.cpp CPU-Only Command',
      command: `${note}${launch.program} ${target} -ngl 0${cpuFlags}${numaFlag}${dioFlag} ${launch.context}${kvLlamaFlag} -fa on${specFlag}`,
    };
  }

  if (resolvedOffloadMode === 'moe_cache') {
    const rawMib = Math.round(hotExpertCacheGB * 1024);
    const alignedMib = Math.max(64, Math.floor(rawMib / 64) * 64);
    const cpuShare =
      topology.totalUsableVramGB <= 12.5 || hotExpertFraction < 0.15
        ? '0.90'
        : topology.totalUsableVramGB <= 18
          ? '0.50'
          : '0.25';
    const spillNote =
      nvmeExpertSpillGB > 0.1
        ? `# WARNING: ${round1(nvmeExpertSpillGB)} GB experts spill to ${topology.storageSpec.shortLabel}\n`
        : '';
    return {
      label: 'llama.cpp ClassLRU MoE Cache Command',
      command: `${note}${fastSubsetComment}${vulkanNote}${spillNote}${visibleDevicesPrefix}llama-server ${target}${deviceFlag} -ngl 999 -cmoe${slots === 1 ? ' --fit off -np 1' : ''} --moe-cache-mib ${alignedMib} --moe-cache-cpu-share ${cpuShare} --load-mode mmap --lazy-mode on${otFlag}${splitFlag}${mainGpuFlag}${numaFlag} ${launch.context}${kvLlamaFlag} -fa on${specFlag}`,
    };
  }

  const gpuLayers = Math.max(0, model.layers - offloadLayersUsed);
  const nglFlag = opts.singleLlama?.gpuLayerFlag ?? (opts.fixedLayerPlan
    ? llamaGpuLayerFlag(model.layers, offloadLayersUsed)
    : offloadLayersUsed === 0 ? '999' : String(gpuLayers));
  const moeFlag =
    resolvedOffloadMode === 'moe_cpu_offload' && moeOffloadLayersUsed > 0
      ? topology.rig.cpuExpertLayers === 'gate'
        ? ' -ot "ffn_gate_exps[.]=CPU"'
        : moeOffloadLayersUsed >= model.layers
        ? ' --cpu-moe'
        : ` --n-cpu-moe ${moeOffloadLayersUsed}`
      : '';
  const dioFlags =
    topology.isUnifiedRig && ssdOffloadedTableGB > 0
      ? ` --load-mode dio --lazy-mode on ${formatLlamaCppOtFlag(model.sparseTableCliPattern)}`
      : '';
  const unifiedRpcFlag =
    topology.isUnifiedRig && usedCount > 1
      ? ` --rpc ${Array.from({ length: usedCount - 1 }, (_, i) => `node${i + 2}:50052`).join(',')}`
      : '';

  return {
    label:
      topology.isUnifiedRig && usedCount > 1
        ? `llama.cpp RPC Cluster Command (${usedCount} Nodes)`
        : slots > 1 ? 'llama.cpp Server' : 'llama.cpp Command',
    command: `${note}${fastSubsetComment}${vulkanNote}${visibleDevicesPrefix}${launch.program} ${target}${deviceFlag} -ngl ${nglFlag}${moeFlag}${otFlag}${dioFlags}${unifiedRpcFlag}${unifiedRpcFlag ? '' : splitFlag}${mainGpuFlag}${numaFlag} ${launch.context}${kvLlamaFlag} -fa on${specFlag}`,
  };
}

// ─── 2. simulateRigRun ────────────────────────────────────────────────────────

interface DecodeStepEval {
  readonly tokPerSecStream: number;
  readonly batchedTokPerSec: number;
  readonly latencyWaterfall: LatencyWaterfall;
  readonly singleStepUniqueExperts: number;
  readonly verifyStepUniqueExperts: number;
  readonly effectiveVerifyHitRate: number;
  readonly missAmplificationRatio: number;
  readonly expectedAcceptedTokens: number;
  readonly acceptanceRate: number;
  readonly isTightCacheDegraded: boolean;
}

function evaluateDecodeStep(opts: {
  readonly topology: ResolvedRigTopology;
  readonly model: ModelPreset;
  readonly engine: InferenceEngineSpec;
  readonly quantId: LabQuantId;
  readonly buckets: WeightBuckets;
  readonly kvCacheGB: number;
  readonly kvPrecisionId: KvPrecisionId;
  readonly moeOffloadLayersUsed: number;
  readonly hostLayerKvShare: number;
  readonly ramStreamedKvGB: number;
  readonly contextLength: number;
  readonly batchSize: number;
  readonly resolvedOffloadMode: Exclude<OffloadMode, 'auto'>;
  readonly parallelismMode: ParallelismMode;
  readonly usedSlots: readonly ResolvedGpuSlot[];
  readonly slotAllocations: readonly GpuSlotAllocation[];
  readonly effectiveGpuBwGiBs: number;
  readonly hostToGpuDmaBwGBs: number;
  readonly primaryHostDmaBwGBs?: number;
  readonly interGpuPeerBwGBs: number;
  readonly interGpuHopLatencyMs: number;
  readonly isNvlinkPeer: boolean;
  readonly offloadLayersUsed: number;
  readonly hotExpertCacheGB: number;
  readonly coldExpertsGB: number;
  readonly hotExpertFraction: number;
  readonly baseHitRate: number;
  readonly usableVramPoolGB: number;
  readonly nvmeExpertSpillGB: number;
  readonly offloadedTableGB: number;
  readonly ssdOffloadedTableGB: number;
  readonly nvmeTableGB: number;
  readonly speculativeMode: SpeculativeMode;
  readonly speculativeWorkload: SpeculativeWorkload;
  readonly draftTokens: number;
  readonly mtpHeadVramGB: number;
  readonly usedPrecision: PrecisionCapabilities;
}): DecodeStepEval {
  const {
    topology,
    model,
    engine,
    quantId,
    buckets,
    kvCacheGB,
    ramStreamedKvGB,
    contextLength,
    batchSize: B,
    resolvedOffloadMode,
    parallelismMode,
    usedSlots,
    slotAllocations,
    effectiveGpuBwGiBs,
    hostToGpuDmaBwGBs,
    primaryHostDmaBwGBs,
    interGpuPeerBwGBs,
    interGpuHopLatencyMs,
    isNvlinkPeer,
    offloadLayersUsed,
    hotExpertCacheGB,
    coldExpertsGB,
    hotExpertFraction,
    baseHitRate,
    usableVramPoolGB,
    nvmeExpertSpillGB,
    offloadedTableGB,
    ssdOffloadedTableGB,
    nvmeTableGB,
    speculativeMode,
    speculativeWorkload,
    draftTokens,
    mtpHeadVramGB,
    usedPrecision,
  } = opts;

  const isSpecActive = speculativeMode !== 'off' && draftTokens > 0;
  const isDflash2 = speculativeMode === 'dflash' && engine.speculative.supportsDflash2;
  const alpha = getSpeculativeAcceptanceRate(speculativeMode, speculativeWorkload, isDflash2);
  const verifyTokens = isSpecActive ? draftTokens + 1 : 1;
  const expectedAcceptedTokens = isSpecActive
    ? (1 - Math.pow(alpha, draftTokens + 1)) / Math.max(0.01, 1 - alpha)
    : 1.0;

  const E = Math.max(4, model.numExperts ?? 64);
  const kTok = Math.max(
    1,
    Math.min(
      E - 1,
      model.expertsPerTok ??
        Math.max(1, Math.round(E * Math.min(0.35, model.activeParamsB / Math.max(0.1, model.totalParamsB)))),
    ),
  );

  // Coupon-collector unique expert activation counts (single-step vs verify-step)
  const E_single = model.isMoE ? E * (1 - Math.pow(1 - kTok / E, B)) : 0;
  const E_verify = model.isMoE ? E * (1 - Math.pow(1 - kTok / E, B * verifyTokens)) : 0;
  const E_verify_1stream = model.isMoE ? E * (1 - Math.pow(1 - kTok / E, verifyTokens)) : 0;
  const routedSingleScale = model.isMoE ? E_single / kTok : 1;
  const routedVerifyScale = model.isMoE ? E_verify / kTok : 1;

  // DSA / QSA sparse attention: skip full KV reads only when the selected engine natively supports sparse top-K kernels
  let effectiveKvReadGB = kvCacheGB;
  let dsaIndexerComputeSec = 0;
  const sparseAttnActive =
    hasNativeSparseAttnKernel(model, engine.id, contextLength) &&
    Boolean(model.sparseAttnTopK) &&
    contextLength > (model.sparseAttnTopK ?? 0);

  if (sparseAttnActive && model.sparseAttnTopK && kvCacheGB > 0) {
    const fixedSsmGB = computeFixedSsmStateGB(model, B);
    const pool = model.sparseAttnIndexerPool ?? 4;
    const idxDim = model.sparseAttnIndexerDim ?? 128;
    const idxHeads = model.sparseAttnIndexerHeads ?? 32;
    const attnLayers =
      model.attentionLayerRatio && model.attentionLayerRatio > 0 && model.attentionLayerRatio < 1
        ? Math.max(1, Math.round(model.layers * model.attentionLayerRatio))
        : model.layers;
    const topKFrac = Math.min(1, model.sparseAttnTopK / contextLength);
    const indexerReadGB = (attnLayers * (contextLength / pool) * idxDim * B) / GIB;
    const attnKvOnlyGB = Math.max(0, kvCacheGB - fixedSsmGB - indexerReadGB);
    effectiveKvReadGB = fixedSsmGB + attnKvOnlyGB * topKFrac + indexerReadGB;

    const clusterGflops =
      usedSlots.length === 0
        ? topology.cpuPrefillGflops
        : usedSlots.reduce((acc, s) => acc + s.gpu.fp16Tflops * 1000, 0) * 0.65;
    const totalIndexerGflops =
      (attnLayers * (contextLength / pool) * idxHeads * idxDim * 2 * B) / 1e9;
    dsaIndexerComputeSec = totalIndexerGflops / Math.max(10, clusterGflops);
  }

  const totalUsedFp16Tflops = usedSlots.reduce((acc, s) => acc + s.gpu.fp16Tflops, 0);
  const decodeAttnComputeSec =
    usedSlots.length > 0
      ? computeDecodeAttentionComputeSec({
          model,
          contextLength,
          batchSize: B,
          verifyTokens,
          totalFp16Tflops: totalUsedFp16Tflops,
          sparseAttnActive,
        })
      : 0;

  // Quantization dequantization efficiency (fused CUDA EXL3 trellis kernels vs sub-4-bit GGUF LUT unpacking)
  const isFusedExl3 = engine.id === 'exllamav3';
  const dequantEff = isFusedExl3
    ? 0.94
    : buckets.activeBpw < 3.5
      ? 0.76
      : buckets.activeBpw < 4.1
        ? 0.9
        : 1.0;
  const nonExpDequantEff = isFusedExl3 ? 0.96 : buckets.activeBpw < 3.5 ? 0.85 : 1.0;

  // Base GPU decode BW with engine baseDecodeEfficiency (NEVER double-counting MTP/DFlash!)
  // Tensor Parallelism shards VRAM reads across N GPUs while interGpuXferSec below pays the exact AllReduce cost;
  // Non-NVLink PCIe TP saturates above 4 cards due to PCIe root-complex ring contention.
  let multiGpuTpFactor = 1.0;
  if (parallelismMode === 'tensor_parallel' && usedSlots.length > 1) {
    const N = usedSlots.length;
    if (usedSlots.every((s) => Boolean(s.gpu.isAppleSilicon))) {
      multiGpuTpFactor = 1 + (Math.min(N, 8) - 1) * 0.68;
    } else if (usedSlots.every((s) => s.isUnified)) {
      multiGpuTpFactor = 1 + (Math.min(N, 8) - 1) * 0.72;
    } else if (isNvlinkPeer) {
      multiGpuTpFactor = 1 + (Math.min(N, 8) - 1) * 0.78;
    } else {
      multiGpuTpFactor = N === 2 ? 1.72 : N <= 4 ? 1 + (N - 1) * 0.68 : 2.65;
    }
  }

  // Shared hardware-architecture decode calibration (Apple Metal MoE/DeltaNet, AMD RDNA 3/4 MoE).
  // Weighted across all participating slots by allocation share so heterogeneous/mixed rigs are strictly slot-order invariant.
  const hwEngineKind: 'mlx' | 'strata_basalt' | 'standard' =
    engine.id === 'mlx'
      ? 'mlx'
      : engine.id === 'strata' ||
          engine.id === 'basalt' ||
          (resolvedOffloadMode === 'moe_cache' && coldExpertsGB > 0.05)
        ? 'strata_basalt'
        : 'standard';
  let hwCal = { bwEfficiencyScale: 1.0, extraPerLayerOhMs: 0 };
  // A layer split executes the same blocks sequentially. Apply the
  // per-card estimate once, with the boundary transfer charged separately.
  const resident = !isSpecActive && !offloadLayersUsed && !coldExpertsGB && !ramStreamedKvGB &&
    !offloadedTableGB && !ssdOffloadedTableGB && resolvedOffloadMode === 'vram_only' &&
    (usedSlots.length === 1 || parallelismMode === 'pipeline_split') &&
    usedSlots.every(s => s.gpu.id === usedSlots[0].gpu.id && s.bandwidthGBs === s.gpu.bandwidthGBs);
  const arcBackend = topology.backendMode === 'sycl' &&
    (topology.rig.llamaBackend === 'sycl_legacy' ||
      (validArcBuild(topology.rig.arcBuild) && topology.rig.arcBuild < ARC_DPAS_BUILD))
    ? 'sycl_legacy' : topology.backendMode;
  const arc = resident && usedSlots.length === 1 && B === 1 &&
      topology.rig.gpus[usedSlots[0].slotIndex].customBandwidthGBs === undefined
    ? arcHybridDecode({
        gpu: usedSlots[0].gpu, model, engine: engine.id, backend: arcBackend,
        windows: topology.rig.osEnv === 'windows_wddm',
        build: topology.rig.arcBuild, quant: quantId, precision: opts.kvPrecisionId, depth: contextLength,
      })
    : undefined;
  const calibrationFor = (gpu: ResolvedGpuSlot['gpu']) =>
    (resident && vegaDecodeCalibration({
      gpu, model, engineId: engine.id, backend: topology.backendMode, bpw: buckets.activeBpw, batchSize: B,
    })) || computeHardwareDecodeCalibration({
      gpu, model, engineKind: hwEngineKind, vulkan: topology.backendMode === 'vulkan',
    });
  if (usedSlots.length === 1) {
    hwCal = calibrationFor(usedSlots[0].gpu);
  } else if (usedSlots.length > 1) {
    const shareBySlot = new Map(slotAllocations.map((a) => [a.slotIndex, a.weightShare]));
    let totalW = 0;
    let invBwScale = 0;
    let sumExtraOh = 0;
    for (const s of usedSlots) {
      const w = shareBySlot.get(s.slotIndex) ?? 1 / usedSlots.length;
      const cal = calibrationFor(s.gpu);
      totalW += w;
      invBwScale += w / Math.max(0.1, cal.bwEfficiencyScale);
      sumExtraOh += w * cal.extraPerLayerOhMs;
    }
    if (totalW > 0) {
      hwCal = {
        bwEfficiencyScale: totalW / Math.max(1e-6, invBwScale),
        extraPerLayerOhMs: sumExtraOh / totalW,
      };
    }
  }

  const gpuEffBwGiBs = Math.max(
    1,
    effectiveGpuBwGiBs * hwCal.bwEfficiencyScale * engine.baseDecodeEfficiency * multiGpuTpFactor,
  );
  const cpuRamBwGiBs = Math.max(
    2,
    topology.effectiveHostRamBwGBs * GB_TO_GIB * BASE_CPU_STREAM_EFFICIENCY,
  );
  const dmaLinkBwGiBs = Math.max(0.5, hostToGpuDmaBwGBs * GB_TO_GIB);
  const primaryDmaBwGBs = primaryHostDmaBwGBs ?? hostToGpuDmaBwGBs;
  const primaryDmaLinkBwGiBs = Math.max(0.5, primaryDmaBwGBs * GB_TO_GIB);

  let gpuReadSec = 0;
  let interGpuXferSec = 0;
  let cpuRamSec = 0;
  let pcieDmaSec = 0;
  let ssdSpillSec = 0;
  let computeSec = 0;
  let speculativeDraftSec = 0;
  let overheadSec = 0;
  let effectiveVerifyHitRate = baseHitRate;
  let missAmplificationRatio = 1.0;
  let isTightCacheDegraded = false;
  let moeEngineMultiplier = 1.0;

  const denseReadGB =
    (model.activeParamsB * (1 - buckets.activeRoutedShare) * 1e9 * (buckets.nonExpertActiveBpw / 8)) /
    GIB;
  const routedReadGB =
    (model.activeParamsB * buckets.activeRoutedShare * 1e9 * (buckets.activeBpw / 8)) / GIB;

  // A packed checkpoint mixes int8 dense layers with lower-bit experts.
  // Only the routed fraction scales with distinct experts per verify window.
  const packed = basaltPack(model, engine.id, quantId);
  const singleTokenRoutedGB = packed || buckets.gguf?.routedExpertBytes ? buckets.routedExpertsGB * (kTok / E) : routedReadGB;
  const activeNonExpGB = packed ? denseReadGB + routedReadGB - singleTokenRoutedGB : denseReadGB;

  // ── Mode 1: Pure CPU-Only Execution ──
  if (resolvedOffloadMode === 'cpu_only' || usedSlots.length === 0) {
    const activeWeightsGB = model.isMoE
      ? activeNonExpGB + singleTokenRoutedGB * routedVerifyScale
      : (model.activeParamsB * 1e9 * (buckets.activeBpw / 8)) / GIB;
    const cpuEngineEff =
      engine.baseDecodeEfficiency *
      (engine.id === 'ik_llamacpp' && (topology.cpuSimdClass === 'avx512' || topology.cpuSimdClass === 'amx')
        ? 1.15
        : 1.0);
    cpuRamSec = (activeWeightsGB + effectiveKvReadGB) / (cpuRamBwGiBs * cpuEngineEff * dequantEff);
    if (B * verifyTokens > 1) {
      computeSec = (2 * model.activeParamsB * B * verifyTokens) / Math.max(10, topology.cpuPrefillGflops);
    }
    const perLayerOhMs = model.isMoE ? 0.095 : 0.065;
    overheadSec = (model.layers * perLayerOhMs) / 1000;
  }
  // ── Mode 2: Dynamic MoE Hot-Expert Caching (Strata / Basalt / llama.cpp ClassLRU / ExLlamaV3) ──
  else if (resolvedOffloadMode === 'moe_cache' && model.isMoE && buckets.routedExpertsGB > 0.05) {
    const isLru = engine.id === 'llamacpp' || engine.id === 'exllamav3';
    const isBasalt = engine.id === 'basalt';
    const isStreaming = coldExpertsGB > 0.05;
    const hasExternalEgpu = usedSlots.some((s) => s.isExternalEgpu);

    const hotSlotsPerLayer = hotExpertFraction * E;
    const coldSlotsPerLayer = Math.max(0, (1 - hotExpertFraction) * E);
    const ramBw = topology.effectiveHostRamBwGBs;
    const linkBw = primaryDmaBwGBs;
    // Multi-channel server RAM (>=100 GB/s, e.g. 8-ch/12-ch EPYC/Xeon) with >=18 GB VRAM executes cold experts
    // directly on host CPU cores in RAM rather than stalling behind a PCIe x16 DMA weight transfer burst.
    const isServerCpuColdExec = !hasExternalEgpu && usableVramPoolGB >= 18 && ramBw >= 100;
    // Strata with zero NVMe spill (entire model + lookup table pinned in >=32 GB RAM) uses async double-buffered
    // CPU+GPU expert prefetching, avoiding tight-cache PCIe thrash even on 6-12 GB GPUs (RTX 2060/2080/3060).
    // On RAM-starved 16 GB rigs where NVMe paging occurs (nvmeTableGB >= 0.1 or nvmeExpertSpillGB >= 0.1),
    // tight-cache MTP degradation still applies honestly.
    const isStrataRamResident =
      engine.id === 'strata' &&
      !hasExternalEgpu &&
      nvmeExpertSpillGB < 0.1 &&
      (nvmeTableGB < 0.1 || usableVramPoolGB > 9.5);
    const isTightCache =
      isStreaming &&
      !isServerCpuColdExec &&
      !isStrataRamResident &&
      (usableVramPoolGB <= 9.5 || hotExpertFraction < 0.08);

    // Working-set cache pressure during speculative verification:
    // Mild bounded LRU pressure only when single-stream verification touches >45% of per-layer hot slots,
    // without compounding against the upfront MTP VRAM deduction or coupon-collector miss amplification.
    const cachePressure =
      hotSlotsPerLayer > 0.5 ? E_verify_1stream / hotSlotsPerLayer : 2.0;
    const thrashDrop =
      isSpecActive && isStreaming && !isServerCpuColdExec && !isStrataRamResident && cachePressure > 0.45
        ? Math.min(0.35, (cachePressure - 0.45) * 0.72)
        : 0;
    effectiveVerifyHitRate =
      baseHitRate * (1 - thrashDrop) + hotExpertFraction * thrashDrop;

    if (isSpecActive && isStreaming && (isTightCache || thrashDrop > 0.05)) {
      isTightCacheDegraded = true;
    }

    // Two-pool Zipfian coupon-collector (strictly bounded by H_slots hot & C_slots cold!)
    // Hot experts share strong temporal locality across consecutive tokens in a stream;
    // cold tail misses experience coupon-collector amplification across the verify window,
    // while RAM-resident Strata async prefetching and large-VRAM server caches coalesce consecutive MTP cold fetches.
    const isDflashStreaming = isStreaming && speculativeMode === 'dflash';
    const hotTokenFactor = isSpecActive
      ? isDflashStreaming
        ? isStrataRamResident
          ? speculativeWorkload === 'code'
            ? 1 + (verifyTokens - 1) * 0.28
            : 1 + (verifyTokens - 1) * 0.24
          : speculativeWorkload === 'code'
            ? 1 + (verifyTokens - 1) * 0.56
            : 1 + (verifyTokens - 1) * 0.66
        : isStrataRamResident || (isServerCpuColdExec && hotExpertFraction >= 0.20)
          ? speculativeWorkload === 'code'
            ? 1 + (verifyTokens - 1) * 0.20
            : 1 + (verifyTokens - 1) * 0.30
          : speculativeWorkload === 'code'
            ? 1 + (verifyTokens - 1) * 0.44
            : 1 + (verifyTokens - 1) * 0.56
      : 1;
    const coldTokenFactor = isSpecActive
      ? isDflashStreaming
        ? isStrataRamResident
          ? 1 + (verifyTokens - 1) * 0.42
          : 1 + (verifyTokens - 1) * 1.04
        : isStrataRamResident
          ? 1 + (verifyTokens - 1) * 0.34
          : isServerCpuColdExec && hotExpertFraction >= 0.20
            ? 1 + (verifyTokens - 1) * 0.45
            : 1 + (verifyTokens - 1) * 0.95
      : 1;

    // On multi-channel server rigs with large cold pools (>=64 cold experts), concurrent users (B > 1)
    // share popular warm-cold Zipfian tail experts sub-linearly rather than drawing uniformly across all cold slots.
    const effectiveBatchCold =
      isServerCpuColdExec && B > 1 && coldSlotsPerLayer >= 64 ? Math.pow(B, 0.68) : B;

    const M_hot = B * hotTokenFactor * kTok * effectiveVerifyHitRate;
    // Qwen4 DFlash2 verifies one block. A row can request each of its
    // selected experts at most once, even if every draft hits a new expert.
    const coldRows = packed ? Math.min(verifyTokens, coldTokenFactor) : coldTokenFactor;
    const M_cold = effectiveBatchCold * coldRows * kTok * (1 - effectiveVerifyHitRate);
    const uniqueHot =
      hotSlotsPerLayer <= 0.01
        ? 0
        : hotSlotsPerLayer *
          (1 - Math.pow(1 - Math.min(0.99, 1 / hotSlotsPerLayer), M_hot));
    const uniqueCold =
      coldSlotsPerLayer <= 0.01
        ? 0
        : coldSlotsPerLayer *
          (1 - Math.pow(1 - Math.min(0.99, 1 / coldSlotsPerLayer), M_cold));

    // Baseline single-step cold misses for miss-amplification diagnostic
    const M_cold_single = effectiveBatchCold * kTok * (1 - baseHitRate);
    const uniqueColdSingle =
      coldSlotsPerLayer <= 0.01
        ? 0
        : coldSlotsPerLayer *
          (1 - Math.pow(1 - Math.min(0.99, 1 / coldSlotsPerLayer), M_cold_single));
    missAmplificationRatio =
      uniqueColdSingle > 0.01 ? round2(uniqueCold / uniqueColdSingle) : 1.0;

    const singleExpertGB = buckets.routedExpertsGB / E;
    const gpuRoutedGB = uniqueHot * singleExpertGB;
    const missRoutedGB = uniqueCold * singleExpertGB;

    // Only stream cold KV over PCIe when filled sequence actually exceeds the 32K resident VRAM window
    const kvSpillActive =
      ramStreamedKvGB > 0.01 && contextLength > STRATA_KV_RESIDENT_TOKENS;
    const streamedKvRatio =
      kvSpillActive && kvCacheGB > 0 ? clamp(ramStreamedKvGB / kvCacheGB, 0, 0.98) : 0;
    const vramKvReadGB = effectiveKvReadGB * (1 - streamedKvRatio);
    const pcieKvReadGB = effectiveKvReadGB * streamedKvRatio;

    gpuReadSec =
      activeNonExpGB / (gpuEffBwGiBs * nonExpDequantEff) +
      gpuRoutedGB / (gpuEffBwGiBs * dequantEff) +
      vramKvReadGB / gpuEffBwGiBs;

    if (pcieKvReadGB > 0) {
      pcieDmaSec += pcieKvReadGB / primaryDmaLinkBwGiBs;
    }

    if (isStreaming && missRoutedGB > 0) {
      const nvmeSpillRatio = clamp(nvmeExpertSpillGB / Math.max(0.05, buckets.routedExpertsGB), 0, 1);
      const ramMissGB = missRoutedGB * (1 - nvmeSpillRatio);
      const ssdMissGB = missRoutedGB * nvmeSpillRatio;

      // Hybrid CPU+DMA miss execution bandwidth (strictly respects host RAM BW & host PCIe/TB4 link!)
      let effectiveMissBwGBs: number;
      if (hasExternalEgpu) {
        // External eGPU (TB4 / OCuLink): DMA is hard-throttled by the external tunnel!
        effectiveMissBwGBs = linkBw * (isLru ? 0.92 : 1.05);
      } else if (isServerCpuColdExec) {
        // Multi-channel server RAM executes cold experts directly on CPU cores + coalesces batch memory channels
        const batchRamScale = B > 1 ? 1 + Math.min(0.22, (B - 1) * 0.04) : 1.0;
        const baseServerMissBw = isBasalt
          ? ramBw * 1.05 + linkBw * 0.55
          : isLru
            ? ramBw * 0.88 + linkBw * 0.45
            : ramBw * 0.96 + linkBw * 0.45;
        effectiveMissBwGBs = Math.max(linkBw, baseServerMissBw * batchRamScale);
      } else if (isLru) {
        effectiveMissBwGBs = isTightCache
          ? Math.max(linkBw, Math.min(ramBw * 0.65, linkBw * 2.0))
          : Math.max(linkBw, ramBw * 0.75 + linkBw * 0.55);
      } else if (isBasalt) {
        effectiveMissBwGBs = isTightCache
          ? Math.max(linkBw, Math.min(ramBw * 0.75, linkBw * 2.3))
          : Math.max(linkBw, ramBw * 1.18 + linkBw * 1.15);
      } else if (isStrataRamResident && usableVramPoolGB <= 12.5) {
        // Consumer 6-12 GB cards streaming from dual-channel DDR4/DDR5 remain strictly bounded below physical host DRAM BW
        effectiveMissBwGBs = Math.max(linkBw, Math.min(ramBw * 0.90, ramBw * 0.76 + linkBw * 0.35));
      } else {
        effectiveMissBwGBs = isTightCache
          ? Math.max(linkBw, Math.min(ramBw * 0.72, linkBw * 2.15))
          : Math.max(linkBw, ramBw * 1.0 + linkBw * 0.9);
      }

      // When a tight-cache cold burst exceeds ~0.20 GiB in a single verify step on consumer RAM, transfers saturate PCIe DMA
      const isTightPcieBurst = isTightCache && !isServerCpuColdExec && !isStrataRamResident && missRoutedGB > 0.20;
      if (isTightPcieBurst) {
        effectiveMissBwGBs = Math.min(effectiveMissBwGBs, linkBw);
      } else if (isDflashStreaming) {
        // DFlash parallel block verification creates burstier host-RAM / PCIe contention across k+1 tokens
        effectiveMissBwGBs *= 0.94;
      }

      const rawRamMissSec =
        ramMissGB > 0 ? ramMissGB / (effectiveMissBwGBs * GB_TO_GIB * dequantEff) : 0;
      const gpuHotSec = gpuRoutedGB / (gpuEffBwGiBs * dequantEff);
      const overlapCoeff =
        hasExternalEgpu
          ? 0.15
          : isTightPcieBurst
            ? 0.08
            : isLru
              ? 0.38
              : isBasalt
                ? isDflashStreaming
                  ? 0.62
                  : 0.70
                : isDflashStreaming
                  ? 0.50
                  : 0.58;
      const minResidualFrac =
        hasExternalEgpu
          ? 0.85
          : isTightPcieBurst
            ? 0.94
            : isLru
              ? 0.52
              : isBasalt
                ? isDflashStreaming
                  ? 0.33
                  : 0.26
                : isDflashStreaming
                  ? 0.42
                  : 0.36;
      const overlappedMissSec =
        rawRamMissSec > 0
          ? Math.max(rawRamMissSec * minResidualFrac, rawRamMissSec - gpuHotSec * overlapCoeff)
          : 0;

      const missLayers =
        model.layers * (1 - Math.pow(effectiveVerifyHitRate, Math.max(1, uniqueHot + uniqueCold)));
      const egpuHopExtraMs = hasExternalEgpu ? Math.max(...usedSlots.map((s) => s.hostLink.hopLatencyMs)) * 2 : 0;
      // Per-layer speculative cold-expert gather barrier when streaming MoE experts over PCIe/DDR
      // (serialized at Batch 1, partially amortized across coalesced streams as batch size B increases)
      const batchBarrierScale = 1 / Math.sqrt(Math.max(1, B));
      // The packed drafter verifies through the same fused expert path as
      // MTP. Charge the normal gather barrier and account for the wider
      // window through uniqueCold and DMA contention, not a second penalty.
      const specGatherBarrierMs =
        !isTightCache && isSpecActive
          ? (isDflashStreaming && !packed ? 0.265 : isStrataRamResident && usableVramPoolGB <= 12.5 ? 0.145 : isStrataRamResident ? 0.085 : 0.165) *
            batchBarrierScale
          : 0;
      const baseSyncMs =
        (isLru ? 0.125 : 0.10) +
        (isTightCache ? (isLru ? 0.085 : 0.055) : specGatherBarrierMs) +
        egpuHopExtraMs;
      // Uniform per-cold-expert dispatch latency
      const perColdExpertMs = isTightCache
        ? isLru
          ? 0.072
          : 0.060
        : isBasalt
          ? isDflashStreaming
            ? 0.0056
            : 0.005
          : 0.012;
      const missSyncSec =
        missLayers > 0
          ? (missLayers * (baseSyncMs / dequantEff) +
              model.layers * uniqueCold * (perColdExpertMs / dequantEff)) /
            1000
          : 0;

      const totalRamDmaMissSec =
        missLayers > 0
          ? Math.max(overlappedMissSec, missSyncSec) +
            Math.min(overlappedMissSec, missSyncSec) * (isTightCache ? 0.45 : 0.2)
          : overlappedMissSec;

      // Attribute miss time cleanly between PCIe DMA and Host CPU RAM for the latency waterfall
      const dmaShare = hasExternalEgpu ? 0.82 : isTightCache ? 0.55 : 0.42;
      pcieDmaSec += totalRamDmaMissSec * dmaShare;
      cpuRamSec += totalRamDmaMissSec * (1 - dmaShare);

      if (ssdMissGB > 0) {
        ssdSpillSec +=
          ssdMissGB / (topology.storageSpec.spillReadBwGBs * GB_TO_GIB);
      }

      if (isLru && missLayers > 0) {
        moeEngineMultiplier = 1.07;
      }
    }

    // Multi-GPU Strata/MoE helper card on a slow PCIe x4 link (<=4.5 GB/s) incurs per-layer MoE routing
    // activation transfer latency across the x4 riser plus an architecture-mismatch sync penalty when mixing GPU generations.
    if (usedSlots.length > 1 && engine.id === 'strata') {
      const slowHelpers = usedSlots.filter((s) => s.effectiveLinkBwGBs <= 4.5);
      if (slowHelpers.length > 0) {
        const distinctArches = new Set(usedSlots.map((s) => s.gpu.arch)).size;
        const mixedGenMs = distinctArches > 1 ? 0.065 : 0;
        const helperVramShare =
          slowHelpers.reduce((acc, s) => acc + s.usableVramGB, 0) /
          Math.max(1, usedSlots.reduce((acc, s) => acc + s.usableVramGB, 0));
        const helperRouteMs = model.layers * (0.195 * helperVramShare + mixedGenMs) * (isSpecActive ? 1.45 : 1.0);
        pcieDmaSec += helperRouteMs / 1000;
      }
    }

    const moeDispatchScale = Math.pow(Math.max(1, (uniqueHot + uniqueCold) / kTok), 0.48);
    const cacheExtraOhMs =
      isLru &&
      usedSlots.length > 0 &&
      !usedSlots[0].gpu.isAppleSilicon &&
      !(
        usedSlots[0].gpu.vendor === 'amd' &&
        (usedSlots[0].gpu.arch === 'rdna3' || usedSlots[0].gpu.arch === 'rdna4')
      )
        ? 0
        : hwCal.extraPerLayerOhMs;
    const perLayerOhMs =
      (isLru
        ? 0.016 + 0.042 * moeDispatchScale
        : isBasalt
          ? 0.014 + 0.024 * moeDispatchScale
          : 0.016 + 0.034 * moeDispatchScale) + cacheExtraOhMs;
    overheadSec = (model.layers * perLayerOhMs) / 1000;
  }
  // ── Mode 3: Static MoE Expert CPU Offload (llama.cpp --n-cpu-moe / ik_llama -ot / KTransformers) ──
  else if (resolvedOffloadMode === 'moe_cpu_offload' && model.isMoE) {
    const activeRoutedGB = singleTokenRoutedGB * routedVerifyScale;
    const gpuRoutedGB = activeRoutedGB * hotExpertFraction;
    const cpuRoutedGB = activeRoutedGB * (1 - hotExpertFraction);
    const streamedKvRatio = kvCacheGB > 0 ? clamp(ramStreamedKvGB / kvCacheGB, 0, 0.98) : 0;
    const vramKvReadGB = effectiveKvReadGB * (1 - streamedKvRatio);
    const pcieKvReadGB = effectiveKvReadGB * streamedKvRatio;

    gpuReadSec =
      activeNonExpGB / (gpuEffBwGiBs * nonExpDequantEff) +
      gpuRoutedGB / (gpuEffBwGiBs * dequantEff) +
      vramKvReadGB / gpuEffBwGiBs;
    if (pcieKvReadGB > 0) {
      pcieDmaSec += pcieKvReadGB / dmaLinkBwGiBs;
    }

    // KTransformers & ik_llama.cpp improve CPU DRAM stream utilization with AVX-512/AMX repacking
    // over generic llama.cpp CPU threads while remaining strictly below physical DRAM bus bandwidth.
    const simdFactor =
      topology.cpuSimdClass === 'amx'
        ? 1.06
        : topology.cpuSimdClass === 'avx512'
          ? 1.02
          : 0.92;
    const baseOffloadEff =
      engine.id === 'ktransformers'
        ? 0.84
        : engine.id === 'ik_llamacpp'
          ? 0.76
          : 0.60;
    const cappedStreamEff = Math.min(0.86, baseOffloadEff * simdFactor);
    const scatteredMoeRamEff = (model.numExperts ?? 64) >= 256 ? 0.70 : 0.84;
    const streamEfficiency = engine.id === 'llamacpp' && !isSpecActive && B === 1 &&
      topology.sockets === 1 && topology.channels === 2
      ? CPU_EXPERT_STREAM_EFFICIENCY : cappedStreamEff * scatteredMoeRamEff;
    const hybridCpuBwGiBs = Math.max(
      2,
      topology.effectiveHostRamBwGBs * GB_TO_GIB * streamEfficiency,
    );
    const moeSwapRatio =
      coldExpertsGB > 0.05 && nvmeExpertSpillGB > 0.05
        ? clamp(nvmeExpertSpillGB / coldExpertsGB, 0, 1)
        : 0;
    const ramRoutedGB = cpuRoutedGB * (1 - moeSwapRatio);
    const ssdRoutedGB = cpuRoutedGB * moeSwapRatio;
    cpuRamSec = ramRoutedGB > 0 ? ramRoutedGB / (hybridCpuBwGiBs * dequantEff) : 0;
    if (ssdRoutedGB > 0) {
      ssdSpillSec += ssdRoutedGB / (topology.storageSpec.spillReadBwGBs * GB_TO_GIB);
    }

    // Activation round-trip across PCIe/TB4 per offloaded MoE layer
    const offloadedLayers = opts.moeOffloadLayersUsed;
    if (offloadedLayers > 0) {
      // The gate projection returns one intermediate vector per selected expert.
      const gateWidth = engine.id === 'llamacpp' && topology.rig.cpuExpertLayers === 'gate'
        ? (buckets.gguf?.routedExpertParameters ?? (model.routedExpertsParamsB ?? 0) * 1e9) /
          (3 * model.hiddenDim * model.layers * E) : 0;
      const actBytes = B * verifyTokens * (gateWidth > 0
        ? 4 * (model.hiddenDim + kTok * gateWidth) : 4 * model.hiddenDim);
      const xferBytesGB = (offloadedLayers * actBytes) / GIB;
      const maxSlotHopMs = Math.max(...usedSlots.map((s) => s.hostLink.hopLatencyMs));
      pcieDmaSec +=
        xferBytesGB / dmaLinkBwGiBs +
        (offloadedLayers * maxSlotHopMs * 2) / 1000;
    }

    const moeDispatchScale = Math.pow(Math.max(1, routedVerifyScale), 0.6);
    overheadSec =
      (model.layers * (0.016 + 0.026 * moeDispatchScale + hwCal.extraPerLayerOhMs)) / 1000;
  }
  // ── Mode 4: Standard Layer Offload (-ngl) OR Pure VRAM ──
  else {
    // In-VRAM MoE speculative verification shares strong intra-stream temporal locality across consecutive draft tokens:
    // Sequential MTP (k=4) reuses ~75-85% of routed experts + L2 cache hits across consecutive code tokens,
    // while parallel DFlash2 block diffusion (k=8) spans a wider sequence window with broader expert activation.
    const vramHotTokenFactor = isSpecActive
      ? speculativeMode === 'dflash'
        ? speculativeWorkload === 'code'
          ? 1 + (verifyTokens - 1) * 0.44
          : 1 + (verifyTokens - 1) * 0.22
        : speculativeWorkload === 'code'
          ? 1 + (verifyTokens - 1) * 0.14
          : 1 + (verifyTokens - 1) * 0.28
      : 1;
    const vramUniqueExperts = model.isMoE
      ? E * (1 - Math.pow(1 - kTok / E, B * vramHotTokenFactor))
      : 0;
    const vramRoutedScale = model.isMoE ? vramUniqueExperts / kTok : 1;
    const activeWeightsGB = model.isMoE
      ? activeNonExpGB + singleTokenRoutedGB * vramRoutedScale
      : (model.activeParamsB * 1e9 * (buckets.activeBpw / 8)) / GIB;
    const offloadRatio =
      resolvedOffloadMode === 'layer_offload'
        ? clamp(offloadLayersUsed / Math.max(1, model.layers), 0, 1)
        : 0;
    const gpuActiveGB = activeWeightsGB * (1 - offloadRatio);
    const cpuActiveGB = activeWeightsGB * offloadRatio;
    const hasExternalEgpu = usedSlots.some((s) => s.isExternalEgpu);
    const streamedKvRatio = kvCacheGB > 0 ? clamp(ramStreamedKvGB / kvCacheGB, 0, 0.98) : 0;
    const hostKvReadGB = effectiveKvReadGB * opts.hostLayerKvShare;
    const vramKvReadGB = effectiveKvReadGB * (1 - streamedKvRatio) - hostKvReadGB;
    const pcieKvReadGB = effectiveKvReadGB * streamedKvRatio;

    const effectiveDequant = isFusedExl3 ? 0.94 : buckets.activeBpw < 3.5 ? 0.8 : 1.0;
    const scan = usedSlots.length === 1 && B === 1 && !isSpecActive && !offloadLayersUsed &&
        !ramStreamedKvGB && topology.rig.gpus[usedSlots[0].slotIndex].customBandwidthGBs === undefined
      ? arcKvReadSeconds({
          gpu: usedSlots[0].gpu, model, engine: engine.id, precision: opts.kvPrecisionId,
          backend: arcBackend,
          vramKvReadGB, effectiveGpuBWGiBs: gpuEffBwGiBs, attentionComputeSec: decodeAttnComputeSec,
        })
      : vramKvReadGB / gpuEffBwGiBs;
    const weightRead = gpuActiveGB / ((arc?.weightGiBs ?? gpuEffBwGiBs) * effectiveDequant);
    gpuReadSec = weightRead + Math.max(scan, (arc?.scanFloorSec ?? 0) - decodeAttnComputeSec);
    if (pcieKvReadGB > 0) {
      pcieDmaSec += pcieKvReadGB / dmaLinkBwGiBs;
    }

    if (cpuActiveGB > 0) {
      const layerSwapRatio =
        resolvedOffloadMode === 'layer_offload' &&
        coldExpertsGB > 0.05 &&
        nvmeExpertSpillGB > 0.05
          ? clamp(nvmeExpertSpillGB / coldExpertsGB, 0, 1)
          : 0;
      const ramActiveGB = cpuActiveGB * (1 - layerSwapRatio);
      const ssdActiveGB = cpuActiveGB * layerSwapRatio;
      if (hasExternalEgpu) {
        // On an external TB4/OCuLink eGPU, spilling layers across the external tunnel incurs severe DMA/host transfer bottleneck
        const spillBwGiBs = Math.min(cpuRamBwGiBs, dmaLinkBwGiBs * 1.15);
        pcieDmaSec += ramActiveGB / (spillBwGiBs * effectiveDequant);
        cpuRamSec = (ramActiveGB / (cpuRamBwGiBs * effectiveDequant)) * 0.35;
      } else {
        cpuRamSec = ramActiveGB / (cpuRamBwGiBs * effectiveDequant);
        // PCIe activation handoff between GPU and CPU layers
        const boundaryActGB = (2 * B * verifyTokens * model.hiddenDim * 2) / GIB;
        pcieDmaSec += boundaryActGB / dmaLinkBwGiBs + 0.00015;
      }
      cpuRamSec += hostKvReadGB / cpuRamBwGiBs;
      if (ssdActiveGB > 0) {
        ssdSpillSec += ssdActiveGB / (topology.storageSpec.spillReadBwGBs * GB_TO_GIB);
      }
    } else if (hasExternalEgpu) {
      // Pure in-VRAM on eGPU: only tiny per-token logits/embedding control return crosses TB4!
      pcieDmaSec += Math.max(...usedSlots.map((s) => s.hostLink.hopLatencyMs)) / 1000;
    }

    const moeDispatchScale =
      model.isMoE && B * verifyTokens > 1 ? Math.pow(routedVerifyScale, 0.7) : 1.0;
    const perLayerOhMs =
      (model.isMoE ? 0.016 + 0.026 * moeDispatchScale : 0.016) + (arc?.extraPerLayerOhMs ?? hwCal.extraPerLayerOhMs);
    overheadSec = (model.layers * perLayerOhMs) / 1000;
  }

  // ── Inter-GPU Transfer Cost (Pipeline Hops or TP AllReduce) ──
  if (usedSlots.length > 1) {
    const N = usedSlots.length;
    const S_actBytes = 2 * B * verifyTokens * model.hiddenDim; // BF16 residual tensor
    const peerBwBytesPerSec = Math.max(1e8, interGpuPeerBwGBs * 1e9);
    const serializationMs = (S_actBytes / peerBwBytesPerSec) * 1000;

    if (parallelismMode === 'tensor_parallel') {
      // 2 AllReduces per layer (ring/tree factor 2*(N-1)/N)
      const ringFactor = (2 * (N - 1)) / N;
      const perAllReduceMs = interGpuHopLatencyMs + serializationMs * ringFactor;
      interGpuXferSec = (2 * model.layers * perAllReduceMs) / 1000;
    } else {
      // Pipeline Layer Split: (N - 1) boundary hops per forward pass
      const perHopMs = interGpuHopLatencyMs + serializationMs;
      interGpuXferSec = ((N - 1) * perHopMs) / 1000;
    }
  }

  // ── Compute Roofline (especially for multi-batch + speculative verification!) ──
  if (usedSlots.length > 0 && B * verifyTokens > 1) {
    const totalFlops = 2 * model.activeParamsB * 1e9 * B * verifyTokens;
    const totalEffectiveTflops = usedSlots.reduce((acc, s) => {
      if (
        (quantId === 'nvfp4' || quantId === 'mxfp4') &&
        s.gpu.fp4Tops &&
        ((quantId === 'nvfp4' && usedPrecision.supportsNvfp4) ||
          (quantId === 'mxfp4' && usedPrecision.supportsMxfp4))
      ) {
        return acc + s.gpu.fp4Tops * 0.45;
      }
      if (quantId === 'fp8' && s.gpu.fp8Tflops && usedPrecision.supportsFp8) {
        return acc + s.gpu.fp8Tflops * 0.52;
      }
      return acc + s.gpu.fp16Tflops * 0.55;
    }, 0);
    computeSec = totalFlops / Math.max(1e11, totalEffectiveTflops * 1e12);
  }

  // ── Speculative Draft Head Execution Cost ──
  if (isSpecActive) {
    const singleLayerActiveGB =
      ((model.activeParamsB / Math.max(1, model.layers)) * 1e9 * (buckets.nonExpertActiveBpw / 8)) /
      GIB;
    if (speculativeMode === 'dflash') {
      // Basalt fuses DFlash2 into a single Blackwell CUDA graph; generic llama.cpp / vLLM / SGLang incur higher per-block draft dispatch
      const isFusedBasalt = engine.id === 'basalt';
      const diffusionSteps = isDflash2 ? (isFusedBasalt ? 1.5 : 2.6) : 2.6;
      const stepDispatchSec = isFusedBasalt ? 0.00035 : 0.0009;
      speculativeDraftSec =
        diffusionSteps * ((mtpHeadVramGB * 0.25) / gpuEffBwGiBs + stepDispatchSec);
    } else {
      // MTP rolls out draftTokens lightweight single-layer autoregressive draft passes
      speculativeDraftSec =
        draftTokens *
        (singleLayerActiveGB / (gpuEffBwGiBs * nonExpDequantEff) +
          0.0003 +
          (isTightCacheDegraded ? 0.0005 : 0));
    }
  }

  // ── Sparse Lookup Table O(1) Penalty (Host RAM vs SSD Direct I/O / mmap) ──
  let sparseLookupPenalty = 1.0;
  let ssdLookupExtraSec = 0;
  const storage = topology.storageSpec;
  const specLookupMultiplier = Math.max(1, 1 + (verifyTokens - 1) * 0.72);
  if (ssdOffloadedTableGB > 0.05) {
    sparseLookupPenalty = storage.id === 'nvme4' || storage.id === 'nvme5' || storage.id === 'nvme_raid0' ? 1.03 : 1.05;
    const unifiedIoFactor = topology.isUnifiedRig ? 1.28 : 1.0;
    ssdLookupExtraSec =
      (storage.sparseLookupLatencyMs * unifiedIoFactor * specLookupMultiplier) / 1000;
  } else if (nvmeTableGB > 0.1 && !topology.isUnifiedRig && !topology.isCpuOnlyRig) {
    sparseLookupPenalty = storage.id === 'nvme4' || storage.id === 'nvme5' || storage.id === 'nvme_raid0' ? 1.05 : 1.07;
    ssdLookupExtraSec =
      (Math.max(0, storage.sparseLookupLatencyMs - 0.35) * specLookupMultiplier) / 1000;
  } else if (offloadedTableGB > 0.05 && !topology.isUnifiedRig && !topology.isCpuOnlyRig) {
    sparseLookupPenalty = 1.03;
  }

  ssdSpillSec += ssdLookupExtraSec;

  // Apply OS kernel overhead multiplier (e.g., Windows WDDM 1.03x), sparse lookup & LRU multiplier
  const coreSec =
    gpuReadSec +
    interGpuXferSec +
    cpuRamSec +
    pcieDmaSec +
    ssdSpillSec +
    computeSec +
    decodeAttnComputeSec +
    speculativeDraftSec +
    dsaIndexerComputeSec +
    overheadSec;

  const extraFactor =
    topology.osSpec.kernelOverheadMultiplier * sparseLookupPenalty * moeEngineMultiplier;
  const extraOverheadSec = Math.max(0, coreSec * (extraFactor - 1));
  const combinedOverheadSec =
    overheadSec +
    computeSec +
    decodeAttnComputeSec +
    speculativeDraftSec +
    dsaIndexerComputeSec +
    extraOverheadSec;

  const totalStepSec = Math.max(
    0.001,
    gpuReadSec + interGpuXferSec + cpuRamSec + pcieDmaSec + ssdSpillSec + combinedOverheadSec,
  );

  const gpuReadMs = round2(gpuReadSec * 1000);
  const interGpuXferMs = round2(interGpuXferSec * 1000);
  const cpuRamMs = round2(cpuRamSec * 1000);
  const pcieDmaMs = round2(pcieDmaSec * 1000);
  const ssdSpillMs = round2(ssdSpillSec * 1000);
  const overheadMs = round2(combinedOverheadSec * 1000);
  const computeMs = round2((computeSec + decodeAttnComputeSec + dsaIndexerComputeSec) * 1000);
  const speculativeDraftMs = round2(speculativeDraftSec * 1000);
  const totalStepMs = round2(
    gpuReadMs + interGpuXferMs + cpuRamMs + pcieDmaMs + ssdSpillMs + overheadMs,
  );

  // Classify primary bottleneck
  const candidates: Array<{ key: PrimaryBottleneck; ms: number; label: string }> = [
    { key: 'gpu_vram_bandwidth', ms: gpuReadMs, label: 'GPU VRAM Bandwidth' },
    { key: 'inter_gpu_link', ms: interGpuXferMs, label: 'Inter-GPU Link Latency / Bandwidth' },
    { key: 'host_ram_bandwidth', ms: cpuRamMs, label: 'Host System RAM Bandwidth' },
    { key: 'pcie_dma', ms: pcieDmaMs, label: 'PCIe / eGPU DMA Link' },
    { key: 'ssd_spill', ms: ssdSpillMs, label: 'SSD Spill Random I/O' },
    { key: 'compute_roofline', ms: computeMs, label: 'Compute Roofline (TFLOPS)' },
    { key: 'runtime_overhead', ms: Math.max(0, overheadMs - computeMs), label: 'Kernel / Dispatch Overhead' },
  ];
  candidates.sort((a, b) => b.ms - a.ms);
  const primary = candidates[0];

  const tokPerSecStream = round1(expectedAcceptedTokens / Math.max(0.001, totalStepMs / 1000));
  const batchedTokPerSec = round1(tokPerSecStream * B);
  const effectiveMsPerTok = round2(totalStepMs / Math.max(1, expectedAcceptedTokens));

  return {
    tokPerSecStream,
    batchedTokPerSec,
    latencyWaterfall: {
      gpuReadMs,
      interGpuXferMs,
      cpuRamMs,
      pcieDmaMs,
      ssdSpillMs,
      overheadMs,
      computeMs,
      speculativeDraftMs,
      totalStepMs,
      expectedAcceptedTokens: round2(expectedAcceptedTokens),
      effectiveMsPerTok,
      primaryBottleneck: primary.key,
      bottleneckLabel: primary.label,
    },
    singleStepUniqueExperts: round2(E_single),
    verifyStepUniqueExperts: round2(E_verify),
    effectiveVerifyHitRate: round3(effectiveVerifyHitRate),
    missAmplificationRatio,
    expectedAcceptedTokens: round2(expectedAcceptedTokens),
    acceptanceRate: round2(alpha),
    isTightCacheDegraded,
  };
}

// Shared identity for recipe selection and v1 setup links.
export function getRecipeConfigKey(sim: RigSimulationResult): string {
  return [
    sim.config.engineId,
    sim.config.quantId,
    sim.config.kvPrecisionId,
    sim.resolvedOffloadMode,
    sim.speculative.effectiveMode,
  ].join('|');
}

/** Shared hardware gate for ordered nominal plans and file-backed Lab search. */
export function supportsOrderedCudaRig(topology: ResolvedRigTopology) {
  const { rig, activeGpuSlots, osSpec, engineEligibility } = topology;
  const eligibility = engineEligibility.llamacpp;
  return activeGpuSlots.length >= 2 && activeGpuSlots.length <= 15 &&
    activeGpuSlots.length === rig.gpus.length &&
    topology.backendMode === 'cuda' && eligibility.eligible && eligibility.fullMultiGpuSpanEligible &&
    osSpec.id === rig.osEnv && rig.osEnv !== 'macos_metal' &&
    Number.isFinite(rig.hostRamGB) && rig.hostRamGB >= 4 &&
    activeGpuSlots.every(({ gpu }, i) => gpu.id !== 'custom' && gpu.id === rig.gpus[i].gpuId &&
      rig.gpus[i].customVramGB === undefined);
}

function orderedSplitRig(rig: RigSpec, config: RigRunConfig, resolved?: ResolvedRigTopology) {
  const mode = config.offloadMode ?? 'auto';
  if (rig.gpus.length < 2 || rig.gpus.length > 15 ||
      Array.from(rig.gpus).some((slot) => !slot || slot.customVramGB !== undefined) ||
      config.engineId !== 'llamacpp' || (config.batchSize ?? 1) !== 1 || config.kvStreaming ||
      (config.speculativeMode ?? 'off') !== 'off' ||
      !['auto', 'vram_only', 'layer_offload', 'cpu_only'].includes(mode)) return null;
  const topology = resolved ?? resolveRigTopology(rig);
  if (!supportsOrderedCudaRig(topology)) return null;
  return {
    slots: rig.gpus.map(({gpuId}, i) => ({
      gpuId, bandwidthGBs: topology.slots[i].bandwidthGBs, osReserveGB: topology.slots[i].osReserveGB,
    })),
    hostRamGB: rig.hostRamGB, usableHostGiB: topology.usableHostRamGB,
    quantId: config.quantId, kvPrecisionId: config.kvPrecisionId,
  };
}

/** Optimize across the entire selected group in slot order, even when a
 * normal throughput recommendation would consider smaller subsets. */
export function simulateSplitLimit(
  rig: RigSpec, model: ModelPreset, config: RigRunConfig,
  hostLayers: number | 'auto' = config.offloadMode === 'vram_only' ? 0 : 'auto',
  request?: PreloadGroupRequest,
) {
  const setup = orderedSplitRig(rig, config);
  if (!setup || config.offloadMode === 'cpu_only' ||
      rig.gpus.some(({ customBandwidthGBs: bw }) =>
        bw !== undefined && (!Number.isFinite(bw) || bw <= 0)) ||
      (config.offloadMode === 'vram_only' && hostLayers !== 0))
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  return planSplitLimit(model, setup, hostLayers, request);
}

function gpuSubset(
  rig: RigSpec, model: ModelPreset, config: RigRunConfig, topology?: ResolvedRigTopology,
  contextLength?: number,
) {
  const setup = orderedSplitRig(rig, config, topology);
  if (!setup || config.offloadMode === 'cpu_only' ||
      rig.gpus.some(({ customBandwidthGBs: bw }) =>
        bw !== undefined && (!Number.isFinite(bw) || bw <= 0)))
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  return planGpuSubset(model, setup, config.offloadMode !== 'vram_only', !!config.forceAllGpus, contextLength);
}

/** Best nominal length over eligible nonempty ordered GPU groups. Unlike
 * simulateSplitLimit, idle slots are allowed unless forceAllGpus is set.
 * Re-simulate this length to obtain the selected launch and its fixed limit. */
export function simulateGpuSubsetLimit(rig: RigSpec, model: ModelPreset, config: RigRunConfig) {
  return gpuSubset(rig, model, config);
}

/** Resolve nominal topology for compatibility only. Never sort the cards by speed
 * or select a faster subset behind the caller's measured device bindings. */
export function simulatePreloadSplit(
  rig: RigSpec, model: ModelPreset, config: RigRunConfig, request: PreloadGroupRequest,
  placement?: PreloadPlacement,
) {
  const mode = config.offloadMode ?? 'auto';
  const unsupported = { status: 'unavailable', reason: 'unsupported-profile' } as const;
  const setup = orderedSplitRig(rig, config);
  if (!setup) return unsupported;
  const selected = placement ?? (mode === 'vram_only' ? { hostLayers: 0 } :
    mode === 'cpu_only' ? { hostLayers: model.layers } :
    { hostLayers: 'auto' as const, forceAll: config.forceAllGpus });
  const choice = selected.hostLayers === 'auto' && selected.forceAll === undefined
    ? { ...selected, forceAll: config.forceAllGpus } : selected;
  if ((mode === 'vram_only' && choice.hostLayers !== 0) ||
      (mode === 'cpu_only' && choice.hostLayers !== model.layers) ||
      (config.forceAllGpus && (choice.hostLayers === 'auto' ? !choice.forceAll : choice.hostLayers === model.layers)))
    return unsupported;
  return planPreloadSplit(model, { ...setup, contextLength: config.contextLength }, request, choice);
}

/** A single pre-load observation applies to this capacity query only. */
export function simulatePreloadCapacity(
  rig: RigSpec, model: ModelPreset, config: RigRunConfig, request: PreloadRequest,
) {
  const mode = config.offloadMode ?? 'auto';
  if (rig.gpus.length !== 1 || rig.gpus[0].customVramGB !== undefined ||
      config.engineId !== 'llamacpp' || (config.batchSize ?? 1) !== 1 || config.kvStreaming ||
      (config.speculativeMode ?? 'off') !== 'off' ||
      !['auto', 'vram_only', 'layer_offload', 'cpu_only'].includes(mode)) {
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  }
  const topology = resolveRigTopology(rig);
  if (topology.osSpec.id !== rig.osEnv || rig.osEnv === 'macos_metal' ||
      topology.backendMode !== 'cuda' || !topology.engineEligibility.llamacpp.eligible ||
      topology.activeGpuSlots.length !== 1 || !Number.isFinite(rig.hostRamGB) || rig.hostRamGB < 4) {
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  }
  return planPreloadCapacity(model, {
    gpuId: rig.gpus[0].gpuId, hostRamGB: rig.hostRamGB, usableHostGiB: topology.usableHostRamGB,
    hostLayers: mode === 'vram_only' ? 0 : mode === 'cpu_only' ? model.layers : 'auto',
    contextLength: config.contextLength, quantId: config.quantId, kvPrecisionId: config.kvPrecisionId,
  }, request);
}

/**
 * Full deterministic rig simulation for any RigSpec, ModelPreset, and RigRunConfig.
 */
export function simulateRigRun(
  rig: RigSpec,
  model: ModelPreset,
  config: RigRunConfig,
): RigSimulationResult {
  const topology = resolveRigTopology(rig, config.engineId);
  const slots = topology.activeGpuSlots;
  const primary = simulatePlacement(topology, model, config);
  if (slots.length < 2 || topology.isUnifiedRig || !primary.engine.supportsTensorParallel ||
      primary.resolvedOffloadMode !== 'vram_only') {
    return primary;
  }

  // Basalt's server supports tensor sharding specifically for the two-card
  // Qwen4 NVFP4 pack. A larger rig can still use that pair or a layer split.
  // https://github.com/jesdga95/basalt/blob/main/docs/configuration/gpus.md
  const basalt = config.engineId === 'basalt';
  if (config.forceAllGpus && !(basalt && slots.length === 2)) return primary;
  if (basalt && basaltPack(model, config.engineId, config.quantId)?.basalt?.quantId !== 'nvfp4') return primary;
  if (!basalt && !topology.tpTopologyEligible && primary.parallelismMode !== 'tensor_parallel') return primary;
  const ordered = slots.filter(s => !basalt || s.gpu.computeCapability === 'sm_120').sort(byGpuSpeed);

  // Compare one bandwidth-ordered prefix per supported width. Reuse the
  // original topology for display reserves, idle power and launch ordinals,
  // but recompute workspace, KV replication and timings for each width.
  let best = primary;
  const maxWidth = basalt ? Math.min(2, ordered.length) : ordered.length - 1;
  for (let width = basalt ? 2 : 1; width <= maxWidth; width++) {
    if ((!basalt && width === primary.usedSlotIndices.length) ||
        model.numHeads % width !== 0 || tensorIssue(model, width)) continue;
    const participants = ordered.slice(0, width);
    if (participants.some(s => getSlotEffectiveCapGB(s, primary.engine, config.gpuMemUtil) *
        width < primary.gpuWeightsGB)) continue;
    const next = simulatePlacement(topology, model, config, participants);
    if (!next.engineCompatible || next.status === 'oom' || next.resolvedOffloadMode !== 'vram_only' ||
        next.usedSlotIndices.length !== width || (width > 1 && next.parallelismMode !== 'tensor_parallel') ||
        next.slotAllocations.some(a => a.allocatedGB > a.usableVramGB)) continue;
    if (best.engineCompatible && best.status !== 'oom') {
      if (next.requiredHostRamGB > best.requiredHostRamGB || next.nvmeTableGB > best.nvmeTableGB ||
          next.nvmeExpertSpillGB > best.nvmeExpertSpillGB) continue;
      if (next.estimatedTokPerSec < best.estimatedTokPerSec ||
          (next.estimatedTokPerSec === best.estimatedTokPerSec && width >= best.usedSlotIndices.length)) continue;
    }
    best = next;
  }
  return best;
}

function simulatePlacement(
  topology: ResolvedRigTopology,
  model: ModelPreset,
  config: RigRunConfig,
  candidate?: readonly ResolvedGpuSlot[],
): RigSimulationResult {
  const { rig } = topology;
  const participants = candidate ?? topology.activeGpuSlots;
  const engine = getInferenceEngine(config.engineId);
  const batchSize = Math.max(1, Math.round(config.batchSize ?? 1));
  const contextLength = engine.id === 'llamacpp'
    ? llamaRequestLength(config.contextLength) : Math.max(256, Math.round(config.contextLength));
  const promptTokens = Math.max(
    1,
    Math.min(contextLength, Math.round(config.promptTokens ?? contextLength)),
  );
  const forceAllGpus = Boolean(config.forceAllGpus);
  const requestedSpecMode: SpeculativeMode = config.speculativeMode ?? 'off';
  const speculativeWorkload: SpeculativeWorkload = config.speculativeWorkload ?? 'code';
  const cpuExperts = engine.id === 'llamacpp' && model.isMoE && !topology.isCpuOnlyRig &&
    !topology.isUnifiedRig ? rig.cpuExpertLayers : undefined;
  const requestedOffloadMode: OffloadMode = cpuExperts !== undefined
    ? 'moe_cpu_offload' : config.offloadMode ?? 'auto';

  const warnings: string[] = [...topology.warnings];
  const advisories: string[] = [];

  // 1. Single-source-of-truth weight buckets
  const pack = basaltPack(model, engine.id, config.quantId)?.basalt;
  const kernelQuant = pack?.quantId === 'mxfp8' ? 'fp8' : pack?.quantId ?? config.quantId;
  const buckets = computeLabWeightBuckets(model, config.quantId, engine.id);
  const labQuant = getLabQuantFormat(config.quantId);

  const expertModeError = cpuExperts !== undefined && !validCpuExperts(model, cpuExperts)
    ? 'This model does not support the requested CPU expert placement.'
    : !model.isMoE &&
    (requestedOffloadMode === 'moe_cache' || requestedOffloadMode === 'moe_cpu_offload')
    ? 'Expert placement requires a mixture-of-experts model.' : null;
  const parallelIssue = engine.id === 'llamacpp'
    ? llamaParallelIssue(contextLength, batchSize, model.maxContext) : null;
  const concurrent = engine.id === 'llamacpp' && batchSize > 1;
  const artifactError = parallelIssue ??
    basaltIssue(model, engine.id, config.quantId, config.kvPrecisionId, batchSize, contextLength) ??
    ggufIssue(model, engine.id, config.quantId, batchSize, contextLength) ??
    (model.gguf && requestedSpecMode !== 'off' ? 'Speculative decoding requires a separate verified artifact.' : null);
  const cacheIssue = engine.id === 'llamacpp' ? llamaPlanIssue(model, config.kvPrecisionId) : null;
  const unsupportedFormat = artifactError ?? expertModeError ?? modelIssue(engine.id, model.isMoE) ??
    formatIssue(engine, labQuant, config.kvPrecisionId, model, topology.backendMode) ??
    cacheIssue;
  if (unsupportedFormat) warnings.push(unsupportedFormat);
  if (topology.backendMode === 'vulkan') {
    advisories.push('Vulkan uses a generic GPU throughput estimate. Driver and kernel performance can vary. Verify the selected devices with --list-devices.');
  }

  // 2. Validate speculative decoding eligibility & compute head VRAM footprint BEFORE sizing hotExpertCacheGB
  let effectiveSpecMode: SpeculativeMode = requestedSpecMode;
  let draftTokens = 0;

  if (requestedSpecMode === 'mtp') {
    if (model.mtpHeads <= 0) {
      effectiveSpecMode = 'off';
      warnings.push(
        `${model.shortName} has no native MTP heads; MTP speculative decoding disabled.`,
      );
    } else if (!engine.speculative.supportsMtp) {
      effectiveSpecMode = 'off';
      warnings.push(
        `${engine.shortLabel} does not support native MTP speculative decoding.`,
      );
    } else {
      const maxDraft = Math.max(1, engine.speculative.maxMtpDraftTokens);
      draftTokens = clamp(config.mtpDraftTokens ?? maxDraft, 1, maxDraft);
    }
  } else if (requestedSpecMode === 'dflash') {
    if (!model.supportsDflash) {
      effectiveSpecMode = 'off';
      warnings.push(
        `${model.shortName} does not have a supported DFlash block-diffusion drafter; DFlash disabled.`,
      );
    } else if (!engine.speculative.supportsDflash) {
      effectiveSpecMode = 'off';
      warnings.push(
        `${engine.shortLabel} does not support DFlash speculative decoding.`,
      );
    } else if (engine.id === 'llamacpp' && topology.osSpec.id === 'macos_metal') {
      effectiveSpecMode = 'off';
      warnings.push(
        `DFlash block-diffusion verification in llama.cpp requires CUDA or discrete GPU kernels; use MLX or MTP on Apple Silicon.`,
      );
    } else {
      const defaultDflash = pack ? 7 : engine.speculative.supportsDflash2 ? 6 : 4;
      draftTokens = clamp(config.mtpDraftTokens ?? defaultDflash, 1, 12);
    }
  }

  if (engine.id === 'llamacpp' && effectiveSpecMode === 'dflash') {
    advisories.push('DFlash2 requires a matching draft GGUF. Its availability and size are unverified. Draft memory and speed are estimates.');
  }

  // The two packaged draft heads are excluded from text weights. Only the
  // selected one is loaded. Generic checkpoints still use a size estimate.
  const mtpHeadVramGB = pack
    ? (effectiveSpecMode === 'off' ? 0 : (effectiveSpecMode === 'mtp' ? pack.mtpBytes : pack.dflashBytes) / GIB)
    : computeSpeculativeHeadVramGB(model, effectiveSpecMode, buckets.activeBpw, buckets.nonExpertActiveBpw);

  // 3. KV cache & SSM fixed state
  const effectivePrefixShare =
    !concurrent && engine.supportsPrefixCache && batchSize > 1
      ? clamp(config.prefixCacheShare ?? 0, 0, 0.85)
      : 0;
  const fixedSsmStateGB = computeFixedSsmStateGB(model, batchSize, effectivePrefixShare);
  const pagingMult = 1 + engine.kvPagingOverheadPct / 100;
  const packedCacheBytes = pack && basaltCacheBytes(config.kvPrecisionId);
  // Allocation rounds up for concurrent slots and paged caches. Decode only
  // reads occupied positions, including the model's local windows and fixed state.
  const cacheAt = (length: number, replication = 1, occupied = false) => {
    const multiplier = replication * (occupied ? 1 : pagingMult);
    if (packedCacheBytes) {
      const copies = batchSize - (batchSize - 1) * effectivePrefixShare;
      return (packedCacheBytes * length * copies * multiplier) / GIB + fixedSsmStateGB;
    }
    return estimateCacheBytes(model, {
      length: concurrent && !occupied ? llamaCacheLength(length) : length,
      batch: batchSize,
      precision: config.kvPrecisionId,
      prefixShare: effectivePrefixShare,
      multiplier,
    }).allocatedBytes / GIB;
  };

  // 4. Determine effective GPU pool & engine compatibility
  const canHostRamOffloadTable =
    !topology.isCpuOnlyRig && !topology.isUnifiedRig && requestedOffloadMode !== 'cpu_only';
  const fullRigEligibility = topology.engineEligibility[engine.id];

  // Basalt uses a single device or a layer split on discrete cards unless
  // the validated Qwen4 pair above is being evaluated. Keep the separate
  // pooled-node scaling model for existing unified-memory clusters.
  const allowTensor = engine.supportsTensorParallel &&
    (engine.id !== 'basalt' || candidate?.length === 2 ||
      (topology.isUnifiedRig && !isQwenBasalt(model, engine.id)));
  const fullTpEligible = allowTensor && participants.length > 1 &&
    model.numHeads % participants.length === 0 &&
    (candidate ? evaluateEngineEligibility(topology, engine.id, participants).fullMultiGpuSpanEligible
      : topology.tpTopologyEligible);

  // Estimate initial GPU pool capacity for mode resolution
  const totalRigEffectiveCapGB = topology.isCpuOnlyRig
    ? topology.totalUsableVramGB
    : participants.reduce(
        (acc, s) => acc + getSlotEffectiveCapGB(s, engine, config.gpuMemUtil),
        0,
      );

  const initialGpuCount = Math.max(1, participants.length);
  const initialTpKvRep =
    fullTpEligible &&
    model.attentionType !== 'mla' &&
    initialGpuCount > model.numKvHeads
      ? initialGpuCount / model.numKvHeads
      : 1;
  const initialKvGB = cacheAt(contextLength, initialTpKvRep);
  // Retain hypothetical memory arithmetic for historical manual links only.
  const hypothetical = canHostRamOffloadTable && engine.id === 'llamacpp' && Boolean(config.kvStreaming);
  const canStreamKv = hypothetical ||
    (canHostRamOffloadTable && engine.supportsKvRamStreaming && Boolean(config.kvStreaming));
  const isKvStreamingActive = canStreamKv && contextLength > STRATA_KV_RESIDENT_TOKENS;
  if (hypothetical) warnings.push(HYPOTHETICAL_KV_SPLIT);
  const initialResidentKvGB = isKvStreamingActive
    ? Math.min(
        initialKvGB,
        cacheAt(STRATA_KV_RESIDENT_TOKENS, initialTpKvRep),
      )
    : initialKvGB;
  const initialRuntimeGB = computeRuntimeOverheadGB(
    model,
    engine,
    contextLength,
    batchSize,
    initialGpuCount,
    topology.isUnifiedRig,
    topology.isCpuOnlyRig,
  );

  // Resolve a single llama.cpp card before selecting offload mode. Using the
  // stored checkpoint size here would put the input embedding on the GPU.
  const planOne = (slot: ResolvedGpuSlot, hostLayers: number | 'auto') =>
    engine.id === 'llamacpp' && effectiveSpecMode === 'off' &&
    !unsupportedFormat && !canStreamKv && !slot.isUnified && !slot.isCpuOnly
      ? planSingleLlama({
          gpu: slot.gpu,
          model, weights: buckets, hostLayers, batchSize, hostGiB: topology.usableHostRamGB,
          precision: config.kvPrecisionId, baseGiB: engine.vramRuntimeOverheadGB, contextLength,
          budget: deviceBudget(slot.rawVramGB, Math.min(slot.osReserveGB, slot.rawVramGB - 0.5), 1),
        })
      : null;
  let singleLlama = topology.activeGpuSlots.length === 1 && fullRigEligibility.eligible &&
      (requestedOffloadMode === 'auto' || requestedOffloadMode === 'layer_offload' ||
       requestedOffloadMode === 'vram_only' || requestedOffloadMode === 'cpu_only')
    ? planOne(topology.activeGpuSlots[0], requestedOffloadMode === 'vram_only' ? 0
        : requestedOffloadMode === 'cpu_only' ? model.layers : 'auto')
    : null;

  // 5. Resolve offload mode ('auto' -> concrete physical execution mode)
  let resolvedOffloadMode: Exclude<OffloadMode, 'auto'>;
  let effectiveOffloadTables = Boolean(config.offloadTables);

  if (topology.isCpuOnlyRig || requestedOffloadMode === 'cpu_only') {
    resolvedOffloadMode = 'cpu_only';
  } else if (
    topology.isUnifiedRig &&
    (requestedOffloadMode === 'layer_offload' ||
      requestedOffloadMode === 'moe_cache' ||
      requestedOffloadMode === 'moe_cpu_offload')
  ) {
    resolvedOffloadMode = 'vram_only';
    advisories.push('The CPU and GPU use shared memory. Moving layers or experts to the CPU frees no capacity.');
  } else if (singleLlama) {
    resolvedOffloadMode = !singleLlama.gpuLayers
      ? 'cpu_only'
      : singleLlama.hostLayers ? 'layer_offload' : 'vram_only';
  } else if (requestedOffloadMode !== 'auto') {
    resolvedOffloadMode = requestedOffloadMode;
  } else {
    // Auto mode selection
    const fullVramNeeded =
      buckets.totalWeightsGB -
      (effectiveOffloadTables && buckets.sparseTableGB > 0 ? buckets.sparseTableGB : 0) +
      initialResidentKvGB +
      initialRuntimeGB +
      mtpHeadVramGB;

    if (fullVramNeeded <= totalRigEffectiveCapGB) {
      resolvedOffloadMode = 'vram_only';
    } else if (
      buckets.sparseTableGB > 0 &&
      !effectiveOffloadTables &&
      engine.supportsTablePlacement &&
      canHostRamOffloadTable &&
      fullVramNeeded - buckets.sparseTableGB <= totalRigEffectiveCapGB
    ) {
      effectiveOffloadTables = true;
      resolvedOffloadMode = 'vram_only';
      advisories.push(
        `Auto-offloaded ${round1(buckets.sparseTableGB)} GB O(1) sparse lookup table to Host RAM so core weights fit 100% in VRAM.`,
      );
    } else if (
      model.isMoE &&
      canHostRamOffloadTable &&
      buckets.routedExpertsGB > 0.05 &&
      engine.supportsDynamicMoeCache
    ) {
      resolvedOffloadMode = 'moe_cache';
      if (buckets.sparseTableGB > 0 && engine.supportsTablePlacement) effectiveOffloadTables = true;
    } else if (
      model.isMoE &&
      canHostRamOffloadTable &&
      buckets.routedExpertsGB > 0.05 &&
      engine.supportsMoeExpertOffload
    ) {
      resolvedOffloadMode = 'moe_cpu_offload';
      if (buckets.sparseTableGB > 0 && engine.supportsTablePlacement) effectiveOffloadTables = true;
    } else if (canHostRamOffloadTable && engine.supportsCpuLayerOffload) {
      resolvedOffloadMode = 'layer_offload';
      if (buckets.sparseTableGB > 0 && engine.supportsTablePlacement) effectiveOffloadTables = true;
    } else {
      resolvedOffloadMode = 'vram_only';
    }
  }

  // KTransformers always runs routed experts on CPU AMX/AVX-512 when MoE + discrete GPU
  if (
    engine.id === 'ktransformers' &&
    requestedOffloadMode === 'auto' &&
    model.isMoE &&
    canHostRamOffloadTable &&
    buckets.routedExpertsGB > 0.05
  ) {
    resolvedOffloadMode = 'moe_cpu_offload';
  }

  // Validate requested MoE / offload modes against engine capabilities
  if (resolvedOffloadMode === 'moe_cache' && (!model.isMoE || !canHostRamOffloadTable || !engine.supportsDynamicMoeCache)) {
    warnings.push(
      `Dynamic MoE VRAM caching requires a discrete GPU, a sparse MoE model, and a streaming engine (Strata, Basalt, llama.cpp ClassLRU, or ExLlamaV3).`,
    );
  }

  // Choose a CPU prefix against individual GPU budgets before the legacy
  // pooled overflow heuristic can place weights without their KV cache.
  const splitRequest = topology.activeGpuSlots.length > 1 && !topology.isUnifiedRig &&
    !topology.isCpuOnlyRig && fullRigEligibility.eligible && fullRigEligibility.fullMultiGpuSpanEligible &&
    engine.id === 'llamacpp' && effectiveSpecMode === 'off' &&
    !unsupportedFormat && !canStreamKv && uniformAttention(model) && !buckets.sparseTableGB
    ? {
        model, weights: buckets, devices: topology.activeGpuSlots, engine, contextLength, batchSize,
        repairLayerSplit: true,
        precision: config.kvPrecisionId, prefixShare: effectivePrefixShare,
        utilization: config.gpuMemUtil ?? 0.9, hostGiB: topology.usableHostRamGB,
      }
    : null;
  const selection = splitRequest && !forceAllGpus && requestedOffloadMode !== 'cpu_only' && resolvedOffloadMode !== 'moe_cpu_offload'
    ? gpuSubset(rig, model, { ...config, batchSize, speculativeMode: effectiveSpecMode }, topology, contextLength)
    : null;
  const chosen = selection?.status === 'planned' ? selection : null;
  // An exhausted GPU search says nothing about the whole-host command.
  // Try it explicitly before falling back to a failed GPU diagnosis.
  const hostFallback = selection?.status === 'infeasible' && splitRequest &&
      requestedOffloadMode !== 'vram_only'
    ? planDenseDevices({ ...splitRequest, hostLayers: model.layers }) : null;
  let mixedPlan: DevicePlan | null = null;
  if (chosen) {
    if ('devices' in chosen.plan) mixedPlan = chosen.plan;
    else singleLlama = chosen.plan;
  } else if (hostFallback && hostFallback.status !== 'oom') {
    mixedPlan = hostFallback;
  } else if (splitRequest) {
    if (resolvedOffloadMode === 'cpu_only')
      mixedPlan = planDenseDevices({ ...splitRequest, hostLayers: model.layers });
    else if (resolvedOffloadMode === 'layer_offload')
      mixedPlan = autoLlamaSplit(splitRequest, forceAllGpus);
  }

  // 6. Memory Tiering & Packing
  let offloadedTableGB = 0;
  let ssdOffloadedTableGB = 0;
  let gpuWeightsGB = buckets.totalWeightsGB;
  let vramKvGB = initialKvGB;
  let ramStreamedKvGB = 0;
  let vramReserveGB = 0;
  let hotExpertCacheGB = model.isMoE ? buckets.routedExpertsGB : 0;
  let coldExpertsGB = 0;
  let hotExpertFraction = 1;
  let expertCacheHitRate = 1;
  let offloadLayersUsed = 0;
  let moeOffloadLayersUsed = 0;
  let requiredHostRamGB = 0;
  let ramResidentTableGB = 0;
  let nvmeTableGB = 0;
  let nvmeExpertSpillGB = 0;
  let hostRamOom = false;
  // Basalt locks the whole table in RAM or reads rows directly from SSD.
  const tableInRam = (available: number) =>
    pack && offloadedTableGB > available ? 0 : Math.min(offloadedTableGB, available);

  // Helper to evaluate GPU runtime for a specific count of used GPUs
  const computeFinalRuntimeForCount = (n: number) =>
    computeRuntimeOverheadGB(
      model,
      engine,
      contextLength,
      batchSize,
      n,
      topology.isUnifiedRig,
      resolvedOffloadMode === 'cpu_only',
    );

  // Sparse table placement
  if (buckets.sparseTableGB > 0) {
    if (
      canHostRamOffloadTable &&
      (effectiveOffloadTables ||
        (engine.supportsTablePlacement && (resolvedOffloadMode === 'moe_cache' || resolvedOffloadMode === 'moe_cpu_offload')) ||
        engine.id === 'basalt' ||
        engine.id === 'strata')
    ) {
      offloadedTableGB = buckets.sparseTableGB;
    } else if (!canHostRamOffloadTable && effectiveOffloadTables) {
      ssdOffloadedTableGB = buckets.sparseTableGB;
      nvmeTableGB = buckets.sparseTableGB;
    }
  }

  // Preliminary VRAM workload before fast-subset packing (for vram_only we pack all weights+KV+runtime+mtp)
  let runtimeOverheadGB = computeFinalRuntimeForCount(initialGpuCount);
  let kvCacheGB = initialKvGB;
  let placement: PackedPlacement;

  const cpuPlacement = (): PackedPlacement => ({
    usedSlots: [],
    excludedSlots: topology.activeGpuSlots,
    fastSubsetActive: false,
    allocations: [],
    tensorSplitPcts: [],
    tensorSplitArg: null,
    rawHarmonicBwGBs: 0,
    effectiveHarmonicBwGiBs: 0,
  });
  const packSplit = (plan: DevicePlan) => {
    offloadLayersUsed = plan.hostLayers;
    if (plan.hostLayers === model.layers) {
      resolvedOffloadMode = 'cpu_only';
      return cpuPlacement();
    }
    resolvedOffloadMode = plan.hostLayers ? 'layer_offload' : 'vram_only';
    coldExpertsGB = (buckets.gguf?.blockOffsets[offloadLayersUsed] ??
      Math.round(buckets.transformerLayersGB * GIB * offloadLayersUsed / model.layers)) / GIB;
    // Preserve original slot order and membership. applyDevicePlan replaces
    // provisional shares with checked allocations before reporting a result.
    return packWorkloadFastestFirst(topology.activeGpuSlots, plan.requiredBytes / GIB,
      engine, config.gpuMemUtil, true, false, topology.backendDecodeEfficiency);
  };

  if (chosen) {
    const plan = chosen.plan;
    offloadLayersUsed = plan.hostLayers;
    resolvedOffloadMode = plan.hostLayers ? 'layer_offload' : 'vram_only';
    coldExpertsGB = 'gpuLayers' in plan
      ? (plan.host.weightsBytes - plan.inputBytes) / GIB
      : (buckets.gguf?.blockOffsets[plan.hostLayers] ??
          Math.round(buckets.transformerLayersGB * GIB * plan.hostLayers / model.layers)) / GIB;
    placement = selectedCudaPlacement(topology.activeGpuSlots, chosen.slotIndices);
  } else if (mixedPlan) {
    placement = packSplit(mixedPlan);
  } else if (resolvedOffloadMode === 'cpu_only') {
    offloadLayersUsed = singleLlama?.hostLayers ?? 0;
    gpuWeightsGB = Math.max(0, buckets.totalWeightsGB - ssdOffloadedTableGB);
    vramKvGB = cacheAt(contextLength);
    kvCacheGB = vramKvGB;
    runtimeOverheadGB = computeFinalRuntimeForCount(1);
    requiredHostRamGB = gpuWeightsGB + vramKvGB + runtimeOverheadGB + mtpHeadVramGB;
    placement = cpuPlacement();
  } else {
    // Check if workload fits on a single fastest GPU (for fast-subset runtime accuracy)
    const singleGpuRuntimeGB = computeFinalRuntimeForCount(1);
    const singleGpuKvGB = isKvStreamingActive
      ? Math.min(
          cacheAt(contextLength),
          cacheAt(STRATA_KV_RESIDENT_TOKENS),
        )
      : cacheAt(contextLength);
    const singleGpuWorkloadGB =
      Math.max(0, buckets.totalWeightsGB - offloadedTableGB - ssdOffloadedTableGB) +
      singleGpuKvGB +
      singleGpuRuntimeGB +
      mtpHeadVramGB;

    const prelimWorkloadGB =
      resolvedOffloadMode === 'vram_only'
        ? singleGpuWorkloadGB <=
            Math.max(...participants.map((s) => getSlotEffectiveCapGB(s, engine, config.gpuMemUtil))) *
              0.985 &&
          !forceAllGpus
          ? singleGpuWorkloadGB
          : Math.max(0, buckets.totalWeightsGB - offloadedTableGB - ssdOffloadedTableGB) +
            initialResidentKvGB +
            runtimeOverheadGB +
            mtpHeadVramGB
        : totalRigEffectiveCapGB; // Offload/streaming modes utilize available GPU pool

    placement = packWorkloadFastestFirst(
      topology.activeGpuSlots,
      prelimWorkloadGB,
      engine,
      config.gpuMemUtil,
      forceAllGpus,
      fullTpEligible,
      topology.backendDecodeEfficiency,
      participants,
    );

    // Recompute exact runtime & KV for the ACTUAL used GPU count (e.g. 1 GPU if fast-subset activated!)
    const usedCount = Math.max(1, placement.usedSlots.length);
    const usedSubHomogeneous =
      usedCount <= 1 ||
      (new Set(placement.usedSlots.map((s) => s.gpu.vendor)).size === 1 &&
        Math.min(...placement.usedSlots.map((s) => s.usableVramGB)) /
          Math.max(...placement.usedSlots.map((s) => s.usableVramGB)) >=
          TP_MIN_VRAM_RATIO &&
        Math.min(...placement.usedSlots.map((s) => s.bandwidthGBs)) /
          Math.max(...placement.usedSlots.map((s) => s.bandwidthGBs)) >=
          TP_MIN_BW_RATIO);
    const actualTpEligible =
      usedCount > 1 &&
      usedSubHomogeneous &&
      allowTensor &&
      model.numHeads % usedCount === 0;
    const actualTpKvRep =
      actualTpEligible && model.attentionType !== 'mla' && usedCount > model.numKvHeads
        ? usedCount / model.numKvHeads
        : 1;

    kvCacheGB = cacheAt(contextLength, actualTpKvRep);
    if (isKvStreamingActive) {
      const residentKvGB =
        cacheAt(STRATA_KV_RESIDENT_TOKENS, actualTpKvRep);
      vramKvGB = Math.min(kvCacheGB, residentKvGB);
      ramStreamedKvGB = Math.max(0, kvCacheGB - vramKvGB);
    } else {
      vramKvGB = kvCacheGB;
      ramStreamedKvGB = 0;
    }
    runtimeOverheadGB = computeFinalRuntimeForCount(usedCount);

    const usedVramPoolGB = placement.usedSlots.reduce(
      (acc, s) => acc + getSlotEffectiveCapGB(s, engine, config.gpuMemUtil),
      0,
    );

    // Now compute exact memory placement for the resolved offload mode
    // Multi-GPU Strata helper mode duplicates shared non-expert buffers + CUDA workspace on each helper card,
    // and 256K+ KV streaming allocates extra page-table/QSA staging workspace on Strata.
    const activePlacedSlots = placement.usedSlots;
    const strataMultiGpuReplicaGB =
      engine.id === 'strata' && activePlacedSlots.length > 1
        ? (activePlacedSlots.length - 1) * (buckets.nonExpertWeightsGB * 0.85 + 1.35)
        : 0;
    const strata256kStagingGB =
      engine.id === 'strata' && contextLength >= 262144 && isKvStreamingActive ? 3.4 : 0;

    // On dual-GPU Strata with a PCIe x4 helper card (<=4.5 GB/s), Strata prioritizes loading experts into
    // the primary x16 slot and conservatively caps expert fill on the slow x4 helper (order-invariant via link BW).
    const computeStrataSlowHelperCapGB = (mtpCostGB: number): number | null => {
      if (engine.id !== 'strata' || activePlacedSlots.length <= 1) return null;
      const slowHelpers = activePlacedSlots.filter((s) => s.effectiveLinkBwGBs <= 4.5);
      const fastPrimaries = activePlacedSlots.filter((s) => s.effectiveLinkBwGBs > 4.5);
      if (slowHelpers.length === 0 || fastPrimaries.length === 0) return null;
      const perPrimaryFloor =
        buckets.nonExpertWeightsGB +
        vramKvGB +
        runtimeOverheadGB / activePlacedSlots.length +
        mtpCostGB +
        strata256kStagingGB;
      const perHelperFloor =
        buckets.nonExpertWeightsGB * 0.85 + 1.35 + runtimeOverheadGB / activePlacedSlots.length;
      const primaryBudget = fastPrimaries.reduce(
        (acc, s) =>
          acc +
          Math.max(
            0,
            getSlotEffectiveCapGB(s, engine, config.gpuMemUtil) - vramReserveGB - perPrimaryFloor,
          ),
        0,
      );
      const helperBudget = slowHelpers.reduce(
        (acc, s) =>
          acc +
          Math.max(0, getSlotEffectiveCapGB(s, engine, config.gpuMemUtil) - perHelperFloor) * 0.62,
        0,
      );
      return primaryBudget + helperBudget;
    };

    if (resolvedOffloadMode === 'moe_cache' && model.isMoE && buckets.routedExpertsGB > 0.05) {
      // CRITICAL: Deduct MTP / DFlash head VRAM BEFORE sizing hotExpertCacheGB!
      const pinnedFloorWithoutReserve =
        buckets.nonExpertWeightsGB +
        vramKvGB +
        runtimeOverheadGB +
        mtpHeadVramGB +
        strataMultiGpuReplicaGB +
        strata256kStagingGB;
      vramReserveGB = Math.min(STRATA_VRAM_RESERVE_GB, usedVramPoolGB * 0.08);
      const slowHelperCap = computeStrataSlowHelperCapGB(mtpHeadVramGB);

      if (pinnedFloorWithoutReserve > usedVramPoolGB) {
        hotExpertCacheGB = 0;
        coldExpertsGB = buckets.routedExpertsGB;
        hotExpertFraction = 0;
        expertCacheHitRate = 0;
        gpuWeightsGB = buckets.nonExpertWeightsGB + strataMultiGpuReplicaGB + strata256kStagingGB;
      } else if (
        slowHelperCap === null &&
        pinnedFloorWithoutReserve + buckets.routedExpertsGB <= usedVramPoolGB
      ) {
        hotExpertCacheGB = buckets.routedExpertsGB;
        coldExpertsGB = 0;
        hotExpertFraction = 1;
        expertCacheHitRate = 1;
        gpuWeightsGB =
          buckets.nonExpertWeightsGB +
          buckets.routedExpertsGB +
          strataMultiGpuReplicaGB +
          strata256kStagingGB;
      } else {
        const rawAvailableForCache = Math.max(
          0,
          usedVramPoolGB - vramReserveGB - pinnedFloorWithoutReserve,
        );
        const availableForCache =
          slowHelperCap !== null
            ? Math.min(rawAvailableForCache, slowHelperCap)
            : rawAvailableForCache;
        hotExpertCacheGB = Math.min(buckets.routedExpertsGB, availableForCache);
        coldExpertsGB = Math.max(0, buckets.routedExpertsGB - hotExpertCacheGB);
        hotExpertFraction =
          buckets.routedExpertsGB > 0 ? hotExpertCacheGB / buckets.routedExpertsGB : 1;
        expertCacheHitRate = computeZipfianExpertHitRate(
          hotExpertFraction,
          model.numExperts,
          model.expertsPerTok,
        );
        gpuWeightsGB =
          buckets.nonExpertWeightsGB +
          hotExpertCacheGB +
          strataMultiGpuReplicaGB +
          strata256kStagingGB;
      }

      // Host RAM + SSD tiering for cold experts + streamed KV + sparse lookup tables
      const pinnedExpertsAndKvRamGB =
        (coldExpertsGB > 0.05 ? buckets.routedExpertsGB : 0) + ramStreamedKvGB;
      const ramForExperts = Math.min(topology.usableHostRamGB, pinnedExpertsAndKvRamGB);
      nvmeExpertSpillGB = Math.max(0, pinnedExpertsAndKvRamGB - ramForExperts);
      const remainingRamForTable = Math.max(0, topology.usableHostRamGB - ramForExperts);
      ramResidentTableGB = tableInRam(remainingRamForTable);
      if (pack && pinnedExpertsAndKvRamGB > topology.usableHostRamGB) {
        hostRamOom = true;
        nvmeExpertSpillGB = 0;
        warnings.push('Basalt needs enough system RAM for the pinned expert pool and streamed cache.');
      }
      nvmeTableGB = ssdOffloadedTableGB + Math.max(0, offloadedTableGB - ramResidentTableGB);
      requiredHostRamGB = pinnedExpertsAndKvRamGB + ramResidentTableGB;

      if (nvmeExpertSpillGB > 0.1) {
        warnings.push(
          `Host RAM spill: routed expert pool (${round1(pinnedExpertsAndKvRamGB)} GB) exceeds usable Host RAM (${round1(topology.usableHostRamGB)} GB), spilling ${round1(nvmeExpertSpillGB)} GB to ${topology.storageSpec.shortLabel}.`,
        );
      }
    } else if (resolvedOffloadMode === 'moe_cpu_offload' && model.isMoE && buckets.routedExpertsGB > 0.05) {
      const cudaFile = engine.id === 'llamacpp' && buckets.gguf && topology.backendMode === 'cuda' &&
        batchSize === 1 && !ramStreamedKvGB;
      const memory = cudaFile && usedCount === 1
        ? staticExpertMemory(model, contextLength, engine.vramRuntimeOverheadGB) : null;
      // llama.cpp assigns dev_input to CPU before choosing device backends.
      // An untied token embedding needs no second copy for output projection.
      const hostInputGB = engine.id === 'llamacpp' && buckets.gguf && !model.tieWordEmbeddings
        ? buckets.inputEmbeddingGB : 0;
      const pinnedBase = buckets.nonExpertWeightsGB - hostInputGB + vramKvGB +
        (memory?.workspaceGiB ?? runtimeOverheadGB) + mtpHeadVramGB;
      if (cpuExperts !== undefined && validCpuExperts(model, cpuExperts)) {
        moeOffloadLayersUsed = typeof cpuExperts === 'number' ? cpuExperts : model.layers;
      } else if (engine.id === 'ktransformers') {
        // KTransformers executes all routed MoE experts on CPU AMX/AVX-512 while pinning attention/MLA & shared layers on GPU
        moeOffloadLayersUsed = model.layers;
      } else {
        const overflow = Math.max(0, pinnedBase + buckets.routedExpertsGB - usedVramPoolGB);
        if (overflow > 0 && buckets.routedExpertPerLayerGB > 0.005) {
          // A prefix can contain a different mix of quantizations than the rest of the file.
          while (moeOffloadLayersUsed < model.layers &&
              buckets.routedExpertsGB * cpuExpertFraction(model, moeOffloadLayersUsed) < overflow + 0.2)
            moeOffloadLayersUsed++;
        }
      }
      const inputGiB = moeOffloadLayersUsed ? hostInputGB : 0;
      if (memory && moeOffloadLayersUsed) runtimeOverheadGB = memory.workspaceGiB;
      const cpuShare = cpuExpertFraction(model, cpuExperts === 'gate' ? 'gate' : moeOffloadLayersUsed);
      const offloadedMoeGB = buckets.routedExpertsGB * cpuShare;
      hotExpertCacheGB = Math.max(0, buckets.routedExpertsGB - offloadedMoeGB);
      coldExpertsGB = offloadedMoeGB;
      hotExpertFraction = 1 - cpuShare;
      expertCacheHitRate = hotExpertFraction;
      gpuWeightsGB = Math.max(
        0,
        buckets.totalWeightsGB - offloadedTableGB - ssdOffloadedTableGB - offloadedMoeGB - inputGiB,
      );
      const pinnedRamGB = offloadedMoeGB + inputGiB + ramStreamedKvGB;
      requiredHostRamGB = pinnedRamGB + offloadedTableGB;
      const ramForMoe = Math.min(topology.usableHostRamGB, pinnedRamGB);
      nvmeExpertSpillGB = Math.max(0, pinnedRamGB - ramForMoe);
      ramResidentTableGB = Math.min(offloadedTableGB, Math.max(0, topology.usableHostRamGB - ramForMoe));
      nvmeTableGB = ssdOffloadedTableGB + Math.max(0, offloadedTableGB - ramResidentTableGB);
      if (pinnedRamGB > topology.usableHostRamGB) {
        hostRamOom = true;
        warnings.push(
          `Host RAM overflow: pinned CPU tensors (${round1(pinnedRamGB)} GB) exceed usable Host RAM (${round1(topology.usableHostRamGB)} GB) by ${round1(nvmeExpertSpillGB)} GB. Upgrade Host RAM or switch to dynamic MoE streaming.`,
        );
      }
    } else if (singleLlama) {
      offloadLayersUsed = singleLlama.hostLayers;
      coldExpertsGB = (singleLlama.host.weightsBytes - singleLlama.inputBytes) / GIB;
      requiredHostRamGB = singleLlama.host.requiredBytes / GIB;
    } else if (resolvedOffloadMode === 'layer_offload') {
      const baseVram =
        Math.max(0, buckets.totalWeightsGB - offloadedTableGB - ssdOffloadedTableGB) +
        vramKvGB +
        runtimeOverheadGB +
        mtpHeadVramGB;
      const overflow = Math.max(0, baseVram - usedVramPoolGB);
      offloadLayersUsed =
        overflow > 0 && buckets.weightPerLayerGB > 0.005
          ? Math.min(model.layers, Math.ceil((overflow + 0.2) / buckets.weightPerLayerGB))
          : 0;
      const layerOffloadGB =
        offloadLayersUsed >= model.layers
          ? buckets.transformerLayersGB + buckets.nonLayerGB
          : buckets.weightPerLayerGB * offloadLayersUsed;
      coldExpertsGB = layerOffloadGB;
      gpuWeightsGB = Math.max(
        0,
        buckets.totalWeightsGB - offloadedTableGB - ssdOffloadedTableGB - layerOffloadGB,
      );
      requiredHostRamGB = layerOffloadGB + offloadedTableGB + ramStreamedKvGB;
      const ramForLayers = Math.min(topology.usableHostRamGB, layerOffloadGB + ramStreamedKvGB);
      nvmeExpertSpillGB = Math.max(0, layerOffloadGB + ramStreamedKvGB - ramForLayers);
      ramResidentTableGB = Math.min(offloadedTableGB, Math.max(0, topology.usableHostRamGB - ramForLayers));
      nvmeTableGB = ssdOffloadedTableGB + Math.max(0, offloadedTableGB - ramResidentTableGB);
      if (layerOffloadGB + ramStreamedKvGB > topology.usableHostRamGB + 0.1) {
        hostRamOom = true;
        warnings.push(
          `Host RAM overflow: ${offloadLayersUsed} offloaded layers (${round1(layerOffloadGB)} GB) exceed usable Host RAM (${round1(topology.usableHostRamGB)} GB) by ${round1(nvmeExpertSpillGB)} GB. Upgrade Host RAM, use a smaller quant, or add VRAM.`,
        );
      }
    } else {
      // Pure VRAM (with optional RAM-streamed cold KV beyond 32K)
      gpuWeightsGB = Math.max(0, buckets.totalWeightsGB - offloadedTableGB - ssdOffloadedTableGB);
      requiredHostRamGB = offloadedTableGB + ramStreamedKvGB;
      const ramForStreamedKv = Math.min(topology.usableHostRamGB, ramStreamedKvGB);
      ramResidentTableGB = tableInRam(Math.max(0, topology.usableHostRamGB - ramForStreamedKv));
      if (pack) requiredHostRamGB = ramResidentTableGB + ramStreamedKvGB;
      nvmeTableGB = ssdOffloadedTableGB + Math.max(0, offloadedTableGB - ramResidentTableGB);
    }

    // Re-pack final exact GPU workload across active GPUs so slotAllocations & --tensor-split match exact VRAM usage!
    const exactGpuWorkloadGB = singleLlama ? singleLlama.memory.requiredBytes / GIB
      : gpuWeightsGB + vramKvGB + runtimeOverheadGB + mtpHeadVramGB;
    placement = packWorkloadFastestFirst(
      topology.activeGpuSlots,
      exactGpuWorkloadGB,
      engine,
      config.gpuMemUtil,
      forceAllGpus,
      actualTpEligible,
      topology.backendDecodeEfficiency,
      // An admitted pair on a three-card rig must remain a pair when KV
      // and runtime are recalculated. A third rank can invalidate the split.
      actualTpEligible ? placement.usedSlots : participants,
    );
  }

  // The preliminary pooled estimate can hide a local overflow, including
  // a fast subset that only appeared to fit. Never relax a VRAM-only pin.
  if (splitRequest && !chosen && !mixedPlan && requestedOffloadMode === 'auto' && resolvedOffloadMode === 'vram_only') {
    const selected = placement.usedSlots;
    const proposed = selected.length === 1 ? planOne(selected[0], 0)
      : planDenseDevices({ ...splitRequest, devices: selected });
    if (proposed?.status === 'oom') {
      mixedPlan = autoLlamaSplit(splitRequest, forceAllGpus);
      if (mixedPlan) placement = packSplit(mixedPlan);
    }
  }

  // 7. Finalize used slots, precision intersection on used slots, parallelism mode, and advisories
  const usedSlots = placement.usedSlots;
  const excludedSlots = placement.excludedSlots;
  const usedPrecision = computePrecisionIntersection(usedSlots);
  const usedVendors = [...new Set(usedSlots.map((s) => s.gpu.vendor))];
  const subsetEligibility = evaluateEngineEligibility(topology, engine.id, usedSlots);

  if (placement.fastSubsetActive && excludedSlots.length > 0 && resolvedOffloadMode !== 'cpu_only') {
    const usedNames = usedSlots.map((s) => s.gpu.shortName).join(' + ');
    const excludedNames = excludedSlots.map((s) => s.gpu.shortName).join(', ');
    advisories.push(
      chosen
        ? `Fast-subset mode uses ${usedNames} and leaves ${excludedNames} idle. The plan minimizes CPU layers, then GPU count. Bandwidth breaks ties. Using fewer GPUs can leave less headroom. Actual speed depends on the workload and links.`
        : `Fast-subset mode selects ${usedNames} and leaves ${excludedNames} idle. Compare with all GPUs to estimate the effect on speed.`,
    );
  }

  if (chosen && excludedSlots.length) {
    advisories.push('The launch assumes the rig matches the original CUDA device order. Check the visibility mask before running it.');
  }

  // Check if selected engine is compatible with the actually used GPU subset
  const placementError = placementIssue(
    engine,
    offloadedTableGB > 0 || ssdOffloadedTableGB > 0,
    requestedOffloadMode === 'layer_offload',
  );
  if (placementError) warnings.push(placementError);
  const rankError = engine.isServing && !topology.isUnifiedRig ? tensorIssue(model, usedSlots.length) : null;
  if (rankError) warnings.push(rankError);
  const unitIssue = splitRequest && usedSlots.length > 1
    ? llamaSplitIssue(model.layers - offloadLayersUsed, usedSlots.length) : null;
  const denseCandidate = !topology.isUnifiedRig && !topology.isCpuOnlyRig &&
    !model.isMoE && resolvedOffloadMode === 'vram_only' && !requiredHostRamGB && !ssdOffloadedTableGB &&
    !mtpHeadVramGB && effectiveSpecMode === 'off' && !canStreamKv;
  const planUsedDevices = () => planDenseDevices({
    repairLayerSplit: true,
    model, weights: buckets, devices: usedSlots, engine, contextLength, batchSize,
    precision: config.kvPrecisionId, prefixShare: effectivePrefixShare,
    utilization: config.gpuMemUtil ?? 0.9, hostGiB: topology.usableHostRamGB,
  });
  // A final output-only device runs no attention kernels. Resolve the
  // layer plan once so compatibility and the memory ledger agree on slots.
  const layerPlan = mixedPlan ?? (denseCandidate && !unsupportedFormat && !unitIssue &&
    engine.id === 'llamacpp' && usedSlots.length > 1 ? planUsedDevices() : null);
  let attentionIssue: string | null = null;
  if (engine.id === 'llamacpp' && resolvedOffloadMode !== 'cpu_only' && offloadLayersUsed < model.layers &&
      topology.backendMode !== 'vulkan' && usedVendors.length === 1 && usedVendors[0] === 'nvidia') {
    const outputOnly = new Set(layerPlan?.devices.filter(d => d.layerCount === 0).map(d => d.slotIndex));
    for (const slot of usedSlots) {
      if (outputOnly.has(slot.slotIndex)) continue;
      attentionIssue = llamaCudaAttentionIssue(model, slot.gpu);
      if (attentionIssue) break;
    }
  }
  // A zero-block offload proposal still emits a fully resident launch.
  // True expert offload and ClassLRU have different ownership contracts.
  const moeProfile = model.isMoE && engine.id === 'llamacpp' &&
    effectiveSpecMode === 'off' && ((usedSlots.length > 1 && supportsOrderedCudaRig(topology)) ||
      (concurrent && topology.activeGpuSlots.length === 1 && usedSlots.length === 1 &&
       topology.backendMode === 'cuda' && usedSlots[0].gpu.id !== 'custom' &&
       rig.gpus[0].customVramGB === undefined)) &&
    !unsupportedFormat && !config.kvStreaming && !offloadLayersUsed && !moeOffloadLayersUsed &&
    !coldExpertsGB && !requiredHostRamGB && !offloadedTableGB && !ssdOffloadedTableGB &&
    resolvedOffloadMode !== 'cpu_only' && resolvedOffloadMode !== 'moe_cache'
    ? residentMoeProfile(model, config.quantId, config.kvPrecisionId) : null;
  const moePlan = moeProfile && (placement.tensorSplitArg || usedSlots.length === 1) ? planResidentMoe({
    model, engine, precision: config.kvPrecisionId, quantId: config.quantId, devices: usedSlots, batchSize,
    contextLength, hostGiB: topology.usableHostRamGB,
    // Match the Calculator's canonical split on identical cards. The
    // percentage packer may fill just the first GPU on an otherwise tied rig.
    ratios: usedSlots.every(s => s.gpu.id === usedSlots[0].gpu.id &&
      s.bandwidthGBs === usedSlots[0].bandwidthGBs)
      ? undefined : placement.tensorSplitArg?.split(',').map(Number),
    repairLayerSplit: true,
  }) : null;
  const moeIssue = moeProfile && !moePlan
    ? contextLength > moeProfile.ceiling
      ? `This MoE profile supports up to ${moeProfile.ceiling.toLocaleString('en-US')} tokens without context extension.`
      : 'Unable to verify the resident MoE layer split.'
    : null;
  // A CPU prefix can make the first GPU's blocks much smaller than the second's.
  // Check both cards, including the final output unit, before emitting a layer split.
  const splitStaticAt = (length: number) => staticExpertSplit({
    model, placement: cpuExperts ?? moeOffloadLayersUsed, devices: usedSlots,
    cacheGiB: cacheAt(length), workspaceGiB: computeRuntimeOverheadGB(
      model, engine, length, batchSize, usedSlots.length, false, false,
    ),
    contextLength: length, batchSize, prefixShare: effectivePrefixShare,
  });
  const staticSplit = resolvedOffloadMode === 'moe_cpu_offload' && moeOffloadLayersUsed > 0 &&
    engine.id === 'llamacpp' && buckets.gguf && usedSlots.length === 2 && supportsOrderedCudaRig(topology) &&
    batchSize === 1 && !config.kvStreaming && effectiveSpecMode === 'off' &&
    usedSlots.every(s => s.gpu.id === usedSlots[0].gpu.id && s.bandwidthGBs === usedSlots[0].bandwidthGBs)
    ? splitStaticAt(contextLength) : null;
  if (staticSplit) {
    const { ratios, weightsGiB, cacheGiB, workspaceGiB, hostWeightsGiB } = staticSplit;
    gpuWeightsGB = weightsGiB[0] + weightsGiB[1];
    requiredHostRamGB = hostWeightsGiB;
    runtimeOverheadGB = workspaceGiB[0] + workspaceGiB[1];
    const firstPct = Math.round(100 * ratios[0] / (ratios[0] + ratios[1]));
    const allocations = placement.allocations.map(a => {
      const i = usedSlots.findIndex(slot => slot.slotIndex === a.slotIndex);
      if (i < 0) return a;
      const allocatedGB = weightsGiB[i] + cacheGiB[i] + workspaceGiB[i];
      return {
        ...a, allocatedGB: round2(allocatedGB), tensorSplitPct: i ? 100 - firstPct : firstPct,
        weightShare: weightsGiB[i] / gpuWeightsGB, utilizationPct: round1(100 * allocatedGB / a.usableVramGB),
      };
    });
    placement = { ...placement, allocations, tensorSplitArg: ratios.join(','),
      tensorSplitPcts: allocations.map(a => a.tensorSplitPct) };
    if (staticSplit.marginGiB < 0) warnings.push('One GPU cannot hold its share of the remaining layers.');
  }
  const staticRamIssue = resolvedOffloadMode === 'moe_cpu_offload' && requiredHostRamGB > topology.usableHostRamGB
    ? 'The selected CPU experts exceed usable system RAM. Offload fewer layers or add RAM.' : null;
  const splitIssue = staticRamIssue ?? unitIssue ?? attentionIssue ?? moeIssue ?? (model.gguf && !mixedPlan && !singleLlama &&
    (topology.isDistributedCpuCluster || (usedSlots.length > 1 && (topology.isUnifiedRig ||
     (resolvedOffloadMode !== 'vram_only' && !staticSplit) || usedSlots.length > model.layers + 1)) ||
     (topology.activeGpuSlots.length > 1 && resolvedOffloadMode === 'layer_offload'))
    ? 'Use a supported discrete GPU split for this GGUF file.' : null);
  if (splitIssue) warnings.push(splitIssue);
  const precisionError = precisionIssue(
    usedPrecision, kernelQuant, config.kvPrecisionId, model.nativeQuantId,
    engine.id === 'llamacpp' && (resolvedOffloadMode === 'cpu_only' || offloadLayersUsed >= model.layers),
  );
  if (precisionError) warnings.push(precisionError);
  const unsupportedReason = unsupportedFormat ?? splitIssue ?? placementError ?? rankError ?? precisionError ?? (hypothetical ? HYPOTHETICAL_KV_SPLIT : null) ?? (
    !subsetEligibility.eligible || (usedSlots.length > 1 && !subsetEligibility.fullMultiGpuSpanEligible)
      ? subsetEligibility.reasons[0] ?? 'The runtime cannot use the selected devices.'
      : null
  );
  const engineCompatible = !unsupportedReason;
  if (!engineCompatible) {
    for (const r of subsetEligibility.reasons) {
      if (!warnings.includes(r)) warnings.push(r);
    }
  } else if (topology.isMixedVendor && excludedSlots.length === 0 && !fullRigEligibility.fullMultiGpuSpanEligible) {
    for (const r of fullRigEligibility.reasons) {
      if (!warnings.includes(r)) warnings.push(r);
    }
  }

  // Parallelism mode
  let parallelismMode: ParallelismMode;
  let tpEligibleForModel = false;
  if (resolvedOffloadMode === 'cpu_only' || usedSlots.length === 0) {
    parallelismMode = topology.isDistributedCpuCluster ? 'distributed_cluster' : 'cpu_only';
  } else if (usedSlots.length === 1) {
    parallelismMode = 'single_gpu';
  } else {
    const minU = Math.min(...usedSlots.map((s) => s.usableVramGB));
    const maxU = Math.max(...usedSlots.map((s) => s.usableVramGB));
    const minB = Math.min(...usedSlots.map((s) => s.bandwidthGBs));
    const maxB = Math.max(...usedSlots.map((s) => s.bandwidthGBs));
    const sameVendor = usedVendors.length === 1;
    tpEligibleForModel =
      sameVendor &&
      minU / Math.max(0.01, maxU) >= TP_MIN_VRAM_RATIO &&
      minB / Math.max(1, maxB) >= TP_MIN_BW_RATIO &&
      model.numHeads % usedSlots.length === 0 &&
      allowTensor;
    parallelismMode = tpEligibleForModel ? 'tensor_parallel' : 'pipeline_split';
  }

  // Effective backend efficiency on the actually used subset
  const subsetBackendPrefillEff =
    usedSlots.length === 0 || topology.backendMode === 'vulkan'
      ? 1.0
      : usedVendors.length > 1
        ? 0.78
        : usedVendors[0] === 'nvidia' || usedVendors[0] === 'apple'
          ? 1.0
          : usedVendors[0] === 'amd'
            ? 0.90
            : 0.85;

  // Host-to-GPU DMA streaming bound & Inter-GPU peer link
  const minUsedLinkBw =
    usedSlots.length > 0
      ? Math.min(...usedSlots.map((s) => s.effectiveLinkBwGBs))
      : topology.effectiveHostRamBwGBs;
  const maxUsedLinkBw =
    usedSlots.length > 0
      ? Math.max(...usedSlots.map((s) => s.effectiveLinkBwGBs))
      : topology.effectiveHostRamBwGBs;
  const hostToGpuDmaBwGBs = round2(Math.min(topology.effectiveHostRamBwGBs, minUsedLinkBw));
  const primaryHostDmaBwGBs = round2(Math.min(topology.effectiveHostRamBwGBs, maxUsedLinkBw));
  const peerLink = computeInterGpuPeerLink(usedSlots, rig.clusterInterconnect);

  if (chosen && peerLink.isNvlink && (!rig.clusterInterconnect || rig.clusterInterconnect === 'auto')) {
    advisories.push('The speed estimate assumes an NVLink connection between the selected GPUs. Verify the installed link.');
  }

  // External eGPU spill warning
  if (
    usedSlots.some((s) => s.isExternalEgpu) &&
    (coldExpertsGB > 0.05 || offloadLayersUsed > 0 || ramStreamedKvGB > 0.05)
  ) {
    warnings.push(
      `External eGPU link bottleneck (${hostToGpuDmaBwGBs} GB/s effective DMA): spilling weights or cold experts across an external tunnel severely throttles decode throughput compared to in-VRAM execution.`,
    );
  }

  // 8. Total VRAM & Fit Status
  const slot = usedSlots[0];
  const fixedDense = engineCompatible && denseCandidate;
  let devicePlan = mixedPlan ?? (engineCompatible ? moePlan : null);
  if (!devicePlan && fixedDense && usedSlots.length > 1) {
    if (engine.id === 'llamacpp') devicePlan = layerPlan;
    else if (parallelismMode === 'tensor_parallel') devicePlan = planUsedDevices();
  }
  if (!singleLlama && fixedDense && usedSlots.length === 1 && topology.activeGpuSlots.length > 1) {
    singleLlama = planOne(slot, 0);
  }
  const cpuLlama = topology.isCpuOnlyRig && rig.gpus.length <= 1 && engineCompatible &&
    engine.id === 'llamacpp' && effectiveSpecMode === 'off' &&
    !mtpHeadVramGB && !ssdOffloadedTableGB
    ? planCpuLlama(model, buckets, config.kvPrecisionId, contextLength, topology.totalUsableVramGB, undefined, batchSize)
    : null;
  if (cpuLlama) {
    gpuWeightsGB = cpuLlama.host.weightsBytes / GIB;
    kvCacheGB = vramKvGB = cpuLlama.host.cacheBytes / GIB;
    runtimeOverheadGB = cpuLlama.host.workspaceBytes / GIB;
    requiredHostRamGB = cpuLlama.host.requiredBytes / GIB;
  } else if (singleLlama) {
    gpuWeightsGB = singleLlama.memory.allocations.weightsBytes / GIB;
    kvCacheGB = singleLlama.blockCacheBytes / GIB;
    vramKvGB = singleLlama.memory.allocations.cacheBytes / GIB;
    runtimeOverheadGB = singleLlama.memory.allocations.workspaceBytes / GIB;
    requiredHostRamGB = singleLlama.host.requiredBytes / GIB;
    advisories.push('The input embedding uses host RAM. Each transformer layer keeps its cache on the device that runs it.');
  } else if (devicePlan) {
    if (usedSlots.length) placement = applyDevicePlan(placement, devicePlan);
    gpuWeightsGB = devicePlan.weightsBytes / GIB;
    kvCacheGB = devicePlan.blockCacheBytes / GIB;
    vramKvGB = devicePlan.cacheBytes / GIB;
    runtimeOverheadGB = devicePlan.workspaceBytes / GIB;
    requiredHostRamGB = (devicePlan.host?.requiredBytes ?? 0) / GIB;
    if (devicePlan.moe) {
      resolvedOffloadMode = 'vram_only';
      hotExpertCacheGB = devicePlan.moe.storedExpertBytes / GIB;
      if (devicePlan.status === 'oom') warnings.push('Timing estimates assume a successful load. This placement exceeds the available memory.');
      advisories.push('Estimated from the default llama.cpp tensor formats. All experts stay on their layer’s GPU. Check the matching GGUF and runtime memory before relying on this split.');
    }
    if (devicePlan.hostLayers) {
      advisories.push('The CPU runs the first layers and keeps their cache in host RAM.');
    } else if (devicePlan.hostWeightsBytes) {
      advisories.push('The input embedding uses host memory. KV follows the layers assigned to each GPU.');
    }
    if (devicePlan.marginBytes < 0) {
      const short = round2(-devicePlan.marginBytes / GIB) || '<0.01';
      warnings.push(`GPU ${devicePlan.limitingSlot + 1} is ${short} GiB short on this split. Free space on another card cannot absorb this allocation.`);
    }
  } else if (fixedDense && usedSlots.length === 1 && topology.activeGpuSlots.length > 1) {
    // Preliminary packing can discover a smaller participating set.
    runtimeOverheadGB = computeFinalRuntimeForCount(1);
    kvCacheGB = vramKvGB = cacheAt(contextLength);
  }
  const residentMemory = singleLlama ? singleLlama.memory :
    slot &&
    engineCompatible &&
    (topology.activeGpuSlots.length === 1 || (fixedDense && usedSlots.length === 1)) &&
    !slot.isCpuOnly &&
    (!model.isMoE || slot.isUnified) &&
    resolvedOffloadMode === 'vram_only' &&
    !requiredHostRamGB &&
    !ssdOffloadedTableGB &&
    !mtpHeadVramGB &&
    effectiveSpecMode === 'off'
      ? residentMemoryFromGiB(
          runtimeBudget(
            slot.isUnified
              ? unifiedBudget(slot.rawVramGB, unifiedShare(slot.gpu, Boolean(rig.unifiedOverride)))
              : deviceBudget(slot.rawVramGB, Math.min(slot.osReserveGB, slot.rawVramGB - 0.5), 1),
            engine.id,
            config.gpuMemUtil,
          ),
          gpuWeightsGB,
          vramKvGB,
          runtimeOverheadGB,
        )
      : null;
  const fixedSplit = slot && topology.activeGpuSlots.length === 1 && !slot.isUnified &&
    !model.isMoE && !offloadedTableGB && !mtpHeadVramGB && (engineCompatible || hypothetical) &&
    (resolvedOffloadMode === 'layer_offload' || (resolvedOffloadMode === 'vram_only' && canStreamKv));
  const hostMemory = cpuLlama ? cpuLlama.host : singleLlama ? singleLlama.host : devicePlan ? devicePlan.host : fixedSplit
    ? evaluateHostMemory(topology.usableHostRamGB, requiredHostRamGB - ramStreamedKvGB, ramStreamedKvGB)
    : null;
  if (hostMemory?.status === 'oom' || (resolvedOffloadMode === 'vram_only' &&
      Math.round(ramStreamedKvGB * GIB) > Math.floor(topology.usableHostRamGB * GIB))) {
    hostRamOom = true;
    warnings.push(cpuLlama || singleLlama || devicePlan?.host
      ? 'Host RAM overflow. The host weights, cache and workspace exceed usable memory.'
      : 'Host RAM cannot hold the offloaded layers and streamed cache at this context.');
  }
  const totalVramUsedGB = round2(
    residentMemory
      ? residentMemory.requiredBytes / GIB
      : gpuWeightsGB + vramKvGB + runtimeOverheadGB + mtpHeadVramGB,
  );
  const usableVramPoolGB = devicePlan ? round2(devicePlan.usableBytes / GIB) : residentMemory
    ? round2(residentMemory.budget.usableBytes / GIB)
    : resolvedOffloadMode === 'cpu_only'
      ? (topology.isCpuOnlyRig ? topology.totalUsableVramGB : topology.usableHostRamGB)
      : round2(
          usedSlots.reduce(
            (acc, s) => acc + getSlotEffectiveCapGB(s, engine, config.gpuMemUtil),
            0,
          ),
        );
  const checkExact = Boolean(staticSplit) || Boolean(hostMemory) || resolvedOffloadMode === 'cpu_only';
  const requiredBytes = Math.round(gpuWeightsGB * GIB) + Math.round(vramKvGB * GIB) +
    Math.round(runtimeOverheadGB * GIB) + Math.round(mtpHeadVramGB * GIB);
  const marginGB = staticSplit ? staticSplit.marginGiB : devicePlan ? devicePlan.marginBytes / GIB : residentMemory
    ? residentMemory.marginBytes / GIB
    : checkExact
      ? (Math.floor(usableVramPoolGB * GIB) - requiredBytes) / GIB
      : usableVramPoolGB - totalVramUsedGB;
  const overflowGB = round2(Math.max(0, -marginGB));
  const headroomGB = round2(Math.max(0, marginGB));
  const utilizationPct = cpuLlama ? round1(100 * cpuLlama.host.requiredBytes / cpuLlama.host.usableBytes!)
    : devicePlan ? round1(100 * devicePlan.maxUtilization) : residentMemory
    ? round1((100 * residentMemory.requiredBytes) / residentMemory.budget.usableBytes)
    : usableVramPoolGB > 0
      ? round1((totalVramUsedGB / usableVramPoolGB) * 100)
      : 100;

  const isMoeStreamingActive = resolvedOffloadMode === 'moe_cache' && coldExpertsGB > 0.05;
  const overflow = checkExact ? marginGB < 0 : overflowGB > 0.02;
  const status: FitStatus =
    cpuLlama && cpuLlama.host.status !== 'unknown' ? cpuLlama.host.status :
    singleLlama?.status ?? devicePlan?.status ?? residentMemory?.status ??
    (overflow || hostRamOom
      ? 'oom'
      : isMoeStreamingActive
        ? hotExpertFraction < 0.08 ||
          nvmeExpertSpillGB > 0.1 ||
          usableVramPoolGB -
            (buckets.nonExpertWeightsGB + vramKvGB + runtimeOverheadGB + mtpHeadVramGB) <
            1.5
          ? 'tight'
          : 'fit'
        : utilizationPct >= 86 || (staticSplit && placement.allocations.some(a => a.utilizationPct >= 86)) ||
          hostMemory?.status === 'tight'
          ? 'tight'
          : 'fit');

  // The packing pass cannot know the final workspace or free-memory limit.
  const slotAllocations = residentMemory
    ? placement.allocations.map(a => a.isUsed
        ? { ...a, allocatedGB: totalVramUsedGB, usableVramGB: usableVramPoolGB, utilizationPct }
        : a)
    : placement.allocations;

  // 9. Decode Speed Evaluation (Baseline OFF + Active Speculative Mode)
  // Basalt's elastic KV grows into the tail of the expert cache. Size the rig
  // for the requested context above, but estimate decode at the filled prompt
  // plus the same 512-token response window used for streaming decisions.
  // https://github.com/jesdga95/basalt/blob/main/docs/architecture/batching.md
  const filled = Math.min(contextLength, Math.max(promptTokens + 512, 2048));
  const elasticGB = pack && resolvedOffloadMode === 'moe_cache' && usedSlots.length === 1
    ? Math.max(0, vramKvGB - cacheAt(filled)) : 0;
  const decodingExperts = (hot: number, cold: number, fraction: number, hitRate: number) => {
    const reclaimed = Math.min(elasticGB, cold);
    if (reclaimed <= 0) return { hotExpertCacheGB: hot, coldExpertsGB: cold, hotExpertFraction: fraction, baseHitRate: hitRate };
    const share = (hot + reclaimed) / buckets.routedExpertsGB;
    return {
      hotExpertCacheGB: hot + reclaimed,
      coldExpertsGB: cold - reclaimed,
      hotExpertFraction: share,
      baseHitRate: computeZipfianExpertHitRate(share, model.numExperts, model.expertsPerTok),
    };
  };
  // Predict the next token after prefill. The response allowance above only
  // sizes the elastic expert cache. Capacity, placement and max context still
  // use the entire requested window.
  const replication = parallelismMode === 'tensor_parallel' && model.attentionType !== 'mla' &&
    usedSlots.length > model.numKvHeads ? usedSlots.length / model.numKvHeads : 1;
  const decodeCacheGB = Math.min(kvCacheGB, cacheAt(promptTokens, replication, true));
  const decodeStreamGB = ramStreamedKvGB > 0 && promptTokens > STRATA_KV_RESIDENT_TOKENS
    ? Math.min(ramStreamedKvGB, Math.max(0, decodeCacheGB - cacheAt(STRATA_KV_RESIDENT_TOKENS, replication, true)))
    : 0;
  const commonDecodeOpts = {
    topology,
    model,
    engine,
    quantId: kernelQuant,
    buckets,
    kvCacheGB: decodeCacheGB,
    kvPrecisionId: config.kvPrecisionId,
    moeOffloadLayersUsed,
    hostLayerKvShare: (singleLlama || devicePlan) && kvCacheGB > 0
      ? clamp(1 - vramKvGB / kvCacheGB, 0, 1) : 0,
    ramStreamedKvGB: decodeStreamGB,
    contextLength: promptTokens,
    batchSize,
    resolvedOffloadMode,
    parallelismMode,
    usedSlots,
    slotAllocations,
    effectiveGpuBwGiBs: placement.effectiveHarmonicBwGiBs,
    hostToGpuDmaBwGBs,
    primaryHostDmaBwGBs,
    interGpuPeerBwGBs: peerLink.peerBwGBs,
    interGpuHopLatencyMs: peerLink.hopLatencyMs,
    isNvlinkPeer: peerLink.isNvlink,
    offloadLayersUsed,
    usableVramPoolGB,
    nvmeExpertSpillGB,
    offloadedTableGB,
    ssdOffloadedTableGB,
    nvmeTableGB,
    usedPrecision,
  };

  // Compute true baseline (speculative OFF, with full hotExpertCacheGB BEFORE MTP deduction!) for honest netMultiplier
  let baselineHotCacheGB = hotExpertCacheGB;
  let baselineColdGB = coldExpertsGB;
  let baselineHotFrac = hotExpertFraction;
  let baselineHitRate = expertCacheHitRate;
  if (effectiveSpecMode !== 'off' && resolvedOffloadMode === 'moe_cache' && model.isMoE && buckets.routedExpertsGB > 0.05) {
    const baseReplicaGB =
      engine.id === 'strata' && usedSlots.length > 1
        ? (usedSlots.length - 1) * (buckets.nonExpertWeightsGB * 0.85 + 1.35)
        : 0;
    const base256kGB =
      engine.id === 'strata' && contextLength >= 262144 && isKvStreamingActive ? 3.4 : 0;
    const pinnedNoMtp =
      buckets.nonExpertWeightsGB + vramKvGB + runtimeOverheadGB + baseReplicaGB + base256kGB;
    const baseSlowCap =
      engine.id === 'strata' &&
      usedSlots.length > 1 &&
      usedSlots.some((s) => s.effectiveLinkBwGBs <= 4.5) &&
      usedSlots.some((s) => s.effectiveLinkBwGBs > 4.5)
        ? usedSlots
            .filter((s) => s.effectiveLinkBwGBs > 4.5)
            .reduce(
              (acc, s) =>
                acc +
                Math.max(
                  0,
                  getSlotEffectiveCapGB(s, engine, config.gpuMemUtil) -
                    vramReserveGB -
                    (buckets.nonExpertWeightsGB + vramKvGB + runtimeOverheadGB / usedSlots.length + base256kGB),
                ),
              0,
            ) +
          usedSlots
            .filter((s) => s.effectiveLinkBwGBs <= 4.5)
            .reduce(
              (acc, s) =>
                acc +
                Math.max(
                  0,
                  getSlotEffectiveCapGB(s, engine, config.gpuMemUtil) -
                    (buckets.nonExpertWeightsGB * 0.85 + 1.35 + runtimeOverheadGB / usedSlots.length),
                ) *
                  0.62,
              0,
            )
        : null;
    if (baseSlowCap === null && pinnedNoMtp + buckets.routedExpertsGB <= usableVramPoolGB) {
      baselineHotCacheGB = buckets.routedExpertsGB;
      baselineColdGB = 0;
      baselineHotFrac = 1;
      baselineHitRate = 1;
    } else if (pinnedNoMtp <= usableVramPoolGB) {
      const rawAvail = Math.max(0, usableVramPoolGB - vramReserveGB - pinnedNoMtp);
      baselineHotCacheGB = Math.min(
        buckets.routedExpertsGB,
        baseSlowCap !== null ? Math.min(rawAvail, baseSlowCap) : rawAvail,
      );
      baselineColdGB = Math.max(0, buckets.routedExpertsGB - baselineHotCacheGB);
      baselineHotFrac = baselineHotCacheGB / buckets.routedExpertsGB;
      baselineHitRate = computeZipfianExpertHitRate(
        baselineHotFrac,
        model.numExperts,
        model.expertsPerTok,
      );
    }
  }

  const baselineEval = evaluateDecodeStep({
    ...commonDecodeOpts,
    ...decodingExperts(baselineHotCacheGB, baselineColdGB, baselineHotFrac, baselineHitRate),
    speculativeMode: 'off',
    speculativeWorkload,
    draftTokens: 0,
    mtpHeadVramGB: 0,
  });

  const activeEval =
    effectiveSpecMode === 'off'
      ? baselineEval
      : evaluateDecodeStep({
          ...commonDecodeOpts,
          ...decodingExperts(hotExpertCacheGB, coldExpertsGB, hotExpertFraction, expertCacheHitRate),
          speculativeMode: effectiveSpecMode,
          speculativeWorkload,
          draftTokens,
          mtpHeadVramGB,
        });

  const netMultiplier =
    baselineEval.tokPerSecStream > 0
      ? round2(activeEval.tokPerSecStream / baselineEval.tokPerSecStream)
      : 1.0;

  // Tight-cache MTP/DFlash warning when VRAM-starved streaming degrades speculative speedup
  if (effectiveSpecMode !== 'off' && (activeEval.isTightCacheDegraded || (coldExpertsGB > 0.05 && netMultiplier <= 1.05))) {
    warnings.push(
      `Tight-cache speculative warning: ${effectiveSpecMode.toUpperCase()} head deducts ${round2(mtpHeadVramGB)} GB from hot expert VRAM cache (leaving ${round2(hotExpertCacheGB)} GB, ${Math.round(hotExpertFraction * 100)}% of routed experts) and activates ${round1(activeEval.verifyStepUniqueExperts)} unique experts per verify step vs ${round1(activeEval.singleStepUniqueExperts)} single-step (${activeEval.missAmplificationRatio}x cold-miss amplification), yielding ${netMultiplier}x net speed. Disable ${effectiveSpecMode.toUpperCase()} on VRAM-starved streaming rigs.`,
    );
  }

  const specLabel =
    effectiveSpecMode === 'off'
      ? 'Off'
      : effectiveSpecMode === 'dflash'
        ? engine.speculative.supportsDflash2
          ? `DFlash2 (${speculativeWorkload})`
          : `DFlash (${speculativeWorkload})`
        : `MTP (${speculativeWorkload})`;

  const speculative: SpeculativeResult = {
    requestedMode: requestedSpecMode,
    effectiveMode: effectiveSpecMode,
    label: specLabel,
    workload: speculativeWorkload,
    acceptanceRate: activeEval.acceptanceRate,
    draftTokens,
    expectedAcceptedTokens: activeEval.expectedAcceptedTokens,
    mtpHeadVramGB,
    singleStepUniqueExperts: activeEval.singleStepUniqueExperts,
    verifyStepUniqueExperts: activeEval.verifyStepUniqueExperts,
    missAmplificationRatio: activeEval.missAmplificationRatio,
    baselineTokPerSec: baselineEval.tokPerSecStream,
    netMultiplier,
    isTightCacheDegraded: activeEval.isTightCacheDegraded || (effectiveSpecMode !== 'off' && coldExpertsGB > 0.05 && netMultiplier <= 1.05),
  };

  // 10. Prefill Throughput & TTFT
  const prefill = computePrefillMetrics({
    topology,
    model,
    engine,
    quantId: kernelQuant,
    promptTokens,
    batchSize,
    usedSlots,
    slotAllocations,
    usedPrecision,
    parallelismMode,
    resolvedOffloadMode,
    offloadLayersUsed,
    gpuWeightsGB,
    coldExpertsGB,
    activeRoutedShare: buckets.activeRoutedShare,
    effectiveGpuBwGiBs: placement.effectiveHarmonicBwGiBs,
    hostToGpuDmaBwGBs,
    nvmeExpertSpillGB,
    backendPrefillEfficiency: subsetBackendPrefillEff,
  });

  // 11. Max Safe Context Estimation (binary search conserving exact KV, KV streaming & architecture caps)
  let maxSafeContextTokens = 0;
  if (parallelIssue || cacheIssue || splitIssue || (model.gguf && !engineCompatible) || usedSlots.some(s => boardIssue(s.gpu))) {
    maxSafeContextTokens = 0;
  } else if (staticSplit || (moeOffloadLayersUsed && buckets.gguf && engine.id === 'llamacpp' &&
      topology.backendMode === 'cuda' && batchSize === 1 && usedSlots.length === 1 && !ramStreamedKvGB)) {
    let lo = 0;
    let hi = model.maxContext;
    while (lo < hi) {
      const n = Math.ceil((lo + hi) / 2);
      const remaining = staticSplit ? splitStaticAt(n)?.marginGiB ?? -1 :
        usableVramPoolGB - gpuWeightsGB - cacheAt(n) - mtpHeadVramGB -
          (staticExpertMemory(model, n, engine.vramRuntimeOverheadGB)?.workspaceGiB ?? runtimeOverheadGB);
      if (remaining >= 0) lo = n;
      else hi = n - 1;
    }
    maxSafeContextTokens = lo;
  } else if (cpuLlama) {
    maxSafeContextTokens = Math.min(model.maxContext, cpuLlama.maxContext);
  } else if (singleLlama) {
    maxSafeContextTokens = Math.min(model.maxContext, singleLlama.maxContext);
  } else if (devicePlan) {
    maxSafeContextTokens = Math.min(model.maxContext, devicePlan.maxContext);
  } else if (hostMemory) {
    maxSafeContextTokens = splitContextLimit({
      ceiling: model.maxContext,
      deviceBytes: Math.floor(usableVramPoolGB * GIB),
      deviceWeightsGiB: gpuWeightsGB,
      host: hostMemory,
      residentTokens: canStreamKv ? STRATA_KV_RESIDENT_TOKENS : model.maxContext,
      cacheGiBAt: cacheAt,
      workspaceGiBAt: (ctx) => computeRuntimeOverheadGB(model, engine, ctx, batchSize, 1, false, false),
    });
  } else if (status !== 'oom' || (residentMemory && !canStreamKv)) {
    const kvAt = (ctx: number) => cacheAt(ctx, replication);
    if (residentMemory && !canStreamKv) {
      maxSafeContextTokens = residentContextLimit(residentMemory, model.maxContext, kvAt, (ctx) =>
        computeRuntimeOverheadGB(model, engine, ctx, batchSize, 1, topology.isUnifiedRig, false),
      );
    } else if (canStreamKv) {
      // With the modeled split, active 32K KV stays in VRAM and older KV pages live in Host RAM.
      // Cap maxSafeContextTokens cleanly by remaining usable Host RAM (after pinned experts / layers) and model.maxContext.
      const residentKvCapGB = kvAt(STRATA_KV_RESIDENT_TOKENS);
      const otherRamUsedGB =
        resolvedOffloadMode === 'moe_cache' && coldExpertsGB > 0.05
          ? buckets.routedExpertsGB
          : coldExpertsGB;
      const availRamForStreamedKvGB = Math.max(0, topology.usableHostRamGB - otherRamUsedGB);
      const maxTotalKvBudgetGB = residentKvCapGB + availRamForStreamedKvGB;
      if (kvAt(model.maxContext) <= maxTotalKvBudgetGB) {
        maxSafeContextTokens = model.maxContext;
      } else {
        let lo = Math.min(contextLength, model.maxContext);
        let hi = model.maxContext;
        if (kvAt(lo) > maxTotalKvBudgetGB)
          lo = Math.min(STRATA_KV_RESIDENT_TOKENS, model.maxContext);
        for (let i = 0; i < 20; i++) {
          const mid = Math.floor((lo + hi) / 2);
          if (kvAt(mid) <= maxTotalKvBudgetGB) lo = mid;
          else hi = mid;
        }
        maxSafeContextTokens = lo;
      }
    } else {
      const minCacheFloorGB = isMoeStreamingActive
        ? Math.min(buckets.routedExpertsGB * 0.15, 1.5, hotExpertCacheGB)
        : 0;
      const fixedBaseGB =
        resolvedOffloadMode === 'moe_cache'
          ? buckets.nonExpertWeightsGB +
            runtimeOverheadGB +
            mtpHeadVramGB +
            vramReserveGB +
            minCacheFloorGB
          : gpuWeightsGB + runtimeOverheadGB + mtpHeadVramGB;
      const availForKv = usableVramPoolGB - fixedBaseGB;
      if (availForKv > 0.02) {
        if (kvAt(model.maxContext) <= availForKv) {
          maxSafeContextTokens = model.maxContext;
        } else {
          let lo = 0;
          let hi = model.maxContext;
          for (let i = 0; i < 20; i++) {
            const mid = Math.floor((lo + hi) / 2);
            if (kvAt(mid) <= availForKv) lo = mid;
            else hi = mid;
          }
          maxSafeContextTokens = lo;
        }
      }
    }
  }

  // 12. Runnable CLI Command
  const usedSlotIndices = usedSlots.map((s) => s.slotIndex);
  const excludedSlotIndices = excludedSlots.map((s) => s.slotIndex);
  // Carry the actual simulated sizes through both launch and calculator transfer.
  // llama.cpp interprets -c 0 as the model's training context.
  const launchConfig = cpuExperts !== undefined ? { ...config, contextLength, batchSize, offloadMode: 'auto' as const }
    : pack || concurrent || cpuLlama || singleLlama || devicePlan?.kind === 'layer'
    ? { ...config, contextLength, batchSize } : config;
  const cli = unsupportedReason ? unavailableCommand(unsupportedReason)
    : model.sourceKind && !model.gguf && !model.basalt ? unavailableCommand('Import a specific weight file for a launch command.')
    : concurrent && status === 'oom' ? serverMemoryFailure
    : (devicePlan?.moe || moeOffloadLayersUsed > 0) && status === 'oom' ? moeMemoryFailure
    : buildRigCliCommand({
    topology,
    model,
    engine,
    config: launchConfig,
    resolvedOffloadMode,
    parallelismMode,
    usedSlotIndices,
    excludedSlotIndices,
    slotAllocations,
    tensorSplitArg: placement.tensorSplitArg,
    fixedLayerPlan: Boolean(cpuLlama) || devicePlan?.kind === 'layer' ||
      (engine.id === 'llamacpp' && moeOffloadLayersUsed > 0 && effectiveSpecMode === 'off' &&
       (usedSlots.length === 1 || !!staticSplit)),
    singleLlama,
    offloadLayersUsed: cpuLlama ? model.layers : offloadLayersUsed,
    moeOffloadLayersUsed,
    offloadedTableGB,
    ssdOffloadedTableGB,
    sparseTableGB: buckets.sparseTableGB,
    hotExpertCacheGB,
    hotExpertFraction,
    expertCacheHitRate,
    requiredHostRamGB,
    nvmeTableGB,
    nvmeExpertSpillGB,
    vramReserveGB,
    speculative,
    status,
  });

  return {
    topology,
    model,
    engine,
    config: launchConfig,
    devicePlan,
    singleLlama,
    cpuLlama,
    residentMemory,
    hostMemory,
    status,
    engineCompatible,
    unsupportedReason,
    parallelismMode,
    resolvedOffloadMode,
    fastSubsetActive: placement.fastSubsetActive,
    usedSlotIndices,
    excludedSlotIndices,
    slotAllocations,
    tensorSplitPcts: placement.tensorSplitPcts,
    tensorSplitArg: placement.tensorSplitArg,
    usedPrecision,
    tpEligibleForModel,
    rawHarmonicBandwidthGBs: placement.rawHarmonicBwGBs,
    effectiveHarmonicBandwidthGiBs: placement.effectiveHarmonicBwGiBs,
    hostToGpuDmaBwGBs,
    interGpuPeerBwGBs: peerLink.peerBwGBs,
    effectiveQuantLabel: buckets.label,
    effectiveBpw: buckets.effectiveBpw,
    activeDecodeBpw: buckets.activeBpw,
    totalWeightsGB: round2(devicePlan?.moe ? devicePlan.moe.payloadBytes / GIB : buckets.totalWeightsGB),
    gpuWeightsGB: round2(gpuWeightsGB),
    nonExpertWeightsGB: round2(devicePlan?.moe
      ? (devicePlan.moe.payloadBytes - devicePlan.moe.storedExpertBytes) / GIB : buckets.nonExpertWeightsGB),
    routedExpertsGB: round2(devicePlan?.moe ? hotExpertCacheGB : buckets.routedExpertsGB),
    sparseTableGB: round2(buckets.sparseTableGB),
    offloadedTableGB: round2(offloadedTableGB),
    ssdOffloadedTableGB: round2(ssdOffloadedTableGB),
    kvCacheGB: kvCacheGB > 0 && kvCacheGB < 0.1 ? round4(kvCacheGB) : round2(kvCacheGB),
    vramKvGB: vramKvGB > 0 && vramKvGB < 0.1 ? round4(vramKvGB) : round2(vramKvGB),
    ramStreamedKvGB: round2(ramStreamedKvGB),
    fixedSsmStateGB: fixedSsmStateGB > 0 && fixedSsmStateGB < 0.01 ? round4(fixedSsmStateGB) : round2(fixedSsmStateGB),
    runtimeOverheadGB: round2(runtimeOverheadGB),
    mtpHeadVramGB: round2(mtpHeadVramGB),
    vramReserveGB: round2(vramReserveGB),
    hotExpertCacheGB: round2(hotExpertCacheGB),
    coldExpertsGB: round2(coldExpertsGB),
    hotExpertFraction: round3(hotExpertFraction),
    expertCacheHitRate: round3(expertCacheHitRate),
    effectiveVerifyHitRate: activeEval.effectiveVerifyHitRate,
    offloadLayersUsed,
    moeOffloadLayersUsed,
    totalVramUsedGB,
    usableVramPoolGB,
    utilizationPct,
    overflowGB,
    headroomGB,
    requiredHostRamGB: round2(requiredHostRamGB),
    ramResidentTableGB: round2(ramResidentTableGB),
    nvmeTableGB: round2(nvmeTableGB),
    nvmeExpertSpillGB: round2(nvmeExpertSpillGB),
    maxSafeContextTokens,
    estimatedTokPerSec: activeEval.tokPerSecStream,
    batchedTokPerSec: activeEval.batchedTokPerSec,
    baselineDecodeTokPerSec: baselineEval.tokPerSecStream,
    prefillTokPerSec: prefill.prefillTokPerSec,
    ttftSeconds: prefill.ttftSeconds,
    prefillAttentionFlopsSavedPct: prefill.prefillAttentionFlopsSavedPct,
    effectivePrefillTflops: prefill.effectivePrefillTflops,
    speculative,
    latencyWaterfall: activeEval.latencyWaterfall,
    warnings,
    advisories,
    runCommandLabel: cli.label,
    runCommand: cli.command,
  };
}

function getSparseTableShortName(model: ModelPreset): string {
  const raw = model.offloadableTableLabel ?? '';
  if (/engram/i.test(raw)) return 'Engram table';
  if (/n-gram/i.test(raw)) return 'N-gram table';
  if (/ple|per-layer/i.test(raw) || (model.pleParamsB ?? 0) > 0) return 'PLE table';
  return 'sparse lookup table';
}

/**
 * Canonical memory-tier placement classification separating 100% VRAM-resident weights
 * with an O(1) Host RAM/SSD sparse lookup table from true layer or MoE expert streaming.
 */
export function classifyRigPlacement(sim: RigSimulationResult): RigPlacementClassification {
  const topology = sim.topology;
  const tableShortName = getSparseTableShortName(sim.model);
  const ramGenLabel = topology.ramGen.toUpperCase();
  const coldExpertsInRamGB = round2(Math.max(0, sim.coldExpertsGB - sim.nvmeExpertSpillGB));
  const ssdTableGB = round2(Math.max(sim.nvmeTableGB, sim.ssdOffloadedTableGB));
  const hasWeightOrExpertSsdSpill = sim.nvmeExpertSpillGB > 0.05;
  const isSparseTableInSsd = ssdTableGB > 0.05;
  const ramUsedGB = topology.isCpuOnlyRig
    ? round2(sim.totalVramUsedGB)
    : sim.resolvedOffloadMode === 'cpu_only' || sim.devicePlan?.hostWeightsBytes || sim.singleLlama || isQwenBasalt(sim.model, sim.engine.id)
      ? round2(sim.requiredHostRamGB)
      : round2(coldExpertsInRamGB + sim.ramResidentTableGB + sim.ramStreamedKvGB);
  const ssdUsedGB = round2(sim.nvmeExpertSpillGB + ssdTableGB);

  if (!sim.engineCompatible || sim.status === 'oom') {
    return {
      kind: sim.engineCompatible ? 'oom' : 'unsupported',
      badgeLabel: sim.engineCompatible ? 'OOM' : 'Unsupported',
      shortSummary: sim.unsupportedReason ?? (sim.hostMemory?.status === 'oom'
        ? 'Exceeds available host RAM.'
        : sim.devicePlan
          ? `GPU ${sim.devicePlan.limitingSlot + 1} exceeds its memory budget on this split.`
          : 'Exceeds available memory.'),
      tableShortName,
      isCoreInVram: false,
      isWeightOrExpertStreaming: false,
      isSparseTableOnlyInRam: false,
      isSparseTableInSsd,
      hasWeightOrExpertSsdSpill,
      ramUsedGB,
      ssdUsedGB,
    };
  }

  if (sim.resolvedOffloadMode === 'cpu_only') {
    const usableRam = topology.isCpuOnlyRig ? sim.usableVramPoolGB : topology.usableHostRamGB;
    return {
      kind: 'cpu_only',
      badgeLabel: isSparseTableInSsd ? 'CPU RAM + SSD Table' : 'Runs in CPU RAM',
      shortSummary: isSparseTableInSsd
        ? `Core weights run in ${round1(sim.totalVramUsedGB)} / ${round1(usableRam)} GB ${ramGenLabel}; ${round1(ssdTableGB)} GB ${tableShortName} stays on ${topology.storageSpec.shortLabel} via Direct I/O.`
        : `Runs in ${round1(sim.requiredHostRamGB)} / ${round1(usableRam)} GB ${ramGenLabel} host RAM.`,
      tableShortName,
      isCoreInVram: false,
      isWeightOrExpertStreaming: false,
      isSparseTableOnlyInRam: false,
      isSparseTableInSsd,
      hasWeightOrExpertSsdSpill: false,
      ramUsedGB,
      ssdUsedGB,
    };
  }

  if (topology.isUnifiedRig) {
    if (isSparseTableInSsd) {
      return {
        kind: 'unified_plus_ssd_table',
        badgeLabel: 'Unified (+ SSD Lookup Table)',
        shortSummary: `Core weights fit 100% in unified memory (${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB); ${round1(ssdTableGB)} GB ${tableShortName} stays on ${topology.storageSpec.shortLabel} with O(1) lookup.`,
        tableShortName,
        isCoreInVram: true,
        isWeightOrExpertStreaming: false,
        isSparseTableOnlyInRam: false,
        isSparseTableInSsd: true,
        hasWeightOrExpertSsdSpill: false,
        ramUsedGB,
        ssdUsedGB,
      };
    }
    return {
      kind: 'unified',
      badgeLabel: 'Fits in Unified Memory',
      shortSummary: `Fits 100% in unified memory (${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB).`,
      tableShortName,
      isCoreInVram: true,
      isWeightOrExpertStreaming: false,
      isSparseTableOnlyInRam: false,
      isSparseTableInSsd: false,
      hasWeightOrExpertSsdSpill: false,
      ramUsedGB,
      ssdUsedGB,
    };
  }

  const hasWeightOrExpertRamOffload =
    sim.resolvedOffloadMode === 'moe_cpu_offload' ||
    sim.resolvedOffloadMode === 'layer_offload' ||
    sim.coldExpertsGB > 0.05 ||
    sim.offloadLayersUsed > 0 ||
    sim.ramStreamedKvGB > 0.05;

  if (sim.resolvedOffloadMode === 'vram_only' && !hasWeightOrExpertRamOffload) {
    if (sim.ramResidentTableGB > 0.05 && !isSparseTableInSsd) {
      return {
        kind: 'vram_plus_ram_table',
        badgeLabel: 'Fits in VRAM (+ RAM Lookup Table)',
        shortSummary: `Core weights fit 100% in VRAM (${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB); ${round1(sim.ramResidentTableGB)} GB ${tableShortName} stays in ${ramGenLabel} with O(1) lookup.`,
        tableShortName,
        isCoreInVram: true,
        isWeightOrExpertStreaming: false,
        isSparseTableOnlyInRam: true,
        isSparseTableInSsd: false,
        hasWeightOrExpertSsdSpill: false,
        ramUsedGB,
        ssdUsedGB,
      };
    }
    if (isSparseTableInSsd) {
      return {
        kind: 'vram_plus_ssd_table',
        badgeLabel: 'Fits in VRAM (+ SSD Lookup Table)',
        shortSummary: `Core weights fit 100% in VRAM (${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB); ${round1(ssdTableGB)} GB ${tableShortName} stays on ${topology.storageSpec.shortLabel} with O(1) lookup.`,
        tableShortName,
        isCoreInVram: true,
        isWeightOrExpertStreaming: false,
        isSparseTableOnlyInRam: false,
        isSparseTableInSsd: true,
        hasWeightOrExpertSsdSpill: false,
        ramUsedGB,
        ssdUsedGB,
      };
    }
    const multiNote =
      sim.usedSlotIndices.length > 1
        ? ` across ${sim.usedSlotIndices.length} GPUs`
        : '';
    return {
      kind: 'vram_resident',
      badgeLabel: sim.singleLlama || sim.devicePlan?.hostWeightsBytes ? 'GPU layers and host embedding' : 'Fits in VRAM',
      shortSummary: sim.singleLlama || sim.devicePlan?.hostWeightsBytes
        ? `Layers and KV fit${multiNote}. Host allocations including the input embedding need ${ramUsedGB} GiB.`
        : `Core weights fit 100% in VRAM${multiNote} (${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB).`,
      tableShortName,
      isCoreInVram: true,
      isWeightOrExpertStreaming: false,
      isSparseTableOnlyInRam: false,
      isSparseTableInSsd: false,
      hasWeightOrExpertSsdSpill: false,
      ramUsedGB,
      ssdUsedGB,
    };
  }

  if (hasWeightOrExpertSsdSpill) {
    return {
      kind: 'ssd_spill',
      badgeLabel: sim.model.isMoE ? 'MoE Streaming (+ SSD Spill)' : 'RAM + SSD Spill',
      shortSummary: `Streams cold ${sim.model.isMoE ? 'experts' : 'layers'} from ${ramGenLabel} with ${round1(sim.nvmeExpertSpillGB)} GB spilling to ${topology.storageSpec.shortLabel}.`,
      tableShortName,
      isCoreInVram: false,
      isWeightOrExpertStreaming: true,
      isSparseTableOnlyInRam: false,
      isSparseTableInSsd,
      hasWeightOrExpertSsdSpill: true,
      ramUsedGB,
      ssdUsedGB,
    };
  }

  if (sim.resolvedOffloadMode === 'moe_cache' || sim.resolvedOffloadMode === 'moe_cpu_offload') {
    const hitPct = Math.round(sim.expertCacheHitRate * 100);
    return {
      kind: 'moe_streaming',
      badgeLabel: sim.resolvedOffloadMode === 'moe_cpu_offload' ? 'CPU experts' : 'MoE Streaming',
      shortSummary:
        sim.resolvedOffloadMode === 'moe_cache'
          ? `Pins ${round1(sim.hotExpertCacheGB)} GB hot experts in VRAM (${hitPct}% hit rate) and streams ${round1(sim.coldExpertsGB)} GB cold experts from ${ramGenLabel}.`
          : `Pins attention in VRAM and executes ${round1(sim.coldExpertsGB)} GB routed MoE experts from ${ramGenLabel}.`,
      tableShortName,
      isCoreInVram: false,
      isWeightOrExpertStreaming: true,
      isSparseTableOnlyInRam: false,
      isSparseTableInSsd,
      hasWeightOrExpertSsdSpill: false,
      ramUsedGB,
      ssdUsedGB,
    };
  }

  return {
    kind: 'ram_offload',
    badgeLabel: 'RAM Layer Offload',
    shortSummary: sim.singleLlama || sim.devicePlan?.hostLayers
      ? `${sim.offloadLayersUsed}/${sim.model.layers} layers run on the CPU. Host weights, cache and workspace need ${ramUsedGB} GiB.`
      : `Offloads ${sim.offloadLayersUsed}/${sim.model.layers} layers (${round1(sim.coldExpertsGB)} GB) to ${ramGenLabel} host RAM.`,
    tableShortName,
    isCoreInVram: false,
    isWeightOrExpertStreaming: true,
    isSparseTableOnlyInRam: false,
    isSparseTableInSsd,
    hasWeightOrExpertSsdSpill: false,
    ramUsedGB,
    ssdUsedGB,
  };
}

// Re-export key Phase 0 catalog helpers & types for ergonomic downstream consumption
export {
  CLUSTER_INTERCONNECTS,
  GPU_PRESETS,
  INFERENCE_ENGINE_CATALOG,
  LAB_QUANT_FORMATS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  formatContextLabel,
  getCpuFamily,
  getGpuPreset,
  getHostLinkSpec,
  getInferenceEngine,
  getKvPrecision,
  getLabQuantFormat,
  getLabStorageTierSpec,
  getModelNativeQuantId,
  getOsEnvSpec,
  type ClusterInterconnectId,
  type CpuFamilyId,
  type InferenceEngineId,
  type KvPrecisionId,
  type LabQuantId,
  type LabStorageTierId,
  type ModelPreset,
  type NumaModeId,
  type OsEnvId,
  type RamGenId,
};
