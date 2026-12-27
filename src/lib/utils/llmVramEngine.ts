// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Pure deterministic LLM VRAM, KV Cache, SWA/MLA/Hybrid SSM, CPU RAM, Speed, Training & Run Command Engine.
// Zero React or DOM imports so Node SSR and browser hydration stay identical.

import {
  deviceBudget,
  unifiedBudget,
  unifiedShare,
  runtimeBudget,
  runtimeFractionFlag,
  GIB,
  residentContextLimit,
  largestFittingContext,
  residentMemoryFromGiB,
  type ResidentMemory,
} from '../inference/residentMemory';
import { resolvePreloadGroup, resolvePreloadMemory, type PreloadGroupRequest, type PreloadRequest } from '../inference/preloadMemory';
import { llamaParallelIssue, llamaCacheLength, llamaRequestLength } from '../inference/llamaContext';
import { llamaFrontend, serverMemoryFailure, moeMemoryFailure, fixedLlamaFlags, llamaCacheFlags, llamaExecutionFlag, fixedLlamaModel, llamaModelArgs } from './llamaLaunch';
import {
  llamaPlanIssue, llamaCacheLayout, llamaGpuLayerFlag, cpuLlamaLayout, planCpuLlama, type CpuLlamaPlan, planSingleLlama, type SingleLlamaPlan,
} from '../inference/llamaLayers';
import { llamaCudaAttentionIssue } from '../inference/llamaCudaAttention';
import { planResidentMoe, residentMoeProfile } from '../inference/llamaMoe';
import { planLlamaWorkspace } from '../inference/llamaWorkspace';
import { usesPaddedBuffers } from '../inference/llamaAllocation';
import { searchLlamaGpuGroups } from '../inference/llamaGpuGroups';
import { planDenseDevices, planPreloadDevices, maximizeLlamaSplit, layerSplitUnits, llamaBackendIssue, llamaSplitIssue, tensorIssue, type DevicePlan, type PreloadPlacement } from '../inference/devicePlan';
import { arcHybridDecode, arcKvReadSeconds } from '../inference/arcPerformance';
import { vegaDecodeCalibration } from '../inference/vegaPerformance';
import { CPU_EXPERT_STREAM_EFFICIENCY, cpuExpertFraction, staticExpertMemory } from '../inference/cpuExperts';
import { uniformAttention, ELEMENT_BYTES, estimateCacheBytes, recurrentStateBytes, type AttentionType, type KvPrecisionId } from '../inference/cache';
export { kvElementsPerTokenPerLayer, type AttentionType, type KvPrecisionId } from '../inference/cache';
import { estimateWeights, validGgufLayerTotals, type WeightBuckets } from '../inference/weights';
export type { WeightBuckets } from '../inference/weights';
import { evaluateHostMemory, splitContextLimit, type HostMemory } from '../inference/hostMemory';
import { boardIssue, ggufIssue, precisionIssue, formatIssue, HYPOTHETICAL_KV_SPLIT, modelIssue, placementIssue, unavailableCommand } from '../inference/compatibility';
import { estimateWorkspaceBytes } from '../inference/workspace';
import {
  MODEL_AUDIT_OVERLAY,
  MODEL_FAMILY_TABS,
  MODEL_PRESETS,
  type CapabilityTier,
  type ModelLicenseTier,
  type ModelPreset,
  type ModelReleaseStatus,
  type ModelUseCase,
} from '../data/llmModels';
import {
  CPU_FAMILIES,
  GPU_PRESETS,
  LAB_STORAGE_TIERS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  RAM_GENERATIONS,
  computeEffectiveSystemRamBwGBs,
  getCpuFamily,
  getHostLinkSpec,
  getLabStorageTierSpec,
  getOsEnvSpec,
  getRamGenSpec,
  matchCpuFamilyFromQuery,
  type CpuFamilyId,
  type CpuFamilySpec,
  type CpuFamilyMatchResult,
  type CpuSimdClass,
  type GpuPreset,
  type HardwareArch,
  type HardwareFormFactor,
  type HardwareVendor,
  type HostLinkId,
  type HostLinkSpec,
  type LabStorageTierId,
  type LabStorageTierSpec,
  type NumaModeId,
  type OsEnvId,
  type OsEnvSpec,
  type RamGenId,
  type RamGenSpec,
} from '../data/hardwareCatalog';
import {
  INFERENCE_ENGINE_CATALOG,
  getInferenceEngine,
  type EngineKind,
  type InferenceEngineId,
  type InferenceEngineSpec,
  type KvCacheMode,
  type QuantFormatFamily,
  type SpeculativeSupport,
} from '../data/inferenceEngines';

export {
  MODEL_AUDIT_OVERLAY,
  MODEL_FAMILY_TABS,
  MODEL_PRESETS,
  type CapabilityTier,
  type ModelLicenseTier,
  type ModelPreset,
  type ModelReleaseStatus,
  type ModelUseCase,
  CPU_FAMILIES,
  GPU_PRESETS,
  LAB_STORAGE_TIERS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  RAM_GENERATIONS,
  computeEffectiveSystemRamBwGBs,
  getCpuFamily,
  getHostLinkSpec,
  getLabStorageTierSpec,
  getOsEnvSpec,
  getRamGenSpec,
  matchCpuFamilyFromQuery,
  type CpuFamilyId,
  type CpuFamilySpec,
  type CpuFamilyMatchResult,
  type CpuSimdClass,
  type GpuPreset,
  type HardwareArch,
  type HardwareFormFactor,
  type HardwareVendor,
  type HostLinkId,
  type HostLinkSpec,
  type LabStorageTierId,
  type LabStorageTierSpec,
  type NumaModeId,
  type OsEnvId,
  type OsEnvSpec,
  type RamGenId,
  type RamGenSpec,
  INFERENCE_ENGINE_CATALOG,
  getInferenceEngine,
  type EngineKind,
  type InferenceEngineId,
  type InferenceEngineSpec,
  type KvCacheMode,
  type QuantFormatFamily,
  type SpeculativeSupport,
};

export type CalculatorMode = 'inference' | 'lora' | 'qlora' | 'full_ft';
export type RuntimeEngine = 'llamacpp' | 'ollama' | 'strata' | 'vllm' | 'sglang' | 'trtllm';
export type OptimizerType = 'adamw_fp32' | 'adamw_8bit' | 'sgd';
export type ShardingStrategy = 'none' | 'zero2' | 'zero3';
export type LoraTargets = 'all_linear' | 'attention_only';
export type QuantId =
  | 'native'
  | 'fp32'
  | 'fp16'
  | 'fp8'
  | 'nvfp4'
  | 'mxfp4'
  | 'awq'
  | 'gptq'
  | 'q8_0'
  | 'q6_k'
  | 'q5_k_m'
  | 'q4_k_m'
  | 'q3_k_m'
  | 'q2_k'
  | 'iq2_s';
export type MoeStreamingEngine = 'strata' | 'llamacpp_lru' | null;
export type SystemRamType = 'ddr5' | 'ddr4' | 'ddr3' | 'ddr4_8ch' | 'ddr5_12ch';
export type StorageTierId = 'nvme4' | 'nvme3' | 'sata';

export interface RamTypeSpec {
  readonly id: SystemRamType;
  readonly label: string;
  readonly shortLabel: string;
  readonly bwScale: number;
  readonly typicalBwLabel: string;
}

export const SYSTEM_RAM_TYPES: readonly RamTypeSpec[] = [
  { id: 'ddr5', label: 'DDR5 (2-ch)', shortLabel: 'DDR5', bwScale: 1.0, typicalBwLabel: '55-85 GB/s' },
  { id: 'ddr4', label: 'DDR4 (2-ch)', shortLabel: 'DDR4', bwScale: 0.50, typicalBwLabel: '34-42 GB/s' },
  { id: 'ddr3', label: 'DDR3 (2-ch)', shortLabel: 'DDR3', bwScale: 0.30, typicalBwLabel: '18-23 GB/s' },
  { id: 'ddr4_8ch', label: '8-ch Server DDR4 (EPYC/Xeon)', shortLabel: '8-ch DDR4', bwScale: 2.76, typicalBwLabel: '150-190 GB/s' },
  { id: 'ddr5_12ch', label: '12-ch Server DDR5 (EPYC/Xeon)', shortLabel: '12-ch DDR5', bwScale: 6.55, typicalBwLabel: '320-420 GB/s' },
] as const;

export function getRamTypeSpec(id: SystemRamType): RamTypeSpec {
  return SYSTEM_RAM_TYPES.find((r) => r.id === id) ?? SYSTEM_RAM_TYPES[0];
}

export interface StorageTierSpec {
  readonly id: StorageTierId;
  readonly label: string;
  readonly shortLabel: string;
  readonly sparseLookupLatencyMs: number;
  readonly spillReadBwGBs: number;
}

export const STORAGE_TIERS: readonly StorageTierSpec[] = [
  { id: 'nvme4', label: 'NVMe Gen4+', shortLabel: 'NVMe Gen4+', sparseLookupLatencyMs: 0.35, spillReadBwGBs: 3.2 },
  { id: 'nvme3', label: 'NVMe Gen3', shortLabel: 'NVMe Gen3', sparseLookupLatencyMs: 0.75, spillReadBwGBs: 1.8 },
  { id: 'sata', label: 'SATA SSD', shortLabel: 'SATA SSD', sparseLookupLatencyMs: 4.5, spillReadBwGBs: 0.35 },
] as const;

export function getStorageTierSpec(id: StorageTierId): StorageTierSpec {
  return STORAGE_TIERS.find((s) => s.id === id) ?? STORAGE_TIERS[0];
}
export type GpuCategory =
  | 'Consumer GPU'
  | 'Unified Memory'
  | 'CPU / System RAM'
  | 'Workstation'
  | 'Data Center';
export type FitStatus = 'fit' | 'tight' | 'oom';
export type ClusterInterconnectId =
  | 'auto'
  | 'eth_1g'
  | 'eth_2_5g'
  | 'usb3_10g'
  | 'tb4_40g'
  | 'tb5_120g'
  | 'nic_200g'
  | 'nvlink';

export interface ClusterInterconnectSpec {
  readonly id: Exclude<ClusterInterconnectId, 'auto'>;
  readonly label: string;
  readonly shortLabel: string;
  readonly hopLatencyMs: number;
  readonly bandwidthGBs: number;
  readonly topology: 'tree' | 'ring' | 'fabric';
}

export const CLUSTER_INTERCONNECTS: readonly ClusterInterconnectSpec[] = [
  { id: 'eth_1g', label: '1 Gbps Ethernet (LAN)', shortLabel: '1GbE LAN', hopLatencyMs: 0.21, bandwidthGBs: 0.11, topology: 'tree' },
  { id: 'eth_2_5g', label: '2.5 Gbps Ethernet', shortLabel: '2.5GbE', hopLatencyMs: 0.145, bandwidthGBs: 0.28, topology: 'tree' },
  { id: 'usb3_10g', label: '10 Gbps USB 3.2 DbC / 10GbE', shortLabel: '10G USB3 / 10GbE', hopLatencyMs: 0.075, bandwidthGBs: 1.0, topology: 'tree' },
  { id: 'tb4_40g', label: '40 Gbps Thunderbolt 4 / USB4', shortLabel: '40G TB4 / USB4', hopLatencyMs: 0.035, bandwidthGBs: 3.8, topology: 'ring' },
  { id: 'tb5_120g', label: '120 Gbps Thunderbolt 5 / RDMA', shortLabel: '120G TB5 RDMA', hopLatencyMs: 0.018, bandwidthGBs: 10.5, topology: 'ring' },
  { id: 'nic_200g', label: '200 Gbps ConnectX-7 / IB', shortLabel: '200G RoCE / IB', hopLatencyMs: 0.006, bandwidthGBs: 22.0, topology: 'fabric' },
  { id: 'nvlink', label: 'NVLink / NVSwitch', shortLabel: 'NVLink', hopLatencyMs: 0.0015, bandwidthGBs: 450.0, topology: 'fabric' },
] as const;

export function getInterconnectSpec(id: Exclude<ClusterInterconnectId, 'auto'>): ClusterInterconnectSpec {
  return CLUSTER_INTERCONNECTS.find((l) => l.id === id) ?? CLUSTER_INTERCONNECTS[2];
}

export interface CustomModelSpec {
  readonly name: string;
  readonly hfRepoId?: string;
  readonly hfRevision?: string;
  readonly sourceKind?: 'hub-config' | 'pasted-config' | 'edited' | 'gguf' | 'basalt';
  readonly basalt?: import('./hfBasalt').BasaltInventory;
  readonly gguf?: import('../inference/ggufModel').GgufInventory;
  readonly localOnly?: boolean;
  readonly totalParamsB: number;
  readonly activeParamsB: number;
  readonly isMoE?: boolean;
  readonly layers: number;
  readonly hiddenDim: number;
  readonly numHeads: number;
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly vocabSize?: number;
  readonly intermediateSize?: number;
  readonly tieWordEmbeddings?: boolean;
  readonly maxContext?: number;
  readonly attentionType: AttentionType;
  readonly mlaLatentDim?: number;
  readonly attentionLayerRatio?: number;
  readonly recurrentLayers?: number;
  readonly kvEffectiveLayers?: number;
  readonly kvGlobalLayers?: number;
  readonly kvLocalLayers?: number;
  readonly globalHeadDim?: number;
  readonly globalKvHeads?: number;
  readonly pleParamsB?: number;
  readonly kvNativeBytesPerElem?: number;
  readonly swaLocalRatio?: number;
  readonly swaWindow?: number;
  readonly sparseAttnTopK?: number;
  readonly sparseAttnIndexerPool?: number;
  readonly sparseAttnIndexerDim?: number;
  readonly sparseAttnIndexerHeads?: number;
  readonly nativeQuantId?: QuantId;
  readonly nativeQuantLabel?: string;
  readonly nativeWeightsBpw?: number;
  readonly nativeActiveBpw?: number;
  readonly offloadableTableGB?: number;
  readonly offloadableTableLabel?: string;
  readonly sparseTableParamsB?: number;
  readonly sparseTableNativeBpw?: number;
  readonly sparseTableLayerIds?: readonly number[];
  readonly sparseTableCliPattern?: string;
  readonly transformerLayersParamsB?: number;
  readonly transformerLayersNativeGB?: number;
  readonly nonLayerParamsB?: number;
  readonly numExperts?: number;
  readonly expertsPerTok?: number;
  readonly routedExpertsParamsB?: number;
  readonly routedExpertsNativeGB?: number;
  readonly activeRoutedParamsB?: number;
  readonly mtpHeads?: number;
  readonly mtpParamsB?: number;
  readonly isVision?: boolean;
  readonly isAudio?: boolean;
}

export interface CustomGpuSpec {
  readonly name: string;
  readonly vramGB: number;
  readonly bandwidthGBs: number;
  readonly isUnified: boolean;
  readonly isCpuOnly?: boolean;
}

export interface QuantFormat {
  readonly id: QuantId;
  readonly label: string;
  readonly shortLabel: string;
  readonly bpw: number;
  readonly qualityNote: string;
  readonly runtimeTag: string;
}

export interface KvPrecisionFormat {
  readonly id: KvPrecisionId;
  readonly label: string;
  readonly shortLabel: string;
  readonly bytesPerElement: number;
}

export type LabQuantId =
  | QuantId
  | 'iq4_xs'
  | 'iq3_xxs'
  | 'exl3_6bpw'
  | 'exl3_4bpw'
  | 'exl3_3bpw'
  | 'mlx_8bit'
  | 'mlx_6bit'
  | 'mlx_4bit';

export interface LabQuantFormat {
  readonly id: LabQuantId;
  readonly label: string;
  readonly shortLabel: string;
  readonly bpw: number;
  readonly qualityNote: string;
  readonly runtimeTag: string;
  readonly quantFamily: QuantFormatFamily;
}

export interface CalculatorState {
  readonly modelId: string; // preset id or 'custom'
  readonly customModel: CustomModelSpec;
  readonly quantId: QuantId;
  readonly kvPrecisionId: KvPrecisionId;
  readonly contextLength: number;
  readonly batchSize: number;
  readonly mode: CalculatorMode;
  readonly runtime: RuntimeEngine;
  /** Optional single-device OS/display allowance transferred from Simulation Lab. */
  readonly gpuReserveGiB?: number;
  readonly gpuReservesGiB?: readonly number[];
  readonly hostReserveGiB?: number;
  readonly gpuMemUtil: number; // 0.70 - 0.98 for vLLM / SGLang / TensorRT-LLM
  readonly prefixCacheShare: number; // 0 - 0.75 shared system/RAG prefix ratio across batch > 1
  readonly loraRank: 8 | 16 | 32 | 64;
  readonly loraTargets: LoraTargets;
  readonly optimizer: OptimizerType;
  readonly sharding: ShardingStrategy;
  readonly gradCheckpointing: boolean;
  readonly flashAttnChunkedCe: boolean;
  readonly gpuId: string; // preset id or 'custom'
  readonly customGpu: CustomGpuSpec;
  readonly gpuCount: number;
  readonly clusterInterconnect: ClusterInterconnectId;
  readonly unifiedOverride: boolean;
  readonly offloadLayers: number;
  readonly moeOffloadLayers: number; // llama.cpp --n-cpu-moe N (0..layers), offloads ONLY routed MoE experts
  readonly llamaMoeCache: boolean; // Mainline llama.cpp v1.0+ ClassLRU GPU MoE cache (-cmoe --moe-cache-mib)
  readonly offloadTables: boolean;
  readonly hostRamGB: number; // 0 = Auto (report required System RAM), or explicit 16/32/64/96/128/256 GB
  readonly ramType: SystemRamType; // System RAM generation ('ddr5' default = 1.0x calibrated baseline)
  readonly storageType: StorageTierId; // Storage tier ('nvme4' default = existing baseline)
  readonly kvStreaming: boolean; // Strata --kv-streaming on --kv-resident 32768
}

export interface SmartFixAction {
  readonly id: string;
  readonly label: string;
  readonly savingsGB: number;
  readonly detail: string;
  readonly patch: Partial<CalculatorState>;
}

export interface CpuFriendlyHint {
  readonly targetCpuId: string;
  readonly targetCpuShortName: string;
  readonly currentRamGB: number;
  readonly currentCpuTokPerSec: number;
  readonly q4RamGB: number;
  readonly q4CpuTokPerSec: number;
  readonly fitsAtCurrentQuant: boolean;
  readonly suggestQuantSwitch: boolean;
}

export interface VramBreakdown {
  /** Capacity status is separate from whether this exact setup can be launched. */
  readonly unsupportedReason: string | null;
  readonly cpuLlama: CpuLlamaPlan | null;
  readonly singleLlama: SingleLlamaPlan | null;
  readonly devicePlan: DevicePlan | null;
  readonly residentMemory: ResidentMemory | null;
  readonly hostMemory: HostMemory | null;
  readonly resolvedModel: ModelPreset;
  readonly resolvedGpu: GpuPreset;
  readonly nativeQuantId: QuantId;
  readonly effectiveQuantLabel: string;
  readonly upcastWarning: string | null;
  readonly hardwarePrecisionWarning: string | null;
  readonly effectiveBpw: number;
  readonly activeDecodeBpw: number;
  readonly totalWeightsGB: number;
  readonly gpuWeightsGB: number;
  readonly ramOffloadGB: number;
  readonly offloadedTableGB: number;
  readonly ssdOffloadedTableGB: number;
  readonly displaySsdOffloadedTableGB: number;
  readonly isSsdTableActive: boolean;
  readonly ramType: SystemRamType;
  readonly storageType: StorageTierId;
  readonly showRamTypeSelector: boolean;
  readonly showStorageTierSelector: boolean;
  readonly effectiveHostRamBwGBs: number;
  readonly sparseTableGB: number;
  readonly transformerLayersGB: number;
  readonly nonLayerGB: number;
  readonly routedExpertsGB: number;
  readonly nonExpertWeightsGB: number;
  readonly routedExpertPerLayerGB: number;
  readonly activeRoutedShare: number;
  readonly isMoeStreamingMode: boolean;
  readonly isMoeStreamingActive: boolean;
  readonly moeStreamingEngine: MoeStreamingEngine;
  readonly llamaMoeCacheMib: number;
  readonly llamaMoeCacheCpuShare: number;
  readonly vramReserveGB: number;
  readonly minExpertCacheFloorGB: number;
  readonly isMoeExpertOffloadActive: boolean;
  readonly moeOffloadLayersUsed: number;
  readonly hotExpertCacheGB: number;
  readonly coldExpertsGB: number;
  readonly hotExpertFraction: number;
  readonly expertCacheHitRate: number;
  readonly vramKvGB: number;
  readonly ramStreamedKvGB: number;
  readonly requiredHostRamGB: number;
  readonly ramResidentTableGB: number;
  readonly nvmeTableGB: number;
  readonly nvmeExpertSpillGB: number;
  readonly strataUnsupportedReason: string | null;
  readonly strataRamWarning: string | null;
  readonly displayHotExpertCacheGB: number;
  readonly displayPinnedBackboneGB: number;
  readonly displayOffloadedMoeGB: number;
  readonly sparseTableOffloadUnsupportedOnUnified: boolean;
  readonly kvCacheGB: number;
  readonly gradientsGB: number;
  readonly optimizerGB: number;
  readonly activationsGB: number;
  readonly runtimeOverheadGB: number;
  readonly activationsAndRuntimeGB: number;
  readonly unquantizedEmbedGB: number;
  readonly trainableParamsM: number;
  readonly totalVramGB: number;
  readonly displayTotalVramGB: number;
  readonly rawGpuCapacityGB: number;
  readonly usableGpuCapacityGB: number;
  readonly gpuCapacityGB: number; // effective usable limit used for fit/OOM math
  readonly utilizationPct: number;
  readonly overflowGB: number;
  readonly displayOverflowGB: number;
  readonly displayRamOffloadGB: number;
  readonly displayOffloadedTableGB: number;
  readonly displayOffloadedLayersGB: number;
  readonly headroomGB: number;
  readonly status: FitStatus;
  readonly isUnifiedSystem: boolean;
  readonly isCpuOnlySystem: boolean;
  readonly isDistributedCpuCluster: boolean;
  readonly unifiedUsableRatio: number;
  readonly appleMultiChipNote: boolean;
  readonly resolvedInterconnect: ClusterInterconnectSpec | null;
  readonly pcieZero3Warning: boolean;
  readonly tpKvReplicationFactor: number;
  readonly estimatedTokPerSec: number | null;
  readonly batchedTokPerSec: number | null;
  readonly denseComparisonTokPerSec: number | null;
  readonly moeOverheadNote: boolean;
  readonly maxSafeContextTokens: number;
  readonly maxVramContextTokens: number;
  readonly isContextArchCapped: boolean;
  readonly kvPer1kTokensGB: number;
  readonly fixedSsmStateGB: number;
  readonly swaSavedPct: number;
  readonly hybridSavedPct: number;
  readonly weightPerLayerGB: number;
  readonly cloudCostPerHr: number | null;
  readonly cpuFriendlyHint: CpuFriendlyHint | null;
  readonly smartFixes: readonly SmartFixAction[];
  readonly verdict: string;
  readonly runCommandLabel: string;
  readonly runCommand: string;
}

export interface ContextCliffPoint {
  readonly contextTokens: number;
  readonly label: string;
  readonly weightsFloorGB: number;
  readonly activeTotalGB: number;
  readonly mhaTotalGB: number;
  readonly gqaTotalGB: number;
  readonly mlaTotalGB: number;
}

export interface ContextCliffSeries {
  readonly points: readonly ContextCliffPoint[];
  readonly maxChartContext: number;
  readonly gpuLimitGB: number;
  readonly maxYGB: number;
  readonly activeCliffTokens: number;
  readonly mhaCliffTokens: number;
  readonly gqaCliffTokens: number;
  readonly mlaCliffTokens: number;
}

export interface HardwareMatrixRow {
  readonly gpu: GpuPreset;
  readonly usableVramGB: number;
  readonly status: FitStatus;
  readonly utilizationPct: number;
  readonly estimatedTokPerSec: number | null;
  readonly tokPerSecPer1kUsd: number | null;
  readonly maxSafeContextTokens: number;
  readonly minGpusNeeded: number;
  readonly isClusterFeasible: boolean;
  readonly isMoeStreamingActive: boolean;
  readonly hotExpertFraction: number;
  readonly coldExpertsGB: number;
  readonly requiredHostRamGB: number;
  readonly nvmeExpertSpillGB: number;
}

export { GIB };
// Converts decimal hardware bandwidth specs (GB/s = 10^9 B/s) into binary GiB/s so GiB / (GiB/s) stays unit-consistent
export const GB_TO_GIB = 1e9 / GIB;
const CPU_DDR_BANDWIDTH_GBS = 55;
const STRATA_MISS_HYBRID_BW_GBS = 95;
const STRATA_TIGHT_MISS_BW_GBS = 46;
const LLAMACPP_LRU_MISS_BW_GBS = 78;
const LLAMACPP_LRU_TIGHT_MISS_BW_GBS = 36;
const PCIE_GEN4_STREAM_BW_GBS = 26;
const NVME_RANDOM_EXPERT_BW_GBS = 3.2;
export const STRATA_VRAM_RESERVE_GB = 1.0;
export const STRATA_KV_RESIDENT_TOKENS = 32768;
export const HOST_RAM_OPTIONS: readonly number[] = [0, 16, 32, 64, 96, 128, 256, 512];

export function round1(v: number): number {
  return Number(v.toFixed(1));
}

export function round2(v: number): number {
  return Number(v.toFixed(2));
}

export function round3(v: number): number {
  return Number(v.toFixed(3));
}

export const QUANT_FORMATS: readonly QuantFormat[] = [
  {
    id: 'fp32',
    label: 'FP32 (32-bit)',
    shortLabel: 'FP32',
    bpw: 32.0,
    qualityNote: 'Reference full float32',
    runtimeTag: 'Research',
  },
  {
    id: 'fp16',
    label: 'FP16 / BF16 (16-bit)',
    shortLabel: 'FP16',
    bpw: 16.0,
    qualityNote: 'Lossless standard inference',
    runtimeTag: 'vLLM / PyTorch',
  },
  {
    id: 'fp8',
    label: 'FP8 (8-bit)',
    shortLabel: 'FP8',
    bpw: 8.0,
    qualityNote: 'Near-lossless Hopper / Blackwell',
    runtimeTag: 'vLLM / SGLang',
  },
  {
    id: 'nvfp4',
    label: 'NVFP4 (Blackwell 4-bit, ~4.5 bpw)',
    shortLabel: 'NVFP4',
    bpw: 4.5,
    qualityNote: 'Blackwell FP4 (16-elem FP8 scales)',
    runtimeTag: 'vLLM / TRT-LLM',
  },
  {
    id: 'mxfp4',
    label: 'MXFP4 (OCP 4-bit, ~4.25 bpw)',
    shortLabel: 'MXFP4',
    bpw: 4.25,
    qualityNote: 'OCP Microscaling FP4 (32-elem scales, gpt-oss)',
    runtimeTag: 'vLLM / SGLang',
  },
  {
    id: 'awq',
    label: 'AWQ 4-bit (~4.5 bpw)',
    shortLabel: 'AWQ',
    bpw: 4.5,
    qualityNote: 'Activation-aware GPU 4-bit serving',
    runtimeTag: 'vLLM / SGLang',
  },
  {
    id: 'gptq',
    label: 'GPTQ-Int4 (~4.5 bpw)',
    shortLabel: 'GPTQ-Int4',
    bpw: 4.5,
    qualityNote: 'Hessian-calibrated GPU 4-bit serving',
    runtimeTag: 'vLLM / SGLang',
  },
  {
    id: 'q8_0',
    label: 'GGUF Q8_0 (~8.5 bpw)',
    shortLabel: 'Q8_0',
    bpw: 8.5,
    qualityNote: 'Virtually identical to FP16',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q6_k',
    label: 'GGUF Q6_K (~6.6 bpw)',
    shortLabel: 'Q6_K',
    bpw: 6.6,
    qualityNote: 'Very low perplexity loss',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q5_k_m',
    label: 'GGUF Q5_K_M (~5.7 bpw)',
    shortLabel: 'Q5_K_M',
    bpw: 5.7,
    qualityNote: 'High quality balanced quant',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q4_k_m',
    label: 'GGUF Q4_K_M (~4.85 bpw)',
    shortLabel: 'Q4_K_M',
    bpw: 4.85,
    qualityNote: 'Recommended local sweet spot',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q3_k_m',
    label: 'GGUF Q3_K_M (~3.9 bpw)',
    shortLabel: 'Q3_K_M',
    bpw: 3.9,
    qualityNote: 'Compact with slight quality dip',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'q2_k',
    label: 'GGUF Q2_K (~3.1 bpw)',
    shortLabel: 'Q2_K',
    bpw: 3.1,
    qualityNote: 'Extreme compression (keeps attn/shared ~4.8 bpw)',
    runtimeTag: 'llama.cpp',
  },
  {
    id: 'iq2_s',
    label: 'GGUF IQ2_S (~2.9 bpw)',
    shortLabel: 'IQ2_S',
    bpw: 2.9,
    qualityNote: 'Unsloth dynamic 2-bit (keeps attn/shared ~4.8 bpw)',
    runtimeTag: 'llama.cpp',
  },
] as const;

function mapQuantIdToFamily(id: QuantId): QuantFormatFamily {
  if (id === 'fp32') return 'fp32';
  if (id === 'fp16') return 'fp16';
  if (id === 'fp8') return 'fp8';
  if (id === 'nvfp4') return 'nvfp4';
  if (id === 'mxfp4') return 'mxfp4';
  if (id === 'awq') return 'awq';
  if (id === 'gptq') return 'gptq';
  return 'gguf';
}

export const LAB_QUANT_FORMATS: readonly LabQuantFormat[] = [
  ...QUANT_FORMATS.map((q) => ({
    ...q,
    id: q.id as LabQuantId,
    quantFamily: mapQuantIdToFamily(q.id),
  })),
  {
    id: 'iq4_xs',
    label: 'GGUF IQ4_XS (~4.25 bpw)',
    shortLabel: 'IQ4_XS',
    bpw: 4.25,
    qualityNote: 'Non-linear 4-bit lookup quant (strong quality per GB)',
    runtimeTag: 'llama.cpp / ik_llama',
    quantFamily: 'iqk',
  },
  {
    id: 'iq3_xxs',
    label: 'GGUF IQ3_XXS (~3.15 bpw)',
    shortLabel: 'IQ3_XXS',
    bpw: 3.15,
    qualityNote: 'Aggressive 3-bit importance-matrix quant',
    runtimeTag: 'llama.cpp / ik_llama',
    quantFamily: 'iqk',
  },
  {
    id: 'exl3_6bpw',
    label: 'EXL3 6.0 bpw (~6.0 bpw)',
    shortLabel: 'EXL3 6bpw',
    bpw: 6.0,
    qualityNote: 'QTIP trellis 6-bit GPU quant (near-FP16 fidelity)',
    runtimeTag: 'ExLlamaV3',
    quantFamily: 'exl3',
  },
  {
    id: 'exl3_4bpw',
    label: 'EXL3 4.0 bpw (~4.0 bpw)',
    shortLabel: 'EXL3 4bpw',
    bpw: 4.0,
    qualityNote: 'QTIP trellis 4-bit GPU quant (beats Q4_K_M perplexity)',
    runtimeTag: 'ExLlamaV3',
    quantFamily: 'exl3',
  },
  {
    id: 'exl3_3bpw',
    label: 'EXL3 3.0 bpw (~3.0 bpw)',
    shortLabel: 'EXL3 3bpw',
    bpw: 3.0,
    qualityNote: 'QTIP trellis 3-bit GPU quant for tight VRAM budgets',
    runtimeTag: 'ExLlamaV3',
    quantFamily: 'exl3',
  },
  {
    id: 'mlx_8bit',
    label: 'MLX 8-bit (~8.5 bpw)',
    shortLabel: 'MLX 8-bit',
    bpw: 8.5,
    qualityNote: 'Apple Silicon Metal native 8-bit affine quant',
    runtimeTag: 'MLX',
    quantFamily: 'mlx_quant',
  },
  {
    id: 'mlx_6bit',
    label: 'MLX 6-bit (~6.5 bpw)',
    shortLabel: 'MLX 6-bit',
    bpw: 6.5,
    qualityNote: 'Apple Silicon Metal native 6-bit high-quality quant',
    runtimeTag: 'MLX',
    quantFamily: 'mlx_quant',
  },
  {
    id: 'mlx_4bit',
    label: 'MLX 4-bit (~4.5 bpw)',
    shortLabel: 'MLX 4-bit',
    bpw: 4.5,
    qualityNote: 'Apple Silicon Metal native 4-bit (g=64) sweet spot',
    runtimeTag: 'MLX',
    quantFamily: 'mlx_quant',
  },
] as const;

export function getLabQuantFormat(id: LabQuantId): LabQuantFormat {
  if (id === 'native') {
    return {
      id: 'native',
      label: 'Native Mixed Precision',
      shortLabel: 'Native Mixed',
      bpw: 5.35,
      qualityNote: 'Exact mixed-dtype safetensors checkpoint',
      runtimeTag: 'vLLM / SGLang',
      quantFamily: 'mxfp4',
    };
  }
  return (
    LAB_QUANT_FORMATS.find((q) => q.id === id) ??
    LAB_QUANT_FORMATS.find((q) => q.id === 'q4_k_m') ??
    LAB_QUANT_FORMATS[0]
  );
}

export const KV_PRECISIONS: readonly KvPrecisionFormat[] = [
  { id: 'fp16', label: 'FP16 (Default)', shortLabel: 'FP16', bytesPerElement: ELEMENT_BYTES.fp16 },
  { id: 'fp8', label: 'FP8 (2x smaller)', shortLabel: 'FP8', bytesPerElement: ELEMENT_BYTES.fp8 },
  { id: 'q8', label: 'Q8_0 (~1.9x smaller)', shortLabel: 'Q8', bytesPerElement: ELEMENT_BYTES.q8 },
  { id: 'q4', label: 'Q4_0 (~3.6x smaller)', shortLabel: 'Q4', bytesPerElement: ELEMENT_BYTES.q4 },
] as const;

export const RUNTIME_ENGINES: readonly {
  readonly id: RuntimeEngine;
  readonly label: string;
  readonly shortLabel: string;
  readonly note: string;
  readonly isServing: boolean;
}[] = [
  { id: 'llamacpp', label: 'llama.cpp', shortLabel: 'llama.cpp', note: 'GGUF + GPU LRU MoE cache (--moe-cache-mib), --n-cpu-moe & -ngl', isServing: false },
  { id: 'ollama', label: 'Ollama', shortLabel: 'Ollama', note: 'Local GGUF runner built on llama.cpp', isServing: false },
  { id: 'strata', label: 'Strata (MoE)', shortLabel: 'Strata', note: 'Dynamic MoE hot-expert VRAM cache + RAM/NVMe streaming', isServing: false },
  { id: 'vllm', label: 'vLLM', shortLabel: 'vLLM', note: 'PagedAttention + FP8/AWQ + prefix cache', isServing: true },
  { id: 'sglang', label: 'SGLang', shortLabel: 'SGLang', note: 'RadixAttention prefix sharing + FP8', isServing: true },
  { id: 'trtllm', label: 'TensorRT-LLM', shortLabel: 'TRT-LLM', note: 'Compiled FP8 / NVFP4 NVIDIA serving', isServing: true },
] as const;

// GPU_PRESETS is imported & re-exported from ../data/hardwareCatalog (single source of truth).

export const CONTEXT_STEPS: readonly number[] = [
  512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
];

export const GPU_COUNTS: readonly (1 | 2 | 4 | 8 | 16 | 32 | 64)[] = [1, 2, 4, 8, 16, 32, 64];
export const ALL_GPU_COUNTS: readonly number[] = [1, 2, 3, 4, 8, 10, 12, 16, 24, 32, 40, 48, 64];
export const BATCH_OPTIONS: readonly number[] = [1, 2, 4, 8, 16, 32, 64, 128, 256];

export const DEFAULT_CUSTOM_MODEL: CustomModelSpec = {
  name: 'Custom 14B',
  totalParamsB: 14,
  activeParamsB: 14,
  layers: 40,
  hiddenDim: 5120,
  numHeads: 40,
  numKvHeads: 8,
  headDim: 128,
  attentionType: 'gqa',
};

export const DEFAULT_CUSTOM_GPU: CustomGpuSpec = {
  name: 'Custom device',
  vramGB: 36,
  bandwidthGBs: 650,
  isUnified: false,
};

export const DEFAULT_CALCULATOR_STATE: CalculatorState = {
  modelId: 'llama-3.1-8b',
  customModel: DEFAULT_CUSTOM_MODEL,
  quantId: 'fp16',
  kvPrecisionId: 'fp16',
  contextLength: 16384,
  batchSize: 1,
  mode: 'inference',
  runtime: 'llamacpp',
  gpuMemUtil: 0.9,
  prefixCacheShare: 0,
  loraRank: 16,
  loraTargets: 'all_linear',
  optimizer: 'adamw_fp32',
  sharding: 'zero2',
  gradCheckpointing: true,
  flashAttnChunkedCe: true,
  gpuId: 'rtx-4090-24',
  customGpu: DEFAULT_CUSTOM_GPU,
  gpuCount: 1,
  clusterInterconnect: 'auto',
  unifiedOverride: false,
  offloadLayers: 0,
  moeOffloadLayers: 0,
  llamaMoeCache: false,
  offloadTables: false,
  hostRamGB: 0,
  ramType: 'ddr5',
  storageType: 'nvme4',
  kvStreaming: false,
};

export interface QuickScenario {
  readonly id: string;
  readonly label: string;
  readonly caption: string;
  readonly state: Partial<CalculatorState>;
}

// Exactly 5 concise setups so they sit cleanly on one single row on desktop
export const QUICK_SCENARIOS: readonly QuickScenario[] = [
  {
    id: 'rtx-4090-8b',
    label: 'RTX 4090 · 8B FP16',
    caption: 'Fits comfortably with visible MHA vs GQA context cliff',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'fp16',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      mode: 'inference',
      runtime: 'llamacpp',
      gpuId: 'rtx-4090-24',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: '8gb-local',
    label: '8 GB · Local Q4_K_M',
    caption: 'Llama 3.1 8B tuned for an 8 GB RTX 4060',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'q8',
      contextLength: 8192,
      batchSize: 1,
      mode: 'inference',
      runtime: 'llamacpp',
      gpuId: 'rtx-4060-8',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'oom-70b-demo',
    label: '70B OOM -> Fix',
    caption: 'Trigger overflow on 24 GB and test 1-click Make It Fit fixes',
    state: {
      modelId: 'llama-3.3-70b',
      quantId: 'q6_k',
      kvPrecisionId: 'fp16',
      contextLength: 16384,
      batchSize: 1,
      mode: 'inference',
      runtime: 'llamacpp',
      gpuId: 'rtx-4090-24',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'spark-gpt-oss',
    label: 'DGX Spark · gpt-oss 120B',
    caption: 'Native MXFP4 120B MoE on 128 GB unified DGX Spark',
    state: {
      modelId: 'gpt-oss-120b',
      quantId: 'mxfp4',
      kvPrecisionId: 'fp16',
      contextLength: 32768,
      batchSize: 1,
      mode: 'inference',
      runtime: 'vllm',
      gpuId: 'dgx-spark-128',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
  {
    id: 'qlora-12gb',
    label: 'QLoRA · 12 GB',
    caption: 'Fine-tune Llama 8B at 2K seq length on RTX 3060 12 GB',
    state: {
      modelId: 'llama-3.1-8b',
      quantId: 'q4_k_m',
      kvPrecisionId: 'fp16',
      contextLength: 2048,
      batchSize: 1,
      mode: 'qlora',
      loraRank: 16,
      loraTargets: 'all_linear',
      optimizer: 'adamw_8bit',
      sharding: 'none',
      gradCheckpointing: true,
      gpuId: 'rtx-3060-12',
      gpuCount: 1,
      offloadLayers: 0,
    },
  },
];

export function formatContextLabel(tokens: number): string {
  if (tokens >= 1048576) {
    const m = tokens / 1048576;
    return Number.isInteger(m) ? `${m}M` : `${m.toFixed(1)}M`;
  }
  if (tokens >= 1024) {
    const k = tokens / 1024;
    return Number.isInteger(k) ? `${k}K` : `${k.toFixed(1)}K`;
  }
  return String(tokens);
}

export function getQuantFormat(id: QuantId): QuantFormat {
  if (id === 'native') {
    return {
      id: 'native',
      label: 'Native Mixed Precision',
      shortLabel: 'Native Mixed',
      bpw: 5.35,
      qualityNote: 'Exact mixed-dtype safetensors checkpoint',
      runtimeTag: 'vLLM / SGLang',
    };
  }
  return (
    QUANT_FORMATS.find((q) => q.id === id) ??
    QUANT_FORMATS.find((q) => q.id === 'q4_k_m') ??
    QUANT_FORMATS[0]
  );
}

export function isGpuOnlyQuant(id: QuantId): boolean {
  return (
    id === 'awq' ||
    id === 'gptq' ||
    id === 'nvfp4' ||
    id === 'mxfp4' ||
    id === 'fp8' ||
    id === 'native'
  );
}

export function getModelNativeQuantId(model: ModelPreset): QuantId {
  if (model.nativeQuantId) return model.nativeQuantId;
  if (model.defaultQuantId && model.defaultQuantId !== 'q4_k_m') return model.defaultQuantId;
  if (model.nativeWeightsBpw) return 'native';
  return 'fp16';
}

export function getGpuClusterSpec(gpu: GpuPreset): { maxNodes: number; hasNvlink: boolean } {
  if (gpu.maxClusterNodes) return { maxNodes: gpu.maxClusterNodes, hasNvlink: false };
  if (gpu.isCpuOnly) return { maxNodes: 1, hasNvlink: false };
  if (gpu.id === 'dgx-spark-128') return { maxNodes: 4, hasNvlink: false };
  if (gpu.isAppleSilicon) return { maxNodes: 4, hasNvlink: false };
  if (gpu.isUnified) return { maxNodes: 2, hasNvlink: false };
  if (gpu.category === 'Consumer GPU') return { maxNodes: 4, hasNvlink: false };
  if (gpu.category === 'Workstation') {
    return { maxNodes: gpu.id === 'dgx-station-gb300' ? 1 : 8, hasNvlink: false };
  }
  // Data center PCIe accelerators vs NVLink / Infinity Fabric HGX/DGX nodes
  return gpu.supportsNvlink ? { maxNodes: 64, hasNvlink: true } : { maxNodes: 8, hasNvlink: false };
}

export function getValidGpuCounts(gpu: GpuPreset): readonly number[] {
  if (gpu.validClusterCounts && gpu.validClusterCounts.length > 0) return gpu.validClusterCounts;
  if (gpu.id === 'dgx-spark-128') return [1, 2, 3, 4];
  const maxNodes = getGpuClusterSpec(gpu).maxNodes;
  return GPU_COUNTS.filter((c) => c <= maxNodes);
}

export function isSingleNodeCpuOnly(gpu: GpuPreset): boolean {
  return Boolean(gpu.isCpuOnly) && !gpu.isClusterableCpu;
}

export function isServerMultiChannelCpu(gpu: GpuPreset): boolean {
  return (
    Boolean(gpu.isCpuOnly) &&
    (gpu.id === 'cpu-ram-256' ||
      gpu.id === 'cpu-ram-512' ||
      gpu.id === 'cpu-ram-1024' ||
      /epyc|8-ch|12-ch|dual epyc/i.test(gpu.name))
  );
}

export function isConsumerCpuPreset(gpu: GpuPreset): boolean {
  return Boolean(gpu.isCpuOnly) && !isServerMultiChannelCpu(gpu) && gpu.id !== 'custom';
}

export function getEffectiveRamBandwidthGBs(gpu: GpuPreset, ramType: SystemRamType): number {
  const scale = getRamTypeSpec(ramType).bwScale;
  if (isConsumerCpuPreset(gpu)) {
    return Math.round(gpu.bandwidthGBs * scale);
  }
  return gpu.bandwidthGBs;
}

export function getKvPrecision(id: KvPrecisionId): KvPrecisionFormat {
  return KV_PRECISIONS.find((k) => k.id === id) ?? KV_PRECISIONS[0];
}

export function getGpuPreset(id: string, customGpu?: CustomGpuSpec): GpuPreset {
  if (id === 'custom' && customGpu) {
    const vram = Math.max(2, Math.min(4096, customGpu.vramGB));
    const bw = Math.max(15, Math.min(20000, customGpu.bandwidthGBs));
    const isCpu = Boolean(customGpu.isCpuOnly);
    return {
      id: 'custom',
      name: `${customGpu.name.trim() || 'Custom GPU'} (${round1(vram)} GB)`,
      shortName: customGpu.name.trim() || `Custom (${round1(vram)} GB)`,
      vramGB: round1(vram),
      bandwidthGBs: Math.round(bw),
      category: isCpu ? 'CPU / System RAM' : customGpu.isUnified ? 'Unified Memory' : 'Consumer GPU',
      vendor: isCpu ? 'cpu' : 'nvidia',
      arch: isCpu ? 'x86_cpu' : 'ada',
      computeCapability: isCpu ? 'x86_64' : 'custom',
      fp16Tflops: isCpu ? Math.max(0.5, round1(bw * 0.008)) : Math.max(10, Math.round(bw * 0.14)),
      tdpWatts: isCpu ? 65 : customGpu.isUnified ? 90 : 250,
      idleWatts: isCpu ? 15 : 20,
      pcieGen: 4,
      pcieMaxLanes: 16,
      supportsBf16: true,
      supportsFp8: !isCpu && bw >= 256,
      supportsNvfp4: false,
      supportsMxfp4: false,
      supportsNvlink: false,
      formFactor: isCpu ? 'cpu_node' : customGpu.isUnified ? 'unified_desktop' : 'desktop',
      isNewRetailAvailable: false,
      isUnified: !isCpu && customGpu.isUnified,
      isCpuOnly: isCpu,
      isClusterableCpu: isCpu,
      defaultUsableRatio: isCpu ? 0.88 : customGpu.isUnified ? 0.78 : 1,
      maxUsableRatio: isCpu ? 0.94 : customGpu.isUnified ? 0.88 : 1,
      defaultInterconnect: isCpu ? 'usb3_10g' : undefined,
      maxClusterNodes: 64,
      validClusterCounts: [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64],
    };
  }
  return GPU_PRESETS.find((g) => g.id === id) ?? GPU_PRESETS.find((g) => g.id === 'rtx-4090-24') ?? GPU_PRESETS[0];
}

export function resolveModel(modelId: string, custom: CustomModelSpec): ModelPreset {
  if (modelId !== 'custom') {
    const found = MODEL_PRESETS.find((m) => m.id === modelId);
    if (found) return found;
  }

  const totalParamsB = Math.max(0.1, Math.min(3000, custom.totalParamsB));
  const activeParamsB = Math.max(0.1, Math.min(totalParamsB, custom.activeParamsB));
  const layers = Math.max(4, Math.min(256, Math.round(custom.layers)));
  const hiddenDim = Math.max(512, Math.min(32768, Math.round(custom.hiddenDim)));
  const numHeads = Math.max(1, Math.min(256, Math.round(custom.numHeads || hiddenDim / 128)));
  const headDim = Math.max(32, Math.min(512, Math.round(custom.headDim || hiddenDim / numHeads)));

  let numKvHeads = Math.max(1, Math.min(numHeads, Math.round(custom.numKvHeads || 8)));
  if (custom.attentionType === 'mha') numKvHeads = numHeads;
  if (custom.attentionType === 'mqa') numKvHeads = 1;

  const mlaLatentDim =
    custom.attentionType === 'mla'
      ? custom.mlaLatentDim ?? Math.max(256, Math.min(768, Math.round((hiddenDim * 0.08) / 64) * 64 + 64))
      : undefined;

  const attentionLayerRatio =
    custom.attentionLayerRatio && custom.attentionLayerRatio > 0 && custom.attentionLayerRatio < 1
      ? custom.attentionLayerRatio
      : undefined;

  const isMoE =
    custom.isMoE ??
    (activeParamsB < totalParamsB * 0.95 && !custom.pleParamsB && !custom.sparseTableParamsB);
  const vocabSize =
    custom.vocabSize && custom.vocabSize >= 1000 ? Math.round(custom.vocabSize) : 128000;
  const tieWordEmbeddings = custom.tieWordEmbeddings ?? totalParamsB <= 3.5;
  let intermediateSize = custom.intermediateSize;
  if (!intermediateSize || intermediateSize < 512) {
    if (!isMoE) {
      const embedParams = vocabSize * hiddenDim * (tieWordEmbeddings ? 1 : 2);
      const pleParams = (custom.pleParamsB ?? 0) * 1e9;
      const attnPerLayer = 2 * hiddenDim * (numHeads * headDim) + 2 * hiddenDim * (numKvHeads * headDim);
      const rawInter =
        (totalParamsB * 1e9 - embedParams - pleParams - layers * attnPerLayer) /
        Math.max(1, layers * 3 * hiddenDim);
      intermediateSize = Math.max(
        1024,
        Math.round(Math.max(hiddenDim * 2, Math.min(hiddenDim * 5.5, rawInter)) / 128) * 128,
      );
    } else {
      intermediateSize = Math.max(1024, Math.round((hiddenDim * 3.5) / 128) * 128);
    }
  }
  const maxContext = custom.maxContext && custom.maxContext >= 2048 ? Math.round(custom.maxContext) : 1048576;

  const hybridPart = attentionLayerRatio
    ? ` · Hybrid ${Math.round(attentionLayerRatio * 100)}% Attn`
    : '';
  const swaPart =
    custom.kvGlobalLayers !== undefined && custom.kvLocalLayers !== undefined && custom.swaWindow
      ? ` · ${custom.kvGlobalLayers} global${custom.globalHeadDim ? ` (d=${custom.globalHeadDim})` : ''} + ${custom.kvLocalLayers} SWA@${formatContextLabel(custom.swaWindow)}`
      : custom.swaLocalRatio && custom.swaWindow
        ? ` · SWA ${Math.round(custom.swaLocalRatio * 100)}% @ ${formatContextLabel(custom.swaWindow)}`
        : '';
  const plePart = custom.pleParamsB ? ` (${round1(activeParamsB)}B text active + ${custom.pleParamsB}B PLE)` : '';

  const label = custom.name.trim() || `Custom ${round1(totalParamsB)}B`;

  return {
    id: 'custom',
    name: label,
    shortName: label.length > 26 ? `${label.slice(0, 24)}...` : label,
    family: 'Custom / Hugging Face',
    hfRepoId: custom.hfRepoId,
    hfRevision: custom.hfRevision,
    sourceKind: custom.sourceKind,
    gguf: custom.gguf,
    basalt: custom.basalt,
    totalParamsB: custom.gguf ? totalParamsB : round2(totalParamsB),
    activeParamsB: custom.gguf ? activeParamsB : round2(activeParamsB),
    isMoE,
    isVision: custom.isVision,
    layers,
    hiddenDim,
    numHeads,
    numKvHeads,
    headDim,
    vocabSize,
    intermediateSize,
    tieWordEmbeddings,
    attentionType: custom.attentionType,
    mlaLatentDim,
    attentionLayerRatio,
    recurrentLayers: custom.recurrentLayers,
    kvEffectiveLayers: custom.kvEffectiveLayers,
    kvGlobalLayers: custom.kvGlobalLayers,
    kvLocalLayers: custom.kvLocalLayers,
    globalHeadDim: custom.globalHeadDim,
    globalKvHeads: custom.globalKvHeads,
    pleParamsB: custom.pleParamsB,
    kvNativeBytesPerElem: custom.kvNativeBytesPerElem,
    swaLocalRatio: custom.swaLocalRatio,
    swaWindow: custom.swaWindow,
    sparseAttnTopK: custom.sparseAttnTopK,
    sparseAttnIndexerPool: custom.sparseAttnIndexerPool,
    sparseAttnIndexerDim: custom.sparseAttnIndexerDim,
    sparseAttnIndexerHeads: custom.sparseAttnIndexerHeads,
    nativeQuantId: custom.nativeQuantId ?? (custom.nativeWeightsBpw ? 'native' : 'fp16'),
    nativeQuantLabel: custom.nativeQuantLabel,
    nativeWeightsBpw: custom.nativeWeightsBpw,
    nativeActiveBpw: custom.nativeActiveBpw,
    offloadableTableGB: custom.offloadableTableGB,
    offloadableTableLabel: custom.offloadableTableLabel,
    sparseTableParamsB: custom.sparseTableParamsB ?? custom.pleParamsB,
    sparseTableNativeBpw: custom.sparseTableNativeBpw,
    sparseTableLayerIds: custom.sparseTableLayerIds,
    sparseTableCliPattern:
      custom.sparseTableCliPattern ?? (custom.pleParamsB ? 'per_layer_token_embd' : undefined),
    transformerLayersParamsB: custom.transformerLayersParamsB,
    transformerLayersNativeGB: custom.transformerLayersNativeGB,
    nonLayerParamsB: custom.nonLayerParamsB,
    numExperts: custom.numExperts,
    expertsPerTok: custom.expertsPerTok,
    routedExpertsParamsB: custom.routedExpertsParamsB,
    routedExpertsNativeGB: custom.routedExpertsNativeGB,
    activeRoutedParamsB: custom.activeRoutedParamsB,
    mtpHeads: custom.mtpHeads ?? 0,
    mtpParamsB: custom.mtpParamsB,
    supportsDflash: !!custom.basalt,
    useCases: custom.isVision
      ? custom.isAudio
        ? (['general', 'vision', 'audio'] as const)
        : (['general', 'vision'] as const)
      : custom.isAudio
        ? (['general', 'audio'] as const)
        : (['general'] as const),
    capabilityTier:
      totalParamsB >= 200
        ? 'frontier'
        : totalParamsB >= 60
          ? 'flagship'
          : totalParamsB >= 20
            ? 'strong'
            : totalParamsB >= 7
              ? 'capable'
              : 'compact',
    releaseYear: 2026,
    releaseStatus: 'stable',
    licenseTier: 'open_weight',
    defaultContext: Math.min(custom.basalt ? 8192 : 16384, maxContext),
    maxContext,
    architectureNote: `${isMoE ? `MoE ${round1(activeParamsB)}B active` : `Dense${plePart}`} · ${layers}L · ${numHeads}Q/${numKvHeads}KV (d=${headDim}) · ${custom.attentionType.toUpperCase()}${hybridPart}${swaPart}`,
  };
}

export function computeKvCacheGB(
  model: ModelPreset,
  contextLength: number,
  batchSize: number,
  kvPrecisionId: KvPrecisionId,
  overrideAttention?: AttentionType,
  prefixCacheShare = 0,
  ignoreSwa = false,
  ignoreHybrid = false,
  multiplier = 1,
): number {
  return estimateCacheBytes(model, {
    length: contextLength,
    batch: batchSize,
    precision: kvPrecisionId,
    overrideAttention,
    prefixShare: prefixCacheShare,
    ignoreWindow: ignoreSwa,
    ignoreHybrid,
    multiplier,
  }).allocatedBytes / GIB;
}

function estimateInferenceRuntimeGB(
  model: ModelPreset,
  contextLength: number,
  batchSize: number,
  gpuCount: number,
  runtime: RuntimeEngine,
  isUnified: boolean,
  isCpuOnly = false,
): number {
  const isServing =
    !isCpuOnly && (runtime === 'vllm' || runtime === 'sglang' || runtime === 'trtllm');
  // Expert caches still use the legacy runtime estimates.
  const baseGiB = isCpuOnly
    ? 0.25
    : isUnified
      ? 0.35
      : !model.isMoE
        ? getInferenceEngine(runtime).vramRuntimeOverheadGB
        : isServing
          ? 0.85
          : 0.45;
  return (
    estimateWorkspaceBytes({
      layers: model.layers,
      hiddenDim: model.hiddenDim,
      contextLength,
      batchSize,
      executors: isCpuOnly ? 1 : gpuCount,
      baseBytes: baseGiB * GIB,
      serving: isServing,
    }) / GIB
  );
}

/**
 * Returns the O(1) fixed recurrent SSM / Mamba-2 / DeltaNet state memory in GiB
 * (independent of context length, scaling only with recurrent layer count & effective batch).
 */
export function computeFixedSsmStateGB(
  model: ModelPreset,
  batchSize: number,
  _prefixCacheShare = 0,
): number {
  return recurrentStateBytes(model, batchSize) / GIB;
}

/**
 * Computes Zipfian / power-law dynamic hot-expert cache hit rate for MoE streaming (Strata).
 * Higher expert granularity (e.g. 256-512 routed experts) exhibits stronger domain/session locality,
 * while tiny caches below 2x a single token's active working set (k/E) smoothly damp toward 0 due to thrashing.
 */
export function computeZipfianExpertHitRate(
  hotExpertFraction: number,
  numExperts?: number,
  expertsPerTok?: number,
): number {
  const f = Math.max(0, Math.min(1, hotExpertFraction));
  if (f <= 0) return 0;
  if (f >= 0.999) return 1;
  const effectiveE = Math.max(4, numExperts ?? 64);
  const effectiveK = Math.max(1, Math.min(effectiveE - 1, expertsPerTok ?? 2));
  const zipfGamma = Math.max(0.22, Math.min(0.52, 0.62 - 0.065 * Math.log2(effectiveE)));
  const rawZipf = Math.pow(f, zipfGamma);
  const workingSetScale = Math.min(1, f / ((2 * effectiveK) / effectiveE));
  return Math.max(0, Math.min(0.995, rawZipf * workingSetScale));
}

export function computeInferenceWeightBuckets(
  model: ModelPreset,
  quantId: LabQuantId,
): WeightBuckets {
  const nativeId = getModelNativeQuantId(model);
  const format = getLabQuantFormat(quantId === 'native' && model.gguf?.quantId !== 'native' ? 'fp16' : quantId);
  const quant = quantId === 'native' && model.nativeWeightsBpw
    ? { ...format, shortLabel: model.nativeQuantLabel ?? 'Native Mixed' }
    : format;
  return estimateWeights(
    model,
    quant,
    quantId === 'native' || quantId === nativeId,
    quantId === 'native' || ['awq', 'gptq', 'nvfp4', 'mxfp4', 'fp8'].includes(quant.quantFamily),
    getNominalQuantBpw(nativeId, model),
  );
}

function getNominalQuantBpw(quantId: QuantId, model: ModelPreset): number {
  if (quantId === 'native') return model.nativeWeightsBpw ?? 5.35;
  return getQuantFormat(quantId).bpw;
}

function computeUpcastWarning(model: ModelPreset, selectedQuantId: QuantId): string | null {
  const nativeId = getModelNativeQuantId(model);
  if (selectedQuantId === nativeId) return null;

  const nativeNominalBpw = getNominalQuantBpw(nativeId, model);
  const selectedNominalBpw = getNominalQuantBpw(selectedQuantId, model);
  if (selectedNominalBpw <= nativeNominalBpw + 0.1) return null;

  const nativeWeights = computeInferenceWeightBuckets(model, nativeId);
  const selectedWeights = computeInferenceWeightBuckets(model, selectedQuantId);
  if (selectedWeights.totalWeightsGB <= nativeWeights.totalWeightsGB * 1.04) return null;

  const ratio = selectedWeights.totalWeightsGB / Math.max(0.01, nativeWeights.totalWeightsGB);
  const ratioRounded = round1(ratio);
  const ratioStr = Number.isInteger(ratioRounded) ? String(Math.round(ratioRounded)) : String(ratioRounded);
  return `Upcasting from native ${nativeWeights.label} to ${selectedWeights.label} uses ~${ratioStr}× more VRAM with no quality gain.`;
}

function computeHardwarePrecisionWarning(gpu: GpuPreset, selectedQuantId: QuantId): string | null {
  if (gpu.id === 'custom') return null;

  if (selectedQuantId === 'nvfp4' && !gpu.supportsNvfp4) {
    return `${gpu.shortName} lacks native Blackwell NVFP4 Tensor Cores; falls back to software dequantization or emulation with no FP4 speedup.`;
  }
  if (selectedQuantId === 'fp8' && !gpu.supportsFp8) {
    if (gpu.isCpuOnly) {
      return `${gpu.shortName} runs native FP8 via software CPU dequantization (no FP8 Tensor Cores; GGUF Q8_0 / Q4_K_M is an alternative for llama.cpp).`;
    }
    return `${gpu.shortName} lacks native FP8 Tensor Cores (requires Ada/Hopper/Blackwell or newer); falls back to software dequantization.`;
  }
  if (gpu.isCpuOnly && isGpuOnlyQuant(selectedQuantId)) {
    const label = getQuantFormat(selectedQuantId).shortLabel;
    return `${gpu.shortName} cannot run GPU-only ${label} kernels; switch to a GGUF format like Q4_K_M.`;
  }
  return null;
}

/**
 * Exact per-projection LoRA parameter count (handles GQA/MHA/MQA, MLA latent projections, and MoE).
 * On Llama 3.1 8B (32L, H=4096, 32Q/8KV, d=128, FFN=14336, r=16) all-linear:
 * 32 * 16 * [(4096+4096) + 2*(4096+1024) + (4096+4096) + 3*(4096+14336)] = 41,943,040 (41.94M exact).
 */
function computeExactLoraTrainableParams(
  model: ModelPreset,
  loraRank: number,
  loraTargets: LoraTargets,
): number {
  const H = model.hiddenDim;
  const qDim = model.numHeads * model.headDim;
  const kvDim = model.numKvHeads * model.headDim;

  let attnParamsPerLayer = 0;
  if (model.attentionType === 'mla') {
    const kvRank = model.mlaLatentDim ?? 576;
    const qRank = Math.min(1536, Math.round(H * 0.25));
    // q_a_proj + q_b_proj + kv_a_proj_with_mqa + kv_b_proj + o_proj
    attnParamsPerLayer =
      ((H + qRank) + (qRank + qDim) + (H + kvRank) + (kvRank + 2 * qDim) + (qDim + H)) * loraRank;
  } else {
    // q_proj + k_proj + v_proj + o_proj
    attnParamsPerLayer = ((H + qDim) + 2 * (H + kvDim) + (qDim + H)) * loraRank;
  }

  // Hybrid SSM models have fewer pure-attention layers, though SSM in_proj/out_proj are also adapted in all_linear
  const attnLayerFrac = model.attentionLayerRatio ?? 1;
  const totalAttnParams = model.layers * attnLayerFrac * attnParamsPerLayer;

  if (loraTargets === 'attention_only') {
    return totalAttnParams;
  }

  // SwiGLU gate_proj + up_proj + down_proj per layer (for MoE, adapts shared/active FFN paths rather than all 128+ routed experts by default)
  const moeFfnScale = model.isMoE ? 1.5 : 1;
  const mlpParamsPerLayer = 3 * (H + model.intermediateSize) * loraRank * moeFfnScale;
  const ssmProjFallback = (1 - attnLayerFrac) * model.layers * (2 * (H + 2 * H) * loraRank);

  return totalAttnParams + ssmProjFallback + model.layers * mlpParamsPerLayer;
}

function estimateTrainingMemory(
  model: ModelPreset,
  mode: 'lora' | 'qlora' | 'full_ft',
  loraRank: 8 | 16 | 32 | 64,
  loraTargets: LoraTargets,
  optimizer: OptimizerType,
  sharding: ShardingStrategy,
  contextLength: number,
  batchSize: number,
  gpuCount: number,
  gradCheckpointing: boolean,
  flashAttnChunkedCe: boolean,
  isUnified: boolean,
  isCpuOnly = false,
  offloadTables = false,
  isAppleSilicon = false,
): {
  baseWeightsGB: number;
  offloadedTableGB: number;
  unquantizedEmbedGB: number;
  effectiveBpw: number;
  effectiveLabel: string;
  gradientsGB: number;
  optimizerGB: number;
  activationsGB: number;
  runtimeOverheadGB: number;
  activationsAndRuntimeGB: number;
  trainableParamsM: number;
} {
  const totalParams = model.totalParamsB * 1e9;
  const pleParams = (model.sparseTableParamsB ?? model.pleParamsB ?? 0) * 1e9;
  const embedParams = Math.min(
    totalParams * 0.65,
    model.vocabSize * model.hiddenDim * (model.tieWordEmbeddings ? 1 : 2),
  );
  const normAndRouterParams =
    model.layers * (model.hiddenDim * 2 + (model.isMoE ? model.hiddenDim * 64 : 0));

  let rawBaseWeightsGB = 0;
  let unquantizedEmbedGB = 0;
  let rawOffloadedPleGB = 0;
  let effectiveBpw = 16.0;
  let effectiveLabel = 'BF16 (16-bit Base)';
  const canHostRamOffloadTable = !isCpuOnly && !isUnified;

  if (mode === 'qlora') {
    // bitsandbytes NF4 keeps embed_tokens, lm_head, sparse lookup tables (PLE / N-gram nn.Embedding), RMSNorms & MoE routers in BF16 (2 B/param)
    // and quantizes transformer linear layers to NF4 + double quant (~4.25 bpw incl. metadata)
    const unquantizedParams = Math.min(totalParams * 0.85, embedParams + pleParams + normAndRouterParams);
    const quantizedParams = Math.max(0, totalParams - unquantizedParams);
    unquantizedEmbedGB = (unquantizedParams * 2) / GIB;
    const nf4BodyGB = (quantizedParams * (4.25 / 8)) / GIB;
    rawBaseWeightsGB = unquantizedEmbedGB + nf4BodyGB;
    if (offloadTables && pleParams > 0 && canHostRamOffloadTable) {
      rawOffloadedPleGB = Math.min(unquantizedEmbedGB * 0.9, (pleParams * 2) / GIB);
      rawBaseWeightsGB = Math.max(0.1, rawBaseWeightsGB - rawOffloadedPleGB);
      unquantizedEmbedGB = Math.max(0, unquantizedEmbedGB - rawOffloadedPleGB);
    }
    effectiveBpw = round2(((rawBaseWeightsGB + rawOffloadedPleGB) * GIB * 8) / Math.max(1, totalParams));
    const qPrefix = isAppleSilicon ? 'MLX 4-bit' : 'NF4';
    effectiveLabel =
      pleParams > 0
        ? `${qPrefix} + BF16 Embeds/Tables (~${effectiveBpw} bpw)`
        : `${qPrefix} + BF16 Embeds (~${effectiveBpw} bpw)`;
  } else {
    rawBaseWeightsGB = (totalParams * 2) / GIB;
    if (mode === 'lora' && offloadTables && pleParams > 0 && canHostRamOffloadTable) {
      rawOffloadedPleGB = Math.min(rawBaseWeightsGB * 0.6, (pleParams * 2) / GIB);
      rawBaseWeightsGB = Math.max(0.1, rawBaseWeightsGB - rawOffloadedPleGB);
    }
    effectiveBpw = 16.0;
    effectiveLabel = mode === 'full_ft' ? 'BF16 Mixed Precision' : 'BF16 (16-bit Base)';
  }

  // Exact trainable parameter count
  const trainableParams =
    mode === 'full_ft'
      ? totalParams
      : computeExactLoraTrainableParams(model, loraRank, loraTargets);
  const trainableParamsM = trainableParams / 1e6;

  // Gradients + LoRA adapter weights:
  // - Full FT: 2 B/param (BF16 gradients)
  // - BF16 LoRA: 2 B BF16 adapter + 2 B BF16 grad = 4 B/trainable param
  // - QLoRA (PEFT): 4 B FP32 adapter + 2 B BF16 grad = 6 B/trainable param
  const gradBytesPerParam = mode === 'full_ft' ? 2 : mode === 'qlora' ? 6 : 4;
  const rawGradsGB = (trainableParams * gradBytesPerParam) / GIB;

  // Optimizer states bytes per trainable param:
  // - Full FT / BF16 LoRA (AMP mixed precision): AdamW FP32 = 12 B (4 master + 4 m + 4 v); 8-bit AdamW = 6 B (4 master + 1 m + 1 v); SGD = 4 B
  // - QLoRA: adapters are already stored in FP32 above, so no duplicate 4 B master copy -> AdamW FP32 = 8 B (m+v); 8-bit AdamW = 2 B (8-bit m+v); SGD = 4 B
  const optBytesPerParam =
    mode === 'qlora'
      ? optimizer === 'adamw_fp32'
        ? 8
        : optimizer === 'adamw_8bit'
          ? 2
          : 4
      : optimizer === 'adamw_fp32'
        ? 12
        : optimizer === 'adamw_8bit'
          ? 6
          : 4;
  const rawOptGB = (trainableParams * optBytesPerParam) / GIB;

  // ZeRO / FSDP sharding across gpuCount:
  // Total cluster tank = gpuCount * singleGpuVram, so non-sharded items replicate (x gpuCount)
  // while sharded items remain 1x across the cluster. Activations are NEVER sharded across ZeRO-1/2/3.
  const effectiveSharding = gpuCount === 1 ? 'none' : sharding;
  const weightReplication = effectiveSharding === 'zero3' ? 1 : gpuCount;
  const gradOptReplication = effectiveSharding === 'none' ? gpuCount : 1;

  const baseWeightsGB = rawBaseWeightsGB * weightReplication;
  const gradientsGB = rawGradsGB * gradOptReplication;
  const optimizerGB = rawOptGB * gradOptReplication;

  // Analytical per-GPU forward/backward activations (distinct across Full FT vs LoRA/QLoRA, GC ON vs OFF, FlashAttn+ChunkedCE vs Eager):
  const H = model.hiddenDim;
  const S = contextLength;
  const B = batchSize;
  const L = model.layers;

  // Megatron-LM FlashAttention per-layer activation multiplier: ~34 bytes/token/hidden for Full FT vs ~20 for frozen-base LoRA/QLoRA
  const perLayerBytesPerTokH = mode === 'full_ft' ? 34 : 20;
  // MoE capacity factor (~1.2x active routing imbalance)
  const moeActScale = model.isMoE ? 1.2 : 1.0;

  let transformerActBytes = 0;
  if (gradCheckpointing) {
    // Checkpoint inputs saved at each layer boundary (2 B * L * B * S * H) + 1 active layer recomputed at a time
    transformerActBytes = 2 * L * B * S * H + perLayerBytesPerTokH * B * S * H * moeActScale;
    if (!flashAttnChunkedCe) {
      // Eager SDPA materializes O(S^2) attention scores for the active recomputed layer
      transformerActBytes += 2 * B * model.numHeads * S * S * 2;
    }
  } else {
    // All L layers keep full activations simultaneously
    transformerActBytes = L * perLayerBytesPerTokH * B * S * H * moeActScale;
    if (!flashAttnChunkedCe) {
      // Eager SDPA stores O(S^2) attention scores across all L layers
      transformerActBytes += L * 2 * B * model.numHeads * S * S * 2;
    }
  }

  // LoRA intermediate projection activations (B * S * r * adaptedModules * 2 bytes, scales cleanly with rank r=8..64)
  const loraIntermediateBytes =
    mode === 'full_ft'
      ? 0
      : (gradCheckpointing ? 1 : L) *
        (loraTargets === 'all_linear' ? 7 : 4) *
        B *
        S *
        loraRank *
        2;

  // Cross-entropy lm_head logits [B, S, V] in FP32 (4 bytes):
  // Chunked/fused CE (Liger / Unsloth) chunks logits at 1024 tokens; unchunked PyTorch materializes full [B, S, V]
  const ceTokenChunk = flashAttnChunkedCe ? Math.min(B * S, 1024) : B * S;
  const logitsCeBytes = ceTokenChunk * model.vocabSize * 4;

  const perGpuActivationsGB =
    (transformerActBytes + loraIntermediateBytes + logitsCeBytes) / GIB;

  // Real PyTorch training runtime overhead per GPU:
  // CUDA context + cuBLAS/FlashAttention workspace + caching allocator fragmentation buffer
  const baseCudaPerGpuGB = isCpuOnly || isUnified ? 0.5 : 1.25;
  // Multi-GPU NCCL communication ring/bucket buffers
  const ncclPerGpuGB = gpuCount > 1 && !isCpuOnly && !isUnified ? 0.55 : 0;
  // ZeRO-3 / FSDP all-gather prefetch buffer: max(largest single tensor [lm_head/embed], 2x single transformer block BF16)
  const singleBlockBf16GB =
    ((model.totalParamsB * 1e9 - embedParams) / Math.max(1, L) * 2) / GIB;
  const singleEmbedBf16GB = (model.vocabSize * H * 2) / GIB;
  const zero3AllGatherPerGpuGB =
    effectiveSharding === 'zero3' && gpuCount > 1
      ? Math.min(4.0, Math.max(singleEmbedBf16GB, singleBlockBf16GB * 2))
      : 0;
  // QLoRA peak on-the-fly BF16 dequantization scratch buffer (1 transformer MLP block materialized in BF16)
  const qloraDequantPerGpuGB =
    mode === 'qlora' ? Math.min(2.0, (3 * H * model.intermediateSize * 2) / GIB) : 0;

  const perGpuRuntimeGB =
    baseCudaPerGpuGB + ncclPerGpuGB + zero3AllGatherPerGpuGB + qloraDequantPerGpuGB;

  const activationsGB = perGpuActivationsGB * gpuCount;
  const runtimeOverheadGB = perGpuRuntimeGB * gpuCount;

  return {
    baseWeightsGB,
    offloadedTableGB: rawOffloadedPleGB,
    unquantizedEmbedGB: unquantizedEmbedGB * weightReplication,
    effectiveBpw,
    effectiveLabel,
    gradientsGB,
    optimizerGB,
    activationsGB,
    runtimeOverheadGB,
    activationsAndRuntimeGB: activationsGB + runtimeOverheadGB,
    trainableParamsM,
  };
}

export interface MoeStreamingSpeedOpts {
  readonly mode: 'strata' | 'llamacpp_lru' | 'llamacpp_moe';
  readonly cpuLayers?: number;
  readonly activeRoutedShare: number;
  readonly expertCacheHitRate: number;
  readonly hotExpertFraction?: number;
  readonly nonExpertBpw?: number;
  readonly usableVramGB?: number;
  readonly nvmeExpertSpillRatio: number;
  readonly streamedKvRatio: number;
  readonly nvmeTableMmap: boolean;
}

/**
 * Estimates single-stream autoregressive decode speed (tok/s):
 * - Strictly unit-consistent binary GiB / (GiB/s) using GB_TO_GIB conversion on decimal hardware specs
 * - Accounts for DeepSeek Sparse Attention (DSA / index_topk): stores full KV in RAM/VRAM,
 *   but per-token decode only reads top-K attended KV + compressed pooled indexer scan + indexer dot-product compute
 * - Models Strata dynamic MoE hot-expert streaming (Zipfian VRAM cache + hybrid CPU/PCIe miss overlap + NVMe spill + KV streaming)
 *   and llama.cpp static MoE expert offloading (--n-cpu-moe / --cpu-moe)
 * - Models distributed CPU / mini-PC clusters (e.g. 40x Intel N150 over 10 Gbps USB 3.2 DbC tree or 1 Gbps LAN)
 *   using aggregate sharded DDR bandwidth, MoE load imbalance, and 2*L AllReduce tree/ring collective latency
 */
export interface HardwareDecodeCalibration {
  readonly bwEfficiencyScale: number;
  readonly extraPerLayerOhMs: number;
}

/**
 * Shared hardware-architecture decode calibration reused identically by BOTH the VRAM Calculator
 * (llmVramEngine.ts) and the Simulation Lab (rigPhysicsEngine.ts):
 * - Apple Silicon Metal: accounts for realistic Metal stream efficiency and higher per-layer
 *   command-buffer / MoE / 3:1 Gated DeltaNet dispatch overhead on llama.cpp Metal vs native MLX.
 * - Consumer AMD RDNA 3 / RDNA 4 (RX 7000 / RX 9000): accounts for ROCm / Vulkan sparse MoE
 *   stream efficiency and dispatch overhead while leaving CDNA datacenter and Strix Halo untouched.
 * - Grace Blackwell Unified LPDDR5X (DGX Spark GB10): reflects shared 256-bit coherent LPDDR5X
 *   stream efficiency relative to discrete GDDR.
 * - Fine-grained MoE (>=128 experts) and 3:1 Gated DeltaNet hybrid architectures: models scattered
 *   small-expert GEMV stream efficiency and per-token recurrent state read/write overhead.
 */
export function computeHardwareDecodeCalibration(opts: {
  readonly gpu: Pick<GpuPreset, 'vendor' | 'arch' | 'isAppleSilicon' | 'isCpuOnly' | 'isUnified'>;
  readonly model: Pick<ModelPreset, 'isMoE' | 'attentionLayerRatio' | 'numExperts'> &
    Partial<Pick<ModelPreset, 'layers' | 'sparseAttnTopK' | 'sparseTableParamsB'>>;
  readonly engineKind: 'mlx' | 'strata_basalt' | 'standard';
  readonly useDenseActive?: boolean;
  readonly vulkan?: boolean;
}): HardwareDecodeCalibration {
  const { gpu, model, engineKind, useDenseActive = false } = opts;
  if (gpu.isCpuOnly) {
    return { bwEfficiencyScale: 1.0, extraPerLayerOhMs: 0 };
  }
  const effectiveIsMoE = model.isMoE && !useDenseActive;
  const isFineGrainedMoE = effectiveIsMoE && (model.numExperts ?? 0) >= 128;
  const isHybrid =
    Boolean(model.attentionLayerRatio) &&
    (model.attentionLayerRatio ?? 1) > 0 &&
    (model.attentionLayerRatio ?? 1) < 1;

  if (gpu.isAppleSilicon) {
    const isLegacyApple = gpu.arch === 'apple_m1' || gpu.arch === 'apple_m2';
    const isMetal4Apple = gpu.arch === 'apple_m5';
    if (engineKind === 'mlx') {
      return {
        bwEfficiencyScale: (isLegacyApple ? 0.9 : 1.0) * (isFineGrainedMoE ? 0.91 : 1.0),
        extraPerLayerOhMs:
          (effectiveIsMoE ? (isFineGrainedMoE ? 0.095 : 0.08) : 0) +
          (isHybrid ? (isLegacyApple ? 0.06 : 0.025) : 0),
      };
    }
    if (isMetal4Apple) {
      return {
        bwEfficiencyScale: 0.94,
        extraPerLayerOhMs: (effectiveIsMoE ? 0.095 : 0) + (isHybrid ? 0.03 : 0),
      };
    }
    return {
      bwEfficiencyScale: isLegacyApple ? 0.88 : 0.9,
      extraPerLayerOhMs:
        (effectiveIsMoE ? 0.19 : 0) + (isHybrid ? (isLegacyApple ? 0.34 : 0.065) : 0),
    };
  }

  // The native AMD routing costs do not describe llama.cpp's Vulkan kernels.
  // Use the shared MoE model for Vulkan until a build-specific profile is measured.
  if (!opts.vulkan && gpu.vendor === 'amd' && gpu.arch === 'rdna4' && effectiveIsMoE) {
    return {
      bwEfficiencyScale: engineKind === 'strata_basalt' ? 0.94 : 0.92,
      extraPerLayerOhMs: engineKind === 'strata_basalt' ? 0.015 : 0.024,
    };
  }

  if (!opts.vulkan && gpu.vendor === 'amd' && gpu.arch === 'rdna3' && effectiveIsMoE) {
    return {
      bwEfficiencyScale: engineKind === 'strata_basalt' ? 0.88 : 0.8,
      extraPerLayerOhMs: engineKind === 'strata_basalt' ? 0.035 : 0.085,
    };
  }

  // Strata and Basalt already model fused MoE routing & streaming overhead directly in their engine kernels
  if (engineKind === 'strata_basalt') {
    return {
      bwEfficiencyScale: gpu.arch === 'grace_blackwell' && gpu.isUnified ? 0.88 : 1.0,
      extraPerLayerOhMs: 0,
    };
  }

  let bwEfficiencyScale = 1.0;
  let extraPerLayerOhMs = 0;

  if (gpu.arch === 'grace_blackwell' && gpu.isUnified) {
    bwEfficiencyScale *= 0.86;
  }

  if (isFineGrainedMoE) {
    bwEfficiencyScale *= 0.89;
    extraPerLayerOhMs += 0.008;
  }

  if (isHybrid) {
    extraPerLayerOhMs += 0.006;
    // Retain the existing Blackwell hybrid MoE calibration (Reddit batch 2,
    // case 4b). Its 2.688 ms dispatch budget was spread across 48 blocks
    // at 56 µs each. The checkpoint actually has 40, for 67.2 µs per block.
    // Sparse attention and lookup-table graphs have their own latency budget.
    if (
      !opts.vulkan && gpu.arch === 'blackwell' && effectiveIsMoE &&
      !model.sparseAttnTopK && !model.sparseTableParamsB &&
      model.layers === 40 && model.numExperts === 256 && model.attentionLayerRatio === 0.25
    ) {
      extraPerLayerOhMs += 0.0112;
    }
  }

  return { bwEfficiencyScale, extraPerLayerOhMs };
}

/**
 * Determines whether sparse top-K attention skipping (DSA / QSA) is active during decode.
 * MLA+DSA models (DeepSeek V3.2 / V4) are sparse across engines; on ultra-long >128K filled contexts,
 * mainline llama.cpp / Ollama / ik_llama.cpp evaluate non-MLA GQA layers with dense FlashAttention.
 */
export function hasNativeSparseAttnKernel(
  model: Pick<ModelPreset, 'attentionType' | 'sparseAttnTopK'>,
  engineId?: string,
  contextLength = 0,
): boolean {
  if (!model.sparseAttnTopK || model.sparseAttnTopK <= 0) return false;
  if (model.attentionType === 'mla') return true;
  if (
    contextLength > 131072 &&
    (engineId === 'llamacpp' || engineId === 'ollama' || engineId === 'ik_llamacpp')
  ) {
    return false;
  }
  return true;
}

/**
 * Shared low-occupancy FlashAttention decode compute time at the occupied sequence length.
 * Reused identically by both llmVramEngine.ts and rigPhysicsEngine.ts so 1K -> 1M context
 * decay curves reflect real GQA FlashAttention vector/softmax compute alongside KV bandwidth.
 * Speculative verification amortizes the shared KV scan across verifyTokens via higher MMA occupancy.
 */
export function computeDecodeAttentionComputeSec(opts: {
  readonly model: ModelPreset;
  readonly contextLength: number;
  readonly batchSize: number;
  readonly verifyTokens?: number;
  readonly totalFp16Tflops: number;
  readonly sparseAttnActive: boolean;
}): number {
  const {
    model,
    contextLength,
    batchSize,
    verifyTokens = 1,
    totalFp16Tflops,
    sparseAttnActive,
  } = opts;
  if (contextLength <= 0 || totalFp16Tflops <= 0) return 0;

  let globalAttnLayers = 0;
  let globalHeadDim = model.headDim;
  let localSwaLayers = 0;
  const swaWin = model.swaWindow ?? contextLength;

  if (model.kvGlobalLayers !== undefined && model.kvLocalLayers !== undefined) {
    globalAttnLayers = model.kvGlobalLayers;
    globalHeadDim = model.globalHeadDim ?? model.headDim;
    localSwaLayers = model.kvLocalLayers;
  } else {
    const isHybrid =
      Boolean(model.attentionLayerRatio) &&
      (model.attentionLayerRatio ?? 1) > 0 &&
      (model.attentionLayerRatio ?? 1) < 1;
    const attnLayers = isHybrid
      ? Math.max(1, Math.round(model.layers * (model.attentionLayerRatio as number)))
      : model.layers;
    if (model.swaLocalRatio && model.swaWindow && model.swaLocalRatio > 0) {
      localSwaLayers = Math.round(attnLayers * model.swaLocalRatio);
      globalAttnLayers =
        model.swaLocalRatio >= 0.99 ? 0 : Math.max(1, attnLayers - localSwaLayers);
    } else {
      globalAttnLayers = attnLayers;
    }
  }

  const effectiveGlobalCtx =
    sparseAttnActive && model.sparseAttnTopK
      ? Math.min(contextLength, model.sparseAttnTopK)
      : contextLength;
  const effectiveLocalCtx = Math.min(contextLength, swaWin);

  // Speculative draft verification shares the KV load across verifyTokens inside a tiled FA pass
  const effectiveBatchFlopsScale =
    Math.max(1, batchSize) * (1 + (Math.max(1, verifyTokens) - 1) * 0.12);
  const decodeAttnFlops =
    4 *
    (globalAttnLayers * effectiveGlobalCtx * globalHeadDim +
      localSwaLayers * effectiveLocalCtx * model.headDim) *
    model.numHeads *
    effectiveBatchFlopsScale;

  const gqaRatio = Math.max(1, model.numHeads / Math.max(1, model.numKvHeads));
  const attnTflopsEff =
    batchSize >= 8 ? 0.34 : batchSize >= 4 ? 0.28 : gqaRatio >= 8 ? 0.22 : 0.26;

  const effectiveAttnFlopsPerSec = Math.max(1e10, totalFp16Tflops * 1e12 * attnTflopsEff);
  return decodeAttnFlops / effectiveAttnFlopsPerSec;
}

export function estimateDecodeTokPerSec(
  model: ModelPreset,
  bpw: number,
  kvCacheGB: number,
  gpu: GpuPreset,
  gpuCount: number,
  offloadLayers: number,
  useDenseActive = false,
  batchSize = 1,
  offloadTables = false,
  contextLength = 0,
  interconnectId: ClusterInterconnectId = 'auto',
  moeStreamingOpts?: MoeStreamingSpeedOpts,
  ramType: SystemRamType = 'ddr5',
  storageType: StorageTierId = 'nvme4',
  ssdTableOffload = false,
  runtime: RuntimeEngine = 'llamacpp',
  streamedKvRatioFallback = 0,
  nonExpertActiveBpw?: number,
  kvPrecisionId?: KvPrecisionId,
  quantId?: QuantId,
): number {
  const activeParamsB = useDenseActive ? model.totalParamsB : model.activeParamsB;
  const effectiveNodes = isSingleNodeCpuOnly(gpu) ? 1 : Math.max(1, gpuCount);
  const ramSpec = getRamTypeSpec(ramType);
  const storageSpec = getStorageTierSpec(storageType);
  const ramScale = ramSpec.bwScale;
  const effectiveCpuPresetBwGBs = isConsumerCpuPreset(gpu)
    ? gpu.bandwidthGBs * ramScale
    : gpu.bandwidthGBs;

  // Coupon-collector MoE multi-batch active routed-expert scaling:
  // Across batchSize > 1 concurrent sequences, non-expert weights are shared 1x while distinct routed experts
  // activated per layer grow as E * (1 - (1 - k/E)^batchSize), preventing unrealistic 2.0x linear MoE scaling!
  const sparseParamsBForRouting = Math.min(
    model.totalParamsB * 0.65,
    Math.max(0, model.sparseTableParamsB ?? model.pleParamsB ?? 0),
  );
  const nonTableParamsBForRouting = Math.max(0.05, model.totalParamsB - sparseParamsBForRouting);
  const moeE = Math.max(4, model.numExperts ?? 64);
  const moeK = Math.max(
    1,
    Math.min(
      moeE - 1,
      model.expertsPerTok ??
        Math.max(1, Math.round(moeE * Math.min(0.35, model.activeParamsB / nonTableParamsBForRouting))),
    ),
  );
  const uniqueBatchExperts =
    model.isMoE && !useDenseActive && batchSize > 1
      ? moeE * (1 - Math.pow(1 - moeK / moeE, batchSize))
      : moeK;
  const routedBatchScale = uniqueBatchExperts / moeK;

  let resolvedActiveRoutedShare = 0;
  if (model.isMoE && !useDenseActive) {
    if (moeStreamingOpts) {
      resolvedActiveRoutedShare = Math.max(0, Math.min(0.95, moeStreamingOpts.activeRoutedShare));
    } else if (model.activeRoutedParamsB && model.activeRoutedParamsB > 0) {
      resolvedActiveRoutedShare = Math.max(
        0.05,
        Math.min(0.95, model.activeRoutedParamsB / Math.max(0.1, model.activeParamsB)),
      );
    } else {
      const estRoutedB =
        model.routedExpertsParamsB ??
        Math.min(
          nonTableParamsBForRouting * (moeE >= 128 ? 0.985 : 0.965),
          Math.max(0, nonTableParamsBForRouting - model.activeParamsB) * (moeE / Math.max(1, moeE - moeK)),
        );
      resolvedActiveRoutedShare = Math.max(
        0.15,
        Math.min(0.92, (estRoutedB * (moeK / moeE)) / Math.max(0.1, model.activeParamsB)),
      );
    }
  }

  const nonExpBpwEff =
    !useDenseActive && model.isMoE && nonExpertActiveBpw !== undefined
      ? nonExpertActiveBpw
      : bpw;
  const singleStreamActiveNonExpertGB =
    (activeParamsB * (1 - resolvedActiveRoutedShare) * 1e9 * (nonExpBpwEff / 8)) / GIB;
  // In mixed GGUFs the routed experts can use a different precision from
  // the backbone. The tensor inventory supersedes the blended average.
  const singleStreamActiveRoutedGB = !useDenseActive && model.gguf?.routedExpertBytes
    ? model.gguf.routedExpertBytes * (moeK / moeE) / GIB
    : (activeParamsB * resolvedActiveRoutedShare * 1e9 * (bpw / 8)) / GIB;
  const activeWeightsGB =
    singleStreamActiveNonExpertGB + singleStreamActiveRoutedGB * routedBatchScale;

  // DSA / QSA sparse attention: decode skips full KV reads only when the engine natively supports sparse top-K kernels
  let effectiveKvReadGB = kvCacheGB;
  let dsaIndexerComputeSeconds = 0;
  const sparseAttnActive =
    hasNativeSparseAttnKernel(model, runtime, contextLength) &&
    Boolean(model.sparseAttnTopK) &&
    contextLength > (model.sparseAttnTopK ?? 0);
  const cpuComputeScale =
    isConsumerCpuPreset(gpu)
      ? ramType === 'ddr3'
        ? 0.55
        : ramType === 'ddr4'
          ? 0.85
          : 1.0
      : 1.0;
  const nodeGflops =
    gpu.gflopsPerNode !== undefined
      ? gpu.gflopsPerNode * cpuComputeScale
      : gpu.isCpuOnly
        ? Math.max(30, effectiveCpuPresetBwGBs * 2)
        : Math.max(4000, gpu.bandwidthGBs * 20);
  const clusterGflops = nodeGflops * effectiveNodes * (gpu.isCpuOnly ? 0.9 : 0.65);

  if (sparseAttnActive && model.sparseAttnTopK && kvCacheGB > 0) {
    const fixedSsmGB = computeFixedSsmStateGB(model, batchSize);
    const pool = model.sparseAttnIndexerPool ?? 4;
    const idxDim = model.sparseAttnIndexerDim ?? 128;
    const idxHeads = model.sparseAttnIndexerHeads ?? 32;
    const attnLayers =
      model.attentionLayerRatio && model.attentionLayerRatio > 0 && model.attentionLayerRatio < 1
        ? Math.max(1, Math.round(model.layers * model.attentionLayerRatio))
        : model.layers;
    const topKFrac = Math.min(1, model.sparseAttnTopK / contextLength);
    const indexerReadGB =
      (attnLayers * (contextLength / pool) * idxDim * Math.max(1, batchSize)) / GIB;
    const attnKvOnlyGB = Math.max(0, kvCacheGB - fixedSsmGB - indexerReadGB);
    effectiveKvReadGB = fixedSsmGB + attnKvOnlyGB * topKFrac + indexerReadGB;

    // Indexer dot-product FLOPs: attnLayers * (ctx/pool) * idxHeads * idxDim * 2 * batch
    const totalIndexerGflops =
      (attnLayers * (contextLength / pool) * idxHeads * idxDim * 2 * Math.max(1, batchSize)) / 1e9;
    dsaIndexerComputeSeconds = totalIndexerGflops / Math.max(10, clusterGflops);
  }

  const totalGpuFp16Tflops = gpu.isCpuOnly
    ? 0
    : Math.max(4, gpu.fp16Tflops * effectiveNodes);
  const decodeAttnComputeSeconds =
    !gpu.isCpuOnly
      ? computeDecodeAttentionComputeSec({
          model,
          contextLength,
          batchSize: Math.max(1, batchSize),
          totalFp16Tflops: totalGpuFp16Tflops,
          sparseAttnActive,
        })
      : 0;

  // Distributed x86 Mini-PC / CPU Cluster, multi-node Unified AI Boxes/Macs, OR explicit network interconnect
  const useDistributedInterconnectModel =
    effectiveNodes > 1 &&
    (Boolean(gpu.isClusterableCpu) || Boolean(gpu.isUnified) || interconnectId !== 'auto');

  if (gpu.isCpuOnly && !useDistributedInterconnectModel) {
    // Single-node CPU + System RAM inference (llama.cpp -ngl 0): decimal GB/s -> binary GiB/s * 0.72 stream eff
    const effectiveCpuBWGiBs = effectiveCpuPresetBwGBs * GB_TO_GIB * 0.72;
    const readSeconds = (activeWeightsGB + effectiveKvReadGB) / effectiveCpuBWGiBs;
    const batchComputeSeconds =
      batchSize > 1 ? (2 * activeParamsB * batchSize) / Math.max(10, clusterGflops) : 0;
    const perLayerOverheadMs = model.isMoE && !useDenseActive ? 0.095 : 0.065;
    const overheadSeconds = (model.layers * perLayerOverheadMs) / 1000;
    const baseStepSec =
      readSeconds + dsaIndexerComputeSeconds + batchComputeSeconds + overheadSeconds;
    const ssdFactor = ssdTableOffload ? (storageType === 'nvme4' ? 1.03 : 1.05) : 1.0;
    const ssdLatencySec = ssdTableOffload ? storageSpec.sparseLookupLatencyMs / 1000 : 0;
    return 1 / Math.max(0.002, baseStepSec * ssdFactor + ssdLatencySec);
  }

  if (useDistributedInterconnectModel) {
    const resolvedLinkId =
      interconnectId !== 'auto'
        ? interconnectId
        : (gpu.defaultInterconnect ??
          (gpu.isAppleSilicon ? 'tb5_120g' : gpu.isCpuOnly ? 'usb3_10g' : 'nic_200g'));
    const link = getInterconnectSpec(resolvedLinkId);
    const streamEff = gpu.isCpuOnly ? 0.72 : 0.78;
    const distHwCal = computeHardwareDecodeCalibration({
      gpu,
      model,
      engineKind: runtime === 'strata' ? 'strata_basalt' : 'standard',
      useDenseActive,
    });
    // MoE routing across many distributed CPU/EP nodes creates straggler load imbalance;
    // unified multi-node boxes/Macs use Tensor Parallel (balanced expert shards) or Pipeline Split (1 node/layer).
    const moeImbalance =
      model.isMoE && !useDenseActive && !gpu.isUnified
        ? 1 + Math.min(0.65, 0.105 * Math.log2(effectiveNodes))
        : 1.0;
    const nodeBwForCluster = gpu.isCpuOnly ? effectiveCpuPresetBwGBs : gpu.bandwidthGBs;
    const isPipelineLlamaUnified =
      Boolean(gpu.isUnified) && (runtime === 'llamacpp' || runtime === 'ollama');
    const unifiedNodeBwScale = isPipelineLlamaUnified
      ? 1.0
      : gpu.isUnified
        ? 1 + (Math.min(effectiveNodes, 8) - 1) * (gpu.isAppleSilicon ? 0.68 : 0.72)
        : effectiveNodes;
    const aggregateEffBWGiBs =
      (nodeBwForCluster *
        GB_TO_GIB *
        streamEff *
        distHwCal.bwEfficiencyScale *
        unifiedNodeBwScale) /
      moeImbalance;

    const readSeconds = (activeWeightsGB + effectiveKvReadGB) / aggregateEffBWGiBs;

    // Balanced 3-ary tree (e.g. 1->3->9->27 = 40 nodes -> 3 hops up + 3 down = 6 hops), ring, or switched fabric
    let roundTripHops = 2;
    if (link.topology === 'tree') {
      const treeDepth =
        effectiveNodes <= 2
          ? 1
          : Math.max(1, Math.ceil(Math.log(2 * effectiveNodes + 1) / Math.log(3) - 1e-9) - 1);
      roundTripHops = effectiveNodes <= 2 ? 1 : treeDepth * 2;
    } else if (link.topology === 'ring') {
      roundTripHops = 2 * Math.max(1, Math.ceil(Math.log2(effectiveNodes) - 1e-9));
    }

    // Pipeline split pays (N - 1) stage boundary hops; Tensor Parallel pays 2 collective AllReduces per layer
    const payloadBytes = model.hiddenDim * 2 * Math.max(1, Math.min(batchSize, 32));
    const serializationMs = (payloadBytes * 2) / (link.bandwidthGBs * 1e6);
    const perAllReduceMs = roundTripHops * link.hopLatencyMs + serializationMs;
    const syncSeconds = isPipelineLlamaUnified
      ? ((effectiveNodes - 1) * (link.hopLatencyMs + serializationMs * 0.5)) / 1000
      : (2 * model.layers * perAllReduceMs) / 1000;

    // On low-power CPU clusters (e.g. Intel N150), batch > 1 shifts decode into DDR5/AVX2 roofline overlap
    // (producing realistic batched ceilings like ~40 tok/s aggregate on 40x N150!)
    const batchComputeSeconds =
      gpu.isCpuOnly && batchSize > 1
        ? (2 * activeParamsB * batchSize) / Math.max(10, clusterGflops)
        : !gpu.isCpuOnly && batchSize >= 16
          ? (batchSize * activeParamsB * 0.00012) / Math.max(1, Math.min(effectiveNodes, 8))
          : 0;
    const readAndComputeSeconds =
      gpu.isCpuOnly && batchSize > 1
        ? Math.max(readSeconds, batchComputeSeconds) + 0.25 * Math.min(readSeconds, batchComputeSeconds)
        : readSeconds + batchComputeSeconds;

    const perLayerOverheadMs =
      (model.isMoE && !useDenseActive
        ? 0.016 + 0.026 * Math.pow(routedBatchScale, 0.7)
        : 0.016) + distHwCal.extraPerLayerOhMs;
    const overheadSeconds = (model.layers * perLayerOverheadMs) / 1000;
    const sparseLookupPenalty = ssdTableOffload
      ? storageType === 'nvme4'
        ? 1.03
        : 1.05
      : offloadTables && !gpu.isUnified && !gpu.isCpuOnly
        ? 1.03
        : 1.0;
    const ssdLatencySec = ssdTableOffload ? storageSpec.sparseLookupLatencyMs / 1000 : 0;

    const totalStepSeconds = Math.max(
      0.001,
      (readAndComputeSeconds +
        decodeAttnComputeSeconds +
        dsaIndexerComputeSeconds +
        syncSeconds +
        overheadSeconds) *
        sparseLookupPenalty +
        ssdLatencySec,
    );
    return 1 / totalStepSeconds;
  }

  const clampedOffload = Math.max(0, Math.min(model.layers, offloadLayers));
  const offloadRatio = clampedOffload / model.layers;

  const gpuActiveGB = activeWeightsGB * (1 - offloadRatio);
  const cpuActiveGB = activeWeightsGB * offloadRatio;

  // Physically realistic multi-GPU interconnect scaling:
  // - NVLink DC nodes scale TP up to 8x intra-node; >8x switches to Pipeline Parallelism (single-stream BW plateaus at 8x)
  // - llama.cpp / Ollama on non-NVLink PCIe consumer/workstation GPUs default to layer-split pipeline execution (1.0x single-stream BW)
  // - Serving engines (vLLM / SGLang / TRT-LLM) on PCIe GPUs run Tensor Parallelism (saturating ~2.15x-2.25x over PCIe AllReduce)
  const cluster = getGpuClusterSpec(gpu);
  const isPipelineOnlyRuntime = runtime === 'llamacpp' || runtime === 'ollama';
  let multiGpuFactor = 1;
  if (effectiveNodes > 1) {
    if (gpu.isAppleSilicon) {
      multiGpuFactor = 1 + (Math.min(effectiveNodes, 4) - 1) * 0.35;
    } else if (gpu.isUnified) {
      multiGpuFactor = 1 + (Math.min(effectiveNodes, 4) - 1) * 0.45;
    } else if (cluster.hasNvlink) {
      const intraNodeTp = Math.min(effectiveNodes, 8);
      multiGpuFactor = 1 + (intraNodeTp - 1) * 0.72;
    } else if (isPipelineOnlyRuntime) {
      multiGpuFactor = 1.0;
    } else {
      // PCIe cards (no NVLink): all-reduce overhead caps single-stream TP speedup around 2.25x
      multiGpuFactor = effectiveNodes === 2 ? 1.55 : effectiveNodes <= 4 ? 2.15 : 2.25;
    }
  }
  const resident = effectiveNodes === 1 && !useDenseActive && !moeStreamingOpts &&
    !offloadLayers && !offloadTables && !ssdTableOffload && !streamedKvRatioFallback;
  const arc = resident && batchSize === 1
    ? arcHybridDecode({
        gpu, model, engine: runtime, backend: 'sycl', quant: quantId,
        precision: kvPrecisionId, depth: contextLength,
      })
    : undefined;
  const hwCal = (resident && vegaDecodeCalibration({
    gpu, model, engineId: runtime, backend: 'rocm', bpw, batchSize,
  })) || computeHardwareDecodeCalibration({
    gpu,
    model,
    engineKind:
      runtime === 'strata' || moeStreamingOpts?.mode === 'llamacpp_lru'
        ? 'strata_basalt'
        : 'standard',
    useDenseActive,
  });
  const effectiveGpuBWGiBs =
    gpu.bandwidthGBs * GB_TO_GIB * 0.78 * hwCal.bwEfficiencyScale * multiGpuFactor;

  let gpuReadSeconds = 0;
  let cpuReadSeconds = 0;
  let pcieKvSeconds = 0;
  let moeEngineMultiplier = 1.0;

  if (moeStreamingOpts && !useDenseActive && model.isMoE) {
    // Non-expert backbone (attention/SSM + shared experts + lm_head) runs 100% on GPU (shared 1x across batch);
    // routed experts scale by coupon-collector uniqueExperts/k across batchSize > 1 and split between VRAM cache & RAM/NVMe!
    const routedShare = Math.max(0, Math.min(0.95, moeStreamingOpts.activeRoutedShare));
    const nonExpertBpw = moeStreamingOpts.nonExpertBpw ?? bpw;
    const activeNonExpertGB =
      (activeParamsB * (1 - routedShare) * 1e9 * (nonExpertBpw / 8)) / GIB;
    const activeRoutedGB = moeStreamingOpts.mode === 'llamacpp_moe' && model.gguf?.routedExpertBytes
      ? singleStreamActiveRoutedGB * routedBatchScale
      : ((activeParamsB * routedShare * 1e9 * (bpw / 8)) / GIB) * routedBatchScale;
    const hitRate = Math.max(0, Math.min(1, moeStreamingOpts.expertCacheHitRate));
    const gpuRoutedGB = activeRoutedGB * hitRate;
    const missRoutedGB = activeRoutedGB * (1 - hitRate);

    // Sub-4-bit GGUF K/IQ quants (Q2_K / IQ2_S / Q3_K_M) incur LUT/bit-unpacking dequantization overhead
    const dequantEff = bpw < 3.5 ? 0.76 : bpw < 4.1 ? 0.9 : 1.0;
    const nonExpDequantEff = bpw < 3.5 ? 0.85 : 1.0;

    const streamedKvFrac = Math.max(0, Math.min(0.98, moeStreamingOpts.streamedKvRatio));
    const vramKvReadGB = effectiveKvReadGB * (1 - streamedKvFrac);
    const pcieKvReadGB = effectiveKvReadGB * streamedKvFrac;

    gpuReadSeconds =
      activeNonExpertGB / (effectiveGpuBWGiBs * nonExpDequantEff) +
      gpuRoutedGB / (effectiveGpuBWGiBs * dequantEff) +
      vramKvReadGB / effectiveGpuBWGiBs;
    const pcieKvBwGBs =
      ramType === 'ddr3' ? 13 : ramType === 'ddr4' ? 20 : PCIE_GEN4_STREAM_BW_GBS;
    pcieKvSeconds =
      pcieKvReadGB > 0 ? pcieKvReadGB / (pcieKvBwGBs * GB_TO_GIB) : 0;

    if (moeStreamingOpts.mode === 'strata' || moeStreamingOpts.mode === 'llamacpp_lru') {
      const isLru = moeStreamingOpts.mode === 'llamacpp_lru';
      const nvmeFrac = Math.max(0, Math.min(1, moeStreamingOpts.nvmeExpertSpillRatio));
      const effVramGB = moeStreamingOpts.usableVramGB ?? gpu.vramGB * effectiveNodes;
      const hotFrac = moeStreamingOpts.hotExpertFraction ?? hitRate;
      const isServerMultiChRam = ramScale >= 2.0 && effVramGB >= 18;
      // Strata with zero NVMe spill (model + lookup table pinned in >=32 GB RAM) uses async double-buffered
      // CPU+GPU expert prefetching without tight-cache PCIe thrash, matching rigPhysicsEngine.ts.
      const isStrataRamResident =
        moeStreamingOpts.mode === 'strata' && !moeStreamingOpts.nvmeTableMmap && nvmeFrac < 0.05;
      const isTightCache =
        !isServerMultiChRam &&
        !isStrataRamResident &&
        (effVramGB <= 9.5 || hotFrac < 0.08);

      // Multi-channel server RAM executes cold experts on CPU cores directly in DDR4/DDR5
      // with Zipfian warm-cold overlap across concurrent users when batchSize > 1.
      const batchColdOverlapFactor =
        isServerMultiChRam && batchSize > 1
          ? Math.pow(batchSize, 0.68) / Math.max(1, routedBatchScale)
          : 1.0;
      const effectiveMissRoutedGB = missRoutedGB * batchColdOverlapFactor;
      const ramMissGB = effectiveMissRoutedGB * (1 - nvmeFrac);
      const nvmeMissGB = effectiveMissRoutedGB * nvmeFrac;

      let missBwGBs: number;
      if (isServerMultiChRam) {
        const serverRamBwGBs = CPU_DDR_BANDWIDTH_GBS * ramScale;
        const batchRamScale = batchSize > 1 ? 1 + Math.min(0.22, (batchSize - 1) * 0.04) : 1.0;
        missBwGBs = (isLru ? serverRamBwGBs * 0.88 + 12 : serverRamBwGBs * 0.96 + 12) * batchRamScale;
      } else if (isStrataRamResident && effVramGB <= 12.5) {
        // Keep 6-12 GB Strata cards bounded below physical consumer DDR4/DDR5 bandwidth (matching rigPhysicsEngine.ts)
        missBwGBs = Math.max(12.8, CPU_DDR_BANDWIDTH_GBS * ramScale * 1.12);
      } else {
        const baseMissBwGBs = isLru
          ? isTightCache
            ? LLAMACPP_LRU_TIGHT_MISS_BW_GBS
            : LLAMACPP_LRU_MISS_BW_GBS
          : isTightCache
            ? STRATA_TIGHT_MISS_BW_GBS
            : STRATA_MISS_HYBRID_BW_GBS;
        missBwGBs = baseMissBwGBs * ramScale;
      }
      const rawRamMissSec =
        ramMissGB > 0 ? ramMissGB / (missBwGBs * GB_TO_GIB * dequantEff) : 0;

      // Dynamic MoE caching overlaps CPU/PCIe misses with GPU hot experts; Strata's async DMA overlaps more aggressively than generic GGML ClassLRU
      const gpuHotOnlySec = gpuRoutedGB / (effectiveGpuBWGiBs * dequantEff);
      const overlappedRamMissSec =
        rawRamMissSec > 0
          ? isLru
            ? Math.max(rawRamMissSec * 0.48, rawRamMissSec - gpuHotOnlySec * 0.42)
            : Math.max(rawRamMissSec * 0.35, rawRamMissSec - gpuHotOnlySec * 0.6)
          : 0;

      // Per-layer CPU-GPU miss dispatch & synchronization floor (aligned with rigPhysicsEngine.ts):
      // Each layer with >=1 cache miss pays dispatch/sync latency plus per-cold-expert scatter cost on tight caches
      const missLayers =
        hitRate < 0.999 ? model.layers * (1 - Math.pow(hitRate, uniqueBatchExperts)) : 0;
      const tightCacheExtraMs = isTightCache ? (isLru ? 0.085 : 0.055) : 0;
      const baseMissSyncMs = (isLru ? 0.125 : 0.105) + tightCacheExtraMs;
      const uniqueColdEst = Math.max(0, uniqueBatchExperts * (1 - hitRate));
      const perColdExpertMs = isTightCache ? (isLru ? 0.072 : 0.06) : 0;
      const missSyncSec =
        missLayers > 0
          ? (missLayers * (baseMissSyncMs / dequantEff) +
              model.layers * uniqueColdEst * (perColdExpertMs / dequantEff)) /
            1000
          : 0;

      const ramWithSyncSec =
        missLayers > 0
          ? Math.max(overlappedRamMissSec, missSyncSec) +
            Math.min(overlappedRamMissSec, missSyncSec) * (isTightCache ? 0.45 : 0.18)
          : overlappedRamMissSec;
      const spillReadBwGBs =
        storageType === 'nvme4' ? NVME_RANDOM_EXPERT_BW_GBS : storageSpec.spillReadBwGBs;
      const nvmeMissSec =
        nvmeMissGB > 0 ? nvmeMissGB / (spillReadBwGBs * GB_TO_GIB) : 0;
      cpuReadSeconds = ramWithSyncSec + nvmeMissSec;
      if (isLru && missLayers > 0) {
        moeEngineMultiplier = 1.07;
      }
    } else {
      // llama.cpp --n-cpu-moe: static CPU DDR compute for offloaded routed-expert layers
      const hostRamBwGBs = CPU_DDR_BANDWIDTH_GBS * ramScale;
      const efficiency = ramScale < 2 && batchSize === 1 ? CPU_EXPERT_STREAM_EFFICIENCY : 1;
      cpuReadSeconds = missRoutedGB / (hostRamBwGBs * GB_TO_GIB * dequantEff * efficiency);
      // The Calculator assumes a standard desktop link and two 8 μs hops per CPU block.
      const cpuLayers = moeStreamingOpts.cpuLayers ?? Math.round(model.layers * (1 - hitRate));
      pcieKvSeconds += cpuLayers * (16e-6 + 4 * batchSize * model.hiddenDim / (pcieKvBwGBs * 1e9));
    }
  } else {
    const dequantEff = !useDenseActive && bpw < 3.5 ? 0.8 : 1.0;
    const hostRamBwGBs = CPU_DDR_BANDWIDTH_GBS * ramScale;
    const streamedKvFrac = Math.max(0, Math.min(0.98, streamedKvRatioFallback));
    const vramKvReadGB = effectiveKvReadGB * (1 - streamedKvFrac);
    const pcieKvReadGB = effectiveKvReadGB * streamedKvFrac;
    const pcieKvBwGBs =
      ramType === 'ddr3' ? 13 : ramType === 'ddr4' ? 20 : PCIE_GEN4_STREAM_BW_GBS;
    const scan = resident && batchSize === 1
      ? arcKvReadSeconds({
          gpu, model, backend: 'sycl', engine: runtime, precision: kvPrecisionId, vramKvReadGB,
          effectiveGpuBWGiBs, attentionComputeSec: decodeAttnComputeSeconds,
        })
      : vramKvReadGB / effectiveGpuBWGiBs;
    const weightRead = gpuActiveGB / ((arc?.weightGiBs ?? effectiveGpuBWGiBs) * dequantEff);
    gpuReadSeconds = weightRead + Math.max(scan, (arc?.scanFloorSec ?? 0) - decodeAttnComputeSeconds);
    pcieKvSeconds =
      pcieKvReadGB > 0 ? pcieKvReadGB / (pcieKvBwGBs * GB_TO_GIB) : 0;
    cpuReadSeconds =
      cpuActiveGB > 0 ? cpuActiveGB / (hostRamBwGBs * GB_TO_GIB * dequantEff) : 0;
  }

  // Arithmetic intensity compute-roofline dampening for large serving batches (>= 16)
  const batchComputeSeconds =
    batchSize >= 16 ? (batchSize * activeParamsB * 0.00012) / Math.max(1, multiGpuFactor) : 0;

  // Kernel launch + MoE router/expert dispatch + inter-GPU / inter-node sync latency floor per token
  // On MoE models at batchSize > 1, extra unique experts scale the MoE dispatch portion sub-linearly
  const moeDispatchScale =
    model.isMoE && !useDenseActive && batchSize > 1 ? Math.pow(routedBatchScale, 0.7) : 1.0;
  const basePerLayerOverheadMs =
    moeStreamingOpts?.mode === 'llamacpp_lru' && !useDenseActive
      ? 0.016 + 0.042 * moeDispatchScale
      : moeStreamingOpts?.mode === 'strata' && !useDenseActive
        ? 0.016 + 0.036 * moeDispatchScale
        : model.isMoE && !useDenseActive
          ? 0.016 + 0.026 * moeDispatchScale
          : 0.016;
  const appliedExtraOhMs =
    moeStreamingOpts?.mode === 'llamacpp_lru' && !gpu.isAppleSilicon && !(gpu.vendor === 'amd' && (gpu.arch === 'rdna3' || gpu.arch === 'rdna4'))
      ? 0
      : (arc?.extraPerLayerOhMs ?? hwCal.extraPerLayerOhMs);
  const perLayerOverheadMs = basePerLayerOverheadMs + appliedExtraOhMs;
  let syncOverheadMs = 0;
  if (effectiveNodes > 1) {
    if (gpu.isAppleSilicon) {
      // Pipeline-parallel Mac mini clusters (> 4 nodes) add ~1.1 ms per extra Thunderbolt/10GbE hop
      syncOverheadMs =
        3.5 * Math.log2(Math.min(effectiveNodes, 4)) + Math.max(0, effectiveNodes - 4) * 1.1;
    } else if (isPipelineOnlyRuntime && !cluster.hasNvlink) {
      // Layer-split pipeline parallelism only crosses (N - 1) stage boundaries per token (~0.04 ms/hop over PCIe)
      syncOverheadMs = (effectiveNodes - 1) * 0.04;
    } else {
      const extraNodes = effectiveNodes > 8 ? Math.ceil(effectiveNodes / 8) - 1 : 0;
      syncOverheadMs =
        (cluster.hasNvlink ? 0.35 : 1.4) * Math.log2(Math.min(effectiveNodes, 8)) + extraNodes * 0.9;
    }
  }
  const overheadSeconds = (model.layers * perLayerOverheadMs + syncOverheadMs) / 1000;

  // Offloading O(1) sparse lookup tables (N-gram / Engram / PLE):
  // - Host RAM on discrete GPUs: ~3% row-gather overhead
  // - NVMe / SATA SSD streaming (Direct I/O on Unified/CPU or OS mmap on discrete GPU streaming):
  //   NVMe Gen4+ (~0.35 ms/tok), NVMe Gen3 (~0.75 ms/tok), SATA AHCI SSD (~4.5 ms/tok)
  let sparseLookupPenalty = 1.0;
  let ssdLookupExtraSec = 0;
  if (ssdTableOffload) {
    sparseLookupPenalty = storageType === 'nvme4' ? 1.03 : 1.05;
    ssdLookupExtraSec = storageSpec.sparseLookupLatencyMs / 1000;
  } else if (moeStreamingOpts?.nvmeTableMmap && !gpu.isUnified && !gpu.isCpuOnly) {
    if (storageType === 'nvme4') {
      sparseLookupPenalty = 1.05;
    } else {
      sparseLookupPenalty = 1.07;
      ssdLookupExtraSec = Math.max(0, storageSpec.sparseLookupLatencyMs - 0.35) / 1000;
    }
  } else if (
    moeStreamingOpts &&
    !gpu.isUnified &&
    !gpu.isCpuOnly &&
    offloadTables &&
    storageType !== 'nvme4'
  ) {
    sparseLookupPenalty = 1.07;
    ssdLookupExtraSec = Math.max(0, storageSpec.sparseLookupLatencyMs - 0.35) / 1000;
  } else if (offloadTables && !gpu.isUnified && !gpu.isCpuOnly) {
    sparseLookupPenalty = 1.03;
  }

  const totalSecondsPerTok = Math.max(
    0.001,
    (gpuReadSeconds +
      cpuReadSeconds +
      pcieKvSeconds +
      decodeAttnComputeSeconds +
      dsaIndexerComputeSeconds +
      batchComputeSeconds +
      overheadSeconds) *
      sparseLookupPenalty *
      moeEngineMultiplier +
      ssdLookupExtraSec,
  );
  return 1 / totalSecondsPerTok;
}

/** Use identical hardware transitions in the controls and simulated fixes.
 * Device reserves describe a particular rig, including its slot order. */
export function applyCalculatorPatch(
  state: CalculatorState,
  patch: Partial<CalculatorState>,
): CalculatorState {
  const deviceChanged =
    (patch.gpuId !== undefined && patch.gpuId !== state.gpuId) ||
    (patch.gpuCount !== undefined && patch.gpuCount !== state.gpuCount);
  return {
    ...state,
    ...(deviceChanged ? { gpuReserveGiB: undefined, gpuReservesGiB: undefined } : {}),
    ...(deviceChanged || patch.hostRamGB !== undefined ? { hostReserveGiB: undefined } : {}),
    ...patch,
  };
}

export function canShareServingPrefix(runtime: RuntimeEngine): boolean {
  const engine = getInferenceEngine(runtime);
  return engine.isServing && engine.supportsPrefixCache;
}

function getUsableGpuCapacityGB(
  gpu: GpuPreset,
  gpuCount: number,
  unifiedOverride: boolean,
  mode: CalculatorMode,
  runtime: RuntimeEngine,
  gpuMemUtil: number,
): { rawGB: number; usableGB: number; ratio: number } {
  const effectiveCount = isSingleNodeCpuOnly(gpu) ? 1 : Math.max(1, gpuCount);
  const rawGB = gpu.vramGB * effectiveCount;
  let ratio = 1;
  if (gpu.isUnified || gpu.isCpuOnly) {
    ratio = unifiedShare(gpu, unifiedOverride);
  } else if (mode === 'inference' && (runtime === 'vllm' || runtime === 'sglang' || runtime === 'trtllm')) {
    ratio = Math.max(0.7, Math.min(0.98, gpuMemUtil));
  }
  return {
    rawGB: round1(rawGB),
    usableGB: round1(rawGB * ratio),
    ratio,
  };
}

function solveMaxContextForCapacity(
  state: CalculatorState,
  model: ModelPreset,
  gpu: GpuPreset,
  gpuCapacityGB: number,
  fixedInferenceMemoryGB: number,
  effectiveGpuCount: number,
  prefixCacheShare: number,
  kvMultiplier: number,
  overrideAttention?: AttentionType,
  overrideGradCheckpointing?: boolean,
): number {
  if (state.mode === 'inference') {
    const availableGB = gpuCapacityGB - fixedInferenceMemoryGB;
    if (availableGB <= 0.05) return 0;

    const ignoreArchOptim = Boolean(overrideAttention);
    let lo = 0;
    let hi = 1048576;
    const kvAt = (ctx: number) =>
      computeKvCacheGB(
        model,
        state.runtime === 'llamacpp' && state.batchSize > 1 ? llamaCacheLength(ctx) : ctx,
        state.batchSize,
        state.kvPrecisionId,
        overrideAttention,
        prefixCacheShare,
        ignoreArchOptim,
        ignoreArchOptim,
        kvMultiplier,
      );

    if (kvAt(hi) <= availableGB) return hi;

    for (let i = 0; i < 22; i++) {
      const mid = Math.floor((lo + hi) / 2);
      if (kvAt(mid) <= availableGB) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  // Exact binary search on estimateTrainingMemory -> zero algebraic drift between tank and MAX CONTEXT!
  const gc = overrideGradCheckpointing ?? state.gradCheckpointing;
  const totalAt = (ctx: number) => {
    const t = estimateTrainingMemory(
      model,
      state.mode as 'lora' | 'qlora' | 'full_ft',
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      ctx,
      state.batchSize,
      effectiveGpuCount,
      gc,
      state.flashAttnChunkedCe,
      Boolean(gpu.isUnified),
      Boolean(gpu.isCpuOnly),
      state.offloadTables,
      Boolean(gpu.isAppleSilicon),
    );
    return t.baseWeightsGB + t.gradientsGB + t.optimizerGB + t.activationsAndRuntimeGB;
  };

  if (totalAt(128) > gpuCapacityGB) return 0;
  let lo = 128;
  let hi = 262144;
  if (totalAt(hi) <= gpuCapacityGB) return hi;

  for (let i = 0; i < 20; i++) {
    const mid = Math.floor((lo + hi) / 2);
    if (totalAt(mid) <= gpuCapacityGB) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

export function formatLlamaCppOtFlag(pattern?: string): string {
  const raw = (pattern || 'per_layer_token_embd').trim();
  return `-ot "${raw}=CPU"`;
}

function buildRunCommand(
  state: CalculatorState,
  model: ModelPreset,
  gpu: GpuPreset,
  offloadLayers: number,
  moeOffloadLayers: number,
  offloadedTableGB: number,
  ssdOffloadedTableGB: number,
  strataMeta?: {
    readonly status: FitStatus;
    readonly moeStreamingEngine: MoeStreamingEngine;
    readonly isMoeStreamingMode: boolean;
    readonly isMoeStreamingActive: boolean;
    readonly hotExpertCacheGB: number;
    readonly expertCacheHitRate: number;
    readonly requiredHostRamGB: number;
    readonly nvmeTableGB: number;
    readonly nvmeExpertSpillGB: number;
    readonly ramStreamedKvGB: number;
    readonly nonExpertWeightsGB: number;
    readonly pinnedFloorGB: number;
    readonly usableVramGB: number;
    readonly reserveGB: number;
    readonly llamaMoeCacheMib: number;
    readonly llamaMoeCacheCpuShare: number;
  },
  devicePlan?: DevicePlan | null,
  singleLlama?: SingleLlamaPlan | null,
  cpuLlama?: CpuLlamaPlan | null,
): { label: string; command: string } {
  const repo = model.hfRepoId ?? `<org/${model.id}>`;
  const ollamaTag = model.ollamaTag ?? model.id;
  const storageSpec = getStorageTierSpec(state.storageType ?? 'nvme4');

  if (state.mode !== 'inference') {
    // Apple Silicon uses MLX (bitsandbytes NF4 and DeepSpeed/NCCL are CUDA-only)
    if (gpu.isAppleSilicon && state.mode !== 'full_ft') {
      const ckptFlag = state.gradCheckpointing ? ' --grad-checkpoint' : '';
      const mlxOptFlag =
        state.optimizer === 'adamw_8bit'
          ? ' --optimizer adafactor'
          : state.optimizer === 'sgd'
            ? ' --optimizer sgd'
            : '';
      if (state.mode === 'qlora') {
        const isAlreadyMlx4Bit = /^mlx-community\/.*4bit/i.test(repo);
        if (isAlreadyMlx4Bit) {
          return {
            label: 'MLX QLoRA Command (macOS)',
            command: `python -m mlx_lm.lora --model ${repo} --train --fine-tune-type lora --lora-rank ${state.loraRank} --max-seq-length ${state.contextLength} --batch-size ${state.batchSize}${mlxOptFlag}${ckptFlag}`,
          };
        }
        const shortSlug = (repo.split('/').pop() ?? model.id).replace(/[^a-zA-Z0-9._-]/g, '-');
        const local4BitPath = `./${shortSlug}-4bit`;
        return {
          label: 'MLX QLoRA Command (macOS)',
          command: `# MLX QLoRA requires a 4-bit MLX checkpoint (or pass an mlx-community/*-4bit repo directly)\npython -m mlx_lm.convert --hf-path ${repo} -q --q-bits 4 --mlx-path ${local4BitPath} && \\\npython -m mlx_lm.lora --model ${local4BitPath} --train --fine-tune-type lora --lora-rank ${state.loraRank} --max-seq-length ${state.contextLength} --batch-size ${state.batchSize}${mlxOptFlag}${ckptFlag}`,
        };
      }
      return {
        label: 'MLX LoRA Command (macOS)',
        command: `python -m mlx_lm.lora --model ${repo} --train --fine-tune-type lora --lora-rank ${state.loraRank} --max-seq-length ${state.contextLength} --batch-size ${state.batchSize}${mlxOptFlag}${ckptFlag}`,
      };
    }

    const method = state.mode === 'full_ft' ? 'full' : state.mode;
    const isTuringFp16 = gpu.id === 't4-16';
    const dtypeFlag = isTuringFp16 ? ' --fp16' : ' --bf16';
    const optimFlag =
      state.optimizer === 'adamw_8bit'
        ? state.mode === 'qlora'
          ? 'paged_adamw_8bit'
          : 'adamw_bnb_8bit'
        : state.optimizer === 'sgd'
          ? 'sgd'
          : 'adamw_torch_fused';
    const dsFlag =
      !gpu.isCpuOnly && state.gpuCount > 1
        ? state.sharding === 'zero3'
          ? ' --deepspeed ds_z3_config.json'
          : state.sharding === 'zero2'
            ? ' --deepspeed ds_z2_config.json'
            : ''
        : '';
    const ckptFlag = state.gradCheckpointing ? ' --gradient_checkpointing' : '';
    const qloraFlag =
      state.mode === 'qlora'
        ? ' --load_in_4bit --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant --bnb_4bit_compute_dtype bfloat16'
        : '';
    const loraFlag =
      state.mode !== 'full_ft'
        ? ` --lora_r ${state.loraRank} --lora_target ${state.loraTargets === 'all_linear' ? 'all-linear' : 'q_proj,k_proj,v_proj,o_proj'}`
        : '';
    const ceFlag = state.flashAttnChunkedCe ? ' --attn_implementation flash_attention_2 --use_liger_kernel' : '';
    return {
      label: `Training CLI (${method.toUpperCase()})`,
      command: `accelerate launch --num_processes ${gpu.isCpuOnly ? 1 : state.gpuCount} train.py --model ${repo}${dtypeFlag}${qloraFlag}${loraFlag} --seq_len ${state.contextLength} --per_device_train_batch_size ${state.batchSize} --optim ${optimFlag}${ckptFlag}${ceFlag}${dsFlag}`,
    };
  }

  const fixedExperts = state.runtime === 'llamacpp' && moeOffloadLayers > 0 &&
    state.gpuCount === 1 && !gpu.isUnified && !gpu.isCpuOnly;
  const fixedLaunch = Boolean(cpuLlama || singleLlama || devicePlan?.kind === 'layer' || fixedExperts);
  const kvFlag = llamaCacheFlags(state.kvPrecisionId, fixedLaunch);
  const quantTag = state.quantId.toUpperCase();
  const slots = state.runtime === 'llamacpp' ? state.batchSize : 1;
  const launch = llamaFrontend(state.contextLength, slots, fixedLaunch);

  const llamaSource = () => fixedLaunch || model.gguf
    ? fixedLlamaModel(model.id, quantTag, model.gguf?.filename, model.gguf?.shardCount)
    : llamaModelArgs(model.id, repo, quantTag, { effectiveMode: 'off', draftTokens: 0 });

  // Pure CPU + System RAM inference (single node OR distributed mini-PC CPU cluster)
  if (cpuLlama) {
    const { note, target } = llamaSource();
    return {
      label: slots > 1 ? 'llama.cpp CPU Server' : 'llama.cpp CPU-Only Command',
      command: `${note}${launch.program} ${target} -ngl 0${fixedLlamaFlags(0, undefined, 0, slots)} ${launch.context}${kvFlag} -fa on`,
    };
  }
  if (gpu.isCpuOnly) {
    const dioFlag = ssdOffloadedTableGB > 0 ? ' --load-mode dio --lazy-mode on' : '';
    const dioNote =
      ssdOffloadedTableGB > 0
        ? `# Direct I/O (--load-mode dio --lazy-mode on) streams the ~${round1(ssdOffloadedTableGB)} GB O(1) sparse table lazily from ${storageSpec.shortLabel}, avoiding OS page-cache RAM bloat\n`
        : '';
    if (gpu.isClusterableCpu && state.gpuCount > 1) {
      const linkSpec = getInterconnectSpec(
        state.clusterInterconnect !== 'auto'
          ? state.clusterInterconnect
          : (gpu.defaultInterconnect ?? 'usb3_10g'),
      );
      const source = llamaSource();
      return {
        label: `Distributed CPU Cluster CLI (${state.gpuCount}x)`,
        command: `# Distributed across ${state.gpuCount}x ${gpu.shortName} (${round1(gpu.vramGB * state.gpuCount)} GB RAM, ${linkSpec.label})\n# Start rpc-server (or distributed CPU worker) on each worker node, then run coordinator:\n${source.note}${dioNote}${launch.program} ${source.target} --rpc <worker1:50052,...,worker${state.gpuCount - 1}:50052> -ngl 0${dioFlag} ${launch.context}${kvFlag} -fa on`,
      };
    }
    if (state.runtime === 'ollama') {
      const ollamaSsdNote =
        ssdOffloadedTableGB > 0
          ? `# Note: Direct I/O SSD table streaming (--load-mode dio --lazy-mode on) requires mainline llama.cpp\n`
          : '';
      return {
        label: 'Ollama CPU-Only Command',
        command: `${ollamaSsdNote}OLLAMA_NUM_GPU=0 OLLAMA_NUM_CTX=${state.contextLength} ollama run ${ollamaTag}`,
      };
    }
    const source = llamaSource();
    return {
      label: slots > 1 ? 'llama.cpp CPU Server' : 'llama.cpp CPU-Only Command',
      command: `${source.note}${dioNote}${launch.program} ${source.target} -ngl 0 ${llamaExecutionFlag(0)} -t $(nproc)${dioFlag} ${launch.context}${kvFlag} -fa on`,
    };
  }

  if (state.runtime === 'ollama') {
    const ollamaSsdNote =
      ssdOffloadedTableGB > 0
        ? `# Note: Direct I/O SSD table streaming (--load-mode dio --lazy-mode on) requires mainline llama.cpp\n`
        : '';
    return {
      label: 'Ollama Command',
      command: `${ollamaSsdNote}OLLAMA_NUM_CTX=${state.contextLength} ollama run ${ollamaTag}`,
    };
  }

  if (state.runtime === 'strata') {
    const strataKvMap: Record<KvPrecisionId, string> = {
      fp16: 'f16',
      fp8: 'int8',
      q8: 'int8',
      q4: 'q4_0',
    };
    const strataKvFlag =
      state.kvPrecisionId !== 'fp16' ? ` --kv ${strataKvMap[state.kvPrecisionId]}` : '';
    const kvStreamFlag =
      state.kvStreaming && state.contextLength > STRATA_KV_RESIDENT_TOKENS
        ? ` --kv-streaming on --kv-resident ${STRATA_KV_RESIDENT_TOKENS}`
        : '';
    const reserveMib = Math.round(
      (strataMeta?.reserveGB ?? Math.min(STRATA_VRAM_RESERVE_GB, gpu.vramGB * state.gpuCount * 0.08)) *
        1024,
    );
    const isNativeStrataArch =
      model.id !== 'custom' &&
      /qwen.*(flash|4|3\.8|3\.6|next)|inkling|hy4|ornith/i.test(`${model.id} ${model.name} ${model.hfRepoId ?? ''}`);
    const archCompatNote =
      model.isMoE && !isNativeStrataArch
        ? `\n# Note: Upstream Niko1221/Strata targets Qwen-Flash / Qwen4 MoEs; for universal MoE streaming use PolyStrata or llama.cpp --n-cpu-moe`
        : '';

    if (!model.isMoE || gpu.isUnified) {
      const reason = !model.isMoE
        ? 'Dense model (no routed MoE experts to stream). Strata targets sparse MoEs; use llama.cpp or vLLM instead.'
        : 'Unified Memory shares GPU and System RAM; MoE RAM streaming is designed for discrete GPUs (use llama.cpp / MLX instead).';
      return {
        label: 'Strata Launch Command',
        command: `# ${reason}\nstrata launch --model ${repo} --max-context ${state.contextLength} --vram-reserve-mib ${reserveMib}${strataKvFlag}${kvStreamFlag}`,
      };
    }

    if (strataMeta?.status === 'oom') {
      const oomDetail =
        strataMeta.nonExpertWeightsGB > strataMeta.usableVramGB
          ? `Pinned non-expert backbone (${round1(strataMeta.nonExpertWeightsGB)} GB) exceeds GPU VRAM (${round1(strataMeta.usableVramGB)} GB): use a smaller quant or more VRAM`
          : `Pinned non-expert backbone + KV/runtime (${round1(strataMeta.pinnedFloorGB)} GB) exceeds GPU VRAM (${round1(strataMeta.usableVramGB)} GB): ${state.contextLength > STRATA_KV_RESIDENT_TOKENS && !state.kvStreaming ? 'enable --kv-streaming, ' : ''}use a smaller quant, or add VRAM`;
      const ramLine =
        strataMeta.requiredHostRamGB > 0.05
          ? `\n# Routed expert pool requires ~${round1(strataMeta.requiredHostRamGB)} GB pinned Host RAM${offloadedTableGB > 0 ? ` (+ ${round1(offloadedTableGB)} GB lookup table RAM/NVMe)` : ''}`
          : '';
      return {
        label: 'Strata MoE Streaming Command',
        command: `# OOM: ${oomDetail}${ramLine}\nstrata launch --model ${repo} --max-context ${state.contextLength} --expert-cache auto --vram-reserve-mib ${reserveMib}${strataKvFlag}${kvStreamFlag}${archCompatNote}`,
      };
    }

    const summaryParts: string[] = [];
    if (strataMeta?.isMoeStreamingActive) {
      summaryParts.push(
        `~${round1(strataMeta.hotExpertCacheGB)} GB VRAM hot cache (~${Math.round(strataMeta.expertCacheHitRate * 100)}% est. hit)`,
      );
      summaryParts.push(`~${round1(strataMeta.requiredHostRamGB)} GB pinned RAM`);
      if (strataMeta.nvmeTableGB > 0.05) {
        summaryParts.push(`${round1(strataMeta.nvmeTableGB)} GB table ${storageSpec.shortLabel} mmap`);
      } else if (offloadedTableGB > 0) {
        summaryParts.push(`${round1(offloadedTableGB)} GB lookup table RAM/${storageSpec.shortLabel}`);
      }
      if (strataMeta.nvmeExpertSpillGB > 0.05) {
        summaryParts.push(
          state.storageType === 'sata'
            ? `WARNING: ${round1(strataMeta.nvmeExpertSpillGB)} GB experts spill to SATA SSD (severe <3 tok/s bottleneck)`
            : `WARNING: ${round1(strataMeta.nvmeExpertSpillGB)} GB experts spill to ${storageSpec.shortLabel}`,
        );
      }
    } else {
      summaryParts.push('All routed experts fit in GPU VRAM (100% cache hit)');
    }
    const header = `# Strata MoE Expert Streaming (${summaryParts.join(' · ')})\n`;
    return {
      label: 'Strata MoE Streaming Command',
      command: `${header}strata launch --model ${repo} --max-context ${state.contextLength} --expert-cache auto --vram-reserve-mib ${reserveMib}${strataKvFlag}${kvStreamFlag}${archCompatNote}`,
    };
  }

  if (state.runtime === 'vllm') {
    const quantFlag =
      state.quantId === 'fp8'
        ? ' --quantization fp8'
        : state.quantId === 'gptq'
          ? ' --quantization gptq'
          : state.quantId === 'awq'
            ? ' --quantization awq'
            : state.quantId === 'nvfp4' || state.quantId === 'mxfp4'
              ? ' --quantization fp4'
              : '';
    const kvVllmFlag =
      state.kvPrecisionId === 'fp8'
        ? ' --kv-cache-dtype fp8'
        : state.kvPrecisionId === 'q8'
          ? ' --kv-cache-dtype fp8  # vLLM uses fp8 KV cache (q8_0 is llama.cpp-only)'
          : state.kvPrecisionId === 'q4'
            ? ' --kv-cache-dtype int4_per_token_head  # or --kv-cache-dtype fp8 on stable vLLM builds'
            : '';
    const prefixFlag = state.prefixCacheShare > 0 ? ' --enable-prefix-caching' : '';
    const vllmBase = `vllm serve ${repo} --tensor-parallel-size ${state.gpuCount} --max-model-len ${state.contextLength} --gpu-memory-utilization ${runtimeFractionFlag(state.gpuMemUtil)}${quantFlag}${prefixFlag}${kvVllmFlag}`;
    return {
      label: 'vLLM Serve Command',
      command: vllmBase,
    };
  }

  if (state.runtime === 'sglang') {
    const quantFlag =
      state.quantId === 'fp8'
        ? ' --quantization fp8'
        : state.quantId === 'gptq'
          ? ' --quantization gptq'
          : state.quantId === 'awq'
            ? ' --quantization awq'
            : state.quantId === 'nvfp4' || state.quantId === 'mxfp4'
              ? ' --quantization fp4'
              : '';
    const kvSglangFlag =
      state.kvPrecisionId !== 'fp16' ? ' --kv-cache-dtype fp8_e5m2' : '';
    const sglangBase = `python3 -m sglang.launch_server --model-path ${repo} --tp ${state.gpuCount} --context-length ${state.contextLength} --mem-fraction-static ${runtimeFractionFlag(state.gpuMemUtil)}${quantFlag}${kvSglangFlag}`;
    return {
      label: 'SGLang Launch Command',
      command: sglangBase,
    };
  }

  if (state.runtime === 'trtllm') {
    return {
      label: 'TensorRT-LLM Serve Command',
      command: `trtllm-serve ${repo} --tp_size ${state.gpuCount} --max_seq_len ${state.contextLength} --kv_cache_free_gpu_memory_fraction ${runtimeFractionFlag(state.gpuMemUtil)}`,
    };
  }

  // Default: llama.cpp on GPU / Apple Silicon (including mainline v1.0+ ClassLRU GPU MoE Cache)
  const otFlag =
    offloadedTableGB > 0 && !gpu.isUnified && !gpu.isCpuOnly
      ? ` ${formatLlamaCppOtFlag(model.sparseTableCliPattern)}`
      : '';

  if (
    state.runtime === 'llamacpp' &&
    state.llamaMoeCache &&
    strataMeta?.moeStreamingEngine === 'llamacpp_lru'
  ) {
    const source = llamaSource();
    const baseCmd = `${source.note}llama-server ${source.target} -ngl 999 -cmoe${slots === 1 ? ' --fit off -np 1' : ''} --moe-cache-mib ${strataMeta.llamaMoeCacheMib} --moe-cache-cpu-share ${strataMeta.llamaMoeCacheCpuShare.toFixed(2)} --load-mode mmap --lazy-mode on${otFlag} ${launch.context}${kvFlag} -fa on`;

    if (strataMeta.status === 'oom') {
      const oomDetail =
        strataMeta.nonExpertWeightsGB > strataMeta.usableVramGB
          ? `Pinned non-expert backbone (${round1(strataMeta.nonExpertWeightsGB)} GB) exceeds GPU VRAM (${round1(strataMeta.usableVramGB)} GB): use a smaller quant or more VRAM`
          : `Pinned non-expert backbone + KV/runtime (${round1(strataMeta.pinnedFloorGB)} GB) exceeds GPU VRAM (${round1(strataMeta.usableVramGB)} GB): use a smaller quant, shorter context, or more VRAM`;
      const ramLine =
        strataMeta.requiredHostRamGB > 0.05
          ? `\n# Routed expert pool requires ~${round1(strataMeta.requiredHostRamGB)} GB Host RAM mmap`
          : '';
      return {
        label: 'llama.cpp MoE Cache Command (v1.0+)',
        command: `# OOM: ${oomDetail}${ramLine}\n${baseCmd}`,
      };
    }

    const summaryParts: string[] = [];
    if (strataMeta.isMoeStreamingActive) {
      summaryParts.push(
        `~${round1(strataMeta.hotExpertCacheGB)} GB VRAM LRU cache (~${Math.round(strataMeta.expertCacheHitRate * 100)}% est. hit)`,
      );
      summaryParts.push(`~${round1(strataMeta.requiredHostRamGB)} GB RAM mmap`);
      if (strataMeta.nvmeTableGB > 0.05) {
        summaryParts.push(`${round1(strataMeta.nvmeTableGB)} GB table ${storageSpec.shortLabel} mmap`);
      } else if (offloadedTableGB > 0) {
        summaryParts.push(`${round1(offloadedTableGB)} GB lookup table RAM/${storageSpec.shortLabel}`);
      }
      if (strataMeta.nvmeExpertSpillGB > 0.05) {
        summaryParts.push(
          state.storageType === 'sata'
            ? `WARNING: ${round1(strataMeta.nvmeExpertSpillGB)} GB experts spill to SATA SSD (severe <3 tok/s bottleneck)`
            : `WARNING: ${round1(strataMeta.nvmeExpertSpillGB)} GB experts spill to ${storageSpec.shortLabel}`,
        );
      }
    } else {
      summaryParts.push('All routed experts fit in GPU VRAM (100% cache hit; --moe-cache-mib optional)');
    }
    const hybridSlotNote = slots === 1 && model.attentionLayerRatio && model.attentionLayerRatio < 1
      ? '\n# Note: -np 1 keeps hybrid SSM/DeltaNet recurrent state single-slot (default 4 slots would 4x SSM VRAM)'
      : '';
    return {
      label: 'llama.cpp MoE Cache Command (v1.0+)',
      command: `# llama.cpp ClassLRU MoE Cache (${summaryParts.join(' · ')})\n${baseCmd}${hybridSlotNote}`,
    };
  }

  const gpuLayers = Math.max(0, model.layers - offloadLayers);
  const nglFlag = singleLlama?.gpuLayerFlag ?? (devicePlan?.kind === 'layer'
    ? llamaGpuLayerFlag(model.layers, devicePlan.hostLayers)
    : offloadLayers === 0 ? '999' : String(gpuLayers));
  const moeFlag =
    moeOffloadLayers > 0 && model.isMoE && !gpu.isUnified && !gpu.isCpuOnly
      ? moeOffloadLayers >= model.layers
        ? ' --cpu-moe'
        : ` --n-cpu-moe ${moeOffloadLayers}`
      : '';
  const macClusterHeader =
    gpu.isAppleSilicon && state.gpuCount > 1
      ? `# Clustered across ${state.gpuCount}x ${gpu.shortName} via Exo / MLX / llama.cpp RPC (${gpu.clusterLinkLabel ?? 'Thunderbolt / RDMA'})\n`
      : '';
  const cudaCount = gpu.vendor === 'nvidia' && gpu.id !== 'custom' ? state.gpuCount : 0;
  const fixedSplitFlag = singleLlama ? fixedLlamaFlags(singleLlama.gpuLayers, undefined, cudaCount, slots)
    : fixedExperts ? fixedLlamaFlags(gpuLayers, undefined, cudaCount, slots)
    : devicePlan?.kind === 'layer' ? fixedLlamaFlags(gpuLayers, devicePlan.devices.length > 1 ? layerSplitUnits(devicePlan).join(',') : undefined, cudaCount, slots) : '';
  const { note, target } = llamaSource();
  const unifiedSsdDioHeader =
    gpu.isUnified && ssdOffloadedTableGB > 0
      ? `# Direct I/O (--load-mode dio --lazy-mode on) streams the ~${round1(ssdOffloadedTableGB)} GB O(1) sparse table lazily from ${storageSpec.shortLabel}, avoiding OS page-cache RAM bloat\n`
      : '';
  const unifiedSsdFlags =
    gpu.isUnified && ssdOffloadedTableGB > 0
      ? ` --load-mode dio --lazy-mode on ${formatLlamaCppOtFlag(model.sparseTableCliPattern)}`
      : '';
  return {
    label:
      gpu.isAppleSilicon && state.gpuCount > 1
        ? `Clustered Mac CLI (${state.gpuCount}x)`
        : slots > 1 ? 'llama.cpp Server' : 'llama.cpp CLI Command',
    command: `${macClusterHeader}${unifiedSsdDioHeader}${note}${launch.program} ${target} -ngl ${nglFlag}${moeFlag}${otFlag}${fixedSplitFlag}${unifiedSsdFlags} ${launch.context}${kvFlag} -fa on`,
  };
}

function computeCpuFriendlyHint(
  state: CalculatorState,
  model: ModelPreset,
  gpu: GpuPreset,
  currentBpw: number,
  kvCacheGB: number,
): CpuFriendlyHint | null {
  // Show contextually ONLY in Inference mode when testing on a discrete GPU (not already CPU or Unified)
  if (state.mode !== 'inference' || gpu.isCpuOnly || gpu.isUnified) return null;

  const cpuRuntimeGB = estimateInferenceRuntimeGB(
    model,
    state.contextLength,
    state.batchSize,
    1,
    'llamacpp',
    false,
    true,
  );
  const gpuOnlyCurrentQuant = isGpuOnlyQuant(state.quantId) &&
    !(state.runtime === 'llamacpp' && state.quantId === 'mxfp4' && model.nativeQuantId === 'mxfp4');
  const currentWeights = computeInferenceWeightBuckets(model, state.quantId);
  const q4Calc = computeInferenceWeightBuckets(model, 'q4_k_m');
  const q4Bpw = q4Calc.effectiveBpw;
  const ramAt = (weights: WeightBuckets) => {
    const layout = state.batchSize === 1 || state.runtime === 'llamacpp'
      ? cpuLlamaLayout(model, weights, state.kvPrecisionId, undefined, state.batchSize) : null;
    return layout ? layout.requiredAt(state.contextLength) / GIB : weights.totalWeightsGB + kvCacheGB + cpuRuntimeGB;
  };
  const currentRamGB = ramAt(currentWeights);
  const q4RamGB = ramAt(q4Calc);

  const cpu16 = getGpuPreset('cpu-ram-16');
  const cpu32 = getGpuPreset('cpu-ram-32');
  const usable16 = cpu16.vramGB * (cpu16.defaultUsableRatio ?? 0.75); // 12 GB
  const usable32 = cpu32.vramGB * (cpu32.defaultUsableRatio ?? 0.8); // 25.6 GB

  // GPU-only checkpoints (AWQ / GPTQ / NVFP4 / MXFP4 / FP8) always size for Q4_K_M GGUF on CPU RAM
  const lightestGB = gpuOnlyCurrentQuant ? q4RamGB : Math.min(currentRamGB, q4RamGB);
  let targetCpu: GpuPreset | null = null;
  let targetUsable = 0;

  if (lightestGB <= usable16 * 0.94) {
    targetCpu = cpu16;
    targetUsable = usable16;
  } else if (lightestGB <= usable32 * 0.94) {
    targetCpu = cpu32;
    targetUsable = usable32;
  } else {
    return null;
  }

  const currentCpuTokPerSec = round1(
    estimateDecodeTokPerSec(model, currentBpw, kvCacheGB, targetCpu, 1, 0, false),
  );
  const q4CpuTokPerSec = round1(
    estimateDecodeTokPerSec(model, q4Bpw, kvCacheGB, targetCpu, 1, 0, false),
  );

  const fitsAtCurrentQuant = !gpuOnlyCurrentQuant && currentRamGB <= targetUsable;
  const fastAtCurrent = fitsAtCurrentQuant && currentCpuTokPerSec >= 12;
  const fastAtQ4 =
    q4RamGB <= targetUsable && (q4CpuTokPerSec >= 14 || (q4RamGB <= 9.5 && q4CpuTokPerSec >= 10));

  // Keep everyday 8B+ dense models silent unless genuinely snappy on consumer CPU RAM
  if (!fastAtCurrent && !fastAtQ4) return null;

  return {
    targetCpuId: targetCpu.id,
    targetCpuShortName: targetCpu.shortName,
    currentRamGB: round1(gpuOnlyCurrentQuant ? q4RamGB : currentRamGB),
    currentCpuTokPerSec: gpuOnlyCurrentQuant ? q4CpuTokPerSec : currentCpuTokPerSec,
    q4RamGB: round1(q4RamGB),
    q4CpuTokPerSec,
    fitsAtCurrentQuant,
    suggestQuantSwitch: !gpuOnlyCurrentQuant && currentBpw > 8.1 && q4RamGB < currentRamGB * 0.72,
  };
}

function buildSmartFixes(
  state: CalculatorState,
  model: ModelPreset,
  gpu: GpuPreset,
  breakdown: {
    totalWeightsGB: number;
    gpuWeightsGB: number;
    sparseTableGB: number;
    routedExpertsGB: number;
    routedExpertPerLayerGB: number;
    weightPerLayerGB: number;
    kvCacheGB: number;
    activationsGB: number;
    activationsAndRuntimeGB: number;
    totalVramGB: number;
    usableGpuCapacityGB: number;
    overflowGB: number;
    minimumHostLayers?: number;
    fixedLayerPlan?: boolean;
    fixedMoePlan?: boolean;
    host: HostMemory | null;
    maxVramContextTokens: number;
  },
  cpuFriendlyHint: CpuFriendlyHint | null,
): SmartFixAction[] {
  const hostShort = breakdown.host?.status === 'oom';
  if (breakdown.overflowGB <= 0 && !hostShort) return [];

  interface CandidateFix extends SmartFixAction {
    readonly fitsNow: boolean;
    readonly reliefRatio: number;
  }

  const candidates: CandidateFix[] = [];

  // Helper that simulates EVERY candidate fix through the exact engine and STRICTLY validates new_vram <= usable_vram
  const considerFix = (
    id: string,
    labelBuilder: (sim: VramBreakdown, memSavedGB: number, capGainGB: number) => string,
    detail: string,
    patch: Partial<CalculatorState>,
  ) => {
    const sim = calculateVramBreakdownInternal(applyCalculatorPatch(state, patch), true);
    if (sim.status === 'oom' || sim.unsupportedReason) return false; // Never show a Make It Fit button that still OOMs!

    const memSavedGB = Math.max(0, breakdown.totalVramGB - sim.totalVramGB);
    const capGainGB = Math.max(0, sim.usableGpuCapacityGB - breakdown.usableGpuCapacityGB);
    const totalReliefGB = Math.max(0, breakdown.overflowGB - sim.overflowGB);

    candidates.push({
      id,
      label: labelBuilder(sim, memSavedGB, capGainGB),
      savingsGB: round1(Math.max(memSavedGB, capGainGB, totalReliefGB)),
      detail: sim.devicePlan?.moe && sim.hostMemory?.status === 'unknown'
        ? 'Checks GPU budgets only. Confirm host RAM for the input embedding and buffers.'
        : detail,
      patch,
      fitsNow: true,
      reliefRatio: 1,
    });
    return true;
  };

  // A different cut can fit even when this command's own limit is zero.
  // Keep the CPU prefix and all settings except length, then replay the
  // exact patch through the ordinary planner before offering it.
  function considerSplitTrim(hostOnly: boolean) {
    // Any legal fixed split can become feasible as the context shrinks.
    // Their union is monotone. Preserve the displayed command's own limit
    // and probe the ordinary evaluator to find a replayable alternative.
    if (breakdown.fixedMoePlan) {
      const tokens = largestFittingContext(state.contextLength - 1, (length) => {
        const run = calculateVramBreakdownInternal({ ...state, contextLength: Math.max(256, length) }, true);
        return !!run.devicePlan?.moe && !run.unsupportedReason && run.status !== 'oom';
      });
      if (tokens < 256 || tokens >= state.contextLength) return false;
      return considerFix(
        hostOnly ? 'host-context' : `ctx-${tokens}`,
        () => `Trim context to ${tokens} tokens`,
        'Keeps experts on GPU and checks the new split against each GPU and host RAM.',
        { contextLength: tokens },
      );
    }
    if (!breakdown.fixedLayerPlan || state.hostRamGB <= 0 || state.contextLength <= 256 ||
        state.offloadLayers >= model.layers) return false;
    const limit = calculateSplitLimit(state);
    if (limit.status !== 'planned' || limit.maxContextTokens >= state.contextLength) return false;
    const tokens = limit.maxContextTokens;
    return considerFix(
      hostOnly ? 'host-context' : `ctx-${tokens}`,
      () => `Trim context to ${tokens} tokens`,
      'Keeps the same CPU layers and checks the new split against each GPU and host RAM.',
      { contextLength: tokens },
    );
  }

  if (hostShort && breakdown.overflowGB <= 0) {
    const target = breakdown.minimumHostLayers;
    if (target !== undefined && target < state.offloadLayers) {
      considerFix(
        'rebalance-host',
        (sim) => `Move ${state.offloadLayers - target} layers back to GPU (${sim.requiredHostRamGB} GiB host RAM)`,
        'Checks the new layer split against both memory budgets.',
        { offloadLayers: target },
      );
    }
    const limit = breakdown.maxVramContextTokens;
    if (!considerSplitTrim(true) && limit >= 256 && limit < state.contextLength) {
      considerFix('host-context', () => `Trim context to ${limit} tokens`,
        'Check the shorter context against both memory budgets.', { contextLength: limit });
    }
    return candidates;
  }

  // Unified memory / CPU RAM override fix if applicable
  if ((gpu.isUnified || gpu.isCpuOnly) && !state.unifiedOverride && gpu.maxUsableRatio && gpu.defaultUsableRatio) {
    considerFix(
      'unified-override',
      (_sim, _saved, capGain) =>
        gpu.isCpuOnly ? `Free extra RAM (+${round1(capGain)} GB)` : `Raise unified GPU pool (+${round1(capGain)} GB)`,
      gpu.isCpuOnly
        ? 'Close background apps to free more system RAM'
        : 'Assume more shared memory is available. This leaves less for the OS and other applications.',
      { unifiedOverride: true },
    );
  }

  if (state.mode === 'inference') {
    const canHostRamOffloadTable = !gpu.isCpuOnly && !gpu.isUnified;
    const shortTableName =
      model.offloadableTableLabel?.split('(')[0].trim() || 'sparse table';

    // 1. Priority Step 1 (Discrete GPUs): Offload O(1) sparse lookup tables (N-gram / Engram / PLE) to Host RAM first
    // Near-zero (~3%) decode speed impact since each token only performs an O(1) row lookup!
    if (breakdown.sparseTableGB > 0 && !state.offloadTables && canHostRamOffloadTable) {
      considerFix(
        'offload-tables',
        (_sim, saved) => `Offload ${shortTableName} to RAM (-${round1(saved)} GB)`,
        'Moves O(1) sparse lookup tables to host CPU RAM with ~3% decode impact',
        { offloadTables: true },
      );
    }

    // 1a. Priority Step 1 (Pure CPU & Unified Memory): Stream O(1) sparse lookup tables lazily from SSD (--load-mode dio --lazy-mode on)
    if (breakdown.sparseTableGB > 0 && !state.offloadTables && !canHostRamOffloadTable) {
      const simAfterSsd = calculateVramBreakdownInternal({ ...state, offloadTables: true }, true);
      if (simAfterSsd.status !== 'oom') {
        considerFix(
          'ssd-stream-table',
          (_sim, saved) => `Stream ${shortTableName} from SSD (-${round1(saved)} GB)`,
          'Streams O(1) sparse lookup tables lazily from SSD via Direct I/O (--load-mode dio --lazy-mode on)',
          { offloadTables: true },
        );
      } else {
        // Still slightly over capacity after SSD table offload: check verified combo fixes!
        if (!state.unifiedOverride && gpu.maxUsableRatio && gpu.defaultUsableRatio) {
          considerFix(
            'ssd-stream-table-raise-ram',
            () =>
              `SSD ${shortTableName} + Raise ${gpu.isCpuOnly ? 'RAM' : 'pool'} to ${Math.round((gpu.maxUsableRatio ?? 0.85) * 100)}%`,
            'Combines O(1) SSD table streaming with higher usable RAM / wired GPU limit',
            { offloadTables: true, unifiedOverride: true },
          );
        }
        if (state.kvPrecisionId === 'fp16' && breakdown.kvCacheGB >= 0.35) {
          const kvComboPatch: Partial<CalculatorState> =
            !state.unifiedOverride && gpu.maxUsableRatio
              ? { offloadTables: true, kvPrecisionId: 'q4', unifiedOverride: true }
              : { offloadTables: true, kvPrecisionId: 'q4' };
          considerFix(
            'ssd-stream-table-kv-q4',
            (_sim, saved) =>
              `SSD ${shortTableName} + Q4 KV${kvComboPatch.unifiedOverride ? ` + ${Math.round((gpu.maxUsableRatio ?? 0.85) * 100)}% RAM` : ''} (-${round1(saved)} GB)`,
            'Streams O(1) lookup table from SSD and quantizes KV cache to Q4',
            kvComboPatch,
          );
        }
      }
    }

    // 1b. Strata Dynamic MoE Expert Streaming (discrete GPUs + sparse MoE):
    // Pins only the tiny non-expert backbone + KV in VRAM and caches hot experts dynamically while streaming cold experts from RAM!
    if (canHostRamOffloadTable && model.isMoE && breakdown.routedExpertsGB > 0.5) {
      if (state.runtime !== 'strata') {
        const strataPatch: Partial<CalculatorState> = {
          runtime: 'strata',
          llamaMoeCache: false,
          offloadLayers: 0,
          moeOffloadLayers: 0,
          ...(breakdown.sparseTableGB > 0 ? { offloadTables: true } : {}),
        };
        const simDirect = calculateVramBreakdownInternal({ ...state, ...strataPatch }, true);
        if (
          simDirect.status !== 'oom' &&
          (simDirect.isMoeStreamingActive || simDirect.ramStreamedKvGB > 0.05)
        ) {
          considerFix(
            'strata-moe-stream',
            () => 'Stream MoE via Strata',
            'Pins non-expert backbone + dynamic hot-expert cache in VRAM; streams cold routed experts from System RAM',
            strataPatch,
          );
        } else if (
          simDirect.status === 'oom' &&
          state.contextLength > STRATA_KV_RESIDENT_TOKENS &&
          !state.kvStreaming
        ) {
          const strataKvPatch: Partial<CalculatorState> = {
            ...strataPatch,
            kvStreaming: true,
          };
          const simKv = calculateVramBreakdownInternal({ ...state, ...strataKvPatch }, true);
          if (
            simKv.status !== 'oom' &&
            (simKv.isMoeStreamingActive || simKv.ramStreamedKvGB > 0.05)
          ) {
            considerFix(
              'strata-moe-stream-kv',
              () => 'Stream MoE and KV via Strata',
              'Streams cold routed experts and long-context KV cache from System RAM (--kv-streaming on)',
              strataKvPatch,
            );
          }
        }
      } else if (state.contextLength > STRATA_KV_RESIDENT_TOKENS && !state.kvStreaming) {
        considerFix(
          'strata-kv-stream',
          (_sim, saved) => `Stream KV Cache to RAM (--kv-streaming, -${round1(saved)} GB)`,
          `Keeps ${formatContextLabel(STRATA_KV_RESIDENT_TOKENS)} KV tokens in VRAM and streams older KV pages from Host RAM`,
          { kvStreaming: true },
        );
      }

      // 1c. Mainline llama.cpp v1.0+ ClassLRU GPU MoE Cache (--moe-cache-mib)
      if (state.runtime === 'llamacpp' && !state.llamaMoeCache) {
        const llamaLruPatch: Partial<CalculatorState> = {
          runtime: 'llamacpp',
          llamaMoeCache: true,
          offloadLayers: 0,
          moeOffloadLayers: 0,
          ...(breakdown.sparseTableGB > 0 ? { offloadTables: true } : {}),
        };
        const simLru = calculateVramBreakdownInternal({ ...state, ...llamaLruPatch }, true);
        if (simLru.status !== 'oom' && simLru.isMoeStreamingActive) {
          considerFix(
            'llamacpp-moe-cache',
            () => 'Cache experts with llama.cpp',
            'Mainline llama.cpp v1.0+ ClassLRU dynamic GPU expert cache with RAM/NVMe mmap',
            llamaLruPatch,
          );
        }
      }
    }

    // 2. Quantization switch: strictly filter out worse or hardware-incompatible formats!
    // - Never suggest NVFP4 on non-Blackwell GPUs, FP8 on pre-Ada/Hopper GPUs, or GPU-only formats on CPU/Mac
    // - Never suggest Q4_K_M (or worse) on an already-native 4-bit MXFP4/NVFP4/GPTQ/AWQ model
    // - If user upcasted above the model's native format, prioritize switching back to Native first
    const nativeId = getModelNativeQuantId(model);
    const nativeNominalBpw = getNominalQuantBpw(nativeId, model);
    const isNative4Bit =
      nativeId === 'nvfp4' ||
      nativeId === 'mxfp4' ||
      nativeId === 'awq' ||
      nativeId === 'gptq';
    const currentEffectiveBpw = computeInferenceWeightBuckets(model, state.quantId).effectiveBpw;

    const isHardwareCompatibleQuant = (qId: QuantId): boolean => {
      if (qId === 'nvfp4') return Boolean(gpu.supportsNvfp4);
      if (qId === 'mxfp4') {
        if (gpu.isCpuOnly) return state.runtime === 'llamacpp' && qId === nativeId;
        return Boolean(gpu.supportsNvfp4) || gpu.id === 'mi355x-288' || qId === nativeId;
      }
      if (qId === 'fp8') return Boolean(gpu.supportsFp8);
      if (gpu.isCpuOnly) return !isGpuOnlyQuant(qId);
      if (gpu.isAppleSilicon) return !isGpuOnlyQuant(qId) || qId === nativeId;
      return true;
    };

    const candidateQuants: QuantId[] = [];
    // If user upcasted above native, try returning to native first (if hardware-compatible)
    if (
      state.quantId !== nativeId &&
      getNominalQuantBpw(state.quantId, model) > nativeNominalBpw + 0.1 &&
      isHardwareCompatibleQuant(nativeId)
    ) {
      candidateQuants.push(nativeId);
    }
    // Only suggest further quantization downgrades if the model is NOT already native 4-bit
    if (!isNative4Bit) {
      const standardDowngrades: QuantId[] = [
        'fp8',
        'q8_0',
        'q6_k',
        'q5_k_m',
        'q4_k_m',
        'nvfp4',
        'mxfp4',
        'q3_k_m',
        'q2_k',
        'iq2_s',
      ];
      for (const qId of standardDowngrades) {
        if (qId === state.quantId || candidateQuants.includes(qId)) continue;
        if (!isHardwareCompatibleQuant(qId)) continue;
        const nominalBpw = getNominalQuantBpw(qId, model);
        // Never suggest a format higher-bit than the model's native format or not meaningfully smaller than current
        if (nominalBpw > nativeNominalBpw + 0.1) continue;
        if (nominalBpw >= currentEffectiveBpw - 0.15) continue;
        candidateQuants.push(qId);
      }
    }

    for (const qId of candidateQuants) {
      // A pooled estimate for a different format cannot validate this split.
      if (breakdown.fixedMoePlan && !residentMoeProfile(model, qId, state.kvPrecisionId)) continue;
      const sim = calculateVramBreakdownInternal({ ...state, quantId: qId }, true);
      if (!sim.unsupportedReason && sim.status !== 'oom' && sim.totalVramGB < breakdown.totalVramGB - 0.2) {
        const labelText =
          qId === nativeId ? `Native ${sim.effectiveQuantLabel}` : sim.effectiveQuantLabel;
        considerFix(
          `quant-${qId}`,
          (_s, saved) => `Switch to ${labelText} (-${round1(saved)} GB)`,
          'Fits cleanly in memory',
          { quantId: qId },
        );
        break;
      }
    }

    // Combo fix on CPU/Unified when SSD table alone wasn't enough: pair SSD table streaming with smaller quant
    if (
      breakdown.sparseTableGB > 0 &&
      !state.offloadTables &&
      !canHostRamOffloadTable &&
      !candidates.some((c) => c.id === 'ssd-stream-table')
    ) {
      let foundSsdQuantCombo = false;
      for (const qId of candidateQuants) {
        const simCombo = calculateVramBreakdownInternal(
          { ...state, offloadTables: true, quantId: qId },
          true,
        );
        if (simCombo.status !== 'oom') {
          const labelText =
            qId === nativeId ? `Native ${simCombo.effectiveQuantLabel}` : simCombo.effectiveQuantLabel;
          considerFix(
            `ssd-stream-quant-${qId}`,
            (_s, saved) => `SSD ${shortTableName} + ${labelText} (-${round1(saved)} GB)`,
            'Streams O(1) sparse table lazily from SSD paired with a more compact quantization',
            { offloadTables: true, quantId: qId },
          );
          foundSsdQuantCombo = true;
          break;
        }
      }
      if (!foundSsdQuantCombo && !state.unifiedOverride && gpu.maxUsableRatio) {
        for (const qId of candidateQuants) {
          const simCombo = calculateVramBreakdownInternal(
            { ...state, offloadTables: true, quantId: qId, unifiedOverride: true },
            true,
          );
          if (simCombo.status !== 'oom') {
            const labelText =
              qId === nativeId ? `Native ${simCombo.effectiveQuantLabel}` : simCombo.effectiveQuantLabel;
            considerFix(
              `ssd-stream-quant-ram-${qId}`,
              (_s, saved) =>
                `SSD ${shortTableName} + ${labelText} + ${Math.round((gpu.maxUsableRatio ?? 0.85) * 100)}% (-${round1(saved)} GB)`,
              'Combines SSD sparse-table streaming, compact quantization, and raised RAM pool',
              { offloadTables: true, quantId: qId, unifiedOverride: true },
            );
            break;
          }
        }
      }
    }

    if (!gpu.isCpuOnly && cpuFriendlyHint) {
      considerFix(
        `cpu-${cpuFriendlyHint.targetCpuId}`,
        () => `Run on ${cpuFriendlyHint.targetCpuShortName} (No GPU)`,
        `Runs in system RAM at ~${cpuFriendlyHint.fitsAtCurrentQuant ? cpuFriendlyHint.currentCpuTokPerSec : cpuFriendlyHint.q4CpuTokPerSec} tok/s`,
        {
          gpuId: cpuFriendlyHint.targetCpuId,
          gpuCount: 1,
          offloadLayers: 0,
          runtime: 'llamacpp',
          ...(cpuFriendlyHint.fitsAtCurrentQuant ? {} : { quantId: 'q4_k_m' }),
        },
      );
    }

    if (state.kvPrecisionId === 'fp16' && breakdown.kvCacheGB >= 0.8) {
      // A lower byte count alone cannot establish runtime compatibility.
      for (const targetKv of ['fp8', 'q8', 'q4'] as const) {
        if (considerFix(
          `kv-${targetKv}`,
          (_sim, saved) => `Quantize KV to ${targetKv.toUpperCase()} (-${round1(saved)} GB)`,
          'Compresses cached attention keys and values',
          { kvPrecisionId: targetKv },
        )) break;
      }
    }

    if (gpu.isCpuOnly && hostShort && breakdown.maxVramContextTokens >= 256 &&
        breakdown.maxVramContextTokens < state.contextLength) {
      const limit = breakdown.maxVramContextTokens;
      considerFix('host-context', () => `Trim context to ${limit} tokens`,
        'Keep the current model and CPU RAM budget.', { contextLength: limit });
    } else if (!considerSplitTrim(false) &&
      breakdown.maxVramContextTokens >= 1024 &&
      breakdown.maxVramContextTokens < state.contextLength
    ) {
      const safeStep =
        [...CONTEXT_STEPS].reverse().find((c) => c <= breakdown.maxVramContextTokens) ??
        Math.floor(breakdown.maxVramContextTokens / 512) * 512;
      if (safeStep >= 512 && safeStep < state.contextLength) {
        considerFix(
          `ctx-${safeStep}`,
          (_sim, saved) => `Trim context to ${formatContextLabel(safeStep)} (-${round1(saved)} GB)`,
          'Stays right below the OOM context cliff',
          { contextLength: safeStep },
        );
      }
    }

    const cluster = getGpuClusterSpec(gpu);
    if (isSingleNodeCpuOnly(gpu)) {
      const nextCpu = GPU_PRESETS.find((g) => {
        if (!g.isCpuOnly || g.isClusterableCpu || g.vramGB <= gpu.vramGB) return false;
        return calculateVramBreakdownInternal({ ...state, gpuId: g.id, gpuCount: 1, offloadLayers: 0 }, true).status !== 'oom';
      });
      if (nextCpu) {
        considerFix(
          `upgrade-${nextCpu.id}`,
          (sim) => `Use ${nextCpu.shortName} (${sim.usableGpuCapacityGB} GB free)`,
          'More system RAM for pure CPU execution',
          { gpuId: nextCpu.id, gpuCount: 1, offloadLayers: 0 },
        );
      }
    } else {
      // Only suggest scaling current GPU up to its realistic cluster ceiling (e.g. max 4x consumer PCIe, 4x DGX Spark, 32x Mac mini, 64x DC NVLink)
      const validCounts = getValidGpuCounts(gpu);
      const nextCount = validCounts.find((n) => {
        if (n <= state.gpuCount || n > cluster.maxNodes) return false;
        const result = calculateVramBreakdownInternal(
          applyCalculatorPatch(state, { gpuCount: n, offloadLayers: 0 }), true,
        );
        return !result.unsupportedReason && result.status !== 'oom';
      });
      // On discrete GPUs with O(1) sparse lookup tables, also check multi-GPU + Host RAM table offload
      // (e.g. Qwen4 BF16 + RAM N-gram table fits on 2x RTX 6000 Ada instead of requiring 4x!)
      const nextCountWithTables =
        breakdown.sparseTableGB > 0 && !state.offloadTables && canHostRamOffloadTable
          ? validCounts.find((n) => {
              if (n <= state.gpuCount || n > cluster.maxNodes) return false;
              return (
                calculateVramBreakdownInternal(
                  { ...state, gpuCount: n, offloadTables: true, offloadLayers: 0 },
                  true,
                ).status !== 'oom'
              );
            })
          : undefined;

      if (nextCountWithTables && (!nextCount || nextCountWithTables < nextCount)) {
        considerFix(
          `gpus-${nextCountWithTables}-tables`,
          (sim) =>
            `Use ${nextCountWithTables}x ${gpu.shortName} + RAM Table (${sim.usableGpuCapacityGB} GB)`,
          `Keeps O(1) ${shortTableName.toLowerCase()} in Host RAM so the model fits on ${nextCountWithTables}x instead of ${nextCount ?? 'more'} GPUs`,
          { gpuCount: nextCountWithTables, offloadTables: true, offloadLayers: 0 },
        );
      } else if (nextCount) {
        considerFix(
          `gpus-${nextCount}`,
          (sim) => `Use ${nextCount}x ${gpu.shortName} (${sim.usableGpuCapacityGB} GB)`,
          gpu.isCpuOnly ? 'Distribute the model across CPU nodes with RPC.' : gpu.isAppleSilicon
            ? gpu.clusterLinkLabel ?? 'RDMA / Thunderbolt cluster'
            : gpu.id === 'dgx-spark-128'
              ? 'ConnectX-7 / 200G QSFP DGX Spark cluster'
              : state.runtime === 'llamacpp'
                ? 'Layer split across multiple GPUs'
                : 'Tensor-parallel split across multiple GPUs',
          { gpuCount: nextCount, offloadLayers: 0 },
        );
      }

      // Priority Step 2a (Discrete GPUs + llama.cpp + MoE): Routed-expert-only offload (--n-cpu-moe / --cpu-moe)
      // Keeps ALL attention, Gated DeltaNet/SSM, shared experts & KV cache on GPU while moving ONLY routed experts to Host RAM!
      if (
        canHostRamOffloadTable &&
        state.runtime === 'llamacpp' &&
        model.isMoE &&
        breakdown.routedExpertPerLayerGB > 0.01
      ) {
        const baseForMoe =
          breakdown.sparseTableGB > 0 && !state.offloadTables
            ? { ...state, offloadTables: true, offloadLayers: 0 }
            : { ...state, offloadLayers: 0 };
        const simBeforeMoe = calculateVramBreakdownInternal(baseForMoe, true);
        if (simBeforeMoe.status === 'oom') {
          const extraMoeNeeded = Math.ceil(
            (simBeforeMoe.overflowGB + 0.25) / breakdown.routedExpertPerLayerGB,
          );
          const targetMoe = Math.min(model.layers, state.moeOffloadLayers + extraMoeNeeded);
          if (targetMoe > state.moeOffloadLayers && targetMoe <= model.layers) {
            const flagLabel =
              targetMoe >= model.layers ? '--cpu-moe' : `--n-cpu-moe ${targetMoe}`;
            considerFix(
              `moe-offload-${targetMoe}`,
              (_sim, saved) =>
                breakdown.sparseTableGB > 0 && !state.offloadTables
                  ? `Offload table + ${targetMoe}L MoE experts (${flagLabel}, -${round1(saved)} GB)`
                  : `Offload ${targetMoe}L MoE experts (${flagLabel}, -${round1(saved)} GB)`,
              'Keeps attention, shared experts, and KV cache 100% on GPU while running routed experts on CPU RAM',
              {
                ...(breakdown.sparseTableGB > 0 ? { offloadTables: true } : {}),
                offloadLayers: 0,
                moeOffloadLayers: targetMoe,
              },
            );
          }
        }
      }

      // Priority Step 2b (Discrete GPUs + llama.cpp/Ollama):
      // If sparse tables exist and weren't enough by themselves, offload sparse tables FIRST, then ONLY the
      // remaining needed transformer layers using exact per-layer bytes (never uniform totalWeights / layers!).
      if (
        canHostRamOffloadTable &&
        (state.runtime === 'llamacpp' || state.runtime === 'ollama')
      ) {
        if (breakdown.sparseTableGB > 0 && !state.offloadTables) {
          const simAfterTable = calculateVramBreakdownInternal(
            { ...state, offloadTables: true, moeOffloadLayers: 0 },
            true,
          );
          if (simAfterTable.status === 'oom' && simAfterTable.weightPerLayerGB > 0.01) {
            const extraLayersNeeded = Math.ceil(
              (simAfterTable.overflowGB + 0.25) / simAfterTable.weightPerLayerGB,
            );
            const targetOffload = state.offloadLayers + extraLayersNeeded;
            if (targetOffload > state.offloadLayers && targetOffload < model.layers) {
              considerFix(
                `offload-table-layers-${targetOffload}`,
                (_sim, saved) =>
                  `Offload ${shortTableName} + ${targetOffload} layers to RAM (-${round1(saved)} GB)`,
                `Moves ${round1(breakdown.sparseTableGB)} GB O(1) table + ${targetOffload}/${model.layers} layers to RAM (-ngl ${model.layers - targetOffload})`,
                { offloadTables: true, offloadLayers: targetOffload, moeOffloadLayers: 0 },
              );
            }
          }
        } else if (breakdown.weightPerLayerGB > 0.01) {
          const extraLayersNeeded = Math.ceil(
            (breakdown.overflowGB + 0.25) / breakdown.weightPerLayerGB,
          );
          const targetOffload = breakdown.minimumHostLayers ?? (state.offloadLayers + extraLayersNeeded);
          if (breakdown.minimumHostLayers === model.layers && state.hostRamGB > 0) {
            considerFix(
              'cpu-only',
              (sim) => `Run on the CPU (${sim.requiredHostRamGB} GiB host RAM)`,
              'Keep all layers and cache in host memory (-ngl 0 --device none).',
              { offloadLayers: model.layers, moeOffloadLayers: 0 },
            );
          } else if (targetOffload > state.offloadLayers && targetOffload < model.layers) {
            considerFix(
              `offload-${targetOffload}`,
              (_sim, saved) => `Offload ${targetOffload} layers to RAM (-${round1(saved)} GB)`,
              `Keep ${model.layers - targetOffload}/${model.layers} layers on GPU (-ngl ${breakdown.minimumHostLayers === undefined && !breakdown.fixedLayerPlan ? model.layers - targetOffload : llamaGpuLayerFlag(model.layers, targetOffload)})`,
              { offloadLayers: targetOffload, moeOffloadLayers: 0 },
            );
          }
        }
      }
    }

    // If no tweak on the current hardware fits (e.g. 476 GiB frontier model on 1x RTX 4090),
    // recommend verified fitting hardware tiers that ACTUALLY resolve the OOM in 1 click!
    if (candidates.length === 0) {
      const suggestedClusters: { gpuId: string; gpuCount: CalculatorState['gpuCount']; offloadTables?: boolean; tag: string }[] = [
        { gpuId: 'rtx-5090-32', gpuCount: 1, tag: 'Consumer GPU' },
        { gpuId: 'rtx-pro-6000-96', gpuCount: 1, tag: 'Workstation' },
        { gpuId: 'm4-max-128', gpuCount: 1, tag: 'Unified Mac' },
        { gpuId: 'm3-ultra-512', gpuCount: 1, tag: 'Unified Mac' },
        { gpuId: 'b300-288', gpuCount: 2, offloadTables: Boolean(model.offloadableTableGB && model.offloadableTableGB > 50), tag: 'NVLink + Host RAM' },
        { gpuId: 'h200-141', gpuCount: 4, offloadTables: Boolean(model.offloadableTableGB), tag: 'NVLink + Host RAM' },
        { gpuId: 'h100-80', gpuCount: 8, tag: 'NVLink Cluster' },
        { gpuId: 'h200-141', gpuCount: 8, tag: 'NVLink Cluster' },
        { gpuId: 'b200-192', gpuCount: 8, tag: 'NVLink Cluster' },
        { gpuId: 'cpu-ram-512', gpuCount: 1, tag: 'Server CPU RAM' },
        { gpuId: 'cpu-ram-1024', gpuCount: 1, tag: 'Server CPU RAM' },
      ];
      for (const opt of suggestedClusters) {
        if (candidates.length >= 3) break;
        if (opt.gpuId === state.gpuId && opt.gpuCount === state.gpuCount) continue;
        const targetPreset = GPU_PRESETS.find((g) => g.id === opt.gpuId);
        if (!targetPreset) continue;
        const patch: Partial<CalculatorState> = {
          gpuId: opt.gpuId,
          gpuCount: opt.gpuCount,
          offloadLayers: 0,
          ...(opt.offloadTables ? { offloadTables: true } : {}),
        };
        considerFix(
          `hw-${opt.gpuId}-${opt.gpuCount}`,
          (sim) =>
            opt.gpuCount === 1
              ? `Switch to ${targetPreset.shortName} (${sim.usableGpuCapacityGB} GB)`
              : `Use ${opt.gpuCount}x ${targetPreset.shortName}${opt.offloadTables ? ' + RAM Tables' : ''} (${sim.usableGpuCapacityGB} GB)`,
          `${opt.tag}: fits cleanly`,
          patch,
        );
      }
    }
  } else {
    // Training modes (LoRA / QLoRA / Full FT): every suggestion strictly verified to resolve OOM!
    const hasSparseTableTrain = Boolean(model.sparseTableParamsB ?? model.pleParamsB);
    if (
      hasSparseTableTrain &&
      !state.offloadTables &&
      !gpu.isCpuOnly &&
      !gpu.isUnified &&
      state.mode !== 'full_ft'
    ) {
      const tableTrainLabel = model.pleParamsB ? 'PLE tables' : 'sparse tables';
      considerFix(
        'offload-ple-train',
        (_sim, saved) => `Offload ${tableTrainLabel} to RAM (-${round1(saved)} GB)`,
        'Keeps O(1) sparse embedding lookups in Host RAM while training LoRA/QLoRA adapters on GPU',
        { offloadTables: true },
      );
    }

    if (state.mode === 'full_ft') {
      considerFix(
        'switch-qlora-from-full',
        (_sim, saved) => `Switch to QLoRA 4-bit (-${round1(saved)} GB)`,
        gpu.isAppleSilicon
          ? 'Freezes base model with MLX 4-bit group quantization and trains small adapters'
          : 'Freezes base model in NF4 + BF16 embeds and trains small adapters',
        { mode: 'qlora', optimizer: 'adamw_8bit' },
      );
      considerFix(
        'switch-lora-from-full',
        (_sim, saved) => `Switch to BF16 LoRA (-${round1(saved)} GB)`,
        'Freezes BF16 base weights and trains low-rank adapters only',
        { mode: 'lora', optimizer: 'adamw_8bit' },
      );
    } else if (state.mode === 'lora') {
      considerFix(
        'switch-qlora',
        (_sim, saved) => `Switch to QLoRA 4-bit (-${round1(saved)} GB)`,
        gpu.isAppleSilicon
          ? 'Quantizes frozen transformer linear layers with MLX 4-bit group quantization'
          : 'Quantizes frozen transformer linear layers to 4-bit NF4',
        { mode: 'qlora', optimizer: 'adamw_8bit' },
      );
    }

    if (!state.gradCheckpointing) {
      considerFix(
        'enable-ckpt',
        (_sim, saved) => `Enable Grad Checkpointing (-${round1(saved)} GB)`,
        'Recomputes forward transformer activations on backward pass',
        { gradCheckpointing: true },
      );
    }

    if (!state.flashAttnChunkedCe) {
      considerFix(
        'enable-flash-ce',
        (_sim, saved) =>
          gpu.isAppleSilicon
            ? `Enable MLX Fused CE + SDPA (-${round1(saved)} GB)`
            : `Enable FlashAttn + Chunked CE (-${round1(saved)} GB)`,
        gpu.isAppleSilicon
          ? 'Uses MLX fused cross-entropy and Metal SDPA to avoid full FP32 logits'
          : 'Replaces O(S^2) attention and full FP32 logits with linear FlashAttention + Liger chunked CE',
        { flashAttnChunkedCe: true },
      );
    }

    if (state.gpuCount > 1 && state.sharding !== 'zero3') {
      considerFix(
        'enable-zero3',
        (_sim, saved) =>
          gpu.isAppleSilicon
            ? `Enable MLX Full Sharding (-${round1(saved)} GB)`
            : `Enable ZeRO-3 / FSDP (-${round1(saved)} GB)`,
        gpu.isAppleSilicon
          ? 'Shards weights, gradients, and optimizer states across Macs via MLX distributed'
          : 'Shards weights, gradients, and optimizer states across all GPUs',
        { sharding: 'zero3' },
      );
    }

    if (state.optimizer === 'adamw_fp32') {
      considerFix(
        'opt-8bit',
        (_sim, saved) =>
          gpu.isAppleSilicon
            ? `Use Adafactor / Low-Mem Opt (-${round1(saved)} GB)`
            : `Use 8-bit AdamW (-${round1(saved)} GB)`,
        gpu.isAppleSilicon
          ? 'Reduces MLX optimizer state memory without CUDA bitsandbytes'
          : 'Compresses optimizer momentum and variance to 8-bit',
        { optimizer: 'adamw_8bit' },
      );
    }

    if (state.contextLength > 1024 && breakdown.activationsGB >= Math.min(breakdown.overflowGB * 0.35, 3.0)) {
      const shorterCtx =
        state.contextLength >= 8192 ? 4096 : state.contextLength >= 4096 ? 2048 : 1024;
      considerFix(
        `train-ctx-${shorterCtx}`,
        (_sim, saved) => `Use ${formatContextLabel(shorterCtx)} seq length (-${round1(saved)} GB)`,
        'Trims activation buffer size per micro-batch',
        { contextLength: shorterCtx },
      );
    }

    const cluster = getGpuClusterSpec(gpu);
    if (!gpu.isCpuOnly) {
      const validCounts = getValidGpuCounts(gpu);
      const nextCount = validCounts.find((n) => {
        if (n <= state.gpuCount || n > cluster.maxNodes) return false;
        const sim = calculateVramBreakdownInternal(
          { ...state, gpuCount: n, sharding: 'zero3' },
          true,
        );
        return sim.status !== 'oom';
      });
      if (nextCount) {
        considerFix(
          `gpus-${nextCount}`,
          (sim) =>
            gpu.isAppleSilicon
              ? `Scale to ${nextCount}x ${gpu.shortName} MLX (${round1(sim.totalVramGB)}/${sim.usableGpuCapacityGB} GB)`
              : `Scale to ${nextCount}x ${gpu.shortName} + ZeRO-3 (${round1(sim.totalVramGB)}/${sim.usableGpuCapacityGB} GB)`,
          gpu.isAppleSilicon
            ? 'Distributes weights and optimizer states over Thunderbolt / RDMA via MLX distributed'
            : 'Distributes weights, gradients, and optimizer states across GPUs with real ZeRO-3 overhead',
          { gpuCount: nextCount, sharding: 'zero3' },
        );
      }
    }
  }

  return candidates.slice(0, 6).map(({ fitsNow: _f, reliefRatio: _r, ...action }) => action);
}

function calculatorMoeProfile(state: CalculatorState, model: ModelPreset, gpu: GpuPreset) {
  // offloadTables alone moves nothing on these two models. Keep checking
  // resident memory when a stale table toggle survives switching models.
  return state.mode === 'inference' && state.runtime === 'llamacpp' &&
    (state.gpuCount > 1 || state.batchSize > 1) && gpu.vendor === 'nvidia' && gpu.id !== 'custom' &&
    !gpu.isUnified && !gpu.isCpuOnly && !state.kvStreaming && !state.llamaMoeCache &&
    !(state.offloadLayers > 0) && !(state.moeOffloadLayers > 0)
    ? residentMoeProfile(model, state.quantId, state.kvPrecisionId)
    : null;
}

function calculateVramBreakdownInternal(
  state: CalculatorState,
  skipFixes: boolean,
): VramBreakdown {
  if (state.mode === 'inference' && state.runtime === 'llamacpp') {
    const contextLength = llamaRequestLength(state.contextLength);
    const batchSize = Math.max(1, Math.round(state.batchSize));
    if (contextLength !== state.contextLength || batchSize !== state.batchSize)
      state = { ...state, contextLength, batchSize };
  }
  const model = resolveModel(state.modelId, state.customModel);
  const gpu = getGpuPreset(state.gpuId, state.customGpu);
  const ramType: SystemRamType = state.ramType ?? 'ddr5';
  const storageType: StorageTierId = state.storageType ?? 'nvme4';
  const ramSpec = getRamTypeSpec(ramType);
  const storageSpec = getStorageTierSpec(storageType);
  const displayGpu: GpuPreset =
    isConsumerCpuPreset(gpu) && ramType !== 'ddr5'
      ? {
          ...gpu,
          name: gpu.name.replace(/DDR5/g, ramSpec.shortLabel),
          bandwidthGBs: Math.round(gpu.bandwidthGBs * ramSpec.bwScale),
        }
      : gpu;
  const effectiveGpuCount = isSingleNodeCpuOnly(gpu) ? 1 : Math.max(1, state.gpuCount);
  const isDistributedCpuCluster = Boolean(gpu.isClusterableCpu) && effectiveGpuCount > 1;
  const resolvedInterconnect: ClusterInterconnectSpec | null =
    effectiveGpuCount > 1 &&
    (Boolean(gpu.isClusterableCpu) || Boolean(gpu.isUnified) || state.clusterInterconnect !== 'auto')
      ? getInterconnectSpec(
          state.clusterInterconnect !== 'auto'
            ? state.clusterInterconnect
            : (gpu.defaultInterconnect ??
              (gpu.isAppleSilicon ? 'tb5_120g' : gpu.isCpuOnly ? 'usb3_10g' : 'nic_200g')),
        )
      : null;
  const legacyCap = getUsableGpuCapacityGB(
    gpu,
    effectiveGpuCount,
    state.unifiedOverride,
    state.mode,
    state.runtime,
    state.gpuMemUtil,
  );
  // A transferred rig can subsequently change runtime or model. Preserve
  // the OS limits even for an aggregate estimate outside fixed placement.
  const reserves = state.gpuReservesGiB;
  if (state.mode === 'inference' && !gpu.isUnified && !gpu.isCpuOnly &&
      effectiveGpuCount > 1 && reserves?.length === effectiveGpuCount) {
    legacyCap.usableGB = reserves.reduce((sum, reserve) =>
      sum + Math.min(gpu.vramGB - reserve, gpu.vramGB * legacyCap.ratio), 0);
  }
  const singleDevice = state.mode === 'inference' && effectiveGpuCount === 1 && !gpu.isCpuOnly;
  const pool = !singleDevice
    ? null
    : gpu.isUnified
      ? unifiedBudget(gpu.vramGB, legacyCap.ratio)
      : !model.isMoE || state.gpuReserveGiB
        ? deviceBudget(gpu.vramGB, Math.min(state.gpuReserveGiB ?? 0, gpu.vramGB - 0.5), 1)
        : null;
  const budget = pool ? runtimeBudget(pool, state.runtime, state.gpuMemUtil) : null;
  const cap = budget ? { ...legacyCap, usableGB: budget.usableBytes / GIB } : legacyCap;
  const canOffload =
    state.mode === 'inference' &&
    !gpu.isCpuOnly &&
    (state.runtime === 'llamacpp' || state.runtime === 'ollama');
  const canMoeOffload =
    state.mode === 'inference' &&
    !gpu.isCpuOnly &&
    !gpu.isUnified &&
    state.runtime === 'llamacpp' &&
    !state.llamaMoeCache &&
    model.isMoE;
  const clampedMoeOffload = canMoeOffload
    ? Math.max(0, Math.min(model.layers, state.moeOffloadLayers))
    : 0;
  const clampedOffload =
    canOffload && !(model.isMoE && state.llamaMoeCache) && clampedMoeOffload === 0
      ? Math.max(0, Math.min(model.layers, state.offloadLayers))
      : 0;

  let effectiveQuantLabel = '';
  let effectiveBpw = 16;
  let activeDecodeBpw = 16;
  let totalWeightsGB = 0;
  let unquantizedEmbedGB = 0;
  let gpuWeightsGB = 0;
  let ramOffloadGB = 0;
  let offloadedTableGB = 0;
  let ssdOffloadedTableGB = 0;
  let sparseTableGB = 0;
  let inferenceWeights: WeightBuckets | undefined;
  let transformerLayersGB = 0;
  let nonLayerGB = 0;
  let routedExpertsGB = 0;
  let nonExpertWeightsGB = 0;
  let routedExpertPerLayerGB = 0;
  let activeRoutedShare = 0;
  let isMoeStreamingMode = false;
  let isMoeStreamingActive = false;
  let moeStreamingEngine: MoeStreamingEngine = null;
  let llamaMoeCacheMib = 0;
  let llamaMoeCacheCpuShare = 0.25;
  let vramReserveGB = 0;
  let minExpertCacheFloorGB = 0;
  let isMoeExpertOffloadActive = false;
  let hotExpertCacheGB = 0;
  let coldExpertsGB = 0;
  let hotExpertFraction = 1;
  let expertCacheHitRate = 1;
  let vramKvGB = 0;
  let ramStreamedKvGB = 0;
  let requiredHostRamGB = 0;
  let ramResidentTableGB = 0;
  let nvmeTableGB = 0;
  let nvmeExpertSpillGB = 0;
  let strataUnsupportedReason: string | null = null;
  let strataRamWarning: string | null = null;
  let weightPerLayerGB = 0;
  let kvCacheGB = 0;
  let gradientsGB = 0;
  let optimizerGB = 0;
  let activationsGB = 0;
  let runtimeOverheadGB = 0;
  let activationsAndRuntimeGB = 0;
  let trainableParamsM = 0;
  let estimatedTokPerSec: number | null = null;
  let denseComparisonTokPerSec: number | null = null;
  let swaSavedPct = 0;
  let hybridSavedPct = 0;

  // Serving engines (vLLM / SGLang / TRT-LLM) run Tensor Parallelism and incur ~4% PagedAttention block fragmentation slack.
  // Pipeline layer-split engines (llama.cpp / Ollama) and Apple Silicon rings do NOT replicate KV heads across GPUs.
  const isServingInference =
    state.mode === 'inference' &&
    !gpu.isCpuOnly &&
    (state.runtime === 'vllm' || state.runtime === 'sglang' || state.runtime === 'trtllm');
  const tpKvReplicationFactor =
    isServingInference &&
    !gpu.isAppleSilicon &&
    model.attentionType !== 'mla' &&
    effectiveGpuCount > model.numKvHeads
      ? effectiveGpuCount / model.numKvHeads
      : 1;
  const kvOverheadMultiplier = tpKvReplicationFactor * (isServingInference ? 1.04 : 1.0);

  const effectivePrefixShare =
    state.mode === 'inference' && !gpu.isCpuOnly && canShareServingPrefix(state.runtime)
      ? state.prefixCacheShare
      : 0;
  const concurrent = state.mode === 'inference' && state.runtime === 'llamacpp' && state.batchSize > 1;
  const cacheAt = (length: number, occupied = false) => estimateCacheBytes(model, {
    length: concurrent && !occupied ? llamaCacheLength(length) : length,
    batch: state.batchSize,
    precision: state.kvPrecisionId,
    prefixShare: effectivePrefixShare,
    multiplier: occupied ? tpKvReplicationFactor : kvOverheadMultiplier,
  });

  if (state.mode === 'inference') {
    const buckets = computeInferenceWeightBuckets(model, state.quantId);
    inferenceWeights = buckets;
    effectiveQuantLabel = buckets.label;
    totalWeightsGB = buckets.totalWeightsGB;
    effectiveBpw = buckets.effectiveBpw;
    activeDecodeBpw = buckets.activeBpw;
    sparseTableGB = buckets.sparseTableGB;
    transformerLayersGB = buckets.transformerLayersGB;
    nonLayerGB = buckets.nonLayerGB;
    routedExpertsGB = buckets.routedExpertsGB;
    nonExpertWeightsGB = buckets.nonExpertWeightsGB;
    routedExpertPerLayerGB = buckets.routedExpertPerLayerGB;
    activeRoutedShare = buckets.activeRoutedShare;
    weightPerLayerGB = buckets.weightPerLayerGB;

    const cache = cacheAt(state.contextLength);
    const rawKvGB = (cache.globalBytes + cache.localBytes + cache.indexBytes + cache.recurrentBytes) / GIB;
    kvCacheGB = cache.allocatedBytes / GIB;
    vramKvGB = kvCacheGB;

    if (
      (model.attentionLayerRatio && model.attentionLayerRatio > 0 && model.attentionLayerRatio < 1) ||
      Boolean(model.kvEffectiveLayers)
    ) {
      if (
        !model.kvEffectiveLayers &&
        model.attentionLayerRatio &&
        model.attentionLayerRatio > 0 &&
        model.attentionLayerRatio < 1
      ) {
        // Match the marginal KV / 1K TOK headline by basing hybrid savings on the marginal attention layer ratio
        // (e.g. 30 DeltaNet + 10 QSA = 25% attn -> 75% savings instead of mixing O(1) fixed SSM state)
        hybridSavedPct = Math.max(0, Math.round((1 - model.attentionLayerRatio) * 100));
      } else {
        const noHybridKv = computeKvCacheGB(
          model,
          state.contextLength,
          state.batchSize,
          state.kvPrecisionId,
          undefined,
          effectivePrefixShare,
          false,
          true,
        );
        if (noHybridKv > 0) {
          hybridSavedPct = Math.max(0, Math.round(((noHybridKv - rawKvGB) / noHybridKv) * 100));
        }
      }
    }

    if ((model.swaLocalRatio || model.kvLocalLayers || model.kvEffectiveLayers) && model.swaWindow && state.contextLength > model.swaWindow) {
      const noSwaKv = computeKvCacheGB(
        model,
        state.contextLength,
        state.batchSize,
        state.kvPrecisionId,
        undefined,
        effectivePrefixShare,
        true,
        false,
      );
      if (noSwaKv > 0) {
        swaSavedPct = Math.max(0, Math.round(((noSwaKv - rawKvGB) / noSwaKv) * 100));
      }
    }

    runtimeOverheadGB = estimateInferenceRuntimeGB(
      model,
      state.contextLength,
      state.batchSize,
      effectiveGpuCount,
      state.runtime,
      Boolean(gpu.isUnified),
      Boolean(gpu.isCpuOnly),
    );
    activationsAndRuntimeGB = runtimeOverheadGB;

    // On discrete GPUs, offloading O(1) sparse lookup tables moves sparseTableGB out of VRAM into System RAM / NVMe.
    // On Unified Memory (Mac, DGX Spark, Strix Halo), GPU and RAM share the same physical pool so Host RAM offload does not free unified capacity.
    const canHostRamOffloadTable = !gpu.isCpuOnly && !gpu.isUnified;
    if (state.runtime === 'strata') {
      if (!model.isMoE) {
        strataUnsupportedReason = modelIssue(state.runtime, model.isMoE);
      } else if (gpu.isUnified) {
        strataUnsupportedReason =
          'Unified Memory shares GPU and System RAM in one physical pool; Strata VRAM-to-RAM expert streaming is designed for discrete GPUs.';
      } else if (gpu.isCpuOnly) {
        strataUnsupportedReason =
          'Pure CPU RAM mode has no discrete GPU VRAM tier for Strata hot-expert caching.';
      }
    }

    const isStrataMoeMode =
      state.runtime === 'strata' &&
      canHostRamOffloadTable &&
      model.isMoE &&
      routedExpertsGB > 0.05;
    const isLlamaLruMoeMode =
      state.runtime === 'llamacpp' &&
      state.llamaMoeCache &&
      canHostRamOffloadTable &&
      model.isMoE &&
      routedExpertsGB > 0.05;

    isMoeStreamingMode = isStrataMoeMode || isLlamaLruMoeMode;
    moeStreamingEngine = isStrataMoeMode ? 'strata' : isLlamaLruMoeMode ? 'llamacpp_lru' : null;

    let moeSpeedOpts: MoeStreamingSpeedOpts | undefined;

    if (isMoeStreamingMode && moeStreamingEngine) {
      // Dynamic MoE caching (Strata & llama.cpp ClassLRU) always offloads O(1) sparse lookup tables to Host RAM / NVMe mmap
      offloadedTableGB = sparseTableGB > 0 ? sparseTableGB : 0;

      // Modeled KV streaming keeps active 32K window in VRAM and streams cold KV from RAM
      if (
        (isStrataMoeMode || isLlamaLruMoeMode) &&
        state.kvStreaming &&
        state.contextLength > STRATA_KV_RESIDENT_TOKENS
      ) {
        const residentKvGB =
          cacheAt(STRATA_KV_RESIDENT_TOKENS).allocatedBytes / GIB;
        vramKvGB = Math.min(kvCacheGB, residentKvGB);
        ramStreamedKvGB = Math.max(0, kvCacheGB - vramKvGB);
      }

      // Multi-GPU Strata helper mode duplicates non-expert backbone + CUDA scratch per extra card,
      // and 256K+ KV streaming allocates extra page-table/QSA staging workspace in VRAM (matching rigPhysicsEngine.ts).
      const strataMultiGpuReplicaGB =
        isStrataMoeMode && effectiveGpuCount > 1
          ? (effectiveGpuCount - 1) * (nonExpertWeightsGB * 0.85 + 1.35)
          : 0;
      const strata256kStagingGB =
        isStrataMoeMode && state.contextLength >= 262144 && ramStreamedKvGB > 0.01 ? 3.4 : 0;
      const pinnedFloorWithoutReserve =
        nonExpertWeightsGB + vramKvGB + runtimeOverheadGB + strataMultiGpuReplicaGB + strata256kStagingGB;
      vramReserveGB = Math.min(STRATA_VRAM_RESERVE_GB, cap.usableGB * 0.08);

      if (pinnedFloorWithoutReserve > cap.usableGB) {
        // Honest OOM: even the always-resident non-expert backbone + resident KV + runtime exceeds usable VRAM
        hotExpertCacheGB = 0;
        coldExpertsGB = routedExpertsGB;
        hotExpertFraction = 0;
        expertCacheHitRate = 0;
        gpuWeightsGB = nonExpertWeightsGB + strataMultiGpuReplicaGB + strata256kStagingGB;
        ramOffloadGB = offloadedTableGB + routedExpertsGB;
      } else if (pinnedFloorWithoutReserve + routedExpertsGB <= cap.usableGB) {
        // Entire routed expert pool fits in GPU VRAM without needing RAM streaming
        hotExpertCacheGB = routedExpertsGB;
        coldExpertsGB = 0;
        hotExpertFraction = 1;
        expertCacheHitRate = 1;
        gpuWeightsGB =
          nonExpertWeightsGB + routedExpertsGB + strataMultiGpuReplicaGB + strata256kStagingGB;
        ramOffloadGB = offloadedTableGB;
      } else {
        // Active Dynamic MoE Caching (Strata or llama.cpp ClassLRU): pin backbone + KV + reserve, fill leftover VRAM with Hot-Expert Cache
        const availableForCache = Math.max(
          0,
          cap.usableGB - vramReserveGB - pinnedFloorWithoutReserve,
        );
        hotExpertCacheGB = Math.min(routedExpertsGB, availableForCache);
        coldExpertsGB = Math.max(0, routedExpertsGB - hotExpertCacheGB);
        hotExpertFraction = routedExpertsGB > 0 ? hotExpertCacheGB / routedExpertsGB : 1;
        expertCacheHitRate = computeZipfianExpertHitRate(
          hotExpertFraction,
          model.numExperts,
          model.expertsPerTok,
        );
        gpuWeightsGB =
          nonExpertWeightsGB + hotExpertCacheGB + strataMultiGpuReplicaGB + strata256kStagingGB;
        ramOffloadGB = offloadedTableGB + coldExpertsGB;
        isMoeStreamingActive = coldExpertsGB > 0.05;
      }

      if (isLlamaLruMoeMode) {
        const rawMib = Math.round(hotExpertCacheGB * 1024);
        const alignedMib = Math.floor(rawMib / 64) * 64;
        llamaMoeCacheMib = alignedMib > 0 ? alignedMib : rawMib;
        llamaMoeCacheCpuShare =
          cap.usableGB <= 12.5 || hotExpertFraction < 0.15
            ? 0.9
            : cap.usableGB <= 18
              ? 0.5
              : 0.25;
      }

      // 3-Tier Host RAM & NVMe Budget Accounting:
      // Pins/maps the full routed-expert pool in Host DDR5 RAM whenever cold experts cannot fit in VRAM
      // (including the OOM branch so Host RAM requirement is reported truthfully rather than 0 GB).
      // On 16 GB machines with llama.cpp --load-mode mmap (PAGE_READONLY), allow ~13.5 GB usable page cache
      // so ~11-12 GB IQ2_S/Q2_K experts fit in RAM while O(1) sparse tables lazily mmap from NVMe with zero spill alarm.
      const pinnedExpertsAndKvRamGB =
        (isMoeStreamingActive || coldExpertsGB > 0.05 ? routedExpertsGB : 0) + ramStreamedKvGB;
      if (state.hostRamGB > 0) {
        const usableHostRamGB =
          state.hostRamGB === 16
            ? 13.5
            : state.hostRamGB >= 128
              ? Math.max(state.hostRamGB * 0.85, state.hostRamGB - 8)
              : state.hostRamGB * 0.85;
        const ramForExpertsAndKv = Math.min(usableHostRamGB, pinnedExpertsAndKvRamGB);
        nvmeExpertSpillGB = Math.max(0, pinnedExpertsAndKvRamGB - ramForExpertsAndKv);
        const remainingRamForTable = Math.max(0, usableHostRamGB - ramForExpertsAndKv);
        ramResidentTableGB = Math.min(offloadedTableGB, remainingRamForTable);
        nvmeTableGB = Math.max(0, offloadedTableGB - ramResidentTableGB);
        requiredHostRamGB = pinnedExpertsAndKvRamGB + ramResidentTableGB;
        if (nvmeExpertSpillGB > 0.1) {
          const recRamGB = Math.max(16, Math.ceil(pinnedExpertsAndKvRamGB / 0.85 / 16) * 16);
          strataRamWarning =
            storageType === 'sata'
              ? `SATA SPILL (Severe Bottleneck, <3 tok/s): Pinned expert pool (~${round1(pinnedExpertsAndKvRamGB)} GB) exceeds ~${round1(usableHostRamGB)} GB usable of your ${state.hostRamGB} GB Host RAM, spilling ~${round1(nvmeExpertSpillGB)} GB to SATA SSD (~0.35 GB/s random read). Use a smaller quant, NVMe SSD, or ≥${recRamGB} GB RAM.`
              : `Pinned expert pool (~${round1(pinnedExpertsAndKvRamGB)} GB) exceeds ~${round1(usableHostRamGB)} GB usable of your ${state.hostRamGB} GB Host RAM, spilling ~${round1(nvmeExpertSpillGB)} GB to ${storageSpec.shortLabel} SSD (major decode slowdown). Use a smaller quant or ≥${recRamGB} GB RAM.`;
        }
      } else {
        // Auto mode: report minimum pinned RAM for experts + streamed KV (lookup tables can live in RAM or fast NVMe O(1) mmap)
        nvmeExpertSpillGB = 0;
        ramResidentTableGB = 0;
        nvmeTableGB = offloadedTableGB;
        requiredHostRamGB = pinnedExpertsAndKvRamGB;
      }

      if (isMoeStreamingActive || ramStreamedKvGB > 0.01) {
        const nvmeExpertSpillRatio =
          routedExpertsGB > 0 ? Math.min(1, nvmeExpertSpillGB / routedExpertsGB) : 0;
        const streamedKvRatio = kvCacheGB > 0 ? Math.min(0.98, ramStreamedKvGB / kvCacheGB) : 0;
        moeSpeedOpts = {
          mode: moeStreamingEngine,
          activeRoutedShare,
          expertCacheHitRate,
          hotExpertFraction,
          nonExpertBpw: buckets.nonExpertActiveBpw,
          usableVramGB: cap.usableGB,
          nvmeExpertSpillRatio,
          streamedKvRatio,
          nvmeTableMmap: state.hostRamGB > 0 && nvmeTableGB > 0.1,
        };
      }
    } else if (clampedMoeOffload > 0 && routedExpertsGB > 0.05) {
      // llama.cpp --n-cpu-moe / --cpu-moe: offload ONLY routed experts of N layers, keeping attention & KV 100% on GPU
      isMoeExpertOffloadActive = true;
      offloadedTableGB =
        canHostRamOffloadTable && state.offloadTables && sparseTableGB > 0 ? sparseTableGB : 0;
      const cpuShare = cpuExpertFraction(model, clampedMoeOffload);
      const moeOffloadGB = routedExpertsGB * cpuShare;
      const cudaFile = gpu.vendor === 'nvidia' && buckets.gguf && state.batchSize === 1;
      const memory = cudaFile && effectiveGpuCount === 1
        ? staticExpertMemory(model, state.contextLength, getInferenceEngine('llamacpp').vramRuntimeOverheadGB) : null;
      if (memory) runtimeOverheadGB = activationsAndRuntimeGB = memory.workspaceGiB;
      // Only graph scratch is CUDA-specific. dev_input lives on the host.
      const inputGiB = buckets.gguf && !model.tieWordEmbeddings ? buckets.inputEmbeddingGB : 0;
      ramOffloadGB = offloadedTableGB + moeOffloadGB + inputGiB;
      gpuWeightsGB = Math.max(0, totalWeightsGB - ramOffloadGB);
      hotExpertCacheGB = Math.max(0, routedExpertsGB - moeOffloadGB);
      coldExpertsGB = moeOffloadGB;
      hotExpertFraction = 1 - cpuShare;
      expertCacheHitRate = hotExpertFraction;
      requiredHostRamGB = ramOffloadGB;
      ramResidentTableGB = offloadedTableGB;
      moeSpeedOpts = {
        mode: 'llamacpp_moe',
        cpuLayers: clampedMoeOffload,
        activeRoutedShare,
        expertCacheHitRate,
        hotExpertFraction,
        nonExpertBpw: buckets.nonExpertActiveBpw,
        usableVramGB: cap.usableGB,
        nvmeExpertSpillRatio: 0,
        streamedKvRatio: 0,
        nvmeTableMmap: false,
      };
    } else {
      offloadedTableGB =
        canHostRamOffloadTable && state.offloadTables && sparseTableGB > 0 ? sparseTableGB : 0;
      ssdOffloadedTableGB =
        !canHostRamOffloadTable && state.offloadTables && sparseTableGB > 0 ? sparseTableGB : 0;
      if (ssdOffloadedTableGB > 0) {
        nvmeTableGB = ssdOffloadedTableGB;
      }

      // Optional KV streaming on llama.cpp / Strata dense models: keep 32K resident KV in VRAM and stream cold KV from Host RAM
      if (
        canHostRamOffloadTable &&
        (state.runtime === 'llamacpp' || state.runtime === 'strata') &&
        state.kvStreaming &&
        state.contextLength > STRATA_KV_RESIDENT_TOKENS
      ) {
        const residentKvGB =
          cacheAt(STRATA_KV_RESIDENT_TOKENS).allocatedBytes / GIB;
        vramKvGB = Math.min(kvCacheGB, residentKvGB);
        ramStreamedKvGB = Math.max(0, kvCacheGB - vramKvGB);
      }

      // Exact per-layer offloading using ONLY transformer layer bytes (excludes sparse tables, embeds, lm_head, vision, MTP)
      // CPU execution on a SoC changes placement, never the physical weight footprint.
      const layerOffloadGB =
        gpu.isUnified || clampedOffload <= 0
          ? 0
          : clampedOffload >= model.layers
            ? transformerLayersGB + nonLayerGB
            : weightPerLayerGB * clampedOffload;
      ramOffloadGB = offloadedTableGB + layerOffloadGB + ramStreamedKvGB;
      gpuWeightsGB = Math.max(0, totalWeightsGB - offloadedTableGB - layerOffloadGB - ssdOffloadedTableGB);
      requiredHostRamGB = ramOffloadGB;
      ramResidentTableGB = offloadedTableGB;
    }

    const isSsdTableOffloadActive = ssdOffloadedTableGB > 0.05;
    const streamedKvRatioFallback =
      !moeSpeedOpts && kvCacheGB > 0 ? Math.min(0.98, ramStreamedKvGB / kvCacheGB) : 0;
    // Full-window estimate. Page fragmentation and alignment reserve memory
    // but are not additional tokens for attention to read.
    const decodeKvGB = cacheAt(state.contextLength, true).allocatedBytes / GIB;
    estimatedTokPerSec = round1(
      estimateDecodeTokPerSec(
        model,
        activeDecodeBpw,
        decodeKvGB,
        gpu,
        effectiveGpuCount,
        clampedOffload,
        false,
        state.batchSize,
        offloadedTableGB > 0,
        state.contextLength,
        state.clusterInterconnect,
        moeSpeedOpts,
        ramType,
        storageType,
        isSsdTableOffloadActive,
        state.runtime,
        streamedKvRatioFallback,
        buckets.nonExpertActiveBpw,
        state.kvPrecisionId,
        state.quantId,
      ),
    );

    if (model.isMoE) {
      denseComparisonTokPerSec = round1(
        estimateDecodeTokPerSec(
          model,
          effectiveBpw,
          decodeKvGB,
          gpu,
          effectiveGpuCount,
          clampedOffload,
          true,
          state.batchSize,
          offloadedTableGB > 0,
          state.contextLength,
          state.clusterInterconnect,
          undefined,
          ramType,
          storageType,
          isSsdTableOffloadActive,
          state.runtime,
          streamedKvRatioFallback,
        ),
      );
    }
  } else {
    const train = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      state.contextLength,
      state.batchSize,
      effectiveGpuCount,
      state.gradCheckpointing,
      state.flashAttnChunkedCe,
      Boolean(gpu.isUnified),
      Boolean(gpu.isCpuOnly),
      state.offloadTables,
      Boolean(gpu.isAppleSilicon),
    );
    const sparseParamsB = model.sparseTableParamsB ?? model.pleParamsB ?? 0;
    sparseTableGB = sparseParamsB > 0 ? (sparseParamsB * 1e9 * 2) / GIB : 0;
    effectiveQuantLabel = train.effectiveLabel;
    effectiveBpw = train.effectiveBpw;
    totalWeightsGB = train.baseWeightsGB + train.offloadedTableGB;
    transformerLayersGB = Math.max(0, totalWeightsGB - sparseTableGB);
    weightPerLayerGB = transformerLayersGB / Math.max(1, model.layers);
    offloadedTableGB = train.offloadedTableGB;
    ramOffloadGB = train.offloadedTableGB;
    unquantizedEmbedGB = train.unquantizedEmbedGB;
    gpuWeightsGB = train.baseWeightsGB;
    gradientsGB = train.gradientsGB;
    optimizerGB = train.optimizerGB;
    activationsGB = train.activationsGB;
    runtimeOverheadGB = train.runtimeOverheadGB;
    activationsAndRuntimeGB = train.activationsAndRuntimeGB;
    trainableParamsM = train.trainableParamsM;
  }

  const engine = getInferenceEngine(state.runtime);
  const formatError = state.mode !== 'inference'
    ? null
    : !engine.supportedVendors.includes(gpu.vendor) || (engine.requiresDiscreteGpu && gpu.isUnified)
      ? `${engine.shortLabel} has no supported configuration for this hardware.`
      : strataUnsupportedReason ?? precisionIssue(
          gpu, state.quantId, state.kvPrecisionId, model.nativeQuantId,
          engine.id === 'llamacpp' && clampedOffload >= model.layers,
        ) ?? formatIssue(
          engine, getLabQuantFormat(state.quantId), state.kvPrecisionId, model, gpu.vendor === 'nvidia' ? 'cuda' : gpu.vendor,
        );
  const hypothetical = state.mode === 'inference' && state.runtime === 'llamacpp' &&
    state.kvStreaming && !gpu.isUnified && !gpu.isCpuOnly;
  const placementError = state.mode === 'inference'
    ? placementIssue(engine, offloadedTableGB > 0 || ssdOffloadedTableGB > 0, state.offloadLayers > 0)
    : null;
  const rankError = isServingInference && !gpu.isUnified ? tensorIssue(model, effectiveGpuCount) : null;
  const cacheError = state.mode === 'inference' && state.runtime === 'llamacpp'
    ? llamaPlanIssue(model, state.kvPrecisionId) : null;
  const boardError = state.mode === 'inference' ? boardIssue(gpu) : null;
  const localLlamaSplit = state.mode === 'inference' && state.runtime === 'llamacpp' &&
    effectiveGpuCount > 1 && !gpu.isUnified && !gpu.isCpuOnly;
  const denseSplit = localLlamaSplit &&
    !sparseTableGB && !hypothetical && uniformAttention(model);
  const splitError = denseSplit
    ? llamaSplitIssue(model.layers - clampedOffload, effectiveGpuCount)
    : localLlamaSplit ? llamaBackendIssue(effectiveGpuCount) : null;
  const attentionError = state.mode === 'inference' && state.runtime === 'llamacpp' &&
    !gpu.isCpuOnly && clampedOffload < model.layers ? llamaCudaAttentionIssue(model, gpu) : null;
  const hostGiB = state.hostRamGB > 0 ? state.hostRamGB - (state.hostReserveGiB ?? 0) : null;
  const devices = () => Array.from({ length: effectiveGpuCount }, (_, slotIndex) => ({
    slotIndex, gpu, rawVramGB: gpu.vramGB, bandwidthGBs: gpu.bandwidthGBs,
    osReserveGB: effectiveGpuCount === 1 ? state.gpuReserveGiB ?? 0 : reserves?.[slotIndex] ?? 0,
  }));
  const parallelIssue = state.mode === 'inference' && state.runtime === 'llamacpp'
    ? llamaParallelIssue(state.contextLength, state.batchSize, model.maxContext) : null;
  const moeProfile = !parallelIssue && !splitError && !boardError && !formatError && !placementError && !attentionError
    ? calculatorMoeProfile(state, model, gpu) : null;
  const moePlan = moeProfile && state.contextLength <= moeProfile.ceiling &&
    Number.isInteger(effectiveGpuCount) && state.gpuId === gpu.id && (effectiveGpuCount === 1 || !state.gpuReserveGiB) &&
    state.hostRamGB >= 0 && (state.hostReserveGiB ?? 0) >= 0 && (state.hostReserveGiB ?? 0) <= state.hostRamGB &&
    (!reserves || reserves.length === effectiveGpuCount)
    ? planResidentMoe({
        model, quantId: state.quantId, precision: state.kvPrecisionId, engine,
        devices: devices(), contextLength: state.contextLength, batchSize: state.batchSize,
        hostGiB, repairLayerSplit: true,
      })
    : null;
  const moeIssue = !moeProfile || moePlan ? null : state.contextLength > moeProfile.ceiling
    ? `This MoE profile supports up to ${moeProfile.ceiling.toLocaleString('en-US')} tokens without context extension.`
    : 'Cannot check this fixed MoE split. Verify each GPU and the memory reserves.';
  const artifactError = parallelIssue ?? splitError ?? moeIssue ?? ggufIssue(model, state.runtime, state.quantId, state.batchSize, state.contextLength, state.mode === 'inference') ??
    (model.gguf && effectiveGpuCount > 1 && !denseSplit
      ? 'Use a supported discrete GPU split for this GGUF file.' : null) ?? cacheError ?? attentionError;
  const unsupportedReason = artifactError ?? boardError ?? formatError ?? placementError ?? rankError ?? (hypothetical ? HYPOTHETICAL_KV_SPLIT : null);
  if (unsupportedReason) {
    estimatedTokPerSec = null;
    denseComparisonTokPerSec = null;
  }
  // A Lab CPU link carries the OS reserve against that same RAM pool.
  // Ignore a stale host field when the selected CPU capacity has changed.
  const cpuCapacity = gpu.id === 'custom' && gpu.vramGB === state.hostRamGB &&
      state.hostReserveGiB !== undefined && hostGiB !== null ? hostGiB : gpu.vramGB * cap.ratio;
  const cpuLlama = state.mode === 'inference' && gpu.isCpuOnly && effectiveGpuCount === 1 &&
    state.runtime === 'llamacpp' && !unsupportedReason &&
    !ssdOffloadedTableGB && inferenceWeights
    ? planCpuLlama(model, inferenceWeights, state.kvPrecisionId, state.contextLength, cpuCapacity, undefined, state.batchSize)
    : null;
  const singleLlama = budget?.pool === 'discrete' && state.runtime === 'llamacpp' &&
    !unsupportedReason && !ssdOffloadedTableGB && inferenceWeights
    ? planSingleLlama({
        gpu,
        model, weights: inferenceWeights, budget, hostGiB, contextLength: state.contextLength, batchSize: state.batchSize,
        precision: state.kvPrecisionId, baseGiB: engine.vramRuntimeOverheadGB, hostLayers: clampedOffload,
      })
    : null;
  const devicePlan = moePlan ?? (state.mode === 'inference' && effectiveGpuCount > 1 && effectiveGpuCount <= 128 &&
    !gpu.isUnified && !gpu.isCpuOnly && !model.isMoE && (!ramOffloadGB || denseSplit) && !ssdOffloadedTableGB &&
    !unsupportedReason && inferenceWeights
    ? planDenseDevices({
        model, weights: inferenceWeights, engine, hostLayers: clampedOffload, repairLayerSplit: true,
        devices: devices(),
        contextLength: state.contextLength, batchSize: state.batchSize, precision: state.kvPrecisionId,
        prefixShare: effectivePrefixShare, utilization: state.gpuMemUtil, hostGiB,
      })
    : null);
  if (cpuLlama) {
    cap.usableGB = cpuLlama.host.usableBytes! / GIB;
    cap.ratio = cap.usableGB / gpu.vramGB;
    gpuWeightsGB = cpuLlama.host.weightsBytes / GIB;
    kvCacheGB = vramKvGB = cpuLlama.host.cacheBytes / GIB;
    runtimeOverheadGB = activationsAndRuntimeGB = cpuLlama.host.workspaceBytes / GIB;
    requiredHostRamGB = cpuLlama.host.requiredBytes / GIB;
    ramOffloadGB = 0;
  } else if (singleLlama) {
    const { allocations } = singleLlama.memory;
    gpuWeightsGB = allocations.weightsBytes / GIB;
    kvCacheGB = singleLlama.blockCacheBytes / GIB;
    vramKvGB = allocations.cacheBytes / GIB;
    runtimeOverheadGB = activationsAndRuntimeGB = allocations.workspaceBytes / GIB;
    requiredHostRamGB = ramOffloadGB = singleLlama.host.requiredBytes / GIB;
    if (!singleLlama.gpuLayers) estimatedTokPerSec = denseComparisonTokPerSec = null;
  } else if (devicePlan) {
    if (devicePlan.moe) {
      const { payloadBytes, outputBytes, storedExpertBytes } = devicePlan.moe;
      totalWeightsGB = payloadBytes / GIB;
      nonLayerGB = (devicePlan.hostWeightsBytes + outputBytes) / GIB;
      transformerLayersGB = totalWeightsGB - nonLayerGB;
      weightPerLayerGB = transformerLayersGB / model.layers;
      hotExpertCacheGB = routedExpertsGB = storedExpertBytes / GIB;
      routedExpertPerLayerGB = routedExpertsGB / model.layers;
      nonExpertWeightsGB = totalWeightsGB - routedExpertsGB;
    }
    cap.usableGB = devicePlan.usableBytes / GIB;
    gpuWeightsGB = devicePlan.weightsBytes / GIB;
    kvCacheGB = devicePlan.blockCacheBytes / GIB;
    vramKvGB = devicePlan.cacheBytes / GIB;
    if (devicePlan.hostLayers === model.layers) estimatedTokPerSec = denseComparisonTokPerSec = null;
    runtimeOverheadGB = activationsAndRuntimeGB = devicePlan.workspaceBytes / GIB;
    requiredHostRamGB = ramOffloadGB = (devicePlan.host?.requiredBytes ?? 0) / GIB;
  }
  const residentMemory = singleLlama ? singleLlama.memory :
    budget &&
    (!model.isMoE || gpu.isUnified) &&
    !ramOffloadGB &&
    !ssdOffloadedTableGB &&
    !ramStreamedKvGB &&
    !unsupportedReason
      ? residentMemoryFromGiB(budget, gpuWeightsGB, vramKvGB, runtimeOverheadGB)
      : null;
  if (residentMemory) cap.usableGB = residentMemory.budget.usableBytes / GIB;
  const effectiveKvForVramGB = state.mode === 'inference' ? vramKvGB : kvCacheGB;
  const totalVramGB = residentMemory
    ? residentMemory.requiredBytes / GIB
    : budget && !model.isMoE && ramOffloadGB > 0
      ? (Math.round(gpuWeightsGB * GIB) + Math.round(effectiveKvForVramGB * GIB) + Math.round(runtimeOverheadGB * GIB)) / GIB
      : gpuWeightsGB + effectiveKvForVramGB + gradientsGB + optimizerGB + activationsAndRuntimeGB;
  const utilizationPct = (devicePlan?.maxUtilization ?? (totalVramGB / cap.usableGB)) * 100;
  const marginGB = devicePlan ? devicePlan.marginBytes / GIB : cap.usableGB - totalVramGB;
  const overflowGB = Math.max(0, -marginGB);
  const headroomGB = Math.max(0, marginGB);

  const fixedSplit = budget && !gpu.isUnified && !model.isMoE && !offloadedTableGB &&
    !formatError && (clampedOffload > 0 || hypothetical);
  const hostMemory = cpuLlama ? cpuLlama.host : singleLlama ? singleLlama.host : devicePlan ? devicePlan.host : (fixedSplit || isMoeExpertOffloadActive)
    ? evaluateHostMemory(
        hostGiB,
        ramOffloadGB - ramStreamedKvGB,
        ramStreamedKvGB,
      )
    : null;
  const deviceStatus: FitStatus =
    devicePlan?.status ?? residentMemory?.status ??
    ((fixedSplit || isMoeExpertOffloadActive ? overflowGB > 0 : overflowGB > 0.01)
      ? 'oom'
      : isMoeStreamingActive
        ? hotExpertFraction < 0.08 ||
          nvmeExpertSpillGB > 0.1 ||
          cap.usableGB - (nonExpertWeightsGB + vramKvGB + runtimeOverheadGB) < 1.5
          ? 'tight'
          : 'fit'
        : utilizationPct >= 86
          ? 'tight'
          : 'fit');

  const status: FitStatus =
    hostMemory?.status === 'oom' ? 'oom'
    : hostMemory?.status === 'tight' && deviceStatus === 'fit' ? 'tight'
    : deviceStatus;
  if ((concurrent || devicePlan?.moe || isMoeExpertOffloadActive) && status === 'oom') estimatedTokPerSec = denseComparisonTokPerSec = null;
  const isActiveKvStream =
    state.mode === 'inference' &&
    !gpu.isCpuOnly &&
    !gpu.isUnified &&
    (state.runtime === 'strata' || state.runtime === 'llamacpp') &&
    state.kvStreaming &&
    status !== 'oom';
  // Protect a sensible minimum hot-expert cache floor + VRAM reserve when solving MAX CONTEXT
  // so long context never cannibalizes 100% of GPU hot experts when KV streaming is OFF.
  minExpertCacheFloorGB =
    state.mode === 'inference' &&
    isMoeStreamingActive &&
    !isActiveKvStream &&
    status !== 'oom'
      ? Math.min(routedExpertsGB * 0.15, 1.5, hotExpertCacheGB)
      : 0;
  const fixedBaseForMaxCtx =
    state.mode === 'inference' && isMoeStreamingMode
      ? isMoeStreamingActive && !isActiveKvStream && status !== 'oom'
        ? nonExpertWeightsGB + runtimeOverheadGB + vramReserveGB + minExpertCacheFloorGB
        : nonExpertWeightsGB + runtimeOverheadGB
      : gpuWeightsGB + runtimeOverheadGB;
  const maxVramContextTokens = boardError || artifactError ? 0 : cpuLlama ? cpuLlama.maxContext : singleLlama ? singleLlama.maxContext : devicePlan ? devicePlan.maxContext : hostMemory && (budget || isMoeExpertOffloadActive)
    ? splitContextLimit({
        ceiling: Math.max(1048576, model.maxContext),
        deviceBytes: budget?.usableBytes ?? Math.floor(cap.usableGB * GIB),
        deviceWeightsGiB: gpuWeightsGB,
        host: hostMemory,
        residentTokens: state.kvStreaming && !isMoeExpertOffloadActive ? STRATA_KV_RESIDENT_TOKENS : Math.max(1048576, model.maxContext),
        cacheGiBAt: (ctx) => cacheAt(ctx).allocatedBytes / GIB,
        workspaceGiBAt: (ctx) => {
          if (isMoeExpertOffloadActive && gpu.vendor === 'nvidia' && effectiveGpuCount === 1 && state.batchSize === 1) {
            const memory = staticExpertMemory(model, ctx, engine.vramRuntimeOverheadGB);
            if (memory) return memory.workspaceGiB;
          }
          return estimateInferenceRuntimeGB(model, ctx, state.batchSize, effectiveGpuCount, state.runtime, false);
        },
      })
    : isActiveKvStream
    ? 1048576
    : residentMemory
      ? residentContextLimit(
          residentMemory,
          Math.max(1048576, model.maxContext),
          (ctx) =>
            cacheAt(ctx).allocatedBytes / GIB,
          (ctx) => estimateInferenceRuntimeGB(model, ctx, state.batchSize, 1, state.runtime, Boolean(gpu.isUnified)),
        )
      : solveMaxContextForCapacity(
          state,
          model,
          gpu,
          cap.usableGB,
          fixedBaseForMaxCtx,
          effectiveGpuCount,
          effectivePrefixShare,
          kvOverheadMultiplier,
        );
  const isContextArchCapped = maxVramContextTokens > model.maxContext;
  const maxSafeContextTokens = Math.min(maxVramContextTokens, model.maxContext);

  // True marginal KV growth per 1K tokens (separates O(1) fixed recurrent SSM state from linear KV slope!)
  const fixedSsmStateGB =
    state.mode === 'inference'
      ? computeFixedSsmStateGB(model, state.batchSize)
      : 0;
  const kvPer1kTokensGB = cpuLlama || singleLlama || devicePlan?.kind === 'layer'
    ? llamaCacheLayout(model, state.kvPrecisionId).tokenPerLayer * model.layers * state.batchSize * 1024 / GIB
    : state.mode === 'inference'
      ? Math.max(
          0,
          cacheAt((devicePlan?.allocatedTokensPerSequence ?? state.contextLength) + 1024).allocatedBytes / GIB -
            kvCacheGB,
        )
      : 0;

  const nativeQuantId = getModelNativeQuantId(model);
  const upcastWarning =
    state.mode === 'inference' ? computeUpcastWarning(model, state.quantId) : null;
  const hardwarePrecisionWarning =
    state.mode === 'inference' && !(state.runtime === 'llamacpp' && (model.gguf || state.quantId === 'mxfp4'))
      ? computeHardwarePrecisionWarning(gpu, state.quantId) : null;

  const cpuFriendlyHint = skipFixes || model.gguf
    ? null
    : computeCpuFriendlyHint(state, model, gpu, effectiveBpw, kvCacheGB);

  const smartFixes = skipFixes || boardError || artifactError
    ? []
    : buildSmartFixes(
        state,
        model,
        gpu,
        {
          totalWeightsGB,
          gpuWeightsGB,
          sparseTableGB,
          routedExpertsGB,
          routedExpertPerLayerGB,
          weightPerLayerGB,
          kvCacheGB,
          activationsGB,
          activationsAndRuntimeGB,
          totalVramGB,
          usableGpuCapacityGB: cap.usableGB,
          overflowGB,
          minimumHostLayers: singleLlama?.minimumHostLayers,
          fixedLayerPlan: devicePlan?.kind === 'layer' && !devicePlan.moe,
          fixedMoePlan: Boolean(devicePlan?.moe),
          host: hostMemory,
          maxVramContextTokens,
        },
        cpuFriendlyHint,
      );

  const pcieZero3Warning =
    state.mode !== 'inference' &&
    effectiveGpuCount > 1 &&
    state.sharding === 'zero3' &&
    gpu.category === 'Consumer GPU';

  const gpuLabel = isSingleNodeCpuOnly(gpu)
    ? gpu.shortName
    : `${effectiveGpuCount}x ${gpu.shortName}`;
  const capLabel = gpu.isCpuOnly
    ? `${round2(cap.usableGB)} GiB usable of ${cap.rawGB} GiB system RAM`
    : gpu.isUnified
      ? `${round2(cap.usableGB)} GiB usable of ${cap.rawGB} GiB unified`
      : `${round2(cap.usableGB)} GiB`;

  const roundedTotalVramGB = round2(totalVramGB);
  const roundedRuntimeGB = round2(runtimeOverheadGB);
  const roundedOverflowGB = round2(overflowGB);
  const roundedRamOffloadGB = round2(ramOffloadGB);
  const roundedOffloadedTableGB = round2(offloadedTableGB);
  const roundedSsdOffloadedTableGB = round2(ssdOffloadedTableGB);
  const displaySsdOffloadedTableGB = round1(roundedSsdOffloadedTableGB);
  const isSsdTableActive = ssdOffloadedTableGB > 0.05;
  const showRamTypeSelector =
    state.mode === 'inference' &&
    (isConsumerCpuPreset(gpu) ||
      (!gpu.isCpuOnly &&
        !gpu.isUnified &&
        (clampedOffload > 0 ||
          clampedMoeOffload > 0 ||
          isMoeStreamingActive ||
          ramStreamedKvGB > 0.05)));
  const showStorageTierSelector =
    state.mode === 'inference' &&
    (isSsdTableActive ||
      nvmeExpertSpillGB > 0.1 ||
      (isMoeStreamingMode && nvmeTableGB > 0.1));
  const effectiveHostRamBwGBs = isConsumerCpuPreset(gpu)
    ? displayGpu.bandwidthGBs
    : Math.round(CPU_DDR_BANDWIDTH_GBS * ramSpec.bwScale);

  // Preserve two decimals for the resident ledger, including when the workload exceeds its budget.
  const displayOverflowGB = devicePlan || residentMemory || hostMemory
    ? round2(overflowGB)
    : status === 'oom' ? round1(Math.max(0.1, Math.ceil(overflowGB * 10 - 1e-9) / 10)) : 0;
  const displayTotalVramGB = devicePlan || residentMemory || hostMemory
    ? roundedTotalVramGB
    : status === 'oom'
      ? round1(Math.max(round1(roundedTotalVramGB), cap.usableGB + displayOverflowGB))
      : round1(roundedTotalVramGB);
  const displayRamOffloadGB = model.gguf ? roundedRamOffloadGB : round1(roundedRamOffloadGB);
  const displayOffloadedTableGB = round1(roundedOffloadedTableGB);
  const fixedHostLayers = singleLlama?.hostLayers ?? devicePlan?.hostLayers;
  const displayOffloadedLayersGB = fixedHostLayers !== undefined && (singleLlama || devicePlan?.host)
    ? round2(model.gguf
        ? model.gguf.blockOffsets[fixedHostLayers] / GIB
        : fixedHostLayers * weightPerLayerGB)
    : offloadedTableGB > 0
      ? round1(Math.max(0, displayRamOffloadGB - displayOffloadedTableGB))
      : displayRamOffloadGB;
  const displayHotExpertCacheGB = round1(hotExpertCacheGB);
  const displayPinnedBackboneGB = round1(nonExpertWeightsGB);
  const displayOffloadedMoeGB = isMoeExpertOffloadActive
    ? round1(coldExpertsGB)
    : 0;

  const batchedTokPerSec =
    state.mode === 'inference' && state.batchSize > 1 && estimatedTokPerSec !== null
      ? round1(estimatedTokPerSec * state.batchSize)
      : null;

  let verdict = '';
  if (status === 'oom') {
    const shortfall = displayOverflowGB || '<0.01';
    verdict = `Exceeds ${gpuLabel} by ${shortfall} GiB (${displayTotalVramGB} GiB needed vs ${capLabel}). Pick a Make It Fit option below.`;
  } else if (state.mode === 'inference') {
    const comfort = devicePlan?.moe && hostMemory?.status === 'unknown'
      ? 'GPU memory fits'
      : status === 'tight' ? 'Fits tightly' : 'Fits comfortably';
    const isKvStreamNvmeBound =
      (state.runtime === 'strata' || state.runtime === 'llamacpp') &&
      state.kvStreaming &&
      nvmeExpertSpillGB > 0.1;
    const diskBoundTag = storageType === 'sata' ? 'SATA-bound' : 'NVMe-bound';
    const ctxNote =
      maxSafeContextTokens >= 1048576
        ? isKvStreamNvmeBound
          ? `1M+ max context (${diskBoundTag})`
          : '1M+ max context'
        : isContextArchCapped
          ? isKvStreamNvmeBound
            ? `model native cap ${formatContextLabel(maxSafeContextTokens)} (streamed ~${formatContextLabel(maxVramContextTokens)}, ${diskBoundTag})`
            : isActiveKvStream
              ? `model native cap ${formatContextLabel(maxSafeContextTokens)} (RAM-streamed KV ~${formatContextLabel(maxVramContextTokens)})`
              : `model native cap ${formatContextLabel(maxSafeContextTokens)} (memory allows ~${formatContextLabel(maxVramContextTokens)})`
          : isKvStreamNvmeBound
            ? `room for ~${formatContextLabel(maxSafeContextTokens)} max context (${diskBoundTag})`
            : `room for ~${formatContextLabel(maxSafeContextTokens)} max context`;
    const speedNote =
      estimatedTokPerSec !== null
        ? batchedTokPerSec !== null
          ? ` at ~${estimatedTokPerSec} tok/s/stream (~${batchedTokPerSec} tok/s total across batch ${state.batchSize})`
          : ` at ~${estimatedTokPerSec} tok/s`
        : '';
    const streamEngineLabel =
      moeStreamingEngine === 'llamacpp_lru' ? 'llama.cpp ClassLRU MoE cache' : 'Strata MoE streaming';
    const ramTierSuffix = ramType !== 'ddr5' ? ` ${ramSpec.shortLabel}` : '';
    const ramPoolLabel =
      moeStreamingEngine === 'llamacpp_lru'
        ? `Host${ramTierSuffix} RAM mmap`
        : `pinned Host${ramTierSuffix} RAM`;
    const spillTag =
      nvmeExpertSpillGB > 0.1
        ? storageType === 'sata'
          ? ` · ${round1(nvmeExpertSpillGB)} GB SATA SPILL (Severe Bottleneck, <3 tok/s)`
          : ` · ${round1(nvmeExpertSpillGB)} GB ${storageSpec.shortLabel} spill`
        : '';
    const cpuLayers = `${clampedOffload} CPU layer${clampedOffload === 1 ? '' : 's'}`;
    const offloadNote = isDistributedCpuCluster
      ? ` (distributed across ${effectiveGpuCount} CPU nodes via ${resolvedInterconnect?.shortLabel ?? '10G USB3 / Ethernet'}${isSsdTableActive ? ` · ${displaySsdOffloadedTableGB} GB table on ${storageSpec.shortLabel}` : ''})`
      : gpu.isCpuOnly
        ? isSsdTableActive
          ? ` (pure CPU + ${ramType !== 'ddr5' ? `${ramSpec.shortLabel} ` : ''}system RAM · ${displaySsdOffloadedTableGB} GB sparse table streamed from ${storageSpec.shortLabel} O(1) lazy)`
          : ramType !== 'ddr5' && isConsumerCpuPreset(gpu)
            ? ` (pure CPU + ${ramSpec.shortLabel} system RAM, no GPU required)`
            : ' (pure CPU + system RAM, no GPU required)'
        : isSsdTableActive
          ? ` (${displaySsdOffloadedTableGB} GB sparse table streamed from ${storageSpec.shortLabel} O(1) lazy)`
          : isMoeStreamingActive
            ? ` (${streamEngineLabel}: ${displayHotExpertCacheGB} GB VRAM hot cache · ~${Math.round(expertCacheHitRate * 100)}% est. hit · ~${round1(requiredHostRamGB)} GB ${ramPoolLabel}${offloadedTableGB > 0 ? ` + ${displayOffloadedTableGB} GB lookup table RAM/${storageSpec.shortLabel}` : ''}${spillTag})`
            : isMoeExpertOffloadActive
              ? ` (${clampedMoeOffload}/${model.layers} MoE expert layers in ${displayRamOffloadGB} GB Host${ramTierSuffix} RAM; attention & KV stay on GPU)`
              : offloadedTableGB > 0 && clampedOffload > 0
                ? ` (${displayOffloadedTableGB} GB sparse table + ${clampedOffload} layers in ${displayRamOffloadGB} GB host${ramTierSuffix} RAM)`
                : offloadedTableGB > 0
                  ? ` (${displayOffloadedTableGB} GB sparse table in host RAM)`
                  : clampedOffload > 0
                    ? gpu.isUnified
                      ? ` (${cpuLayers} in shared memory)`
                      : ` (${cpuLayers}, ${displayRamOffloadGB} GiB total host${ramTierSuffix} RAM)`
                    : '';
    const leadWord = isMoeStreamingActive
      ? status === 'tight'
        ? 'Streams tightly'
        : 'Streams smoothly'
      : comfort;
    verdict = `${leadWord} on ${gpuLabel} (${displayTotalVramGB} / ${capLabel}) with ${ctxNote}${speedNote}${offloadNote}.`;
  } else {
    const modeLabel =
      state.mode === 'full_ft'
        ? 'Full Fine-Tuning'
        : state.mode === 'qlora'
          ? `QLoRA (r=${state.loraRank})`
          : `LoRA (r=${state.loraRank})`;
    const comfort = status === 'tight' ? 'fits tightly' : 'fits comfortably';
    const trainableStr =
      trainableParamsM >= 1000
        ? `${round2(trainableParamsM / 1000)}B`
        : `${round2(trainableParamsM)}M`;
    const cpuTrainNote = gpu.isCpuOnly ? ' Note: CPU training is 20x to 50x slower than GPU training.' : '';
    const runtimeLabel = gpu.isAppleSilicon
      ? 'Metal/unified runtime'
      : gpu.isCpuOnly
        ? 'CPU/runtime'
        : gpu.isUnified && gpu.id !== 'dgx-spark-128'
          ? 'unified runtime'
          : 'CUDA/runtime';
    verdict = `${modeLabel} ${comfort} on ${gpuLabel} (${displayTotalVramGB} / ${capLabel}), training ${trainableStr} params (incl. ${round1(roundedRuntimeGB)} GB ${runtimeLabel}).${cpuTrainNote}`;
  }

  if (devicePlan && devicePlan.hostLayers !== model.layers) {
    const index = devicePlan.limitingSlot;
    const memory = devicePlan.devices[index].memory;
    const need = round2(memory.requiredBytes / GIB);
    const available = round2(memory.budget.usableBytes / GIB);
    if (devicePlan.marginBytes < 0) {
      verdict = `GPU ${index + 1} is ${displayOverflowGB || '<0.01'} GiB short on this split (${need} GiB needed vs ${available} GiB usable). Reduce context or use a smaller quantization.`;
    } else {
      verdict += ` GPU ${index + 1} limits this split (${need} of ${available} GiB).`;
    }
  }
  if (fixedHostLayers === model.layers) {
    verdict = `All layers run on the CPU. The estimate requires ${round2(requiredHostRamGB)} GiB of host RAM.`;
  } else if (devicePlan?.hostLayers) {
    verdict += ` Host weights, cache and buffers need ${round2(requiredHostRamGB)} GiB of host RAM.`;
  } else if (devicePlan?.host || (singleLlama && !singleLlama.hostLayers)) {
    verdict += ` The input embedding and buffers need ${round2(requiredHostRamGB)} GiB of host RAM.`;
  }
  if (hostMemory?.status === 'oom') {
    const short = round2(Math.abs(hostMemory.marginBytes!) / GIB) || '<0.01';
    verdict = `Host RAM is ${short} GiB short. The host allocations need ${round2(hostMemory.requiredBytes / GIB)} GiB.`;
    if (singleLlama || devicePlan?.host) {
      verdict += maxSafeContextTokens >= 256
        ? ` This split supports up to ${maxSafeContextTokens} tokens.`
        : ' This split needs more host memory or a smaller model.';
    }
  } else if (hostMemory?.status === 'unknown' && hostMemory.requiredBytes > 0) {
    verdict += ' Host RAM capacity is unknown. Only the GPU budget has been checked.';
  }

  if (devicePlan?.moe)
    verdict += ' This estimate assumes a matching local GGUF file and all routed experts in GPU memory. Actual peak GPU memory can differ.';
  if (artifactError) verdict = artifactError;
  else if (model.gguf && unsupportedReason) verdict = unsupportedReason;
  else if (boardError) verdict = boardError;
  const runCmd = unsupportedReason ? unavailableCommand(unsupportedReason)
    : model.sourceKind && !model.gguf ? unavailableCommand('Import a specific weight file for a launch command.')
    : concurrent && status === 'oom' ? serverMemoryFailure
    : (devicePlan?.moe || isMoeExpertOffloadActive) && status === 'oom' ? moeMemoryFailure
    : buildRunCommand(
    state,
    model,
    displayGpu,
    clampedOffload,
    clampedMoeOffload,
    offloadedTableGB,
    ssdOffloadedTableGB,
    isMoeStreamingMode
      ? {
          status,
          moeStreamingEngine,
          isMoeStreamingMode,
          isMoeStreamingActive,
          hotExpertCacheGB,
          expertCacheHitRate,
          requiredHostRamGB,
          nvmeTableGB,
          nvmeExpertSpillGB,
          ramStreamedKvGB,
          nonExpertWeightsGB,
          pinnedFloorGB: nonExpertWeightsGB + vramKvGB + runtimeOverheadGB,
          usableVramGB: cap.usableGB,
          reserveGB: vramReserveGB,
          llamaMoeCacheMib,
          llamaMoeCacheCpuShare,
        }
      : undefined,
    devicePlan,
    singleLlama,
    cpuLlama,
  );
  const cloudCostPerHr = gpu.cloudUsdPerHr ? round2(gpu.cloudUsdPerHr * effectiveGpuCount) : null;
  const sparseTableOffloadUnsupportedOnUnified = Boolean(gpu.isUnified) && sparseTableGB > 0;

  return {
    resolvedModel: model,
    unsupportedReason,
    resolvedGpu: displayGpu,
    nativeQuantId,
    effectiveQuantLabel,
    upcastWarning,
    hardwarePrecisionWarning,
    effectiveBpw,
    activeDecodeBpw,
    totalWeightsGB: round2(totalWeightsGB),
    unquantizedEmbedGB: round2(unquantizedEmbedGB),
    gpuWeightsGB: round2(gpuWeightsGB),
    ramOffloadGB: roundedRamOffloadGB,
    offloadedTableGB: roundedOffloadedTableGB,
    ssdOffloadedTableGB: roundedSsdOffloadedTableGB,
    displaySsdOffloadedTableGB,
    isSsdTableActive,
    ramType,
    storageType,
    showRamTypeSelector,
    showStorageTierSelector,
    effectiveHostRamBwGBs,
    sparseTableGB: round2(sparseTableGB),
    transformerLayersGB: round2(transformerLayersGB),
    nonLayerGB: round2(nonLayerGB),
    routedExpertsGB: round2(routedExpertsGB),
    nonExpertWeightsGB: round2(nonExpertWeightsGB),
    routedExpertPerLayerGB: round3(routedExpertPerLayerGB),
    activeRoutedShare: round3(activeRoutedShare),
    isMoeStreamingMode,
    isMoeStreamingActive,
    moeStreamingEngine,
    llamaMoeCacheMib,
    llamaMoeCacheCpuShare,
    vramReserveGB: round2(vramReserveGB),
    minExpertCacheFloorGB: round2(minExpertCacheFloorGB),
    isMoeExpertOffloadActive,
    moeOffloadLayersUsed: clampedMoeOffload,
    hotExpertCacheGB: round2(hotExpertCacheGB),
    coldExpertsGB: round2(coldExpertsGB),
    hotExpertFraction: round3(hotExpertFraction),
    expertCacheHitRate: round3(expertCacheHitRate),
    vramKvGB:
      vramKvGB > 0 && vramKvGB < 0.1
        ? Math.round(vramKvGB * 10000) / 10000
        : round2(vramKvGB),
    ramStreamedKvGB: round2(ramStreamedKvGB),
    requiredHostRamGB: round2(requiredHostRamGB),
    ramResidentTableGB: round2(ramResidentTableGB),
    nvmeTableGB: round2(nvmeTableGB),
    nvmeExpertSpillGB: round2(nvmeExpertSpillGB),
    strataUnsupportedReason,
    strataRamWarning,
    displayHotExpertCacheGB,
    displayPinnedBackboneGB,
    displayOffloadedMoeGB,
    sparseTableOffloadUnsupportedOnUnified,
    kvCacheGB:
      kvCacheGB > 0 && kvCacheGB < 0.1
        ? Math.round(kvCacheGB * 10000) / 10000
        : round2(kvCacheGB),
    gradientsGB: round2(gradientsGB),
    optimizerGB: round2(optimizerGB),
    activationsGB: round2(activationsGB),
    runtimeOverheadGB: roundedRuntimeGB,
    activationsAndRuntimeGB: round2(activationsAndRuntimeGB),
    trainableParamsM: round2(trainableParamsM),
    devicePlan,
    singleLlama,
    cpuLlama,
    residentMemory,
    hostMemory,
    totalVramGB: roundedTotalVramGB,
    displayTotalVramGB,
    rawGpuCapacityGB: cap.rawGB,
    usableGpuCapacityGB: round2(cap.usableGB),
    gpuCapacityGB: cap.usableGB,
    utilizationPct: round1(utilizationPct),
    overflowGB: roundedOverflowGB,
    displayOverflowGB,
    displayRamOffloadGB,
    displayOffloadedTableGB,
    displayOffloadedLayersGB,
    headroomGB: round2(headroomGB),
    status,
    isUnifiedSystem: Boolean(gpu.isUnified),
    isCpuOnlySystem: Boolean(gpu.isCpuOnly),
    isDistributedCpuCluster,
    unifiedUsableRatio: gpu.isUnified && budget ? cap.usableGB / gpu.vramGB : cap.ratio,
    appleMultiChipNote: Boolean(gpu.isAppleSilicon) && effectiveGpuCount > 1,
    resolvedInterconnect,
    pcieZero3Warning,
    tpKvReplicationFactor: round2(tpKvReplicationFactor),
    estimatedTokPerSec,
    batchedTokPerSec,
    denseComparisonTokPerSec,
    moeOverheadNote: model.isMoE && state.mode === 'inference',
    maxSafeContextTokens,
    maxVramContextTokens,
    isContextArchCapped,
    kvPer1kTokensGB:
      kvPer1kTokensGB > 0 && kvPer1kTokensGB < 0.001
        ? Math.round(kvPer1kTokensGB * 100000) / 100000
        : round3(kvPer1kTokensGB),
    fixedSsmStateGB:
      fixedSsmStateGB > 0 && fixedSsmStateGB < 0.01
        ? Math.round(fixedSsmStateGB * 10000) / 10000
        : round2(fixedSsmStateGB),
    swaSavedPct,
    hybridSavedPct,
    weightPerLayerGB: round3(weightPerLayerGB),
    cloudCostPerHr,
    cpuFriendlyHint,
    smartFixes,
    verdict: formatError ?? (hypothetical ? HYPOTHETICAL_KV_SPLIT + ' ' + verdict : verdict),
    runCommandLabel: runCmd.label,
    runCommand: runCmd.command,
  };
}

export function calculateVramBreakdown(state: CalculatorState): VramBreakdown {
  return calculateVramBreakdownInternal(state, false);
}

interface PreloadSetup {
  readonly gpuId: string;
  readonly hostRamGB: number;
  readonly usableHostGiB: number | null;
  readonly hostLayers: number | 'auto';
  readonly contextLength: number;
  readonly quantId: LabQuantId;
  readonly kvPrecisionId: KvPrecisionId;
}

function preloadGpu(gpuId: string, quantId: LabQuantId) {
  const gpu = getGpuPreset(gpuId);
  // Catalog lookup can fall back to a different card for UI defaults.
  return gpu.id === gpuId && gpu.id !== 'custom' && gpu.vendor === 'nvidia' &&
    !gpu.isUnified && !gpu.isCpuOnly && !boardIssue(gpu) &&
    (quantId !== 'nvfp4' || gpu.supportsNvfp4) &&
    getInferenceEngine('llamacpp').supportedVendors.includes(gpu.vendor) ? gpu : null;
}

function validPreloadModel(model: ModelPreset, setup: Omit<PreloadSetup, 'gpuId'>) {
  const { hostLayers, contextLength, quantId, kvPrecisionId } = setup;
  const engine = getInferenceEngine('llamacpp');
  const format = getLabQuantFormat(quantId);
  return !(format.id !== quantId || getKvPrecision(kvPrecisionId).id !== kvPrecisionId ||
      formatIssue(engine, format, kvPrecisionId, model, 'cuda') ||
      !Number.isSafeInteger(model.maxContext) || !Number.isSafeInteger(contextLength) ||
      contextLength < 256 || contextLength > Math.min(2_097_152, model.maxContext) ||
      (hostLayers !== 'auto' && (!Number.isInteger(hostLayers) || hostLayers < 0 || hostLayers > model.layers)) ||
      ggufIssue(model, engine.id, quantId, 1, contextLength) || !uniformAttention(model) ||
      !['gqa', 'mha', 'mqa'].includes(model.attentionType) ||
      (model.gguf && !validGgufLayerTotals(model.gguf, model.layers)) ||
      llamaPlanIssue(model, kvPrecisionId));
}

/** Common capacity-only path. An ephemeral reading must not propagate into
 * saved settings, hardware comparisons, suggested fixes or launch commands. */
export function planPreloadCapacity(model: ModelPreset, setup: PreloadSetup, request: PreloadRequest) {
  const { gpuId, hostRamGB, usableHostGiB, hostLayers, contextLength, quantId, kvPrecisionId } = setup;
  const gpu = preloadGpu(gpuId, quantId);
  const engine = getInferenceEngine('llamacpp');
  if (!gpu || !validPreloadModel(model, setup)) {
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  }
  const resolved = resolvePreloadMemory(
    { gpuId, vramGiB: gpu.vramGB, hostGiB: hostRamGB, usableHostGiB }, request,
  );
  if (resolved.status !== 'resolved') return resolved;
  const plan = planSingleLlama({
    gpu, model, weights: computeInferenceWeightBuckets(model, quantId),
    budget: resolved.budget, hostGiB: resolved.usableHostBytes / GIB,
    contextLength, precision: kvPrecisionId, baseGiB: engine.vramRuntimeOverheadGB, hostLayers,
  });
  if (!plan || (plan.gpuLayers && llamaCudaAttentionIssue(model, gpu))) {
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  }
  return {
    status: 'planned', evidence: resolved.evidence, plan,
    maxSafeContextTokens: Math.min(model.maxContext, plan.maxContext),
  } as const;
}

/** Fixed uses the Calculator slider. Auto solves the split at the supplied context. */
export function calculatePreloadCapacity(
  state: CalculatorState, request: PreloadRequest, placement: 'fixed' | 'auto' = 'fixed',
) {
  const model = resolveModel(state.modelId, state.customModel);
  if (state.mode !== 'inference' || state.runtime !== 'llamacpp' || state.batchSize !== 1 ||
      state.gpuCount !== 1 || state.kvStreaming || model.id !== state.modelId ||
      (placement !== 'fixed' && placement !== 'auto')) {
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  }
  return planPreloadCapacity(model, {
    gpuId: state.gpuId, hostRamGB: state.hostRamGB,
    usableHostGiB: state.hostRamGB > 0 ? state.hostRamGB - (state.hostReserveGiB ?? 0) : null,
    hostLayers: placement === 'auto' ? 'auto' : state.offloadLayers,
    contextLength: state.contextLength, quantId: state.quantId, kvPrecisionId: state.kvPrecisionId,
  }, request);
}

type SplitSetup = Omit<PreloadSetup, 'gpuId' | 'hostLayers'> & {
  readonly slots: readonly { readonly gpuId: string; readonly bandwidthGBs?: number; readonly osReserveGB?: number }[];
};

function splitDevices(slots: SplitSetup['slots'], nominal: boolean, quantId: LabQuantId) {
  const devices = [];
  for (const slot of slots) {
    const gpu = slot && preloadGpu(slot.gpuId, quantId);
    if (!gpu) return null;
    const bandwidthGBs = slot.bandwidthGBs ?? gpu.bandwidthGBs;
    const osReserveGB = nominal ? (slot.osReserveGB ?? 0) : 0;
    if (!Number.isFinite(bandwidthGBs) || bandwidthGBs <= 0 ||
        !Number.isFinite(osReserveGB) || osReserveGB < 0 || osReserveGB > gpu.vramGB - 0.5) return null;
    devices.push({ slotIndex: devices.length, gpu, rawVramGB: gpu.vramGB, osReserveGB, bandwidthGBs });
  }
  return devices;
}

/** Nominal subset search uses the same catalog, geometry and budget checks
 * as ordered placement. Slot ordinals refer to the original, unmasked rig. */
export function planGpuSubset(
  model: ModelPreset, setup: Omit<SplitSetup, 'contextLength'>, allowCpu: boolean,
  forceAll: boolean, contextLength?: number,
) {
  const { slots, hostRamGB, usableHostGiB, quantId, kvPrecisionId } = setup;
  const unsupported = { status: 'unavailable', reason: 'unsupported-profile' } as const;
  if (slots.length < 2 || llamaBackendIssue(slots.length) ||
      model.layers > 256 || model.hiddenDim < 512 ||
      !Number.isSafeInteger(model.layers) || model.layers < 1 ||
      !Number.isFinite(hostRamGB) || hostRamGB <= 0 || usableHostGiB === null ||
      usableHostGiB < 0 || usableHostGiB > hostRamGB || !Number.isSafeInteger(Math.floor(usableHostGiB * GIB)) ||
      !validPreloadModel(model, { ...setup, hostLayers: 0, contextLength: contextLength ?? 256 }))
    return unsupported;
  const devices = splitDevices(slots, true, quantId);
  if (!devices) return unsupported;
  const ceilingTokens = Math.min(2_097_152, model.maxContext);
  const result = searchLlamaGpuGroups({
    model, devices, engine: getInferenceEngine('llamacpp'), precision: kvPrecisionId,
    hostGiB: usableHostGiB, weights: computeInferenceWeightBuckets(model, quantId), forceAll, allowCpu,
  }, ceilingTokens, contextLength);
  return result ? { ...result, ceilingTokens } : unsupported;
}

/** A separate optimization over every selected device. The current prompt
 * length and any prior command's boundaries are not constraints on this query. */
export function planSplitLimit(
  model: ModelPreset, setup: Omit<SplitSetup, 'contextLength'>, hostLayers: number | 'auto',
  request?: PreloadGroupRequest,
) {
  const { slots, hostRamGB, usableHostGiB, quantId, kvPrecisionId } = setup;
  const unsupported = { status: 'unavailable', reason: 'unsupported-profile' } as const;
  if (slots.length < 2 || llamaBackendIssue(slots.length) ||
      !validPreloadModel(model, { ...setup, hostLayers, contextLength: 256 })) return unsupported;
  const devices = splitDevices(slots, request === undefined, quantId);
  if (!devices) return unsupported;
  const group = request === undefined ? null : resolvePreloadGroup({
    devices: devices.map(({gpu}) => ({gpuId: gpu.id, vramGiB: gpu.vramGB})),
    hostGiB: hostRamGB, usableHostGiB,
  }, request);
  if (group?.status === 'unavailable') return group;
  if (!group) {
    if (!Number.isFinite(hostRamGB) || hostRamGB < 0)
      return { status: 'unavailable', reason: 'invalid-host' } as const;
    if (usableHostGiB === null) return { status: 'unavailable', reason: 'missing-host' } as const;
    if (!Number.isFinite(usableHostGiB) ||
        usableHostGiB < 0 || usableHostGiB > hostRamGB || hostRamGB <= 0)
      return { status: 'unavailable', reason: 'invalid-host' } as const;
  }
  const ceilingTokens = Math.min(2_097_152, model.maxContext);
  const result = maximizeLlamaSplit({
    model, devices, engine: getInferenceEngine('llamacpp'), precision: kvPrecisionId,
    batchSize: 1, prefixShare: 0, utilization: 1,
    hostGiB: group ? group.usableHostBytes / GIB : usableHostGiB,
    weights: computeInferenceWeightBuckets(model, quantId),
  }, ceilingTokens, hostLayers, group?.budgets);
  if (!result) return unsupported;
  return { ...result, ceilingTokens, evidence: group?.evidence ?? null };
}

function supportsCalculatorSplit(state: CalculatorState, model: ModelPreset) {
  return state.mode === 'inference' && state.runtime === 'llamacpp' && state.batchSize === 1 &&
    Number.isInteger(state.gpuCount) && state.gpuCount >= 2 && !llamaBackendIssue(state.gpuCount) &&
    !state.kvStreaming && model.id === state.modelId;
}

/** Preserve the Calculator's CPU slider unless the caller requests Auto. */
export function calculateSplitLimit(
  state: CalculatorState, hostLayers: number | 'auto' = state.offloadLayers, request?: PreloadGroupRequest,
) {
  const model = resolveModel(state.modelId, state.customModel);
  const reserves = state.gpuReservesGiB;
  if (!supportsCalculatorSplit(state, model) || (request === undefined && reserves !== undefined &&
      (!Array.isArray(reserves) || reserves.length !== state.gpuCount ||
       !Array.from(reserves).every(Number.isFinite)))) {
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  }
  return planSplitLimit(model, {
    slots: Array.from({length: state.gpuCount}, (_, i) => ({
      gpuId: state.gpuId, osReserveGB: reserves?.[i],
    })),
    hostRamGB: state.hostRamGB,
    usableHostGiB: state.hostRamGB > 0 ? state.hostRamGB - (state.hostReserveGiB ?? 0) : null,
    quantId: state.quantId, kvPrecisionId: state.kvPrecisionId,
  }, hostLayers, request);
}

/** All selected slots stay in caller order. A whole-host fallback uses no split units. */
export function planPreloadSplit(
  model: ModelPreset, setup: SplitSetup, request: PreloadGroupRequest, placement: PreloadPlacement,
) {
  const { slots, hostRamGB, usableHostGiB, contextLength, quantId, kvPrecisionId } = setup;
  const unsupported = { status: 'unavailable', reason: 'unsupported-profile' } as const;
  if (slots.length < 2 || llamaBackendIssue(slots.length) || !placement ||
      !validPreloadModel(model, { ...setup, hostLayers: placement.hostLayers })) return unsupported;
  const devices = splitDevices(slots, false, quantId);
  if (!devices) return unsupported;
  const group = resolvePreloadGroup({
    devices: devices.map(({gpu}) => ({gpuId: gpu.id, vramGiB: gpu.vramGB})),
    hostGiB: hostRamGB, usableHostGiB,
  }, request);
  if (group.status !== 'resolved') return group;
  const plan = planPreloadDevices({
    model, devices, engine: getInferenceEngine('llamacpp'), contextLength, precision: kvPrecisionId,
    batchSize: 1, prefixShare: 0, utilization: 1, hostGiB: group.usableHostBytes / GIB,
    weights: computeInferenceWeightBuckets(model, quantId),
  }, group.budgets, placement);
  if (!plan) return unsupported;
  return {
    status: 'planned', plan, units: layerSplitUnits(plan), evidence: group.evidence,
    maxSafeContextTokens: Math.min(model.maxContext, plan.maxContext),
  } as const;
}

/** Calculator cards share a catalog ID. Each physical card needs its own reading. */
export function calculatePreloadSplit(
  state: CalculatorState, request: PreloadGroupRequest,
  placement: PreloadPlacement = { hostLayers: state.offloadLayers },
) {
  const model = resolveModel(state.modelId, state.customModel);
  if (!supportsCalculatorSplit(state, model)) {
    return { status: 'unavailable', reason: 'unsupported-profile' } as const;
  }
  return planPreloadSplit(model, {
    slots: Array.from({length: state.gpuCount}, () => ({gpuId: state.gpuId})), hostRamGB: state.hostRamGB,
    usableHostGiB: state.hostRamGB > 0 ? state.hostRamGB - (state.hostReserveGiB ?? 0) : null,
    contextLength: state.contextLength, quantId: state.quantId, kvPrecisionId: state.kvPrecisionId,
  }, request, placement);
}

export function buildContextCliffSeries(
  state: CalculatorState,
  breakdown: VramBreakdown,
): ContextCliffSeries {
  const model = breakdown.resolvedModel;
  const gpu = breakdown.resolvedGpu;
  const gpuLimitGB = breakdown.usableGpuCapacityGB;

  // Dynamically expand chart X ceiling up to 256K / 512K / 1M when user selects long context
  const maxChartContext =
    state.contextLength > 524288
      ? 1048576
      : state.contextLength > 262144
        ? 524288
        : state.contextLength > 131072
          ? 262144
          : 131072;

  const sampleContexts =
    maxChartContext === 1048576
      ? [2048, 32768, 65536, 131072, 262144, 524288, 786432, 1048576]
      : maxChartContext === 524288
        ? [2048, 16384, 65536, 131072, 262144, 393216, 524288]
        : maxChartContext === 262144
          ? [2048, 8192, 32768, 65536, 131072, 196608, 262144]
          : [2048, 4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072];

  const weightsFloorGB = breakdown.cpuLlama ? breakdown.cpuLlama.host.weightsBytes / GIB : breakdown.devicePlan ? breakdown.devicePlan.weightsBytes / GIB : breakdown.residentMemory
    ? breakdown.residentMemory.allocations.weightsBytes / GIB
    : round2(
        state.mode === 'inference' && breakdown.isMoeStreamingMode
          ? breakdown.nonExpertWeightsGB
          : breakdown.gpuWeightsGB + breakdown.gradientsGB + breakdown.optimizerGB,
      );
  const effectivePrefixShare =
    state.mode === 'inference' && !gpu.isCpuOnly && canShareServingPrefix(state.runtime)
      ? state.prefixCacheShare
      : 0;

  const effectiveGpuCount = isSingleNodeCpuOnly(gpu) ? 1 : Math.max(1, state.gpuCount);
  const isServingInference =
    state.mode === 'inference' &&
    !gpu.isCpuOnly &&
    (state.runtime === 'vllm' || state.runtime === 'sglang' || state.runtime === 'trtllm');
  const kvOverheadMultiplier = breakdown.tpKvReplicationFactor * (isServingInference ? 1.04 : 1.0);

  // Match the active layout, including page rounding and rotation tables.
  const moePlan = breakdown.devicePlan?.moe ? breakdown.devicePlan : null;
  const concurrentPlan = state.batchSize > 1 && (breakdown.singleLlama || breakdown.devicePlan?.kind === 'layer');
  const matchingAttention = breakdown.cpuLlama || moePlan || concurrentPlan ? model.attentionType : null;
  const moeProfile = moePlan && calculatorMoeProfile(state, model, gpu);
  // The chart extends beyond the native profile. Beyond that limit show
  // hypothetical KV growth with workspace frozen at the last supported size.
  const workspaceSamples = new Map<number, number>();
  function moeWorkspaceAt(contextLength: number) {
    const cached = workspaceSamples.get(contextLength);
    if (cached !== undefined) return cached;
    const sample = calculateVramBreakdownInternal({ ...state, contextLength }, true);
    const workspace = sample.devicePlan
      ? sample.devicePlan.workspaceBytes / GIB : sample.runtimeOverheadGB;
    workspaceSamples.set(contextLength, workspace);
    return workspace;
  }
  const layerLayout = breakdown.cpuLlama || breakdown.singleLlama || breakdown.devicePlan?.kind === 'layer'
    ? llamaCacheLayout(model, state.kvPrecisionId) : null;
  const shards = breakdown.singleLlama?.workspace.devices ?? breakdown.devicePlan?.workspace?.devices ?? [];
  const points: ContextCliffPoint[] = sampleContexts.map((ctx) => {
    if (state.mode === 'inference') {
      const runtimeGB = moeProfile
        ? moeWorkspaceAt(Math.min(ctx, moeProfile.ceiling))
        : breakdown.cpuLlama
        ? planLlamaWorkspace(model, ctx, 0.25, [], true, breakdown.cpuLlama.profile, undefined, state.batchSize).host.totalBytes / GIB
        : layerLayout
        ? planLlamaWorkspace(model, ctx, getInferenceEngine(state.runtime).vramRuntimeOverheadGB, shards, true, null, undefined, state.batchSize).deviceBytes / GIB
        : estimateInferenceRuntimeGB(
        model,
        ctx,
        state.batchSize,
        effectiveGpuCount,
        state.runtime,
        Boolean(gpu.isUnified),
        Boolean(gpu.isCpuOnly),
      );
      const effectiveCtxForVramKv =
        !gpu.isCpuOnly &&
        !gpu.isUnified &&
        (state.runtime === 'strata' || state.runtime === 'llamacpp') &&
        state.kvStreaming
          ? Math.min(ctx, STRATA_KV_RESIDENT_TOKENS)
          : ctx;
      const cells = llamaCacheLength(ctx) * state.batchSize;
      const activeKv = breakdown.cpuLlama && layerLayout
        ? (layerLayout.hostTables + model.layers * layerLayout.perLayerAt(cells)) / GIB
        : layerLayout
        ? layerLayout.perLayerAt(cells, usesPaddedBuffers(gpu)) * (breakdown.singleLlama?.gpuLayers ?? (model.layers - (breakdown.devicePlan?.hostLayers ?? 0))) / GIB
        : computeKvCacheGB(
          model,
          effectiveCtxForVramKv,
          state.batchSize,
          state.kvPrecisionId,
          undefined,
          effectivePrefixShare,
          false, false, kvOverheadMultiplier,
        );
      const mhaKv =
        computeKvCacheGB(
          model,
          ctx,
          state.batchSize,
          state.kvPrecisionId,
          'mha',
          effectivePrefixShare,
          true,
          true,
        ) * kvOverheadMultiplier;
      const gqaKv =
        computeKvCacheGB(
          model,
          ctx,
          state.batchSize,
          state.kvPrecisionId,
          'gqa',
          effectivePrefixShare,
          true,
          true,
        ) * kvOverheadMultiplier;
      const mlaKv =
        computeKvCacheGB(
          model,
          ctx,
          state.batchSize,
          state.kvPrecisionId,
          'mla',
          effectivePrefixShare,
          true,
          true,
        ) * (isServingInference ? 1.04 : 1.0);

      return {
        contextTokens: ctx,
        label: formatContextLabel(ctx),
        weightsFloorGB,
        activeTotalGB: round2(weightsFloorGB + runtimeGB + activeKv),
        mhaTotalGB: round2(weightsFloorGB + runtimeGB + (matchingAttention === 'mha' ? activeKv : mhaKv)),
        gqaTotalGB: round2(weightsFloorGB + runtimeGB + (matchingAttention === 'gqa' ? activeKv : gqaKv)),
        mlaTotalGB: round2(weightsFloorGB + runtimeGB + mlaKv),
      };
    }

    const trainActive = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      ctx,
      state.batchSize,
      effectiveGpuCount,
      state.gradCheckpointing,
      state.flashAttnChunkedCe,
      Boolean(gpu.isUnified),
      Boolean(gpu.isCpuOnly),
      state.offloadTables,
      Boolean(gpu.isAppleSilicon),
    );
    const trainNoCkpt = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      ctx,
      state.batchSize,
      effectiveGpuCount,
      false,
      state.flashAttnChunkedCe,
      Boolean(gpu.isUnified),
      Boolean(gpu.isCpuOnly),
      state.offloadTables,
      Boolean(gpu.isAppleSilicon),
    );
    const trainWithCkpt = estimateTrainingMemory(
      model,
      state.mode,
      state.loraRank,
      state.loraTargets,
      state.optimizer,
      state.sharding,
      ctx,
      state.batchSize,
      effectiveGpuCount,
      true,
      state.flashAttnChunkedCe,
      Boolean(gpu.isUnified),
      Boolean(gpu.isCpuOnly),
      state.offloadTables,
      Boolean(gpu.isAppleSilicon),
    );

    return {
      contextTokens: ctx,
      label: formatContextLabel(ctx),
      weightsFloorGB,
      activeTotalGB: round2(weightsFloorGB + trainActive.activationsAndRuntimeGB),
      mhaTotalGB: round2(weightsFloorGB + trainNoCkpt.activationsAndRuntimeGB),
      gqaTotalGB: round2(weightsFloorGB + trainWithCkpt.activationsAndRuntimeGB),
      mlaTotalGB: round2(weightsFloorGB + trainWithCkpt.activationsAndRuntimeGB),
    };
  });

  const isActiveKvStreamCliff =
    state.mode === 'inference' &&
    !gpu.isCpuOnly &&
    !gpu.isUnified &&
    (state.runtime === 'strata' || state.runtime === 'llamacpp') &&
    state.kvStreaming &&
    breakdown.status !== 'oom';
  const fixedInferenceBase =
    (state.mode === 'inference' && breakdown.isMoeStreamingMode
      ? breakdown.isMoeStreamingActive && !isActiveKvStreamCliff && breakdown.status !== 'oom'
        ? breakdown.nonExpertWeightsGB +
          breakdown.vramReserveGB +
          breakdown.minExpertCacheFloorGB
        : breakdown.nonExpertWeightsGB
      : breakdown.gpuWeightsGB) + breakdown.runtimeOverheadGB;

  // The active curve and the verdict refer to the same evaluated setup.
  const activeCliffTokens = breakdown.maxVramContextTokens;
  const mhaCliffTokens = matchingAttention === 'mha' ? activeCliffTokens : solveMaxContextForCapacity(
    state,
    model,
    gpu,
    gpuLimitGB,
    fixedInferenceBase,
    effectiveGpuCount,
    effectivePrefixShare,
    kvOverheadMultiplier,
    'mha',
    false,
  );
  const gqaCliffTokens = matchingAttention === 'gqa' ? activeCliffTokens : solveMaxContextForCapacity(
    state,
    model,
    gpu,
    gpuLimitGB,
    fixedInferenceBase,
    effectiveGpuCount,
    effectivePrefixShare,
    kvOverheadMultiplier,
    'gqa',
    true,
  );
  const mlaCliffTokens = solveMaxContextForCapacity(
    state,
    model,
    gpu,
    gpuLimitGB,
    fixedInferenceBase,
    effectiveGpuCount,
    effectivePrefixShare,
    isServingInference ? 1.04 : 1.0,
    'mla',
    true,
  );

  // Dynamic Y-axis scaling: never clamp below active peak so OOM models don't paint a solid purple wall!
  const maxActiveAtCeiling = points[points.length - 1]?.activeTotalGB ?? gpuLimitGB;
  const rawMaxY = Math.max(gpuLimitGB * 1.25, maxActiveAtCeiling * 1.12);
  const niceStep = rawMaxY <= 24 ? 4 : rawMaxY <= 120 ? 10 : rawMaxY <= 500 ? 50 : 100;
  const niceCeiling = Math.ceil(rawMaxY / niceStep) * niceStep;

  return {
    points,
    maxChartContext,
    gpuLimitGB,
    maxYGB: Math.max(12, niceCeiling),
    activeCliffTokens,
    mhaCliffTokens,
    gqaCliffTokens,
    mlaCliffTokens,
  };
}

export function evaluateHardwareMatrix(state: CalculatorState): readonly HardwareMatrixRow[] {
  const model = resolveModel(state.modelId, state.customModel);
  const sourceGpu = getGpuPreset(state.gpuId, state.customGpu);
  const sourceIsCpuOrUnified = Boolean(sourceGpu.isCpuOnly || sourceGpu.isUnified);

  return GPU_PRESETS.map((gpu) => {
    const targetIsCpuOrUnified = Boolean(gpu.isCpuOnly || gpu.isUnified);
    const hardwareState = (gpuCount: number) => applyCalculatorPatch(state, {
      gpuId: gpu.id,
      gpuCount,
      offloadLayers: 0,
      moeOffloadLayers: 0,
      offloadTables: sourceIsCpuOrUnified === targetIsCpuOrUnified ? state.offloadTables : false,
    });
    const res = calculateVramBreakdownInternal(hardwareState(1), true);
    if (res.unsupportedReason) return null;
    const cluster = getGpuClusterSpec(gpu);

    const validCounts = getValidGpuCounts(gpu);
    let minGpusNeeded = 1;
    let isClusterFeasible = true;
    let fittedClusterRes: VramBreakdown | null = null;

    if (res.status === 'oom') {
      if (isSingleNodeCpuOnly(gpu)) {
        minGpusNeeded = 1;
        isClusterFeasible = false;
      } else {
        // The permitted count list is small. A pooled size estimate can skip
        // a viable split or land on an unsupported tensor parallel degree.
        for (const cnt of validCounts) {
          if (cnt < 2) continue;
          const clusterSim = calculateVramBreakdownInternal(
            {
              ...hardwareState(cnt),
              ...(state.mode !== 'inference' ? { sharding: 'zero3' } : {}),
            },
            true,
          );
          if (!clusterSim.unsupportedReason && clusterSim.status !== 'oom') {
            fittedClusterRes = clusterSim;
            minGpusNeeded = cnt;
            isClusterFeasible = true;
            break;
          }
        }

        if (!fittedClusterRes) {
          minGpusNeeded = cluster.maxNodes + 1;
          isClusterFeasible = false;
        }
      }
    }

    // Only estimate speed for configs that fit (single unit) or form a physically feasible cluster;
    // NEVER report speed or tok/s per $ on OOM CPU configs or impossible 64x-95x consumer GPU farms!
    const tokPerSec =
      state.mode === 'inference' && isClusterFeasible
        ? res.status !== 'oom'
          ? res.estimatedTokPerSec
          : fittedClusterRes?.estimatedTokPerSec ??
            round1(
              estimateDecodeTokPerSec(
                model,
                res.activeDecodeBpw,
                res.kvCacheGB,
                gpu,
                minGpusNeeded,
                0,
                false,
                state.batchSize,
                res.offloadedTableGB > 0,
                state.contextLength,
                'auto',
                undefined,
                state.ramType,
                state.storageType,
                res.isSsdTableActive,
                state.runtime,
              ),
            )
        : null;

    // Value ranking (tok/s per $1K) applies ONLY to fitting systems or physically feasible multi-GPU clusters
    // (using the real multi-GPU cluster price); OOM CPU configs and impossible consumer farms ALWAYS return null.
    const effectiveNodesForPrice = res.status === 'oom' ? minGpusNeeded : 1;
    const tokPerSecPer1kUsd =
      isClusterFeasible && tokPerSec !== null && gpu.priceUsd
        ? round1((tokPerSec / (gpu.priceUsd * effectiveNodesForPrice)) * 1000)
        : null;

    return {
      gpu: res.resolvedGpu,
      usableVramGB: res.usableGpuCapacityGB,
      status: res.status,
      utilizationPct: res.utilizationPct,
      estimatedTokPerSec: tokPerSec,
      tokPerSecPer1kUsd,
      maxSafeContextTokens: res.maxSafeContextTokens,
      minGpusNeeded,
      isClusterFeasible,
      isMoeStreamingActive: res.isMoeStreamingActive,
      hotExpertFraction: res.hotExpertFraction,
      coldExpertsGB: res.coldExpertsGB,
      requiredHostRamGB: fittedClusterRes?.devicePlan?.moe ? fittedClusterRes.requiredHostRamGB : res.requiredHostRamGB,
      nvmeExpertSpillGB: res.nvmeExpertSpillGB,
    };
  }).filter((row) => row !== null);
}

export interface SpecCardSegment {
  readonly id: 'weights' | 'hot_cache' | 'kv' | 'gradients' | 'optimizer' | 'activations' | 'runtime';
  readonly label: string;
  readonly rawGB: number;
  readonly displayGB: number;
  readonly displayText: string;
}

export interface SpecCardViewModel {
  readonly modeBadge: string;
  readonly modelName: string;
  readonly hwLine: string;
  readonly specMetaLine: string;
  readonly statusText: string;
  readonly breakdownHeader: string;
  readonly displayTotalGB: number;
  readonly displayUsableGB: number;
  readonly displayFreeGB: number;
  readonly displayOverflowGB: number;
  readonly perGpuLabel: string | null;
  readonly segments: readonly SpecCardSegment[];
  readonly kpis: readonly {
    readonly label: string;
    readonly value: string;
    readonly sublabel?: string;
  }[];
}

/**
 * Reconciles 1-decimal displayed segment values so their exact sum equals round1(totalVramGB)
 * (eliminating 0.1 GB rounding drift between Weights + KV + Runtime and the headline Total).
 */
function reconcileCardSegments(
  rawSegments: readonly {
    readonly id: SpecCardSegment['id'];
    readonly label: string;
    readonly gb: number;
  }[],
  targetTotalGB: number,
): readonly SpecCardSegment[] {
  const targetTenths = Math.max(0, Math.round(targetTotalGB * 10));
  const items = rawSegments.map((s) => {
    const exactTenths = Math.max(0, s.gb * 10);
    // Keep genuinely tiny (<50 MB) items as 0.0 GB in tenths so small LoRA/optimizer slices stay honest
    const rounded = s.gb < 0.05 ? 0 : Math.round(exactTenths);
    return {
      ...s,
      exactTenths,
      tenths: rounded,
      isTiny: s.gb > 0.001 && s.gb < 0.05,
    };
  });

  let currentSum = items.reduce((acc, it) => acc + it.tenths, 0);
  let diff = targetTenths - currentSum;

  // Adjust non-tiny slices (preferring those with the largest rounding residual in the direction of diff)
  let guard = 0;
  while (diff !== 0 && guard < 10) {
    guard++;
    const step = diff > 0 ? 1 : -1;
    let bestIdx = -1;
    let bestScore = -Infinity;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (step < 0 && it.tenths <= (it.gb >= 0.05 ? 1 : 0)) continue;
      if (step > 0 && it.gb <= 0.001) continue;
      const residual = step > 0 ? it.exactTenths - it.tenths : it.tenths - it.exactTenths;
      // Tie-break slightly toward larger slices so adjustments stay proportionally imperceptible
      const score = residual + (it.gb > 0.5 ? 0.01 : 0);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;
    items[bestIdx].tenths += step;
    currentSum += step;
    diff = targetTenths - currentSum;
  }

  return items.map((it) => {
    const displayGB = Number((it.tenths / 10).toFixed(1));
    const displayText =
      it.tenths === 0 && it.isTiny
        ? `<0.1 GB`
        : `${displayGB} GB`;
    return {
      id: it.id,
      label: it.label,
      rawGB: it.gb,
      displayGB,
      displayText,
    };
  });
}

/**
 * Pure deterministic data model for the downloadable 1200x630 PNG Spec Card.
 * Guarantees exact component-to-total reconciliation, zero duplicate VRAM subtitles,
 * self-contained architecture/engine/KV metadata, and full Training mode fidelity.
 */
export function buildSpecCardViewModel(
  state: CalculatorState,
  breakdown: VramBreakdown,
): SpecCardViewModel {
  const model = breakdown.resolvedModel;
  const gpu = breakdown.resolvedGpu;
  const effectiveGpuCount = isSingleNodeCpuOnly(gpu) ? 1 : Math.max(1, state.gpuCount);

  const displayTotalGB = breakdown.displayTotalVramGB;
  const displayUsableGB = round1(breakdown.usableGpuCapacityGB);
  const displayFreeGB =
    breakdown.status === 'oom' ? 0 : breakdown.devicePlan
      ? round1(breakdown.headroomGB)
      : round1(Math.max(0, displayUsableGB - displayTotalGB));
  const displayOverflowGB = breakdown.displayOverflowGB;

  // 1. Top-right mode badge
  const modeBadge =
    state.mode === 'inference'
      ? `INFERENCE · ${breakdown.effectiveQuantLabel}`
      : state.mode === 'qlora'
        ? `QLORA · ${gpu.isAppleSilicon ? 'MLX 4-BIT' : 'NF4'} · r=${state.loraRank}`
        : state.mode === 'lora'
          ? `LORA · ${gpu.isAppleSilicon ? 'BF16 (MLX)' : 'BF16'} · r=${state.loraRank}`
          : `FULL FINE-TUNE · BF16 · ${
              effectiveGpuCount === 1
                ? '1X GPU'
                : gpu.isAppleSilicon
                  ? 'MLX RDMA'
                  : state.sharding === 'zero3'
                    ? 'ZERO-3'
                    : state.sharding === 'zero2'
                      ? 'ZERO-2'
                      : 'DDP'
            }`;

  // 2. Clean hardware subtitle (append "(X GB usable)" ONLY when usable < raw capacity)
  const hwPrefix = isSingleNodeCpuOnly(gpu) ? gpu.shortName : `${effectiveGpuCount}x ${gpu.shortName}`;
  const hasReducedUsablePool = breakdown.usableGpuCapacityGB < breakdown.rawGpuCapacityGB - 0.05;
  const hwCapSuffix = hasReducedUsablePool ? ` (${displayUsableGB} GB usable)` : '';
  const ctxUnit = state.mode === 'inference' ? 'ctx' : 'seq';
  const hwLine = `${hwPrefix}${hwCapSuffix} · ${formatContextLabel(state.contextLength)} ${ctxUnit} · Batch ${state.batchSize}`;

  // 3. Self-contained architecture + engine + KV/training spec metadata line
  const archParts: string[] = [];
  if (model.isMoE) {
    archParts.push(`MoE ${round1(model.totalParamsB)}B (${round1(model.activeParamsB)}B active)`);
  } else if (model.pleParamsB) {
    archParts.push(`Dense ${round1(model.totalParamsB)}B (${round1(model.activeParamsB)}B active + ${model.pleParamsB}B PLE)`);
  } else {
    archParts.push(`Dense ${round1(model.totalParamsB)}B`);
  }
  archParts.push(`${model.layers}L`);
  if (model.attentionType === 'mla') archParts.push('MLA');
  if (model.attentionLayerRatio && model.attentionLayerRatio < 1) archParts.push('Hybrid');
  if (model.swaLocalRatio) archParts.push('SWA');

  if (state.mode === 'inference') {
    const rtObj = RUNTIME_ENGINES.find((r) => r.id === state.runtime);
    const engineLabel = gpu.isCpuOnly
      ? state.runtime === 'ollama'
        ? 'Ollama CPU'
        : 'llama.cpp CPU'
      : breakdown.moeStreamingEngine === 'llamacpp_lru'
        ? 'llama.cpp LRU'
        : (rtObj?.shortLabel ?? 'llama.cpp');
    const kvShort = getKvPrecision(state.kvPrecisionId).shortLabel;
    archParts.push(engineLabel, `${kvShort} KV`);
    if (breakdown.isMoeStreamingActive) {
      archParts.push(`~${round1(breakdown.requiredHostRamGB)} GB RAM`);
    }
    if (breakdown.showRamTypeSelector && breakdown.ramType !== 'ddr5') {
      archParts.push(getRamTypeSpec(breakdown.ramType).shortLabel);
    }
    if (breakdown.isSsdTableActive) {
      archParts.push(
        `SSD Table (-${breakdown.displaySsdOffloadedTableGB} GB · ${getStorageTierSpec(breakdown.storageType).shortLabel})`,
      );
    } else if (breakdown.showStorageTierSelector && breakdown.storageType !== 'nvme4') {
      archParts.push(getStorageTierSpec(breakdown.storageType).shortLabel);
    }
  } else {
    const engineLabel = gpu.isAppleSilicon ? 'MLX' : gpu.isCpuOnly ? 'PyTorch CPU' : 'PyTorch';
    const optLabel = gpu.isAppleSilicon
      ? state.optimizer === 'adamw_8bit'
        ? 'Adafactor'
        : state.optimizer === 'sgd'
          ? 'SGD'
          : 'AdamW'
      : state.optimizer === 'adamw_8bit'
        ? '8-bit AdamW'
        : state.optimizer === 'sgd'
          ? 'SGD'
          : 'AdamW FP32';
    const gcTag = `GC ${state.gradCheckpointing ? 'ON' : 'OFF'}`;
    const ceTag = state.flashAttnChunkedCe
      ? gpu.isAppleSilicon
        ? 'MLX Fused CE'
        : 'Chunked CE'
      : 'Eager CE';
    archParts.push(engineLabel, optLabel, gcTag, ceTag);
  }
  const specMetaLine = archParts.join(' · ');

  // 4. Status pill
  const uncheckedMoeHost = breakdown.devicePlan?.moe && breakdown.hostMemory?.status === 'unknown';
  const statusText = breakdown.unsupportedReason ? 'UNSUPPORTED' :
    breakdown.hostMemory?.status === 'oom' ? 'HOST RAM OOM' :
    breakdown.status === 'oom'
      ? `OOM OVERFLOW (+${displayOverflowGB || '<0.01'} GiB)`
      : uncheckedMoeHost ? 'GPU FIT · CHECK HOST RAM'
      : breakdown.isMoeStreamingActive
        ? breakdown.nvmeExpertSpillGB > 0.1
          ? breakdown.storageType === 'sata'
            ? `SATA SPILL (<3 TOK/S)`
            : `STREAM · NVME SPILL`
          : breakdown.hotExpertFraction < 0.02
            ? `TIGHT / LOW CACHE`
            : `STREAMING (${Math.round(breakdown.expertCacheHitRate * 100)}% HIT)`
        : breakdown.status === 'tight'
          ? `TIGHT FIT (${breakdown.utilizationPct}%)`
          : `FITS (${breakdown.utilizationPct}%)`;

  // 5. Breakdown header & reconciled segments (unit-consistent with GB!)
  const breakdownHeader = breakdown.isCpuOnlySystem
    ? 'SYSTEM RAM BREAKDOWN (BINARY GB)'
    : 'GPU VRAM BREAKDOWN (BINARY GB)';

  const rawSegments: { id: SpecCardSegment['id']; label: string; gb: number }[] =
    state.mode === 'inference'
      ? breakdown.isMoeStreamingActive
        ? [
            { id: 'weights', label: 'Backbone', gb: breakdown.nonExpertWeightsGB },
            { id: 'hot_cache', label: 'Hot Experts', gb: breakdown.hotExpertCacheGB },
            { id: 'kv', label: 'KV Cache', gb: breakdown.vramKvGB },
            { id: 'runtime', label: 'Runtime', gb: breakdown.runtimeOverheadGB },
          ]
        : [
            { id: 'weights', label: 'Weights', gb: breakdown.gpuWeightsGB },
            { id: 'kv', label: 'KV Cache', gb: breakdown.vramKvGB },
            { id: 'runtime', label: 'Runtime', gb: breakdown.runtimeOverheadGB },
          ]
      : [
          {
            id: 'weights',
            label: state.mode === 'full_ft' ? 'Weights' : 'Base Weights',
            gb: breakdown.gpuWeightsGB,
          },
          {
            id: 'gradients',
            label: state.mode === 'full_ft' ? 'Gradients' : 'LoRA + Grads',
            gb: breakdown.gradientsGB,
          },
          { id: 'optimizer', label: 'Optimizer', gb: breakdown.optimizerGB },
          { id: 'activations', label: 'Activations', gb: breakdown.activationsGB },
          {
            id: 'runtime',
            label: gpu.isAppleSilicon ? 'Metal Overhead' : 'Overhead',
            gb: breakdown.runtimeOverheadGB,
          },
        ];

  const segments = reconcileCardSegments(rawSegments, displayTotalGB);

  const perGpuLabel = breakdown.devicePlan
    ? `GPU ${breakdown.devicePlan.limitingSlot + 1} limits this split`
    : state.mode !== 'inference' && effectiveGpuCount > 1 && !gpu.isCpuOnly
      ? `${round1(breakdown.totalVramGB / effectiveGpuCount)} / ${round1(breakdown.usableGpuCapacityGB / effectiveGpuCount)} GB per GPU`
      : null;

  // 6. 3 KPI cards
  const kvRateStr =
    breakdown.kvPer1kTokensGB > 0 && breakdown.kvPer1kTokensGB < 0.001
      ? `~${round1(breakdown.kvPer1kTokensGB * 1024)} MB/1K`
      : `${breakdown.kvPer1kTokensGB} GB/1K`;

  const kvSublabel =
    state.mode === 'inference'
      ? breakdown.fixedSsmStateGB > 0
        ? `+ ${round2(breakdown.fixedSsmStateGB)} GB fixed SSM state`
        : breakdown.hybridSavedPct > 0
          ? `Hybrid saves ${breakdown.hybridSavedPct}%`
          : breakdown.swaSavedPct > 0
            ? `SWA saves ${breakdown.swaSavedPct}%`
            : undefined
      : undefined;

  const isKvStreamNvmeBound =
    state.mode === 'inference' &&
    breakdown.moeStreamingEngine === 'strata' &&
    state.kvStreaming &&
    breakdown.nvmeExpertSpillGB > 0.1;
  const cardDiskBoundTag = breakdown.storageType === 'sata' ? 'SATA-bound' : 'NVMe-bound';

  const kpis = [
    {
      label: uncheckedMoeHost ? 'GPU CONTEXT LIMIT' : state.mode === 'inference' ? 'MAX SAFE CONTEXT' : 'MAX SEQ LENGTH',
      value:
        breakdown.maxSafeContextTokens >= 1048576
          ? isKvStreamNvmeBound
            ? `1M+ (${cardDiskBoundTag})`
            : '1M+ tokens'
          : breakdown.maxSafeContextTokens > 0
            ? `~${formatContextLabel(breakdown.maxSafeContextTokens)} tokens`
            : breakdown.devicePlan?.moe ? 'No fitting context' : 'Weights exceed VRAM',
      sublabel: breakdown.isContextArchCapped
        ? isKvStreamNvmeBound
          ? `Model cap (1M+ ${cardDiskBoundTag})`
          : state.mode === 'inference' && breakdown.moeStreamingEngine === 'strata' && state.kvStreaming
            ? `Model cap (RAM KV ~${formatContextLabel(breakdown.maxVramContextTokens)})`
            : `Model cap (VRAM ~${formatContextLabel(breakdown.maxVramContextTokens)})`
        : isKvStreamNvmeBound
          ? `${cardDiskBoundTag} (spills from RAM)`
          : state.mode === 'inference' && breakdown.minExpertCacheFloorGB > 0.05
            ? `Keeps ≥${round1(breakdown.minExpertCacheFloorGB)} GB GPU cache`
            : undefined,
    },
    {
      label: state.mode === 'inference' ? 'EST. DECODE SPEED' : 'TRAINABLE PARAMS',
      value:
        state.mode === 'inference'
          ? breakdown.devicePlan?.moe && breakdown.status === 'oom' ? 'Unavailable' : `~${breakdown.estimatedTokPerSec ?? 0} tok/s`
          : breakdown.trainableParamsM >= 1000
            ? `${round2(breakdown.trainableParamsM / 1000)}B params`
            : `${breakdown.trainableParamsM}M params`,
      sublabel:
        state.mode === 'inference' && breakdown.isMoeStreamingActive
          ? `~${Math.round(breakdown.expertCacheHitRate * 100)}% hot-cache hit (${Math.round(breakdown.hotExpertFraction * 100)}% VRAM)`
          : state.mode === 'inference' && breakdown.isMoeExpertOffloadActive
            ? `${breakdown.moeOffloadLayersUsed}/${model.layers}L MoE on CPU RAM`
            : state.mode === 'inference' && breakdown.denseComparisonTokPerSec !== null
              ? `MoE vs ~${breakdown.denseComparisonTokPerSec} dense`
              : state.mode !== 'inference'
                ? state.mode === 'full_ft'
                  ? 'All model weights'
                  : `${state.loraTargets === 'all_linear' ? 'All linear' : 'Attn only'} · r=${state.loraRank}`
                : undefined,
    },
    {
      label: state.mode === 'inference' ? 'ATTENTION / KV RATE' : 'TRAINING CONFIG',
      value:
        state.mode === 'inference'
          ? `${model.attentionType.toUpperCase()} · ${kvRateStr}`
          : gpu.isAppleSilicon
            ? `${effectiveGpuCount === 1 ? 'MLX Unified' : 'MLX RDMA'} · GC ${state.gradCheckpointing ? 'ON' : 'OFF'}`
            : `${
                effectiveGpuCount === 1
                  ? '1x GPU'
                  : state.sharding === 'zero3'
                    ? 'ZeRO-3'
                    : state.sharding === 'zero2'
                      ? 'ZeRO-2'
                      : 'DDP'
              } · GC ${state.gradCheckpointing ? 'ON' : 'OFF'}`,
      sublabel:
        state.mode === 'inference'
          ? kvSublabel
          : state.flashAttnChunkedCe
            ? gpu.isAppleSilicon
              ? 'MLX Fused CE + Metal SDPA'
              : 'FlashAttn + Chunked CE'
            : 'Eager SDPA + Full FP32 Logits',
    },
  ] as const;

  return {
    modeBadge,
    modelName: model.name,
    hwLine,
    specMetaLine,
    statusText,
    breakdownHeader,
    displayTotalGB,
    displayUsableGB,
    displayFreeGB,
    displayOverflowGB,
    perGpuLabel,
    segments,
    kpis,
  };
}

// ─── URL State Serialization ─────────────────────────────────────────────────

export function serializeStateToQuery(state: CalculatorState): string {
  const params = new URLSearchParams();
  params.set('v', '1');
  params.set('model', state.modelId);
  if (state.modelId === 'custom') {
    const cm = state.customModel;
    // Legacy names remain readable. New links never include user labels or repository IDs.
    params.set('params', String(cm.totalParamsB));
    params.set('active', String(cm.activeParamsB));
    if (cm.isMoE !== undefined) params.set('moe', cm.isMoE ? '1' : '0');
    params.set('layers', String(cm.layers));
    params.set('hidden', String(cm.hiddenDim));
    params.set('heads', String(cm.numHeads));
    params.set('kvheads', String(cm.numKvHeads));
    params.set('hdim', String(cm.headDim));
    params.set('attn', cm.attentionType);
    if (cm.vocabSize) params.set('vocab', String(cm.vocabSize));
    if (cm.intermediateSize) params.set('ffn', String(cm.intermediateSize));
    if (cm.tieWordEmbeddings !== undefined) params.set('tie', cm.tieWordEmbeddings ? '1' : '0');
    if (cm.maxContext) params.set('mctx', String(cm.maxContext));
    if (cm.mlaLatentDim) params.set('mladim', String(cm.mlaLatentDim));
    if (cm.attentionLayerRatio && cm.attentionLayerRatio < 1) {
      params.set('aratio', String(cm.attentionLayerRatio));
    }
    if (cm.kvEffectiveLayers) params.set('kveff', String(cm.kvEffectiveLayers));
    if (cm.kvGlobalLayers !== undefined) params.set('kvgl', String(cm.kvGlobalLayers));
    if (cm.kvLocalLayers !== undefined) params.set('kvll', String(cm.kvLocalLayers));
    if (cm.globalHeadDim) params.set('ghdim', String(cm.globalHeadDim));
    if (cm.globalKvHeads) params.set('gkv', String(cm.globalKvHeads));
    if (cm.pleParamsB) params.set('ple', String(cm.pleParamsB));
    if (cm.kvNativeBytesPerElem) params.set('kvnb', String(cm.kvNativeBytesPerElem));
    if (cm.swaLocalRatio) params.set('swar', String(cm.swaLocalRatio));
    if (cm.swaWindow) params.set('swaw', String(cm.swaWindow));
    if (cm.sparseAttnTopK) params.set('satk', String(cm.sparseAttnTopK));
    if (cm.sparseAttnIndexerPool) params.set('saip', String(cm.sparseAttnIndexerPool));
    if (cm.sparseAttnIndexerDim) params.set('said', String(cm.sparseAttnIndexerDim));
    if (cm.sparseAttnIndexerHeads) params.set('saih', String(cm.sparseAttnIndexerHeads));
    if (cm.nativeQuantId) params.set('nqid', cm.nativeQuantId);
    if (cm.nativeQuantLabel) params.set('nql', cm.nativeQuantLabel);
    if (cm.nativeWeightsBpw) params.set('nwbpw', String(cm.nativeWeightsBpw));
    if (cm.nativeActiveBpw) params.set('nabpw', String(cm.nativeActiveBpw));
    if (cm.offloadableTableGB) params.set('otgb', String(cm.offloadableTableGB));
    if (cm.offloadableTableLabel) params.set('otlbl', cm.offloadableTableLabel);
    if (cm.sparseTableParamsB) params.set('stpb', String(cm.sparseTableParamsB));
    if (cm.sparseTableNativeBpw) params.set('stbpw', String(cm.sparseTableNativeBpw));
    if (cm.sparseTableLayerIds && cm.sparseTableLayerIds.length > 0) {
      params.set('stlids', cm.sparseTableLayerIds.join(','));
    }
    if (cm.sparseTableCliPattern) params.set('stpat', cm.sparseTableCliPattern);
    if (cm.transformerLayersParamsB) params.set('tlpb', String(cm.transformerLayersParamsB));
    if (cm.transformerLayersNativeGB) params.set('tlgb', String(cm.transformerLayersNativeGB));
    if (cm.nonLayerParamsB) params.set('nlpb', String(cm.nonLayerParamsB));
    if (cm.numExperts) params.set('nexp', String(cm.numExperts));
    if (cm.expertsPerTok) params.set('ek', String(cm.expertsPerTok));
    if (cm.routedExpertsParamsB) params.set('rexpb', String(cm.routedExpertsParamsB));
    if (cm.routedExpertsNativeGB) params.set('rexgb', String(cm.routedExpertsNativeGB));
    if (cm.activeRoutedParamsB) params.set('aexpb', String(cm.activeRoutedParamsB));
    if (cm.mtpHeads) params.set('mtp', String(cm.mtpHeads));
    if (cm.mtpParamsB) params.set('mtpb', String(cm.mtpParamsB));
    if (cm.isVision) params.set('vis', '1');
    if (cm.isAudio) params.set('aud', '1');
  }
  params.set('quant', state.quantId);
  params.set('ctx', String(state.contextLength));
  params.set('gpu', state.gpuId);
  if (state.gpuId === 'custom') {
    params.set('gvram', String(state.customGpu.vramGB));
    params.set('gbw', String(state.customGpu.bandwidthGBs));
    if (state.customGpu.isUnified) params.set('gunified', '1');
    if (state.customGpu.isCpuOnly) params.set('gcpu', '1');
  }
  if (state.hostReserveGiB) params.set('hreserve', String(state.hostReserveGiB));
  if (state.gpuReserveGiB) params.set('reserve', String(state.gpuReserveGiB));
  if (state.gpuReservesGiB && state.gpuCount > 1) params.set('reserves', state.gpuReservesGiB.join(','));
  if (state.gpuCount !== 1) params.set('gpus', String(state.gpuCount));
  if (state.clusterInterconnect !== 'auto') params.set('link', state.clusterInterconnect);
  if (state.unifiedOverride) params.set('uover', '1');
  if (state.offloadTables) params.set('otab', '1');
  if (state.mode !== 'inference') {
    params.set('mode', state.mode);
    params.set('optim', state.optimizer);
    params.set('shard', state.sharding);
    if (state.mode !== 'full_ft') {
      params.set('rank', String(state.loraRank));
      if (state.loraTargets !== 'all_linear') params.set('ltarget', state.loraTargets);
    }
    if (!state.gradCheckpointing) params.set('ckpt', '0');
    if (!state.flashAttnChunkedCe) params.set('fce', '0');
  }
  // Runtime settings survive switching to training and back. Use integer
  // percentage points for utilization so 80% never depends on display rounding.
  if (
    state.gpuMemUtil !== DEFAULT_CALCULATOR_STATE.gpuMemUtil ||
    state.runtime === 'vllm' ||
    state.runtime === 'sglang' ||
    state.runtime === 'trtllm'
  ) {
    params.set('util', String(Math.round(state.gpuMemUtil * 100)));
  }
  if (state.runtime !== 'llamacpp') params.set('rt', state.runtime);
  if (state.kvPrecisionId !== 'fp16') params.set('kv', state.kvPrecisionId);
  if (state.offloadLayers > 0) params.set('offload', String(state.offloadLayers));
  if (state.moeOffloadLayers > 0) params.set('moff', String(state.moeOffloadLayers));
  if (state.llamaMoeCache) params.set('lmc', '1');
  if (state.hostRamGB > 0) params.set('hram', String(state.hostRamGB));
  if (state.ramType && state.ramType !== 'ddr5') params.set('ramt', state.ramType);
  if (state.storageType && state.storageType !== 'nvme4') params.set('ssd', state.storageType);
  if (state.kvStreaming) params.set('kvstr', '1');
  if (state.prefixCacheShare > 0) {
    // Legacy links accept fractional percentages even though the slider steps
    // in whole points. Shorten the decimal only when it round-trips.
    const percent = state.prefixCacheShare * 100;
    const concise = Number(percent.toPrecision(15));
    params.set('pcache', String(concise / 100 === state.prefixCacheShare ? concise : percent));
  }
  if (state.batchSize !== 1) params.set('batch', String(state.batchSize));
  return params.toString();
}

export function parseStateFromSearch(search: string): CalculatorState {
  const params = new URLSearchParams(search);
  if (Array.from(params.keys()).length === 0) return DEFAULT_CALCULATOR_STATE;

  const modelParam = params.get('model') ?? params.get('m') ?? DEFAULT_CALCULATOR_STATE.modelId;
  const validModel =
    modelParam === 'custom' || MODEL_PRESETS.some((m) => m.id === modelParam)
      ? modelParam
      : DEFAULT_CALCULATOR_STATE.modelId;

  const attnRaw = params.get('attn');
  const validAttn: AttentionType =
    attnRaw === 'mha' || attnRaw === 'gqa' || attnRaw === 'mqa' || attnRaw === 'mla'
      ? attnRaw
      : DEFAULT_CUSTOM_MODEL.attentionType;

  const totalP = Number(params.get('params'));
  const activeP = Number(params.get('active'));
  const layersP = Number(params.get('layers'));
  const hiddenP = Number(params.get('hidden'));
  const headsP = Number(params.get('heads'));
  const kvHeadsP = Number(params.get('kvheads'));
  const hdimP = Number(params.get('hdim'));
  const aratioP = Number(params.get('aratio'));
  const posParam = (k: string) => {
    const raw = params.get(k);
    if (raw === null || raw === '') return undefined;
    const v = Number(raw);
    return Number.isFinite(v) && v > 0 ? v : undefined;
  };
  const nonNegParam = (k: string) => {
    const raw = params.get(k);
    if (raw === null || raw === '') return undefined;
    const v = Number(raw);
    return Number.isFinite(v) && v >= 0 ? v : undefined;
  };
  const moeRaw = params.get('moe');
  const tieRaw = params.get('tie');

  const customModel: CustomModelSpec = {
    name: params.get('name') || (validModel === 'custom' ? 'Custom model' : DEFAULT_CUSTOM_MODEL.name),
    totalParamsB:
      Number.isFinite(totalP) && totalP >= 0.1 && totalP <= 3000
        ? totalP
        : DEFAULT_CUSTOM_MODEL.totalParamsB,
    activeParamsB:
      Number.isFinite(activeP) && activeP >= 0.1 && activeP <= 3000
        ? activeP
        : Number.isFinite(totalP) && totalP >= 0.1
          ? totalP
          : DEFAULT_CUSTOM_MODEL.activeParamsB,
    ...(moeRaw === '1' || moeRaw === '0' ? { isMoE: moeRaw === '1' } : {}),
    layers:
      Number.isFinite(layersP) && layersP >= 4 && layersP <= 256
        ? Math.round(layersP)
        : DEFAULT_CUSTOM_MODEL.layers,
    hiddenDim:
      Number.isFinite(hiddenP) && hiddenP >= 512 && hiddenP <= 32768
        ? Math.round(hiddenP)
        : DEFAULT_CUSTOM_MODEL.hiddenDim,
    numHeads:
      Number.isFinite(headsP) && headsP >= 1 && headsP <= 256
        ? Math.round(headsP)
        : DEFAULT_CUSTOM_MODEL.numHeads,
    numKvHeads:
      Number.isFinite(kvHeadsP) && kvHeadsP >= 1 && kvHeadsP <= 256
        ? Math.round(kvHeadsP)
        : DEFAULT_CUSTOM_MODEL.numKvHeads,
    headDim:
      Number.isFinite(hdimP) && hdimP >= 32 && hdimP <= 512
        ? Math.round(hdimP)
        : DEFAULT_CUSTOM_MODEL.headDim,
    attentionType: validAttn,
    ...(posParam('vocab') ? { vocabSize: Math.round(posParam('vocab')!) } : {}),
    ...(posParam('ffn') ? { intermediateSize: Math.round(posParam('ffn')!) } : {}),
    ...(tieRaw === '1' || tieRaw === '0' ? { tieWordEmbeddings: tieRaw === '1' } : {}),
    ...(posParam('mctx') ? { maxContext: Math.round(posParam('mctx')!) } : {}),
    ...(posParam('mladim') ? { mlaLatentDim: Math.round(posParam('mladim')!) } : {}),
    ...(Number.isFinite(aratioP) && aratioP > 0 && aratioP < 1 ? { attentionLayerRatio: aratioP } : {}),
    ...(posParam('kveff') ? { kvEffectiveLayers: posParam('kveff') } : {}),
    ...(nonNegParam('kvgl') !== undefined ? { kvGlobalLayers: Math.round(nonNegParam('kvgl')!) } : {}),
    ...(nonNegParam('kvll') !== undefined ? { kvLocalLayers: Math.round(nonNegParam('kvll')!) } : {}),
    ...(posParam('ghdim') ? { globalHeadDim: Math.round(posParam('ghdim')!) } : {}),
    ...(posParam('gkv') ? { globalKvHeads: Math.round(posParam('gkv')!) } : {}),
    ...(posParam('ple') ? { pleParamsB: posParam('ple') } : {}),
    ...(posParam('kvnb') ? { kvNativeBytesPerElem: posParam('kvnb') } : {}),
    ...(posParam('swar') ? { swaLocalRatio: posParam('swar') } : {}),
    ...(posParam('swaw') ? { swaWindow: Math.round(posParam('swaw')!) } : {}),
    ...(posParam('satk') ? { sparseAttnTopK: Math.round(posParam('satk')!) } : {}),
    ...(posParam('saip') ? { sparseAttnIndexerPool: Math.round(posParam('saip')!) } : {}),
    ...(posParam('said') ? { sparseAttnIndexerDim: Math.round(posParam('said')!) } : {}),
    ...(posParam('saih') ? { sparseAttnIndexerHeads: Math.round(posParam('saih')!) } : {}),
    ...(params.get('nqid') &&
    (params.get('nqid') === 'native' || QUANT_FORMATS.some((q) => q.id === params.get('nqid')))
      ? { nativeQuantId: params.get('nqid') as QuantId }
      : {}),
    ...(params.get('nql') ? { nativeQuantLabel: params.get('nql')! } : {}),
    ...(posParam('nwbpw') ? { nativeWeightsBpw: posParam('nwbpw') } : {}),
    ...(posParam('nabpw') ? { nativeActiveBpw: posParam('nabpw') } : {}),
    ...(posParam('otgb') ? { offloadableTableGB: posParam('otgb') } : {}),
    ...(params.get('otlbl') ? { offloadableTableLabel: params.get('otlbl')! } : {}),
    ...(posParam('stpb') ? { sparseTableParamsB: posParam('stpb') } : {}),
    ...(posParam('stbpw') ? { sparseTableNativeBpw: posParam('stbpw') } : {}),
    ...(params.get('stlids')
      ? {
          sparseTableLayerIds: params
            .get('stlids')!
            .split(',')
            .map((s) => Number(s))
            .filter((n) => Number.isFinite(n) && n >= 0),
        }
      : {}),
    ...(params.get('stpat') ? { sparseTableCliPattern: params.get('stpat')! } : {}),
    ...(posParam('tlpb') ? { transformerLayersParamsB: posParam('tlpb') } : {}),
    ...(posParam('tlgb') ? { transformerLayersNativeGB: posParam('tlgb') } : {}),
    ...(posParam('nlpb') ? { nonLayerParamsB: posParam('nlpb') } : {}),
    ...(posParam('nexp') ? { numExperts: Math.round(posParam('nexp')!) } : {}),
    ...(posParam('ek') ? { expertsPerTok: Math.round(posParam('ek')!) } : {}),
    ...(posParam('rexpb') ? { routedExpertsParamsB: posParam('rexpb') } : {}),
    ...(posParam('rexgb') ? { routedExpertsNativeGB: posParam('rexgb') } : {}),
    ...(posParam('aexpb') ? { activeRoutedParamsB: posParam('aexpb') } : {}),
    ...(posParam('mtp') ? { mtpHeads: Math.round(posParam('mtp')!) } : {}),
    ...(posParam('mtpb') ? { mtpParamsB: posParam('mtpb') } : {}),
    ...(params.get('vis') === '1' ? { isVision: true } : {}),
    ...(params.get('aud') === '1' ? { isAudio: true } : {}),
  };

  const quantParam = (params.get('quant') ?? params.get('q')) as QuantId | null;
  const validQuant: QuantId =
    quantParam === 'native' || (quantParam && QUANT_FORMATS.some((q) => q.id === quantParam))
      ? quantParam
      : DEFAULT_CALCULATOR_STATE.quantId;

  const kvParam = params.get('kv') as KvPrecisionId | null;
  const validKv: KvPrecisionId =
    kvParam && KV_PRECISIONS.some((k) => k.id === kvParam)
      ? kvParam
      : DEFAULT_CALCULATOR_STATE.kvPrecisionId;

  const ctxNum = Number(params.get('ctx'));
  const validCtx =
    Number.isFinite(ctxNum) && ctxNum >= 256 && ctxNum <= 2097152
      ? Math.round(ctxNum)
      : DEFAULT_CALCULATOR_STATE.contextLength;

  const batchNum = Number(params.get('batch') ?? params.get('b'));
  const validBatch =
    Number.isFinite(batchNum) && batchNum >= 1 && batchNum <= 512
      ? Math.round(batchNum)
      : DEFAULT_CALCULATOR_STATE.batchSize;

  const modeRaw = params.get('mode');
  const validMode: CalculatorMode =
    modeRaw === 'inference' || modeRaw === 'lora' || modeRaw === 'qlora' || modeRaw === 'full_ft'
      ? modeRaw
      : DEFAULT_CALCULATOR_STATE.mode;

  const rtRaw = params.get('rt') as RuntimeEngine | null;
  const validRt: RuntimeEngine =
    rtRaw && RUNTIME_ENGINES.some((r) => r.id === rtRaw)
      ? rtRaw
      : DEFAULT_CALCULATOR_STATE.runtime;

  const optimRaw = params.get('optim');
  const validOptim: OptimizerType =
    optimRaw === 'adamw_fp32' || optimRaw === 'adamw_8bit' || optimRaw === 'sgd'
      ? optimRaw
      : DEFAULT_CALCULATOR_STATE.optimizer;

  const shardRaw = params.get('shard');
  const validShard: ShardingStrategy =
    shardRaw === 'none' || shardRaw === 'zero2' || shardRaw === 'zero3'
      ? shardRaw
      : DEFAULT_CALCULATOR_STATE.sharding;

  const ltargetRaw = params.get('ltarget');
  const validLtarget: LoraTargets =
    ltargetRaw === 'attention_only' || ltargetRaw === 'all_linear'
      ? ltargetRaw
      : DEFAULT_CALCULATOR_STATE.loraTargets;

  const rankNum = Number(params.get('rank'));
  const validRank: 8 | 16 | 32 | 64 =
    rankNum === 8 || rankNum === 16 || rankNum === 32 || rankNum === 64 ? rankNum : 16;

  const ckptParam = params.get('ckpt');
  const validCkpt = ckptParam === '0' ? false : true;
  const fceParam = params.get('fce');
  const validFce = fceParam === '0' ? false : true;

  const gpuParam = params.get('gpu');
  const validGpu =
    gpuParam === 'custom' || (gpuParam && GPU_PRESETS.some((g) => g.id === gpuParam))
      ? gpuParam
      : DEFAULT_CALCULATOR_STATE.gpuId;

  const gvramNum = Number(params.get('gvram'));
  const gbwNum = Number(params.get('gbw'));
  const customGpu: CustomGpuSpec = {
    name: DEFAULT_CUSTOM_GPU.name,
    vramGB:
      Number.isFinite(gvramNum) && gvramNum >= 2 && gvramNum <= 4096
        ? gvramNum
        : DEFAULT_CUSTOM_GPU.vramGB,
    bandwidthGBs:
      Number.isFinite(gbwNum) && gbwNum >= 15 && gbwNum <= 20000
        ? gbwNum
        : DEFAULT_CUSTOM_GPU.bandwidthGBs,
    isUnified: params.get('gunified') === '1',
    isCpuOnly: params.get('gcpu') === '1',
  };

  const gpusNum = Number(params.get('gpus') ?? params.get('n'));
  const validGpus =
    Number.isFinite(gpusNum) && gpusNum >= 1 && gpusNum <= 128
      ? Math.round(gpusNum)
      : 1;

  const linkRaw = params.get('link') as ClusterInterconnectId | null;
  const validLink: ClusterInterconnectId =
    linkRaw === 'auto' ||
    (linkRaw && CLUSTER_INTERCONNECTS.some((l) => l.id === linkRaw))
      ? linkRaw
      : 'auto';

  const reserve = Number(params.get('reserve'));
  const device = reserve > 0 || params.has('reserves') ? getGpuPreset(validGpu, customGpu) : null;
  const rawReserves = params.get('reserves');
  const reserves = rawReserves && rawReserves.length <= 4096 ? rawReserves.split(',') : [];
  const validReserves = device && !device.isUnified && !device.isCpuOnly && validGpus > 1 &&
    reserves.length === validGpus && reserves.every(r => /^\d+(?:\.\d+)?$/.test(r) && Number(r) <= device.vramGB - 0.5)
    ? reserves.map(Number) : null;
  // Unversioned links did not carry the cap. Preserve their original 90% budget.
  const util = params.get('util') ?? '';
  const gpuMemUtil = /^\d{2}$/.test(util) && Number(util) >= 70 && Number(util) <= 98
    ? Number(util) / 100
    : DEFAULT_CALCULATOR_STATE.gpuMemUtil;

  const pcacheNum = Number(params.get('pcache'));
  const validPcache =
    Number.isFinite(pcacheNum) && pcacheNum >= 0 && pcacheNum <= 75 ? pcacheNum / 100 : 0;

  const offloadNum = Number(params.get('offload'));
  const moeOffloadNum = Number(params.get('moff'));
  const hostRamNum = Number(params.get('hram'));
  const resolved = resolveModel(validModel, customModel);
  const validOffload =
    Number.isFinite(offloadNum) && offloadNum >= 0
      ? Math.min(resolved.layers, Math.round(offloadNum))
      : 0;
  const validMoeOffload =
    Number.isFinite(moeOffloadNum) && moeOffloadNum >= 0
      ? Math.min(resolved.layers, Math.round(moeOffloadNum))
      : 0;
  const hostReserve = Number(params.get('hreserve'));
  const validHostRam =
    Number.isFinite(hostRamNum) && hostRamNum >= 16 && hostRamNum <= 2048
      ? Math.round(hostRamNum)
      : 0;

  const ramtRaw = params.get('ramt');
  const validRamType: SystemRamType =
    ramtRaw === 'ddr5' ||
    ramtRaw === 'ddr4' ||
    ramtRaw === 'ddr3' ||
    ramtRaw === 'ddr4_8ch' ||
    ramtRaw === 'ddr5_12ch'
      ? ramtRaw
      : DEFAULT_CALCULATOR_STATE.ramType;
  const ssdRaw = params.get('ssd');
  const validStorageType: StorageTierId =
    ssdRaw === 'nvme4' || ssdRaw === 'nvme3' || ssdRaw === 'sata'
      ? ssdRaw
      : DEFAULT_CALCULATOR_STATE.storageType;

  return {
    modelId: validModel,
    customModel,
    quantId: validQuant,
    kvPrecisionId: validKv,
    contextLength: validCtx,
    batchSize: validBatch,
    mode: validMode,
    runtime: validRt,
    gpuMemUtil,
    ...(validReserves ? { gpuReservesGiB: validReserves } : {}),
    ...(reserve > 0 && device && validGpus === 1 && !device.isUnified &&
      !device.isCpuOnly && reserve <= device.vramGB - 0.5
      ? { gpuReserveGiB: reserve } : {}),
    prefixCacheShare: validPcache,
    loraRank: validRank,
    loraTargets: validLtarget,
    optimizer: validOptim,
    sharding: validShard,
    gradCheckpointing: validCkpt,
    flashAttnChunkedCe: validFce,
    gpuId: validGpu,
    customGpu,
    gpuCount: validGpus,
    clusterInterconnect: validLink,
    unifiedOverride: params.get('uover') === '1',
    offloadLayers: validOffload,
    moeOffloadLayers: validMoeOffload,
    llamaMoeCache: params.get('lmc') === '1',
    offloadTables: params.get('otab') === '1',
    hostRamGB: validHostRam,
    ...(hostReserve > 0 && hostReserve < validHostRam ? { hostReserveGiB: hostReserve } : {}),
    ramType: validRamType,
    storageType: validStorageType,
    kvStreaming: params.get('kvstr') === '1',
  };
}

/** Keep the legacy parser permissive for callers, but never present a substituted
 * device, model or runtime as the result of opening a shared scenario. */
export function readCalculatorSetup(search: string) {
  const params = new URLSearchParams(search);
  const state = parseStateFromSearch(search);
  const unavailable: string[] = [];
  const check = (name: string, actual: string | null, expected: string) => {
    if (actual !== null && actual !== expected) unavailable.push(name);
  };
  check('link version', params.get('v'), '1');
  check('model', params.get('model') ?? params.get('m'), state.modelId);
  check('hardware', params.get('gpu'), state.gpuId);
  check('runtime', params.get('rt'), state.runtime);
  check('quantization', params.get('quant') ?? params.get('q'), state.quantId);
  check('cache precision', params.get('kv'), state.kvPrecisionId);
  check('workload', params.get('mode'), state.mode);
  check('memory cap', params.get('util'), String(Math.round(state.gpuMemUtil * 100)));
  const checkNumber = (name: string, value: string | null, expected: number) => {
    if (value !== null && Number(value) !== expected) unavailable.push(name);
  };
  checkNumber('device count', params.get('gpus') ?? params.get('n'), state.gpuCount);
  checkNumber('batch size', params.get('batch') ?? params.get('b'), state.batchSize);
  checkNumber('context length', params.get('ctx'), state.contextLength);
  checkNumber('device reserve', params.get('reserve'), state.gpuReserveGiB ?? 0);
  if (params.has('reserves') && !state.gpuReservesGiB) unavailable.push('device reserves');
  checkNumber('host reserve', params.get('hreserve'), state.hostReserveGiB ?? 0);
  checkNumber('host RAM', params.get('hram'), state.hostRamGB);
  if (state.modelId === 'custom') {
    const model = state.customModel;
    checkNumber('parameter count', params.get('params'), model.totalParamsB);
    checkNumber('active parameters', params.get('active'), model.activeParamsB);
    checkNumber('layers', params.get('layers'), model.layers);
    checkNumber('hidden width', params.get('hidden'), model.hiddenDim);
    checkNumber('attention heads', params.get('heads'), model.numHeads);
    checkNumber('KV heads', params.get('kvheads'), model.numKvHeads);
    checkNumber('head width', params.get('hdim'), model.headDim);
    check('attention type', params.get('attn'), model.attentionType);
  }
  if (state.gpuId === 'custom') {
    checkNumber('device memory', params.get('gvram') ?? '', state.customGpu.vramGB);
    checkNumber('device bandwidth', params.get('gbw') ?? '', state.customGpu.bandwidthGBs);
  }
  return { state, unavailable };
}

export function calculatorShareRestriction(state: CalculatorState): string | null {
  if (state.modelId !== 'custom') {
    // An OOM is shareable as a diagnostic only if the same budgets replay.
    if (state.gpuCount <= 1 || !calculatorMoeProfile(
      state, resolveModel(state.modelId, state.customModel), getGpuPreset(state.gpuId, state.customGpu),
    )) return null;
    const { unavailable } = readCalculatorSetup(serializeStateToQuery(state));
    return unavailable.length
      ? `Sharing is off. This link cannot preserve ${unavailable.join(', ')} for the MoE split.`
      : null;
  }
  if (state.customModel.hfRepoId || state.customModel.localOnly || state.customModel.gguf)
    return 'Sharing is off to keep the imported repository ID private.';
  const { unavailable } = readCalculatorSetup(serializeStateToQuery(state));
  return unavailable.length
    ? `Sharing is off. This model exceeds the supported limits for ${unavailable.join(', ')}. Check these inputs before relying on the estimate.`
    : null;
}
