// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

// Pure deterministic LLM Rig Optimization Solver for the SeeingML LLM Simulation Lab.
// Zero React or DOM imports so Node SSR, tests, and browser hydration stay identical.
// Implements:
//   Mode 1: solveOptimalRecipes (Pareto-optimal Fastest / Highest Quality / Max Context recipes)
//   Mode 2: rankModelsForRig (Fast bounded 145+ model ranking split into VRAM vs Streaming)
//   Presets: RIG_ARCHETYPE_PRESETS (7 one-click Lab hardware templates)
//   (Mode 3 compareVpsVsBuyNew lives in rigCostSolver.ts to keep vpsCatalog.ts lazy-loaded.)

import { basaltIssue, isQwenBasalt } from './rigBasalt';
import { formatIssue, ggufIssue, modelIssue, precisionIssue } from '../inference/compatibility';
import {
  allowsLabMemory,
  getRamOffloadGB,
  getSsdSpillGB,
  labMemoryTier,
  type LabMemoryPreference,
} from './labMemory';
import {
  GIB,
  MODEL_PRESETS,
  computeKvCacheGB,
  formatContextLabel,
  getLabQuantFormat,
  getModelNativeQuantId,
  round1,
  round2,
  type CapabilityTier,
  type InferenceEngineId,
  type InferenceEngineSpec,
  type KvPrecisionId,
  type LabQuantId,
  type ModelPreset,
  type ModelUseCase,
  type QuantFormatFamily,
  type WeightBuckets,
} from './llmVramEngine';
import {
  INFERENCE_ENGINE_CATALOG,
  classifyRigPlacement,
  computeLabWeightBuckets,
  evaluateEngineEligibility,
  getRecipeConfigKey,
  resolveRigTopology,
  simulateRigRun,
  supportsOrderedCudaRig,
  type OffloadMode,
  type ResolvedGpuSlot,
  type ResolvedRigTopology,
  type RigRunConfig,
  type RigSimulationResult,
  type RigSpec,
  type SpeculativeMode,
  type SpeculativeWorkload,
} from './rigPhysicsEngine';

// -----------------------------------------------------------------------------
// Shared Solver Types & Constants
// -----------------------------------------------------------------------------

export type SpeculativePreference = 'auto' | 'off' | 'mtp' | 'dflash';
export type Mode2SpeculativePreference = 'auto' | 'off';
export type RecipeRole = 'max_speed' | 'best_quality' | 'max_context';
export type RigFitBucket = 'fits_in_vram' | 'unlocked_by_streaming';

export interface RigArchetypePreset {
  readonly id: string;
  readonly name: string;
  readonly shortName: string;
  readonly badge: string;
  readonly summary: string;
  readonly rig: RigSpec;
}

export interface Mode1SolveOptions {
  readonly memoryPreference?: LabMemoryPreference;
  readonly targetContext?: number;
  readonly promptTokens?: number;
  readonly batchSize?: number;
  readonly minUsableTokPerSec?: number;
  readonly speculativePreference?: SpeculativePreference;
  readonly speculativeWorkload?: SpeculativeWorkload;
  readonly includeAllCandidates?: boolean;
}

export interface ResolvedMode1Options {
  readonly memoryPreference: LabMemoryPreference;
  readonly targetContext: number;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly minUsableTokPerSec: number;
  readonly speculativePreference: SpeculativePreference;
  readonly speculativeWorkload: SpeculativeWorkload;
  readonly includeAllCandidates: boolean;
}

export interface OptimalRecipe {
  readonly role: RecipeRole;
  readonly title: string;
  readonly qualityTierLabel: string;
  readonly whyItWon: string;
  readonly qualityFloorRelaxed: boolean;
  readonly speedFloorRelaxed: boolean;
  readonly simulation: RigSimulationResult;
}

export interface CannotFitDiagnostic {
  readonly unsupportedReason?: string;
  readonly blockedTier?: BlockedTier;
  readonly headline: string;
  readonly explanation: string;
  readonly minVramNeededGB: number | null;
  readonly minRamNeededGB: number | null;
  readonly currentUsableVramGB: number;
  readonly currentUsableRamGB: number;
  readonly suggestedUpgrades: readonly string[];
}

export interface Mode1SolveResult {
  readonly topology: ResolvedRigTopology;
  readonly model: ModelPreset;
  readonly options: ResolvedMode1Options;
  readonly recipes: readonly OptimalRecipe[];
  readonly allCandidates: readonly RigSimulationResult[];
  readonly evaluatedCount: number;
  readonly feasibleCount: number;
  readonly cannotFitDiagnostic?: CannotFitDiagnostic;
}

export interface RuntimeComparisonRow {
  readonly engine: InferenceEngineSpec;
  readonly eligible: boolean;
  readonly fits: boolean;
  readonly reason: string;
  readonly bestSimulation: RigSimulationResult | null;
  readonly isRecommended: boolean;
  readonly badges: readonly string[];
}

export interface Mode2RankOptions {
  readonly memoryPreference?: LabMemoryPreference;
  readonly goal?: RecipeRole;
  readonly targetContext?: number;
  readonly promptTokens?: number;
  readonly batchSize?: number;
  readonly minTokPerSec?: number;
  readonly useCaseFilter?: ModelUseCase | 'all';
  readonly speculativePreference?: Mode2SpeculativePreference;
  readonly speculativeWorkload?: SpeculativeWorkload;
  readonly extraModels?: readonly ModelPreset[];
}

export interface ResolvedMode2Options {
  readonly memoryPreference: LabMemoryPreference;
  readonly goal?: RecipeRole;
  readonly targetContext: number;
  readonly promptTokens: number;
  readonly batchSize: number;
  readonly minTokPerSec: number;
  readonly useCaseFilter: ModelUseCase | 'all';
  readonly speculativePreference: Mode2SpeculativePreference;
  readonly speculativeWorkload: SpeculativeWorkload;
  readonly extraModelCount: number;
}

export interface RankedModelEntry {
  readonly model: ModelPreset;
  readonly bucket: RigFitBucket;
  readonly utilityScore: number;
  /** Capability and precision of the highest-quality shortlisted setup, independent of speed. */
  readonly qualityScore: number;
  readonly fastestRecipe: OptimalRecipe;
  readonly qualityRecipe: OptimalRecipe;
  readonly bestRecipe: OptimalRecipe;
  /** RAM used by offloaded work. An input embedding alone is not an offloaded layer. */
  readonly ramOffloadGB: number;
  readonly hostUsedGB: number;
  readonly ssdSpillGB: number;
  readonly streamingMethodLabel: string | null;
}

export interface UnavailableModelEntry {
  readonly model: ModelPreset;
  readonly reason: string;
  readonly blockedBy: 'ram' | 'ssd' | 'memory' | 'runtime' | 'speed';
}

export interface Mode2RankResult {
  readonly unavailable: readonly UnavailableModelEntry[];
  readonly topology: ResolvedRigTopology;
  readonly options: ResolvedMode2Options;
  readonly totalEvaluated: number;
  readonly fitsInVram: readonly RankedModelEntry[];
  readonly unlockedByStreaming: readonly RankedModelEntry[];
  readonly unrunnableCount: number;
  readonly elapsedMs: number;
}

// -----------------------------------------------------------------------------
// 7 One-Click Lab Rig Archetype Presets
// -----------------------------------------------------------------------------

export const RIG_ARCHETYPE_PRESETS: readonly RigArchetypePreset[] = [
  {
    id: 'gaming-pc-rtx4090',
    name: 'Gaming PC (RTX 4090 + Ryzen 7000)',
    shortName: 'Gaming PC 4090',
    badge: '24 GB VRAM',
    summary: 'Single RTX 4090 24 GB paired with Ryzen 7000/9000, 64 GB DDR5, and NVMe Gen4 on Windows 11.',
    rig: {
      label: 'Gaming PC (RTX 4090 24 GB + Ryzen 7000)',
      osEnv: 'windows_wddm',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-4090-24', linkType: 'pcie4_x16', isDisplayPrimary: true }],
    },
  },
  {
    id: 'budget-laptop-rtx4060',
    name: 'Budget Laptop (RTX 4060 8 GB + 16 GB RAM)',
    shortName: 'Laptop 4060 8G',
    badge: '8 GB VRAM',
    summary: 'RTX 4060 Laptop 8 GB with 16 GB system RAM on Windows 11 WDDM.',
    rig: {
      label: 'Budget Laptop (RTX 4060 8 GB + 16 GB RAM)',
      osEnv: 'windows_wddm',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 16,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'rtx-4060-laptop-8', linkType: 'pcie4_x8', isDisplayPrimary: true }],
    },
  },
  {
    id: 'mac-studio-m4-max-128',
    name: 'Mac Studio M4 Max (128 GB Unified)',
    shortName: 'Mac Studio 128G',
    badge: '128 GB Unified',
    summary: 'Apple Silicon M4 Max with 128 GB unified memory at 546 GB/s for native MLX inference.',
    rig: {
      label: 'Mac Studio M4 Max (128 GB Unified)',
      osEnv: 'macos_metal',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'm4-max-128', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
  },
  {
    id: 'frankenstein-4090-3060',
    name: 'Frankenstein Rig (RTX 4090 + RTX 3060)',
    shortName: '4090 + 3060',
    badge: '36 GB Mixed',
    summary: 'Heterogeneous dual-GPU Linux rig pairing RTX 4090 24 GB with RTX 3060 12 GB and 64 GB DDR5.',
    rig: {
      label: 'Frankenstein Rig (RTX 4090 24 GB + RTX 3060 12 GB)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 64,
      storageTier: 'nvme4',
      gpus: [
        { gpuId: 'rtx-4090-24', linkType: 'pcie4_x16', isDisplayPrimary: true },
        { gpuId: 'rtx-3060-12', linkType: 'pcie4_x8' },
      ],
    },
  },
  {
    id: 'ai-box-dgx-spark-128',
    name: 'AI Box (DGX Spark GB10 128 GB)',
    shortName: 'DGX Spark 128G',
    badge: '128 GB Blackwell',
    summary: 'NVIDIA DGX Spark GB10 unified Blackwell desktop with 128 GB LPDDR5X and native NVFP4.',
    rig: {
      label: 'AI Box (NVIDIA DGX Spark GB10 128 GB)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'modern_standard',
      cpuOverrides: {
        ramGen: 'lpddr5x',
        channels: 8,
        customRamBwGBs: 273,
      },
      hostRamGB: 128,
      storageTier: 'nvme4',
      gpus: [{ gpuId: 'dgx-spark-128', linkType: 'unified_soc', isDisplayPrimary: true }],
    },
  },
  {
    id: 'epyc-server-5090-512g',
    name: 'EPYC Server (1x RTX 5090 + 2x EPYC 512 GB)',
    shortName: '5090 + 2x EPYC',
    badge: '32G + 512G RAM',
    summary: 'Dual-socket 12-channel DDR5 AMD EPYC server with 512 GB RAM and RTX 5090 32 GB for frontier MoE streaming.',
    rig: {
      label: 'EPYC Server (1x RTX 5090 32 GB + 2x EPYC 512 GB DDR5)',
      osEnv: 'linux_headless',
      cpuFamilyId: 'amd_epyc_server',
      cpuOverrides: {
        ramGen: 'ddr5',
        channels: 12,
        sockets: 2,
        numaMode: 'numa_aware',
        hostPcieGen: 5,
      },
      hostRamGB: 512,
      storageTier: 'nvme5',
      gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' }],
    },
  },
  {
    id: 'cpu-only-pc-32g',
    name: 'CPU-Only PC (32 GB DDR5)',
    shortName: 'CPU-Only 32G',
    badge: '32 GB DDR5',
    summary: 'No discrete GPU: Ryzen 7000/9000 with 32 GB dual-channel DDR5 and AVX-512.',
    rig: {
      label: 'CPU-Only PC (Ryzen 7000/9000 + 32 GB DDR5)',
      osEnv: 'linux_desktop',
      cpuFamilyId: 'ryzen_7000_9000',
      hostRamGB: 32,
      storageTier: 'nvme4',
      gpus: [],
    },
  },
] as const;

// -----------------------------------------------------------------------------
// Quantization Quality Metadata & Ranking Helpers
// -----------------------------------------------------------------------------

interface QuantQualityMeta {
  readonly rank: number;
  readonly tierLabel: string;
  readonly fidelityScore: number; // 0..1 for Mode 2 utilityScore
  readonly meetsSpeedQualityFloor: boolean;
}

const QUANT_QUALITY_TABLE: Readonly<Record<LabQuantId, QuantQualityMeta>> = {
  fp32: { rank: 100, tierLabel: 'Reference FP32', fidelityScore: 1.0, meetsSpeedQualityFloor: true },
  fp16: { rank: 95, tierLabel: 'Lossless FP16 / BF16', fidelityScore: 1.0, meetsSpeedQualityFloor: true },
  fp8: { rank: 88, tierLabel: 'Near-Lossless FP8', fidelityScore: 0.99, meetsSpeedQualityFloor: true },
  q8_0: { rank: 84, tierLabel: 'Near-Lossless 8-bit', fidelityScore: 0.99, meetsSpeedQualityFloor: true },
  mlx_8bit: { rank: 84, tierLabel: 'Near-Lossless 8-bit', fidelityScore: 0.99, meetsSpeedQualityFloor: true },
  q6_k: { rank: 76, tierLabel: 'Very High 6-bit', fidelityScore: 0.97, meetsSpeedQualityFloor: true },
  mlx_6bit: { rank: 75, tierLabel: 'Very High 6-bit', fidelityScore: 0.97, meetsSpeedQualityFloor: true },
  exl3_6bpw: { rank: 74, tierLabel: 'Very High 6-bit', fidelityScore: 0.97, meetsSpeedQualityFloor: true },
  q5_k_m: { rank: 68, tierLabel: 'High 5-bit', fidelityScore: 0.95, meetsSpeedQualityFloor: true },
  native: { rank: 66, tierLabel: 'Native Mixed Precision', fidelityScore: 0.96, meetsSpeedQualityFloor: true },
  nvfp4: { rank: 63, tierLabel: 'High 4-bit NVFP4', fidelityScore: 0.94, meetsSpeedQualityFloor: true },
  mxfp4: { rank: 62, tierLabel: 'High 4-bit MXFP4', fidelityScore: 0.93, meetsSpeedQualityFloor: true },
  q4_k_m: { rank: 60, tierLabel: 'Balanced 4-bit', fidelityScore: 0.92, meetsSpeedQualityFloor: true },
  mlx_4bit: { rank: 59, tierLabel: 'Balanced 4-bit', fidelityScore: 0.92, meetsSpeedQualityFloor: true },
  exl3_4bpw: { rank: 58, tierLabel: 'High-Fidelity 4-bit', fidelityScore: 0.92, meetsSpeedQualityFloor: true },
  awq: { rank: 56, tierLabel: 'Serving 4-bit AWQ', fidelityScore: 0.91, meetsSpeedQualityFloor: true },
  gptq: { rank: 55, tierLabel: 'Serving 4-bit GPTQ', fidelityScore: 0.90, meetsSpeedQualityFloor: true },
  iq4_xs: { rank: 54, tierLabel: 'Compact 4-bit', fidelityScore: 0.89, meetsSpeedQualityFloor: true },
  q3_k_m: { rank: 42, tierLabel: 'Compact 3-bit', fidelityScore: 0.78, meetsSpeedQualityFloor: false },
  exl3_3bpw: { rank: 38, tierLabel: 'Compact 3-bit', fidelityScore: 0.78, meetsSpeedQualityFloor: false },
  iq3_xxs: { rank: 34, tierLabel: 'Ultra-Compact 3-bit', fidelityScore: 0.71, meetsSpeedQualityFloor: false },
  q2_k: { rank: 24, tierLabel: 'Extreme 2-bit', fidelityScore: 0.62, meetsSpeedQualityFloor: false },
  iq2_s: { rank: 22, tierLabel: 'Dynamic 2-bit', fidelityScore: 0.62, meetsSpeedQualityFloor: false },
};

const KV_QUALITY_RANK: Readonly<Record<KvPrecisionId, number>> = {
  fp16: 4,
  fp8: 3,
  q8: 3,
  q4: 1,
};

const CAPABILITY_TIER_WEIGHT: Readonly<Record<CapabilityTier, number>> = {
  frontier: 1.0,
  flagship: 0.92,
  strong: 0.8,
  capable: 0.64,
  compact: 0.45,
};

const CANDIDATE_QUANTS_BY_FAMILY: Readonly<Record<QuantFormatFamily, readonly LabQuantId[]>> = {
  fp32: [],
  fp16: ['fp16'],
  fp8: ['fp8'],
  nvfp4: ['nvfp4'],
  mxfp4: ['mxfp4'],
  awq: ['awq'],
  gptq: ['gptq'],
  gguf: ['q8_0', 'q6_k', 'q5_k_m', 'q4_k_m', 'q3_k_m', 'q2_k', 'iq2_s'],
  iqk: ['iq4_xs', 'iq3_xxs'],
  exl3: ['exl3_6bpw', 'exl3_4bpw', 'exl3_3bpw'],
  mlx_quant: ['mlx_8bit', 'mlx_6bit', 'mlx_4bit'],
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export { getRecipeConfigKey };

function getEffectiveQualityRank(quantId: LabQuantId, model: ModelPreset): number {
  const nativeId = getModelNativeQuantId(model);
  const nativeCap =
    nativeId === 'native'
      ? model.nativeWeightsBpw && model.nativeWeightsBpw >= 7.5
        ? 88
        : 66
      : (QUANT_QUALITY_TABLE[nativeId]?.rank ?? 95);

  if (quantId === 'native') {
    return nativeCap;
  }
  const baseRank = QUANT_QUALITY_TABLE[quantId]?.rank ?? 50;
  // Do not reward lossless upcasting above a model's native checkpoint precision
  return Math.min(baseRank, nativeCap);
}

export function getQualityTierLabel(quantId: LabQuantId, model: ModelPreset): string {
  if (quantId === 'native' && model.nativeQuantLabel) {
    return `Native (${model.nativeQuantLabel})`;
  }
  return QUANT_QUALITY_TABLE[quantId]?.tierLabel ?? getLabQuantFormat(quantId).shortLabel;
}

export function meetsSpeedQualityFloor(sim: RigSimulationResult): boolean {
  const meta = QUANT_QUALITY_TABLE[sim.config.quantId];
  if (meta) return meta.meetsSpeedQualityFloor;
  return sim.activeDecodeBpw >= 3.95;
}

function isEngineQuantAllowed(
  engine: InferenceEngineSpec,
  quantId: LabQuantId,
  model: ModelPreset,
  anySlotSupportsFp8: boolean,
  anySlotSupportsNvfp4: boolean,
  anySlotSupportsMxfp4: boolean,
  purpose: 'manual' | 'search' = 'search',
): boolean {
  if (model.basalt) return engine.id === 'basalt' && quantId === 'native';
  if (isQwenBasalt(model, engine.id) && quantId !== 'nvfp4') return false;
  if (quantId === 'fp32' || modelIssue(engine.id, model.isMoE)) return false;
  const format = getLabQuantFormat(quantId);
  if (!model.gguf && purpose === 'search' && engine.manualOnlyQuantFamilies?.includes(format.quantFamily)) return false;

  if (formatIssue(engine, format, undefined, model)) return false;

  // Avoid recommending upcasts strictly above native precision when native is already FP8/FP4
  const nativeId = getModelNativeQuantId(model);
  if (quantId === 'fp16' && (nativeId === 'fp8' || nativeId === 'mxfp4' || nativeId === 'nvfp4' || nativeId === 'native')) {
    return false;
  }
  if (quantId === 'fp8' && (nativeId === 'mxfp4' || nativeId === 'nvfp4')) {
    return false;
  }

  // Search may choose a smaller device subset. The final simulation checks
  // the precision intersection on the actual selected slots.
  if (engine.id === 'mlx' && quantId === 'mxfp4' && model.nativeQuantId !== 'mxfp4') return false;
  return !precisionIssue({
    supportsFp8: anySlotSupportsFp8,
    supportsNvfp4: anySlotSupportsNvfp4,
    supportsMxfp4: anySlotSupportsMxfp4,
  }, quantId, undefined, model.nativeQuantId);
}

function getCandidateQuantsForEngine(
  engine: InferenceEngineSpec,
  model: ModelPreset,
  anySlotSupportsFp8: boolean,
  anySlotSupportsNvfp4: boolean,
  anySlotSupportsMxfp4: boolean,
  purpose: 'manual' | 'search' = 'search',
): LabQuantId[] {
  const result: LabQuantId[] = [];
  const seen = new Set<LabQuantId>();
  const add = (q: LabQuantId) => {
    if (seen.has(q)) return;
    if (isEngineQuantAllowed(engine, q, model, anySlotSupportsFp8, anySlotSupportsNvfp4, anySlotSupportsMxfp4, purpose)) {
      seen.add(q);
      result.push(q);
    }
  };

  if (model.gguf) {
    if (engine.id === 'llamacpp') add(model.gguf.quantId);
    return result;
  }
  if (model.nativeQuantId === 'native') {
    add('native');
  }
  for (const family of engine.supportedQuantFamilies) {
    const list = CANDIDATE_QUANTS_BY_FAMILY[family];
    if (!list) continue;
    for (const q of list) {
      add(q);
    }
  }
  return result;
}

function getCandidateKvPrecisionsForEngine(
  engine: InferenceEngineSpec,
  anySlotSupportsFp8: boolean,
  model?: ModelPreset,
): KvPrecisionId[] {
  const kvs: KvPrecisionId[] = [];
  for (const kv of engine.supportedKvPrecisions) {
    if (kv === 'fp8' && (!anySlotSupportsFp8 || (model && isQwenBasalt(model, engine.id)))) {
      continue;
    }
    kvs.push(kv);
  }
  return kvs.length > 0 ? kvs : ['fp16'];
}

export function getAllowedQuantsForEngineOnRig(
  topology: ResolvedRigTopology,
  engine: InferenceEngineSpec,
  model: ModelPreset,
): readonly LabQuantId[] {
  const anyFp8 = topology.activeGpuSlots.some((s) => s.gpu.supportsFp8);
  const anyNvfp4 = (engine.id !== 'llamacpp' || topology.backendMode === 'cuda') &&
    topology.activeGpuSlots.some((s) => s.gpu.supportsNvfp4);
  const anyMxfp4 = topology.activeGpuSlots.some((s) => s.gpu.supportsMxfp4);
  return getCandidateQuantsForEngine(engine, model, anyFp8, anyNvfp4, anyMxfp4, 'manual');
}

export function getAllowedKvPrecisionsForEngineOnRig(
  topology: ResolvedRigTopology,
  engine: InferenceEngineSpec,
  model?: ModelPreset,
): readonly KvPrecisionId[] {
  const anyFp8 = topology.activeGpuSlots.some((s) => s.gpu.supportsFp8);
  return getCandidateKvPrecisionsForEngine(engine, anyFp8, model);
}

function getFastestSlot(topology: ResolvedRigTopology): ResolvedGpuSlot | null {
  if (topology.activeGpuSlots.length === 0) return null;
  let best = topology.activeGpuSlots[0];
  for (let i = 1; i < topology.activeGpuSlots.length; i++) {
    const s = topology.activeGpuSlots[i];
    if (
      s.bandwidthGBs > best.bandwidthGBs ||
      (s.bandwidthGBs === best.bandwidthGBs && s.usableVramGB > best.usableVramGB)
    ) {
      best = s;
    }
  }
  return best;
}

function getEligibleEnginesForTopology(
  topology: ResolvedRigTopology,
  includeWrappers: boolean,
): InferenceEngineSpec[] {
  const fastestSlot = getFastestSlot(topology);
  const eligible: InferenceEngineSpec[] = [];

  for (const eng of INFERENCE_ENGINE_CATALOG) {
    if (!includeWrappers && eng.kind === 'wrapper') continue;
    const fullElig = topology.engineEligibility[eng.id];
    if (fullElig.eligible) {
      eligible.push(eng);
      continue;
    }
    // Multi-GPU heterogeneous/mixed rigs can run single-GPU engines via fast-subset on the fastest card
    if (topology.activeGpuSlots.length > 1 && fastestSlot) {
      const subElig = evaluateEngineEligibility(topology, eng.id, [fastestSlot]);
      if (subElig.eligible) {
        eligible.push(eng);
      }
    }
  }
  return eligible;
}

/**
 * Checks strict physical runnability of a simulated rig configuration beyond VRAM-only OOM:
 * enforces Host RAM bounds for layer_offload & moe_cpu_offload, SSD Direct I/O support,
 * practical NVMe spill bounds for moe_cache, and native hardware precision compatibility.
 */
function isSimulationPhysicallyFeasible(
  sim: RigSimulationResult,
  topology: ResolvedRigTopology,
): boolean {
  if (sim.status === 'oom') return false;
  if (!sim.engineCompatible) return false;
  if (sim.estimatedTokPerSec < 0.5) return false;

  // Reject software-dequantized NVFP4 / FP8 weights or FP8 KV on used GPU subset
  if (sim.usedSlotIndices.length > 0) {
    if (sim.config.quantId === 'nvfp4' && !sim.usedPrecision.supportsNvfp4) {
      return false;
    }
    if (sim.config.quantId === 'fp8' && !sim.usedPrecision.supportsFp8) {
      return false;
    }
    if (sim.config.kvPrecisionId === 'fp8' && !sim.usedPrecision.supportsFp8) {
      return false;
    }
  }

  const usableRam = topology.usableHostRamGB;

  // Engine must support SSD Direct I/O if sparse tables or experts spill to SSD
  if (!sim.engine.supportsSsdTableDirectIo) {
    if (sim.nvmeTableGB > 0.1 || sim.ssdOffloadedTableGB > 0.1 || sim.nvmeExpertSpillGB > 0.1) {
      return false;
    }
  }

  if (sim.resolvedOffloadMode === 'cpu_only') {
    // Rig physics already marks cpu_only OOM when totalVramUsedGB > usableHostRamGB
    return sim.overflowGB <= 0.02;
  }

  if (sim.resolvedOffloadMode === 'vram_only') {
    return sim.overflowGB <= 0.02;
  }

  if (sim.resolvedOffloadMode === 'layer_offload') {
    // Dense layers offloaded to Host RAM cannot practically swap to disk pagefile
    if (sim.coldExpertsGB > usableRam + 0.05) {
      return false;
    }
    // Reject degenerate 0-GPU-layer offload disguised as layer_offload
    if (sim.offloadLayersUsed >= sim.model.layers && sim.gpuWeightsGB <= 0.05) {
      return false;
    }
    return true;
  }

  if (sim.resolvedOffloadMode === 'moe_cpu_offload') {
    // Static CPU expert offload (--n-cpu-moe / ik_llama -ot / KTransformers) requires experts resident in Host RAM
    if (sim.nvmeExpertSpillGB > 0.1) {
      return false;
    }
    return true;
  }

  if (sim.resolvedOffloadMode === 'moe_cache') {
    if (sim.ramStreamedKvGB > usableRam * 0.9) {
      return false;
    }
    if (sim.coldExpertsGB > 0.05) {
      // Must retain a meaningful hot expert cache in VRAM
      if (sim.hotExpertCacheGB < 0.15) {
        return false;
      }
      if (sim.nvmeExpertSpillGB > 0.1) {
        // Allow light/moderate NVMe mmap tail spill (e.g. Qwen4 35B IQ2_S on 8 GB GPU + 16 GB RAM),
        // while rejecting extreme multi-hundred-GB SSD thrashing
        const maxPracticalNvmeSpillGB = Math.max(4, usableRam * 0.75);
        if (sim.nvmeExpertSpillGB > maxPracticalNvmeSpillGB || sim.estimatedTokPerSec < 1.5) {
          return false;
        }
      }
    }
    return true;
  }

  return true;
}

function isResidentFit(sim: RigSimulationResult): boolean {
  return labMemoryTier(sim) === 'device';
}

type BlockedTier = 'ram' | 'ssd';

// Keep the least restrictive change that unlocks an otherwise feasible setup.
function memoryFilter(preference: LabMemoryPreference) {
  let blockedTier: BlockedTier | undefined;
  return {
    accepts(sim: RigSimulationResult) {
      if (allowsLabMemory(sim, preference)) return true;
      if (blockedTier !== 'ram') blockedTier = labMemoryTier(sim) === 'ram' ? 'ram' : 'ssd';
      return false;
    },
    get blockedTier() {
      return blockedTier;
    },
  };
}

function blockedMemoryReason(tier: BlockedTier): string {
  return tier === 'ram'
    ? 'Allow system RAM offload to run this setup.'
    : 'Allow SSD spill to run this setup.';
}

function blockedMemoryDiagnostic(
  topology: ResolvedRigTopology,
  tier: BlockedTier,
): CannotFitDiagnostic {
  return {
    blockedTier: tier,
    headline: tier === 'ram' ? 'Needs system RAM offload' : 'Needs SSD spill',
    explanation: blockedMemoryReason(tier),
    minVramNeededGB: null,
    minRamNeededGB: null,
    currentUsableVramGB: topology.totalUsableVramGB,
    currentUsableRamGB: topology.usableHostRamGB,
    suggestedUpgrades: [],
  };
}

function getStreamingMethodLabel(sim: RigSimulationResult): string | null {
  if (isResidentFit(sim)) return null;
  if (sim.topology.isCpuOnlyRig && sim.ssdOffloadedTableGB > 0.05) {
    return `${sim.engine.shortLabel} SSD Direct I/O sparse table`;
  }
  if (sim.resolvedOffloadMode === 'moe_cache') {
    if (sim.engine.id === 'basalt') return 'Basalt 3-tier MoE cache';
    if (sim.engine.id === 'strata') return 'Strata MoE streaming';
    if (sim.engine.id === 'llamacpp') return 'llama.cpp ClassLRU MoE cache';
    if (sim.engine.id === 'exllamav3') return 'ExLlamaV3 MoE VRAM cache';
    return `${sim.engine.shortLabel} dynamic MoE cache`;
  }
  if (sim.resolvedOffloadMode === 'moe_cpu_offload') {
    if (sim.engine.id === 'ktransformers') return 'KTransformers AMX/AVX-512 MoE offload';
    if (sim.engine.id === 'ik_llamacpp') return 'ik_llama.cpp -ot MoE CPU offload';
    if (sim.topology.rig.cpuExpertLayers === 'gate') return 'llama.cpp expert gates on CPU';
    return sim.moeOffloadLayersUsed >= sim.model.layers
      ? 'llama.cpp --cpu-moe offload' : 'llama.cpp --n-cpu-moe offload';
  }
  if (sim.resolvedOffloadMode === 'layer_offload') {
    return `${sim.engine.shortLabel} hybrid CPU+GPU layer offload`;
  }
  if (sim.offloadedTableGB > 0.05 || sim.ssdOffloadedTableGB > 0.05) {
    return `${sim.engine.shortLabel} sparse lookup table offload`;
  }
  if (sim.resolvedOffloadMode === 'cpu_only') {
    return `${sim.engine.shortLabel} host RAM execution`;
  }
  return `${sim.engine.shortLabel} hybrid streaming`;
}

// -----------------------------------------------------------------------------
// Plain-English Physics Explanations (Zero Em Dashes)
// -----------------------------------------------------------------------------

function formatSpecSuffix(sim: RigSimulationResult): string {
  if (sim.speculative.effectiveMode === 'off') return '';
  const tag =
    sim.speculative.effectiveMode === 'dflash'
      ? sim.engine.speculative.supportsDflash2
        ? 'DFlash2'
        : 'DFlash'
      : 'MTP';
  return ` + ${tag} (${sim.speculative.netMultiplier}x)`;
}

function formatPlacementSummary(sim: RigSimulationResult): string {
  const placement = classifyRigPlacement(sim);
  if (placement.kind === 'vram_plus_ram_table') {
    return `with core weights 100% in VRAM and ${round1(sim.ramResidentTableGB)} GiB ${placement.tableShortName} in ${sim.topology.ramGen.toUpperCase()}`;
  }
  if (placement.kind === 'vram_plus_ssd_table') {
    const ssdTable = round1(Math.max(sim.nvmeTableGB, sim.ssdOffloadedTableGB));
    return `with core weights 100% in VRAM and ${ssdTable} GiB ${placement.tableShortName} on ${sim.topology.storageSpec.shortLabel}`;
  }
  if (sim.topology.isCpuOnlyRig) {
    return `in ${round1(sim.topology.rawHostRamGB)} GB host RAM`;
  }
  if (sim.topology.isUnifiedRig) {
    return placement.kind === 'unified_plus_ssd_table'
      ? `in unified memory with ${round1(Math.max(sim.nvmeTableGB, sim.ssdOffloadedTableGB))} GB ${placement.tableShortName} on ${sim.topology.storageSpec.shortLabel}`
      : 'in unified memory';
  }
  if (sim.resolvedOffloadMode === 'vram_only') {
    if (sim.fastSubsetActive && sim.usedSlotIndices.length === 1) {
      return `on GPU ${sim.usedSlotIndices[0] + 1}`;
    }
    if (sim.parallelismMode === 'tensor_parallel') {
      return `across ${sim.usedSlotIndices.length} GPUs via Tensor Parallel`;
    }
    if (sim.parallelismMode === 'pipeline_split') {
      return sim.devicePlan?.host
        ? `across ${sim.usedSlotIndices.length} GPUs with ${sim.requiredHostRamGB} GiB of host allocations`
        : `packed fastest-first across ${sim.usedSlotIndices.length} GPUs`;
    }
    return sim.singleLlama
      ? `with the input embedding and buffers in host RAM (${sim.requiredHostRamGB} GiB)`
      : '100% resident in VRAM';
  }
  if (sim.resolvedOffloadMode === 'moe_cache') {
    const hitPct = Math.round(sim.expertCacheHitRate * 100);
    return `with ${round1(sim.hotExpertCacheGB)} GiB hot MoE cache (${hitPct}% hit rate)`;
  }
  if (sim.resolvedOffloadMode === 'moe_cpu_offload') {
    return `with routed MoE experts offloaded to host RAM (${round1(sim.requiredHostRamGB)} GB)`;
  }
  if (sim.resolvedOffloadMode === 'layer_offload') {
    return `with ${sim.offloadLayersUsed}/${sim.model.layers} layers offloaded to host RAM`;
  }
  return 'in host RAM';
}

function formatEngineQuantPair(sim: RigSimulationResult): string {
  const eng = sim.engine.shortLabel;
  const q = sim.effectiveQuantLabel;
  if (q.toLowerCase().startsWith(eng.toLowerCase())) {
    return q;
  }
  return `${eng} ${q}`;
}

export function buildWhyItWon(
  role: RecipeRole,
  sim: RigSimulationResult,
  opts: {
    readonly minUsableTokPerSec: number;
    readonly qualityFloorRelaxed: boolean;
    readonly speedFloorRelaxed: boolean;
  },
): string {
  const engineQuant = formatEngineQuantPair(sim);
  const specText = formatSpecSuffix(sim);
  const placeText = formatPlacementSummary(sim);
  const ctxText = formatContextLabel(sim.maxSafeContextTokens);

  if (role === 'max_speed') {
    if (opts.qualityFloorRelaxed) {
      return `${engineQuant}${specText} is the fastest fitting setup at ${sim.estimatedTokPerSec} tok/s (${sim.ttftSeconds}s TTFT) ${placeText}. It uses extra compression, which may reduce quality.`;
    }
    const precisionNote =
      sim.sparseTableGB > 0.05 && Math.abs(sim.effectiveBpw - sim.activeDecodeBpw) > 0.35
        ? `${sim.effectiveQuantLabel} core weights (${round2(sim.effectiveBpw)} bpw effective avg incl. lookup table)`
        : `${round2(sim.effectiveBpw)} bpw precision`;
    return `${engineQuant}${specText} is estimated at ${sim.estimatedTokPerSec} tok/s (${sim.ttftSeconds}s TTFT) ${placeText} while preserving ${precisionNote}.`;
  }

  if (role === 'best_quality') {
    const tier = getQualityTierLabel(sim.config.quantId, sim.model);
    if (opts.speedFloorRelaxed) {
      return `${engineQuant} (${tier}, ${sim.config.kvPrecisionId.toUpperCase()} KV) preserves maximum fidelity at ${sim.estimatedTokPerSec} tok/s ${placeText} (no fitting option met the ${opts.minUsableTokPerSec} tok/s floor).`;
    }
    const target =
      opts.minUsableTokPerSec > 0 ? ` (meets the ${opts.minUsableTokPerSec} tok/s target)` : '';
    return `${engineQuant} (${tier}, ${sim.config.kvPrecisionId.toUpperCase()} KV) maximizes precision ${placeText} while holding ${sim.estimatedTokPerSec} tok/s${target}.`;
  }

  // max_context
  if (sim.config.kvStreaming && sim.engine.supportsKvRamStreaming && sim.resolvedOffloadMode === 'moe_cache') {
    const activeNote =
      sim.config.contextLength > 32768
        ? 'with --kv-streaming on offloads cold KV beyond 32K to host RAM'
        : 'enables --kv-streaming beyond 32K in host RAM';
    return `${engineQuant} ${activeNote}, unlocking up to ${ctxText} context at ${sim.estimatedTokPerSec} tok/s.`;
  }
  const kvTag = sim.config.kvPrecisionId.toUpperCase();
  return `${engineQuant} with ${kvTag} KV cache stretches safe context to ${ctxText} (${round2(sim.kvCacheGB)} GB KV at target length) while sustaining ${sim.estimatedTokPerSec} tok/s.`;
}

// Use the same placement in search, ranking and the fallback diagnostic.
// Fixed files can use a CPU prefix on a supported discrete CUDA rig.
// Keep other multi-device backends on their existing resident policy.
function initialOffloadMode(topology: ResolvedRigTopology, model: ModelPreset): OffloadMode {
  if (topology.isCpuOnlyRig) return 'cpu_only';
  if (topology.isUnifiedRig) return 'vram_only';
  if (model.gguf && topology.activeGpuSlots.length > 1 && !supportsOrderedCudaRig(topology))
    return 'vram_only';
  return 'auto';
}

function buildCannotFitDiagnostic(
  rig: RigSpec,
  topology: ResolvedRigTopology,
  model: ModelPreset,
  targetContext: number,
  batchSize: number,
): CannotFitDiagnostic {
  if (model.basalt) {
    const probe = simulateRigRun(rig, model, {
      engineId: 'basalt', quantId: 'native', kvPrecisionId: 'q4', batchSize,
      contextLength: targetContext, speculativeMode: 'off', offloadMode: 'auto',
    });
    const ramShort = probe.requiredHostRamGB > topology.usableHostRamGB;
    return {
      ...(probe.unsupportedReason && { unsupportedReason: probe.unsupportedReason }),
      headline: 'No matching setup for this Basalt file.',
      explanation: probe.unsupportedReason ?? (ramShort
        ? 'The full routed expert pool and streamed cache must fit in system RAM.'
        : 'This file fixes the engine and weight precision. Try a shorter context or allow system RAM.'),
      minVramNeededGB: null,
      minRamNeededGB: ramShort ? probe.requiredHostRamGB : null,
      currentUsableVramGB: round2(topology.totalUsableVramGB),
      currentUsableRamGB: round2(topology.usableHostRamGB),
      suggestedUpgrades: [],
    };
  }
  if (model.gguf) {
    // A fixed artifact cannot be shrunk by substituting an unrelated IQ2 file.
    // Re-evaluate a concrete low-cache placement even when the search pruned it.
    const probe = simulateRigRun(rig, model, {
      engineId: 'llamacpp',
      quantId: model.gguf.quantId,
      batchSize,
      kvPrecisionId: model.headDim % 32 === 0 ? 'q4' : 'fp16',
      contextLength: targetContext,
      offloadMode: initialOffloadMode(topology, model),
      speculativeMode: 'off',
    });
    const unsupported = probe.unsupportedReason;
    const storage = `${model.gguf.quantLabel ?? model.gguf.quantId.toUpperCase()} weights occupy ${round2((model.gguf.payloadBytes - (model.gguf.skippedDraftBytes ?? 0)) / GIB)} GiB before device overhead.`;
    const hostShort = probe.hostMemory?.status === 'oom';
    const capacity = hostShort
      ? 'usable host RAM'
      : topology.isUnifiedRig || topology.isCpuOnlyRig
        ? 'available memory'
        : 'available GPU memory';
    const reason =
      probe.status === 'oom'
        ? `The tested placement with ${probe.config.kvPrecisionId.toUpperCase()} KV exceeds ${capacity}.`
        : 'No tested placement met the current solver requirements.';
    return {
      ...(unsupported && { unsupportedReason: unsupported }),
      headline: unsupported
        ? 'This GGUF setup is unsupported.'
        : 'No recommended setup for this GGUF file.',
      explanation: unsupported ?? `${storage} ${reason}`,
      minVramNeededGB: null,
      minRamNeededGB: null,
      currentUsableVramGB: round2(topology.totalUsableVramGB),
      currentUsableRamGB: round2(topology.usableHostRamGB),
      suggestedUpgrades:
        !unsupported &&
        probe.maxSafeContextTokens >= 512 &&
        probe.maxSafeContextTokens < targetContext
          ? [
              `Try a context of ${probe.maxSafeContextTokens} tokens with the same file and placement.`,
            ]
          : [],
    };
  }
  const iq2Buckets = computeLabWeightBuckets(model, 'iq2_s');
  const q4Buckets = computeLabWeightBuckets(model, 'q4_k_m');
  const minKvQ4 = computeKvCacheGB(model, targetContext, batchSize, 'q4');

  const minVramNeededGB = topology.isCpuOnlyRig
    ? 0
    : model.isMoE && !topology.isUnifiedRig
      ? round1(iq2Buckets.nonExpertWeightsGB + minKvQ4 + 1.8)
      : round1(iq2Buckets.totalWeightsGB + minKvQ4 + 1.2);

  const minRamNeededGB = topology.isCpuOnlyRig
    ? round1(iq2Buckets.totalWeightsGB + minKvQ4 + 4.0)
    : model.isMoE && !topology.isUnifiedRig
      ? round1(iq2Buckets.routedExpertsGB + iq2Buckets.sparseTableGB + 6.0)
      : round1(Math.max(0, iq2Buckets.totalWeightsGB - topology.totalUsableVramGB) + minKvQ4 + 4.0);

  const q4TotalGB = round1(q4Buckets.totalWeightsGB);
  const iq2TotalGB = round1(iq2Buckets.totalWeightsGB);

  const headline = `${model.shortName} (${model.totalParamsB}B) cannot fit on this rig at ${formatContextLabel(targetContext)} context.`;
  const explanation = topology.isCpuOnlyRig
    ? `Even compressed to IQ2_S (${iq2TotalGB} GB weights + ${round2(minKvQ4)} GB Q4 KV), the model exceeds your ${round1(topology.usableHostRamGB)} GB usable host RAM (${round1(topology.rawHostRamGB)} GB installed).`
    : topology.isUnifiedRig
      ? `Even at IQ2_S (${iq2TotalGB} GB weights + ${round2(minKvQ4)} GB Q4 KV), the footprint exceeds your ${round1(topology.totalUsableVramGB)} GB usable unified memory pool.`
      : model.isMoE
        ? `Even at IQ2_S (${iq2TotalGB} GB total, ${round1(iq2Buckets.nonExpertWeightsGB)} GB non-expert backbone + ${round1(iq2Buckets.routedExpertsGB)} GB routed experts), this rig (${round1(topology.totalUsableVramGB)} GB usable VRAM and ${round1(topology.usableHostRamGB)} GB usable host RAM) lacks enough memory to pin the backbone and stream experts without severe thrashing.`
        : `Even at IQ2_S (${iq2TotalGB} GB weights + ${round2(minKvQ4)} GB Q4 KV), the model overflows your combined ${round1(topology.totalUsableVramGB)} GB usable VRAM and ${round1(topology.usableHostRamGB)} GB usable host RAM.`;

  const suggestedUpgrades: string[] = [];
  if (topology.isCpuOnlyRig) {
    suggestedUpgrades.push(
      `Upgrade system memory to at least ${Math.ceil(minRamNeededGB / 16) * 16} GB RAM (or ${Math.ceil((q4TotalGB + 8) / 32) * 32} GB for Q4_K_M quality).`,
    );
  } else if (topology.isUnifiedRig) {
    suggestedUpgrades.push(
      `Step up to a unified memory system with at least ${Math.ceil(minVramNeededGB / 32) * 32} GB total memory (or enable higher Metal wired limit if close).`,
    );
  } else {
    if (minVramNeededGB > topology.totalUsableVramGB) {
      suggestedUpgrades.push(
        `Upgrade GPU VRAM to at least ${Math.ceil(minVramNeededGB / 8) * 8} GB usable VRAM to hold the pinned model backbone and KV cache.`,
      );
    }
    if (minRamNeededGB > topology.usableHostRamGB) {
      suggestedUpgrades.push(
        `Expand host system RAM to at least ${Math.ceil(minRamNeededGB / 32) * 32} GB to keep offloaded ${model.isMoE ? 'MoE experts' : 'layers'} resident without disk thrashing (Q4_K_M needs ~${round1(q4TotalGB)} GB total).`,
      );
    }
  }
  if (targetContext > 8192) {
    suggestedUpgrades.push(
      `Try lowering target context from ${formatContextLabel(targetContext)} to 4K or 8K if KV cache pushed VRAM over the limit.`,
    );
  }
  suggestedUpgrades.push(
    `Compare monthly bare-metal GPU or high-RAM EPYC servers in Mode 3, or browse smaller fitting models for your rig in Mode 2.`,
  );

  return {
    headline,
    explanation,
    minVramNeededGB,
    minRamNeededGB,
    currentUsableVramGB: round2(topology.totalUsableVramGB),
    currentUsableRamGB: round2(topology.usableHostRamGB),
    suggestedUpgrades,
  };
}

// -----------------------------------------------------------------------------
// Mode 1: solveOptimalRecipes
// -----------------------------------------------------------------------------

export function solveOptimalRecipes(
  rig: RigSpec,
  model: ModelPreset,
  opts?: Mode1SolveOptions,
): Mode1SolveResult {
  const targetContext = Math.max(
    512,
    Math.min(model.maxContext, Math.round(opts?.targetContext ?? model.defaultContext ?? 16384)),
  );
  const promptTokens = Math.max(
    1,
    Math.min(targetContext, Math.round(opts?.promptTokens ?? Math.min(2048, targetContext))),
  );
  const batchSize = Math.max(1, Math.round(opts?.batchSize ?? 1));
  const minUsableTokPerSec = Math.max(0, opts?.minUsableTokPerSec ?? 15);
  const speculativePreference: SpeculativePreference = opts?.speculativePreference ?? 'auto';
  const speculativeWorkload: SpeculativeWorkload = opts?.speculativeWorkload ?? 'code';
  const includeAllCandidates = opts?.includeAllCandidates ?? true;

  const resolvedOpts: ResolvedMode1Options = {
    memoryPreference: opts?.memoryPreference ?? 'ssd',
    targetContext,
    promptTokens,
    batchSize,
    minUsableTokPerSec,
    speculativePreference,
    speculativeWorkload,
    includeAllCandidates,
  };

  const topology = resolveRigTopology(rig);
  const eligibleEngines = getEligibleEnginesForTopology(topology, false);
  const anySlotSupportsFp8 = topology.activeGpuSlots.some((s) => s.gpu.supportsFp8);
  const anySlotSupportsNvfp4 = topology.activeGpuSlots.some((s) => s.gpu.supportsNvfp4);
  const anySlotSupportsMxfp4 = topology.activeGpuSlots.some((s) => s.gpu.supportsMxfp4);

  const totalVramCap = topology.totalUsableVramGB;
  const totalSystemBudget = topology.isCpuOnlyRig
    ? topology.usableHostRamGB
    : topology.totalUsableVramGB + topology.usableHostRamGB;

  // Cache weight buckets per LabQuantId so each quant is sized at most once
  const bucketCache = new Map<LabQuantId, WeightBuckets>();
  const getBuckets = (q: LabQuantId): WeightBuckets => {
    let b = bucketCache.get(q);
    if (!b) {
      b = computeLabWeightBuckets(model, q);
      bucketCache.set(q, b);
    }
    return b;
  };

  // Precompute minimal Q4/FP16 KV footprints for quick pruning
  const minPossibleKvGB = computeKvCacheGB(model, targetContext, batchSize, 'q4');

  const feasibleSims: RigSimulationResult[] = [];
  const memory = memoryFilter(resolvedOpts.memoryPreference);
  let evaluatedCount = 0;

  const evalConfig = (config: RigRunConfig): RigSimulationResult | null => {
    evaluatedCount++;
    const sim = simulateRigRun(rig, model, config);
    if (!isSimulationPhysicallyFeasible(sim, topology)) {
      return null;
    }
    if (!memory.accepts(sim)) return null;
    feasibleSims.push(sim);
    return sim;
  };

  for (const engine of eligibleEngines) {
    const quants = getCandidateQuantsForEngine(
      engine,
      model,
      anySlotSupportsFp8,
      anySlotSupportsNvfp4,
      anySlotSupportsMxfp4,
    );
    const kvList = getCandidateKvPrecisionsForEngine(engine, anySlotSupportsFp8, model);
    const canOffloadLayers = !topology.isCpuOnlyRig && !topology.isUnifiedRig && engine.supportsCpuLayerOffload;
    const canStreamMoe =
      model.isMoE &&
      !topology.isCpuOnlyRig &&
      !topology.isUnifiedRig &&
      (engine.supportsDynamicMoeCache || engine.supportsMoeExpertOffload);

    for (const quantId of quants) {
      const buckets = isQwenBasalt(model, engine.id) ? computeLabWeightBuckets(model, quantId, engine.id) : getBuckets(quantId);
      const tableReducible =
        engine.supportsTablePlacement &&
        buckets.sparseTableGB > 0 &&
        ((!topology.isCpuOnlyRig && !topology.isUnifiedRig) || engine.supportsSsdTableDirectIo)
          ? buckets.sparseTableGB
          : 0;

      // Fast capacity pruning before invoking simulateRigRun
      if (topology.isCpuOnlyRig) {
        if (buckets.totalWeightsGB - (engine.supportsSsdTableDirectIo ? buckets.sparseTableGB : 0) + minPossibleKvGB > topology.usableHostRamGB * 1.02) {
          continue;
        }
      } else if (topology.isUnifiedRig) {
        if (buckets.totalWeightsGB - (engine.supportsSsdTableDirectIo ? buckets.sparseTableGB : 0) + minPossibleKvGB > totalVramCap * 1.02) {
          continue;
        }
      } else if (!canOffloadLayers && !canStreamMoe) {
        if (buckets.totalWeightsGB - tableReducible + minPossibleKvGB > totalVramCap * 1.02) {
          continue;
        }
      } else if (canStreamMoe) {
        // Non-expert backbone must fit in VRAM (unless engine also supports dense layer offload)
        if (!canOffloadLayers && buckets.nonExpertWeightsGB + minPossibleKvGB * 0.15 > totalVramCap * 1.03) {
          continue;
        }
        const maxPracticalRamAndSpill =
          totalVramCap +
          topology.usableHostRamGB +
          (engine.supportsDynamicMoeCache && engine.supportsSsdTableDirectIo
            ? Math.max(4, topology.usableHostRamGB * 0.75)
            : 0);
        if (buckets.totalWeightsGB - tableReducible > maxPracticalRamAndSpill * 1.05) {
          continue;
        }
      } else if (canOffloadLayers) {
        if (buckets.totalWeightsGB - tableReducible + minPossibleKvGB > totalSystemBudget * 1.03) {
          continue;
        }
      }

      // Offload modes to sweep for this (engine, quant)
      const offloadModes: OffloadMode[] = [
        engine.id === 'llamacpp' && topology.rig.cpuExpertLayers !== undefined && model.isMoE
          ? 'moe_cpu_offload' : initialOffloadMode(topology, model),
      ];

      // For llama.cpp on MoE rigs overflowing VRAM, also explore static --n-cpu-moe alongside dynamic ClassLRU
      if (
        engine.id === 'llamacpp' &&
        model.isMoE &&
        !topology.isCpuOnlyRig &&
        !topology.isUnifiedRig &&
        topology.rig.cpuExpertLayers === undefined &&
        buckets.totalWeightsGB > totalVramCap * 0.92 &&
        buckets.routedExpertsGB <= topology.usableHostRamGB
      ) {
        offloadModes.push('moe_cpu_offload');
      }

      // Determine whether sparse table offload is needed for unified/CPU Direct I/O or tight discrete VRAM
      const needSsdTableOnUnifiedOrCpu =
        (topology.isUnifiedRig || topology.isCpuOnlyRig) &&
        buckets.sparseTableGB > 0 &&
        engine.supportsSsdTableDirectIo &&
        buckets.totalWeightsGB + minPossibleKvGB >
          (topology.isCpuOnlyRig ? topology.usableHostRamGB : totalVramCap) * 0.96;
      const needTableOffloadOnDiscrete =
        engine.supportsTablePlacement &&
        !topology.isUnifiedRig &&
        !topology.isCpuOnlyRig &&
        buckets.sparseTableGB > 0 &&
        buckets.totalWeightsGB + minPossibleKvGB > totalVramCap * 0.95;

      for (const offloadMode of offloadModes) {
        // Pick smart KV subset: always test highest quality KV ('fp16') and lowest ('q4' or 'fp8'), plus 'q8' if helpful
        const kvsToTest: KvPrecisionId[] = [];
        const highestKv = kvList[0];
        const lowestKv = kvList[kvList.length - 1];
        kvsToTest.push(highestKv);
        if (kvList.includes('q8') && highestKv !== 'q8' && lowestKv !== 'q8') {
          kvsToTest.push('q8');
        } else if (kvList.includes('fp8') && highestKv !== 'fp8' && lowestKv !== 'fp8') {
          kvsToTest.push('fp8');
        }
        if (lowestKv !== highestKv) {
          kvsToTest.push(lowestKv);
        }

        let highestKvHitMaxCtx = false;

        for (const kvPrecisionId of kvsToTest) {
          // If highest KV already hit model.maxContext with tiny KV overhead, skip middle KV (still test lowest for max_context diversity)
          if (
            highestKvHitMaxCtx &&
            kvPrecisionId !== highestKv &&
            kvPrecisionId !== lowestKv
          ) {
            continue;
          }

          const baseConfig: RigRunConfig = {
            engineId: engine.id,
            quantId,
            kvPrecisionId,
            contextLength: targetContext,
            promptTokens,
            batchSize,
            offloadMode,
            offloadTables:
              topology.isUnifiedRig || topology.isCpuOnlyRig
                ? needSsdTableOnUnifiedOrCpu
                : needTableOffloadOnDiscrete,
            kvStreaming: false,
            speculativeMode: 'off',
            speculativeWorkload,
          };

          const specModesToTest: SpeculativeMode[] = [];
          if (speculativePreference === 'off') {
            specModesToTest.push('off');
          } else if (speculativePreference === 'mtp') {
            specModesToTest.push(model.mtpHeads > 0 && engine.speculative.supportsMtp ? 'mtp' : 'off');
          } else if (speculativePreference === 'dflash') {
            specModesToTest.push(model.supportsDflash && engine.speculative.supportsDflash ? 'dflash' : 'off');
          } else {
            // 'auto': always evaluate baseline OFF plus any supported MTP / DFlash so tight-cache degradation is honestly detected
            specModesToTest.push('off');
            if (model.mtpHeads > 0 && engine.speculative.supportsMtp) {
              specModesToTest.push('mtp');
            }
            if (model.supportsDflash && engine.speculative.supportsDflash) {
              specModesToTest.push('dflash');
            }
          }

          let basePassed: RigSimulationResult | null = null;
          for (let sIdx = 0; sIdx < specModesToTest.length; sIdx++) {
            const specMode = specModesToTest[sIdx];
            // If baseline OFF failed on VRAM/RAM, speculative mode (which adds head VRAM) cannot rescue it
            if (sIdx > 0 && specModesToTest[0] === 'off' && !basePassed) {
              break;
            }
            const sim = evalConfig({
              ...baseConfig,
              speculativeMode: specMode,
            });
            if (sIdx === 0) {
              basePassed = sim;
              if (
                sim &&
                kvPrecisionId === highestKv &&
                (!model.gguf || isResidentFit(sim)) &&
                sim.maxSafeContextTokens >= model.maxContext &&
                sim.kvCacheGB < sim.totalWeightsGB * 0.1
              ) {
                highestKvHitMaxCtx = true;
              }
            }
          }

          // Explore Strata / Basalt --kv-streaming when engine supports elastic KV streaming on MoE
          if (
            engine.supportsKvRamStreaming &&
            model.isMoE &&
            !topology.isCpuOnlyRig &&
            !topology.isUnifiedRig &&
            kvPrecisionId === lowestKv &&
            (!basePassed || basePassed.maxSafeContextTokens < model.maxContext) &&
            topology.usableHostRamGB >= 16
          ) {
            const preferredSpec: SpeculativeMode =
              speculativePreference === 'dflash' && model.supportsDflash && engine.speculative.supportsDflash
                ? 'dflash'
                : speculativePreference === 'mtp' && model.mtpHeads > 0 && engine.speculative.supportsMtp
                  ? 'mtp'
                  : 'off';
            evalConfig({
              ...baseConfig,
              kvStreaming: true,
              speculativeMode: preferredSpec,
            });
          }
        }
      }
    }
  }

  // Zero feasible configurations -> honest diagnostic
  if (feasibleSims.length === 0) {
    return {
      topology,
      model,
      options: resolvedOpts,
      recipes: [],
      allCandidates: [],
      evaluatedCount,
      feasibleCount: 0,
      cannotFitDiagnostic: memory.blockedTier
        ? blockedMemoryDiagnostic(topology, memory.blockedTier)
        : buildCannotFitDiagnostic(rig, topology, model, targetContext, batchSize),
    };
  }

  // Deduplicate exact 5-tuples for the general candidate table, preserving best representative per 5-tuple
  const bestByKey = new Map<string, RigSimulationResult>();
  for (const sim of feasibleSims) {
    const key = getRecipeConfigKey(sim);
    const existing = bestByKey.get(key);
    if (!existing) {
      bestByKey.set(key, sim);
    } else {
      const betterSpeed = sim.estimatedTokPerSec > existing.estimatedTokPerSec + 0.05;
      const tiedSpeedBetterCtx =
        Math.abs(sim.estimatedTokPerSec - existing.estimatedTokPerSec) <= 0.05 &&
        sim.maxSafeContextTokens > existing.maxSafeContextTokens;
      if (betterSpeed || tiedSpeedBetterCtx) {
        bestByKey.set(key, sim);
      }
    }
  }

  const dedupedPool = [...bestByKey.values()];
  const usedKeys = new Set<string>();
  const recipes: OptimalRecipe[] = [];

  // ── Role 1: max_speed ("Fastest Usable") ──
  // Honor the visitor's speed target before applying the preferred precision
  // floor. A below-target candidate must never exclude every qualifying one.
  const onTarget = feasibleSims.filter((s) => s.estimatedTokPerSec >= minUsableTokPerSec);
  const candidates = onTarget.length ? onTarget : feasibleSims;
  const preferred = candidates.filter(
    (s) => meetsSpeedQualityFloor(s) && s.estimatedTokPerSec >= Math.min(minUsableTokPerSec, 5),
  );
  const speedPool = preferred.length ? preferred : candidates;

  const maxSpeedSim = fastestSimulation(speedPool, model);
  const speedFloorRelaxedQuality = !meetsSpeedQualityFloor(maxSpeedSim);
  usedKeys.add(getRecipeConfigKey(maxSpeedSim));
  recipes.push({
    role: 'max_speed',
    title: 'Max Speed',
    qualityTierLabel: getQualityTierLabel(maxSpeedSim.config.quantId, model),
    whyItWon: buildWhyItWon('max_speed', maxSpeedSim, {
      minUsableTokPerSec,
      qualityFloorRelaxed: speedFloorRelaxedQuality,
      speedFloorRelaxed: !onTarget.length,
    }),
    qualityFloorRelaxed: speedFloorRelaxedQuality,
    speedFloorRelaxed: !onTarget.length,
    simulation: maxSpeedSim,
  });

  // ── Role 2: best_quality ("Best Quality") ──
  const remainingForQuality = feasibleSims.filter((s) => !usedKeys.has(getRecipeConfigKey(s)));
  if (remainingForQuality.length > 0) {
    const tierA = remainingForQuality.filter((s) => s.estimatedTokPerSec >= minUsableTokPerSec);
    const tierB = remainingForQuality.filter((s) => s.estimatedTokPerSec >= 3);
    let qualPool: RigSimulationResult[];
    let speedFloorRelaxed = false;
    if (tierA.length > 0) {
      qualPool = tierA;
    } else if (tierB.length > 0) {
      qualPool = tierB;
      speedFloorRelaxed = true;
    } else {
      qualPool = remainingForQuality;
      speedFloorRelaxed = true;
    }

    const sortedQual = [...qualPool].sort((a, b) => {
      const qa = getEffectiveQualityRank(a.config.quantId, model);
      const qb = getEffectiveQualityRank(b.config.quantId, model);
      if (qb !== qa) return qb - qa;

      const kva = KV_QUALITY_RANK[a.config.kvPrecisionId];
      const kvb = KV_QUALITY_RANK[b.config.kvPrecisionId];
      if (kvb !== kva) return kvb - kva;

      // Prefer zero SSD spill
      const ssdA = getSsdSpillGB(a) > 0.1 ? 1 : 0;
      const ssdB = getSsdSpillGB(b) > 0.1 ? 1 : 0;
      if (ssdA !== ssdB) return ssdA - ssdB;

      // Prefer fit over tight
      if (a.status !== b.status) return a.status === 'fit' ? -1 : 1;

      if (b.estimatedTokPerSec !== a.estimatedTokPerSec) {
        return b.estimatedTokPerSec - a.estimatedTokPerSec;
      }
      return a.ttftSeconds - b.ttftSeconds;
    });

    const bestQualitySim = sortedQual[0];
    usedKeys.add(getRecipeConfigKey(bestQualitySim));
    recipes.push({
      role: 'best_quality',
      title: 'Best Quality',
      qualityTierLabel: getQualityTierLabel(bestQualitySim.config.quantId, model),
      whyItWon: buildWhyItWon('best_quality', bestQualitySim, {
        minUsableTokPerSec,
        qualityFloorRelaxed: !meetsSpeedQualityFloor(bestQualitySim),
        speedFloorRelaxed,
      }),
      qualityFloorRelaxed: !meetsSpeedQualityFloor(bestQualitySim),
      speedFloorRelaxed,
      simulation: bestQualitySim,
    });
  }

  // ── Role 3: max_context ("Max Context") ──
  const remainingForContext = feasibleSims.filter((s) => !usedKeys.has(getRecipeConfigKey(s)));
  if (remainingForContext.length > 0) {
    // Prefer candidates that stay reasonably responsive when achieving near-maximum context
    const maxCtxOverall = Math.max(...remainingForContext.map((s) => s.maxSafeContextTokens));
    const nearPeakCtx = remainingForContext.filter(
      (s) => s.maxSafeContextTokens >= maxCtxOverall * 0.95,
    );
    const usableNearPeak = nearPeakCtx.filter(
      (s) => s.estimatedTokPerSec >= Math.min(minUsableTokPerSec, 10),
    );
    const contextPool = usableNearPeak.length > 0 ? usableNearPeak : nearPeakCtx;

    const sortedCtx = [...contextPool].sort((a, b) => {
      if (b.maxSafeContextTokens !== a.maxSafeContextTokens) {
        return b.maxSafeContextTokens - a.maxSafeContextTokens;
      }
      // At identical max context (e.g. both reach model.maxContext), prefer smaller KV footprint (more batch headroom)
      // combined with strong speed and acceptable quality
      const accA = meetsSpeedQualityFloor(a) ? 1 : 0;
      const accB = meetsSpeedQualityFloor(b) ? 1 : 0;
      if (accB !== accA) return accB - accA;

      const resA = isResidentFit(a) ? 1 : 0;
      const resB = isResidentFit(b) ? 1 : 0;
      if (resB !== resA) return resB - resA;

      // Prefer lower KV cache footprint if both already hit model.maxContext (differentiates from FP16-KV quality pick)
      if (a.maxSafeContextTokens >= model.maxContext && b.maxSafeContextTokens >= model.maxContext) {
        if (Math.abs(a.kvCacheGB - b.kvCacheGB) > 0.25) {
          return a.kvCacheGB - b.kvCacheGB;
        }
      }

      if (Math.abs(b.estimatedTokPerSec - a.estimatedTokPerSec) > 0.5) {
        return b.estimatedTokPerSec - a.estimatedTokPerSec;
      }
      return getEffectiveQualityRank(b.config.quantId, model) - getEffectiveQualityRank(a.config.quantId, model);
    });

    const maxContextSim = sortedCtx[0];
    usedKeys.add(getRecipeConfigKey(maxContextSim));
    recipes.push({
      role: 'max_context',
      title: 'Max Context',
      qualityTierLabel: getQualityTierLabel(maxContextSim.config.quantId, model),
      whyItWon: buildWhyItWon('max_context', maxContextSim, {
        minUsableTokPerSec,
        qualityFloorRelaxed: !meetsSpeedQualityFloor(maxContextSim),
        speedFloorRelaxed: maxContextSim.estimatedTokPerSec < minUsableTokPerSec,
      }),
      qualityFloorRelaxed: !meetsSpeedQualityFloor(maxContextSim),
      speedFloorRelaxed: maxContextSim.estimatedTokPerSec < minUsableTokPerSec,
      simulation: maxContextSim,
    });
  }

  // Build sorted allCandidates table (always ensuring the selected recipe simulations are represented)
  let allCandidates: RigSimulationResult[] = [];
  if (includeAllCandidates) {
    const mergedByKey = new Map<string, RigSimulationResult>();
    for (const c of dedupedPool) {
      mergedByKey.set(getRecipeConfigKey(c), c);
    }
    for (const r of recipes) {
      mergedByKey.set(getRecipeConfigKey(r.simulation), r.simulation);
    }
    const sortedAll = [...mergedByKey.values()].sort((a, b) => {
      if (b.estimatedTokPerSec !== a.estimatedTokPerSec) {
        return b.estimatedTokPerSec - a.estimatedTokPerSec;
      }
      const qa = getEffectiveQualityRank(a.config.quantId, model);
      const qb = getEffectiveQualityRank(b.config.quantId, model);
      if (qb !== qa) return qb - qa;
      return b.maxSafeContextTokens - a.maxSafeContextTokens;
    });
    const topSet = sortedAll.slice(0, 24);
    const topKeys = new Set(topSet.map((c) => getRecipeConfigKey(c)));
    for (const r of recipes) {
      const k = getRecipeConfigKey(r.simulation);
      if (!topKeys.has(k)) {
        topSet.push(r.simulation);
        topKeys.add(k);
      }
    }
    allCandidates = topSet;
  }

  return {
    topology,
    model,
    options: resolvedOpts,
    recipes,
    allCandidates,
    evaluatedCount,
    feasibleCount: feasibleSims.length,
  };
}

// -----------------------------------------------------------------------------
// Mode 1 Companion: compareAllRuntimesForRig (All 11 Audited Engines)
// -----------------------------------------------------------------------------

function formatIneligibleRuntimeReason(
  engine: InferenceEngineSpec,
  topology: ResolvedRigTopology,
): string {
  const fullElig = topology.engineEligibility[engine.id];
  const requiresLinuxOnly =
    engine.supportedOs.length > 0 &&
    engine.supportedOs.every((o) => o === 'linux_headless' || o === 'linux_desktop');

  if (topology.isCpuOnlyRig) {
    if (engine.requiresAppleSilicon) {
      return 'Requires Apple Silicon (macOS Metal)';
    }
    if (engine.requiresBlackwell) {
      return 'Requires NVIDIA Blackwell GPU (RTX 50-series / B200)';
    }
    if (engine.requiresDiscreteGpu || !engine.supportedVendors.includes('cpu')) {
      return 'Requires a compatible GPU (no CPU-only mode)';
    }
    if (!engine.supportedOs.includes(topology.osSpec.id)) {
      return requiresLinuxOnly
        ? 'Requires Linux'
        : `Does not support ${topology.osSpec.shortLabel}`;
    }
  } else {
    const activeSlots = topology.activeGpuSlots;
    const hasApple = activeSlots.every((s) => Boolean(s.gpu.isAppleSilicon));
    const hasBlackwell = activeSlots.every(
      (s) => s.gpu.arch === 'blackwell' || s.gpu.arch === 'grace_blackwell',
    );
    const hasUnifiedOnly = activeSlots.every((s) => s.isUnified);
    const supportedOnAnySlot = activeSlots.some((s) =>
      engine.supportedVendors.includes(s.gpu.vendor),
    );

    if (engine.requiresAppleSilicon && !hasApple) {
      return 'Requires Apple Silicon (macOS Metal)';
    }
    if (engine.requiresBlackwell && !hasBlackwell) {
      return 'Requires NVIDIA Blackwell GPU (RTX 50-series / B200)';
    }
    if (!supportedOnAnySlot) {
      if (engine.supportedVendors.length === 1 && engine.supportedVendors[0] === 'nvidia') {
        if (!engine.supportedOs.includes(topology.osSpec.id) && requiresLinuxOnly) {
          return 'Requires Linux and an NVIDIA GPU';
        }
        return 'Requires an NVIDIA CUDA GPU';
      }
      if (!engine.supportedOs.includes(topology.osSpec.id) && requiresLinuxOnly) {
        return 'Requires Linux with NVIDIA, AMD, or Intel GPU';
      }
    }
    if (engine.requiresDiscreteGpu && hasUnifiedOnly) {
      return 'Requires a discrete GPU with separate host RAM';
    }
    if (!engine.supportedOs.includes(topology.osSpec.id)) {
      return requiresLinuxOnly
        ? 'Requires Linux'
        : `Does not support ${topology.osSpec.shortLabel}`;
    }
    if (
      engine.requiresX86Avx512OrAmx &&
      topology.cpuSimdClass !== 'avx512' &&
      topology.cpuSimdClass !== 'amx'
    ) {
      return 'Requires an x86 CPU with AVX-512 or Intel AMX';
    }
  }

  const raw = fullElig?.reasons[0];
  if (raw) {
    return raw.endsWith('.') ? raw.slice(0, -1) : raw;
  }
  return 'Incompatible with current hardware or OS';
}

function formatFittingRuntimeReason(
  sim: RigSimulationResult,
  rig: RigSpec,
  model: ModelPreset,
): string {
  const wrapperNote = sim.engine.kind === 'wrapper' ? ' (wraps llama.cpp)' : '';
  const quant = sim.effectiveQuantLabel;
  const placement = classifyRigPlacement(sim);

  if (placement.kind === 'vram_plus_ram_table') {
    return `Core weights fit 100% in VRAM (${quant}); ${round1(sim.ramResidentTableGB)} GB ${placement.tableShortName} stays in ${sim.topology.ramGen.toUpperCase()} (O(1))${wrapperNote}`;
  }
  if (placement.kind === 'vram_plus_ssd_table') {
    const ssdTable = round1(Math.max(sim.nvmeTableGB, sim.ssdOffloadedTableGB));
    return `Core weights fit 100% in VRAM (${quant}); ${ssdTable} GB ${placement.tableShortName} stays on ${sim.topology.storageSpec.shortLabel} (O(1))${wrapperNote}`;
  }
  if (sim.topology.isCpuOnlyRig) {
    return `Runs in ${Math.round(rig.hostRamGB)} GB host RAM with ${quant}${wrapperNote}`;
  }
  if (sim.topology.isUnifiedRig) {
    return `Fits in unified memory with ${quant} kernels${wrapperNote}`;
  }
  if (sim.resolvedOffloadMode === 'vram_only') {
    if (sim.fastSubsetActive && sim.usedSlotIndices.length === 1) {
      const slotName =
        sim.slotAllocations.find((a) => a.slotIndex === sim.usedSlotIndices[0])?.gpuName ??
        'the selected GPU';
      return sim.singleLlama
        ? `GPU layers on ${slotName} with ${sim.requiredHostRamGB} GiB in host RAM`
        : `Fits 100% on ${slotName} with ${quant} kernels${wrapperNote}`;
    }
    if (sim.usedSlotIndices.length > 1) {
      const splitLabel =
        sim.parallelismMode === 'tensor_parallel' ? 'Tensor Parallel' : 'pipeline split';
      return `Fits across ${sim.usedSlotIndices.length} GPUs (${splitLabel}) with ${quant}${wrapperNote}`;
    }
    return sim.singleLlama
      ? `GPU layers and cache with ${sim.requiredHostRamGB} GiB in host RAM for ${quant}${wrapperNote}`
      : `Fits 100% in VRAM with ${quant} kernels${wrapperNote}`;
  }
  if (sim.resolvedOffloadMode === 'moe_cache') {
    return `Dynamic hot-expert VRAM cache + ${Math.round(rig.hostRamGB)} GB RAM streaming`;
  }
  if (sim.resolvedOffloadMode === 'moe_cpu_offload') {
    const work = sim.engine.id === 'llamacpp' && rig.cpuExpertLayers === 'gate'
      ? 'Expert gates on CPU' : 'CPU experts in ' + sim.moeOffloadLayersUsed + '/' + model.layers + ' layers';
    return work + ' · ' + round1(sim.requiredHostRamGB) + ' GiB RAM';
  }
  if (sim.resolvedOffloadMode === 'layer_offload') {
    return `Hybrid offload: ${sim.offloadLayersUsed}/${model.layers} layers in ${Math.round(rig.hostRamGB)} GB RAM${wrapperNote}`;
  }
  return `Runs in ${Math.round(rig.hostRamGB)} GB host RAM with ${quant}${wrapperNote}`;
}

function formatEligibleOomReason(
  engine: InferenceEngineSpec,
  topology: ResolvedRigTopology,
  model: ModelPreset,
  targetContext: number,
  subsetOnly: boolean,
  hasAnyAllowedQuant: boolean,
): string {
  if (!hasAnyAllowedQuant) {
    return 'No supported quantization format for this GPU architecture';
  }
  if (subsetOnly) {
    return 'Cannot span mismatched GPUs and model exceeds fastest GPU VRAM';
  }
  if (topology.isCpuOnlyRig) {
    return `Model exceeds available ${round1(topology.usableHostRamGB)} GB usable host RAM`;
  }
  if (topology.isUnifiedRig) {
    return `Model exceeds available ${round1(topology.totalUsableVramGB)} GB usable unified memory`;
  }
  if (
    !engine.supportsCpuLayerOffload &&
    !engine.supportsMoeExpertOffload &&
    !engine.supportsDynamicMoeCache
  ) {
    return 'Model exceeds GPU VRAM and engine does not support CPU offload';
  }
  if (
    model.isMoE &&
    (engine.supportsMoeExpertOffload || engine.supportsDynamicMoeCache) &&
    !engine.supportsCpuLayerOffload
  ) {
    return 'Model backbone or experts exceed available GPU VRAM and host RAM';
  }
  return `Exceeds available GPU VRAM and host RAM at ${formatContextLabel(targetContext)} context`;
}

// Both Auto and the engine list must rank the same estimate shown to the visitor.
// Precision, latency and cache health break ties only after comparing decode speed.
function fastestSimulation(pool: readonly RigSimulationResult[], model: ModelPreset): RigSimulationResult {
  return [...pool].sort((a, b) =>
    b.estimatedTokPerSec - a.estimatedTokPerSec ||
    Number(a.speculative.isTightCacheDegraded) - Number(b.speculative.isTightCacheDegraded) ||
    a.ttftSeconds - b.ttftSeconds ||
    getEffectiveQualityRank(b.config.quantId, model) - getEffectiveQualityRank(a.config.quantId, model) ||
    KV_QUALITY_RANK[b.config.kvPrecisionId] - KV_QUALITY_RANK[a.config.kvPrecisionId] ||
    Number(Boolean(a.config.kvStreaming)) - Number(Boolean(b.config.kvStreaming)) ||
    b.maxSafeContextTokens - a.maxSafeContextTokens,
  )[0];
}

function pickBestCandidateForEngine(
  pool: readonly RigSimulationResult[],
  model: ModelPreset,
): RigSimulationResult | null {
  if (pool.length === 0) return null;
  const acceptable = pool.filter((s) => meetsSpeedQualityFloor(s));
  const candidates = acceptable.length > 0 ? acceptable : pool;
  return fastestSimulation(candidates, model);
}

function evaluateSingleEngineCandidates(
  rig: RigSpec,
  topology: ResolvedRigTopology,
  model: ModelPreset,
  engine: InferenceEngineSpec,
  resolvedOpts: ResolvedMode1Options,
  anySlotSupportsFp8: boolean,
  anySlotSupportsNvfp4: boolean,
  anySlotSupportsMxfp4: boolean,
  getBuckets: (q: LabQuantId) => WeightBuckets,
  minPossibleKvGB: number,
): { readonly sims: readonly RigSimulationResult[]; readonly allowedQuantCount: number } {
  const quants = getCandidateQuantsForEngine(
    engine,
    model,
    anySlotSupportsFp8,
    anySlotSupportsNvfp4,
    anySlotSupportsMxfp4,
  );
  if (quants.length === 0) {
    return { sims: [], allowedQuantCount: 0 };
  }

  const kvList = getCandidateKvPrecisionsForEngine(engine, anySlotSupportsFp8, model);
  const highestKv = kvList[0];
  const lowestKv = kvList[kvList.length - 1];
  const kvsToTest: KvPrecisionId[] = lowestKv !== highestKv ? [lowestKv, highestKv] : [highestKv];

  const totalVramCap = topology.totalUsableVramGB;
  const totalSystemBudget = topology.isCpuOnlyRig
    ? topology.usableHostRamGB
    : topology.totalUsableVramGB + topology.usableHostRamGB;
  const canOffloadLayers =
    !topology.isCpuOnlyRig && !topology.isUnifiedRig && engine.supportsCpuLayerOffload;
  const canStreamMoe =
    model.isMoE &&
    !topology.isCpuOnlyRig &&
    !topology.isUnifiedRig &&
    (engine.supportsDynamicMoeCache || engine.supportsMoeExpertOffload);

  const feasible: RigSimulationResult[] = [];

  for (const quantId of quants) {
    const buckets = isQwenBasalt(model, engine.id) ? computeLabWeightBuckets(model, quantId, engine.id) : getBuckets(quantId);
    const tableReducible =
      engine.supportsTablePlacement &&
      buckets.sparseTableGB > 0 &&
      ((!topology.isCpuOnlyRig && !topology.isUnifiedRig) || engine.supportsSsdTableDirectIo)
        ? buckets.sparseTableGB
        : 0;

    if (topology.isCpuOnlyRig) {
      if (
        buckets.totalWeightsGB -
          (engine.supportsSsdTableDirectIo ? buckets.sparseTableGB : 0) +
          minPossibleKvGB >
        topology.usableHostRamGB * 1.02
      ) {
        continue;
      }
    } else if (topology.isUnifiedRig) {
      if (
        buckets.totalWeightsGB -
          (engine.supportsSsdTableDirectIo ? buckets.sparseTableGB : 0) +
          minPossibleKvGB >
        totalVramCap * 1.02
      ) {
        continue;
      }
    } else if (!canOffloadLayers && !canStreamMoe) {
      if (buckets.totalWeightsGB - tableReducible + minPossibleKvGB > totalVramCap * 1.02) {
        continue;
      }
    } else if (canStreamMoe) {
      if (
        !canOffloadLayers &&
        buckets.nonExpertWeightsGB + minPossibleKvGB * 0.15 > totalVramCap * 1.03
      ) {
        continue;
      }
      const maxPracticalRamAndSpill =
        totalVramCap +
        topology.usableHostRamGB +
        (engine.supportsDynamicMoeCache && engine.supportsSsdTableDirectIo
          ? Math.max(4, topology.usableHostRamGB * 0.75)
          : 0);
      if (buckets.totalWeightsGB - tableReducible > maxPracticalRamAndSpill * 1.05) {
        continue;
      }
    } else if (canOffloadLayers) {
      if (buckets.totalWeightsGB - tableReducible + minPossibleKvGB > totalSystemBudget * 1.03) {
        continue;
      }
    }

    const offloadModes: OffloadMode[] = [
      engine.id === 'llamacpp' && topology.rig.cpuExpertLayers !== undefined && model.isMoE
        ? 'moe_cpu_offload' : initialOffloadMode(topology, model),
    ];

    if (
      engine.id === 'llamacpp' &&
      model.isMoE &&
      !topology.isCpuOnlyRig &&
      !topology.isUnifiedRig &&
      topology.rig.cpuExpertLayers === undefined &&
      buckets.totalWeightsGB > totalVramCap * 0.92 &&
      buckets.routedExpertsGB <= topology.usableHostRamGB
    ) {
      offloadModes.push('moe_cpu_offload');
    }

    const needSsdTableOnUnifiedOrCpu =
      (topology.isUnifiedRig || topology.isCpuOnlyRig) &&
      buckets.sparseTableGB > 0 &&
      engine.supportsSsdTableDirectIo &&
      buckets.totalWeightsGB + minPossibleKvGB >
        (topology.isCpuOnlyRig ? topology.usableHostRamGB : totalVramCap) * 0.96;
    const needTableOffloadOnDiscrete =
      engine.supportsTablePlacement &&
      !topology.isUnifiedRig &&
      !topology.isCpuOnlyRig &&
      buckets.sparseTableGB > 0 &&
      buckets.totalWeightsGB + minPossibleKvGB > totalVramCap * 0.95;

    for (const offloadMode of offloadModes) {
      for (const kvPrecisionId of kvsToTest) {
        const baseConfig: RigRunConfig = {
          engineId: engine.id,
          quantId,
          kvPrecisionId,
          contextLength: resolvedOpts.targetContext,
          promptTokens: resolvedOpts.promptTokens,
          batchSize: resolvedOpts.batchSize,
          offloadMode,
          offloadTables:
            topology.isUnifiedRig || topology.isCpuOnlyRig
              ? needSsdTableOnUnifiedOrCpu
              : needTableOffloadOnDiscrete,
          kvStreaming: false,
          speculativeMode: 'off',
          speculativeWorkload: resolvedOpts.speculativeWorkload,
        };

        const specModes: SpeculativeMode[] = [];
        if (resolvedOpts.speculativePreference === 'off') {
          specModes.push('off');
        } else if (resolvedOpts.speculativePreference === 'mtp') {
          specModes.push(model.mtpHeads > 0 && engine.speculative.supportsMtp ? 'mtp' : 'off');
        } else if (resolvedOpts.speculativePreference === 'dflash') {
          specModes.push(
            model.supportsDflash && engine.speculative.supportsDflash ? 'dflash' : 'off',
          );
        } else {
          specModes.push('off');
          if (model.mtpHeads > 0 && engine.speculative.supportsMtp) specModes.push('mtp');
          if (model.supportsDflash && engine.speculative.supportsDflash) specModes.push('dflash');
        }

        let basePassed = false;
        for (let i = 0; i < specModes.length; i++) {
          if (i > 0 && specModes[0] === 'off' && !basePassed) break;
          const sim = simulateRigRun(rig, model, {
            ...baseConfig,
            speculativeMode: specModes[i],
          });
          if (isSimulationPhysicallyFeasible(sim, topology)) {
            feasible.push(sim);
            if (i === 0) basePassed = true;
          }
        }

        if (
          !basePassed &&
          engine.supportsKvRamStreaming &&
          model.isMoE &&
          !topology.isCpuOnlyRig &&
          !topology.isUnifiedRig &&
          kvPrecisionId === lowestKv &&
          topology.usableHostRamGB >= 16
        ) {
          const sim = simulateRigRun(rig, model, {
            ...baseConfig,
            kvStreaming: true,
            speculativeMode: 'off',
          });
          if (isSimulationPhysicallyFeasible(sim, topology)) {
            feasible.push(sim);
          }
        }
      }
    }
  }

  return { sims: feasible, allowedQuantCount: quants.length };
}

export function compareAllRuntimesForRig(
  rig: RigSpec,
  model: ModelPreset,
  opts?: Mode1SolveOptions,
  precomputedSolve?: Mode1SolveResult,
): readonly RuntimeComparisonRow[] {
  const solveResult =
    precomputedSolve &&
    (!opts?.memoryPreference || opts.memoryPreference === precomputedSolve.options.memoryPreference)
      ? precomputedSolve
      : solveOptimalRecipes(rig, model, {
          ...precomputedSolve?.options,
          ...opts,
          includeAllCandidates: true,
        });
  const topology = solveResult.topology;
  const resolvedOpts = solveResult.options;

  const anySlotSupportsFp8 = topology.activeGpuSlots.some((s) => s.gpu.supportsFp8);
  const anySlotSupportsNvfp4 = topology.activeGpuSlots.some((s) => s.gpu.supportsNvfp4);
  const anySlotSupportsMxfp4 = topology.activeGpuSlots.some((s) => s.gpu.supportsMxfp4);
  const fastestSlot = getFastestSlot(topology);

  const recommendedRecipe =
    solveResult.recipes.find((r) => r.role === 'max_speed') ?? solveResult.recipes[0] ?? null;

  const bucketCache = new Map<LabQuantId, WeightBuckets>();
  const getBuckets = (q: LabQuantId): WeightBuckets => {
    let b = bucketCache.get(q);
    if (!b) {
      b = computeLabWeightBuckets(model, q);
      bucketCache.set(q, b);
    }
    return b;
  };
  const minPossibleKvGB = computeKvCacheGB(
    model,
    resolvedOpts.targetContext,
    resolvedOpts.batchSize,
    'q4',
  );

  // Index existing feasible candidates from precomputed solve by engine id
  const precomputedByEngine = new Map<InferenceEngineId, RigSimulationResult[]>();
  const seedSources = [
    ...solveResult.allCandidates,
    ...solveResult.recipes.map((r) => r.simulation),
  ];
  for (const sim of seedSources) {
    const list = precomputedByEngine.get(sim.engine.id);
    if (list) {
      list.push(sim);
    } else {
      precomputedByEngine.set(sim.engine.id, [sim]);
    }
  }

  const candidatesMayBeTruncated =
    !solveResult.options.includeAllCandidates || solveResult.allCandidates.length >= 24;

  interface DraftRow {
    readonly engine: InferenceEngineSpec;
    readonly catalogIndex: number;
    readonly eligible: boolean;
    readonly fits: boolean;
    readonly reason: string;
    readonly bestSimulation: RigSimulationResult | null;
    readonly isRecommended: boolean;
  }

  const draftRows: DraftRow[] = [];

  for (let catalogIndex = 0; catalogIndex < INFERENCE_ENGINE_CATALOG.length; catalogIndex++) {
    const engine = INFERENCE_ENGINE_CATALOG[catalogIndex];
    const fullElig = topology.engineEligibility[engine.id];
    let isEligible = fullElig.eligible;
    let subsetOnly = false;

    if (!isEligible && topology.activeGpuSlots.length > 1 && fastestSlot) {
      const subElig = evaluateEngineEligibility(topology, engine.id, [fastestSlot]);
      if (subElig.eligible) {
        isEligible = true;
        subsetOnly = true;
      }
    }

    const modelError =
      basaltIssue(model, engine.id, model.basalt ? 'native' : 'nvfp4', undefined, resolvedOpts.batchSize, resolvedOpts.targetContext) ??
      ggufIssue(
        model,
        engine.id,
        model.gguf?.quantId ?? 'fp16',
        resolvedOpts.batchSize,
        resolvedOpts.targetContext,
      ) ?? modelIssue(engine.id, model.isMoE);
    if (!isEligible || modelError) {
      draftRows.push({
        engine,
        catalogIndex,
        eligible: false,
        fits: false,
        reason: modelError ?? formatIneligibleRuntimeReason(engine, topology),
        bestSimulation: null,
        isRecommended: false,
      });
      continue;
    }

    const isRecommended = recommendedRecipe?.simulation.engine.id === engine.id;
    let bestSim: RigSimulationResult | null = null;
    let allowedQuantCount = 1;
    const memory = memoryFilter(resolvedOpts.memoryPreference);

    if (isRecommended && recommendedRecipe) {
      bestSim = recommendedRecipe.simulation;
    } else {
      const existing = precomputedByEngine.get(engine.id) ?? [];
      const needsFallbackSweep =
        engine.kind === 'wrapper' || existing.length === 0 || candidatesMayBeTruncated;

      if (needsFallbackSweep) {
        const evalRes = evaluateSingleEngineCandidates(
          rig,
          topology,
          model,
          engine,
          resolvedOpts,
          anySlotSupportsFp8,
          anySlotSupportsNvfp4,
          anySlotSupportsMxfp4,
          getBuckets,
          minPossibleKvGB,
        );
        allowedQuantCount = evalRes.allowedQuantCount;
        const allowed = evalRes.sims.filter(memory.accepts);
        bestSim = pickBestCandidateForEngine([...existing, ...allowed], model);
      } else {
        bestSim = pickBestCandidateForEngine(existing, model);
      }
    }

    if (bestSim) {
      draftRows.push({
        engine,
        catalogIndex,
        eligible: true,
        fits: true,
        reason: formatFittingRuntimeReason(bestSim, rig, model),
        bestSimulation: bestSim,
        isRecommended,
      });
    } else {
      draftRows.push({
        engine,
        catalogIndex,
        eligible: true,
        fits: false,
        reason: memory.blockedTier
          ? blockedMemoryReason(memory.blockedTier)
          : (model.gguf || model.basalt) && solveResult.cannotFitDiagnostic
            ? solveResult.cannotFitDiagnostic.explanation
            : formatEligibleOomReason(
                engine,
                topology,
                model,
                resolvedOpts.targetContext,
                subsetOnly,
                allowedQuantCount > 0,
              ),
        bestSimulation: null,
        isRecommended: false,
      });
    }
  }

  // Sort: fitting engines descending by speed, then eligible-but-OOM, then hardware/OS-ineligible
  draftRows.sort((a, b) => {
    const tierA = a.fits ? 0 : a.eligible ? 1 : 2;
    const tierB = b.fits ? 0 : b.eligible ? 1 : 2;
    if (tierA !== tierB) return tierA - tierB;

    if (a.fits && b.fits && a.bestSimulation && b.bestSimulation) {
      if (b.bestSimulation.estimatedTokPerSec !== a.bestSimulation.estimatedTokPerSec) {
        return b.bestSimulation.estimatedTokPerSec - a.bestSimulation.estimatedTokPerSec;
      }
      if (a.isRecommended !== b.isRecommended) return a.isRecommended ? -1 : 1;
      if (a.bestSimulation.ttftSeconds !== b.bestSimulation.ttftSeconds) {
        return a.bestSimulation.ttftSeconds - b.bestSimulation.ttftSeconds;
      }
    }
    return a.catalogIndex - b.catalogIndex;
  });

  const fittingDrafts = draftRows.filter(
    (r): r is DraftRow & { readonly bestSimulation: RigSimulationResult } =>
      r.fits && r.bestSimulation !== null,
  );

  const fastestFittingEngineId = fittingDrafts[0]?.engine.id ?? null;

  const bestQualityEngineId =
    [...fittingDrafts].sort((a, b) => {
      const qa = getEffectiveQualityRank(a.bestSimulation.config.quantId, model);
      const qb = getEffectiveQualityRank(b.bestSimulation.config.quantId, model);
      if (qb !== qa) return qb - qa;
      const kva = KV_QUALITY_RANK[a.bestSimulation.config.kvPrecisionId];
      const kvb = KV_QUALITY_RANK[b.bestSimulation.config.kvPrecisionId];
      if (kvb !== kva) return kvb - kva;
      if (b.bestSimulation.estimatedTokPerSec !== a.bestSimulation.estimatedTokPerSec) {
        return b.bestSimulation.estimatedTokPerSec - a.bestSimulation.estimatedTokPerSec;
      }
      if (a.isRecommended !== b.isRecommended) return a.isRecommended ? -1 : 1;
      return a.catalogIndex - b.catalogIndex;
    })[0]?.engine.id ?? null;

  const maxContextEngineId =
    [...fittingDrafts].sort((a, b) => {
      if (b.bestSimulation.maxSafeContextTokens !== a.bestSimulation.maxSafeContextTokens) {
        return b.bestSimulation.maxSafeContextTokens - a.bestSimulation.maxSafeContextTokens;
      }
      if (Math.abs(a.bestSimulation.kvCacheGB - b.bestSimulation.kvCacheGB) > 0.1) {
        return a.bestSimulation.kvCacheGB - b.bestSimulation.kvCacheGB;
      }
      if (b.bestSimulation.estimatedTokPerSec !== a.bestSimulation.estimatedTokPerSec) {
        return b.bestSimulation.estimatedTokPerSec - a.bestSimulation.estimatedTokPerSec;
      }
      if (a.isRecommended !== b.isRecommended) return a.isRecommended ? -1 : 1;
      return a.catalogIndex - b.catalogIndex;
    })[0]?.engine.id ?? null;

  return draftRows.map((row): RuntimeComparisonRow => {
    const badges: string[] = [];
    if (row.isRecommended) badges.push('Recommended');
    if (row.fits && row.engine.id === fastestFittingEngineId) badges.push('Fastest');
    if (row.fits && row.engine.id === bestQualityEngineId) {
      badges.push('Best Quality');
    }
    if (row.fits && row.engine.id === maxContextEngineId) {
      badges.push('Max Context');
    }
    if (row.engine.kind === 'wrapper') {
      badges.push('Wrapper');
    }
    if (
      row.fits &&
      row.bestSimulation &&
      (row.bestSimulation.resolvedOffloadMode === 'moe_cache' ||
        row.bestSimulation.resolvedOffloadMode === 'moe_cpu_offload')
    ) {
      badges.push('MoE Streaming');
    }
    if (
      row.fits &&
      row.bestSimulation &&
      (row.bestSimulation.speculative.effectiveMode !== 'off' ||
        (model.mtpHeads > 0 && row.engine.speculative.supportsMtp))
    ) {
      badges.push('MTP Ready');
    }

    return {
      engine: row.engine,
      eligible: row.eligible,
      fits: row.fits,
      reason: row.reason,
      bestSimulation: row.bestSimulation,
      isRecommended: row.isRecommended,
      badges,
    };
  });
}

// -----------------------------------------------------------------------------
// Mode 2: rankModelsForRig (Fast Bounded Pass Across All 145+ Models)
// -----------------------------------------------------------------------------

function computeModelUtilityScore(
  model: ModelPreset,
  sim: RigSimulationResult,
  targetContext: number,
  ssdSpillGB: number,
): number {
  const tierWeight = CAPABILITY_TIER_WEIGHT[model.capabilityTier] ?? 0.64;
  const recencyBonus = model.releaseYear >= 2026 ? 0.03 : model.releaseYear >= 2025 ? 0.015 : 0;
  const capScore = Math.min(1.0, tierWeight + recencyBonus);

  // Smooth human-readability speed comfort curve
  const tok = sim.estimatedTokPerSec;
  let speedFactor: number;
  if (tok < 2) {
    speedFactor = 0.12 * (tok / 2);
  } else if (tok < 6) {
    speedFactor = 0.12 + 0.23 * ((tok - 2) / 4);
  } else if (tok < 15) {
    speedFactor = 0.35 + 0.33 * ((tok - 6) / 9);
  } else if (tok < 35) {
    speedFactor = 0.68 + 0.22 * ((tok - 15) / 20);
  } else if (tok < 80) {
    speedFactor = 0.9 + 0.08 * ((tok - 35) / 45);
  } else {
    speedFactor = 0.98 + 0.02 * Math.min(1, (tok - 80) / 120);
  }
  const ttftMult = sim.ttftSeconds > 15 ? Math.max(0.85, 1 - (sim.ttftSeconds - 15) / 120) : 1.0;

  const quantMeta = QUANT_QUALITY_TABLE[sim.config.quantId];
  const quantFactor = quantMeta ? quantMeta.fidelityScore : 0.85;

  const ctxFactor =
    sim.maxSafeContextTokens >= targetContext * 2
      ? 1.0
      : sim.maxSafeContextTokens >= targetContext
        ? 0.92 + 0.08 * ((sim.maxSafeContextTokens - targetContext) / Math.max(1, targetContext))
        : 0.75 * (sim.maxSafeContextTokens / Math.max(1, targetContext));

  const rawWeighted =
    0.44 * capScore + 0.30 * (speedFactor * ttftMult) + 0.16 * quantFactor + 0.10 * ctxFactor;

  // Multiplicative usability gate so unplayable 1 tok/s giants never outrank fast strong models
  const speedGate =
    tok >= 15
      ? 1.0
      : tok >= 5
        ? 0.65 + 0.35 * ((tok - 5) / 10)
        : 0.25 + 0.40 * (tok / 5);

  const ssdPenalty = ssdSpillGB > 0.1 ? Math.max(0.72, 1 - ssdSpillGB / 20) : 1.0;

  return round1(clamp(rawWeighted * speedGate * ssdPenalty * 100, 1, 100));
}

interface ShortlistEnginePlan {
  readonly residentEngines: readonly InferenceEngineId[];
  readonly moeStreamingEngines: readonly InferenceEngineId[];
  readonly denseOffloadEngine: InferenceEngineId | null;
  readonly anySlotSupportsFp8: boolean;
  readonly anySlotSupportsNvfp4: boolean;
  readonly anySlotSupportsMxfp4: boolean;
}

function buildRigShortlistPlan(topology: ResolvedRigTopology): ShortlistEnginePlan {
  const eligibleIds = new Set(getEligibleEnginesForTopology(topology, false).map((e) => e.id));
  const pickAvailable = (order: readonly InferenceEngineId[], limit: number): InferenceEngineId[] => {
    const out: InferenceEngineId[] = [];
    for (const id of order) {
      if (eligibleIds.has(id)) {
        out.push(id);
        if (out.length >= limit) break;
      }
    }
    return out;
  };

  let residentEngines: InferenceEngineId[];
  if (topology.isCpuOnlyRig) {
    residentEngines = pickAvailable(['ik_llamacpp', 'llamacpp'], 1);
  } else if (topology.backendMode === 'metal') {
    residentEngines = pickAvailable(['mlx', 'llamacpp'], 1);
  } else if (topology.precision.supportsNvfp4) {
    residentEngines = pickAvailable(['basalt', 'trtllm', 'sglang', 'exllamav3', 'llamacpp'], 2);
  } else if (topology.backendMode === 'cuda') {
    residentEngines = pickAvailable(['exllamav3', 'sglang', 'llamacpp'], 2);
  } else {
    residentEngines = pickAvailable(['llamacpp', 'vllm'], 1);
  }

  const moeOrder: InferenceEngineId[] =
    topology.effectiveHostRamBwGBs >= 140
      ? ['basalt', 'ktransformers', 'strata', 'ik_llamacpp', 'llamacpp']
      : ['basalt', 'strata', 'llamacpp', 'ik_llamacpp'];
  const moeStreamingEngines =
    topology.isCpuOnlyRig || topology.isUnifiedRig ? [] : pickAvailable(moeOrder, 2);

  const denseOffloadEngine =
    topology.isCpuOnlyRig || topology.isUnifiedRig
      ? null
      : (pickAvailable(['llamacpp', 'ik_llamacpp'], 1)[0] ?? null);

  return {
    residentEngines,
    moeStreamingEngines,
    denseOffloadEngine,
    anySlotSupportsFp8: topology.activeGpuSlots.some((s) => s.gpu.supportsFp8),
    anySlotSupportsNvfp4: topology.activeGpuSlots.some((s) => s.gpu.supportsNvfp4),
    anySlotSupportsMxfp4: topology.activeGpuSlots.some((s) => s.gpu.supportsMxfp4),
  };
}

function chooseBestQuantForEngineBudget(
  engineId: InferenceEngineId,
  model: ModelPreset,
  budgetGB: number,
  kvQ8GB: number,
  plan: ShortlistEnginePlan,
  priority?: 'quality' | 'context',
): { quantId: LabQuantId; kvPrecisionId: KvPrecisionId } | null {
  const engine = INFERENCE_ENGINE_CATALOG.find((e) => e.id === engineId);
  if (!engine) return null;

  // Ordered from sweet-spot 4-bit/native fast quants down to compact 2-bit fallback
  let preferredOrder: readonly LabQuantId[];
  if (engineId === 'mlx') {
    preferredOrder = ['mlx_4bit', 'mxfp4', 'mlx_6bit', 'mlx_8bit'];
  } else if (engineId === 'exllamav3') {
    preferredOrder = ['exl3_4bpw', 'exl3_3bpw', 'exl3_6bpw'];
  } else if (engineId === 'basalt') {
    preferredOrder = ['nvfp4', 'mxfp4', 'q4_k_m', 'fp8', 'q3_k_m', 'iq2_s'];
  } else if (engineId === 'trtllm' || engineId === 'sglang' || engineId === 'vllm') {
    preferredOrder = ['nvfp4', 'mxfp4', 'awq', 'fp8', 'fp16'];
  } else if (engineId === 'ik_llamacpp') {
    preferredOrder = ['iq4_xs', 'q4_k_m', 'iq3_xxs', 'q3_k_m', 'iq2_s'];
  } else if (engineId === 'strata') {
    preferredOrder = ['nvfp4', 'mxfp4', 'q4_k_m', 'fp8', 'q3_k_m', 'iq2_s'];
  } else {
    preferredOrder = ['q4_k_m', 'q3_k_m', 'q2_k', 'iq2_s'];
  }

  const kvDefault: KvPrecisionId = engine.supportedKvPrecisions.includes('q8')
    ? 'q8'
    : engine.supportedKvPrecisions.includes('fp8') && plan.anySlotSupportsFp8
      ? 'fp8'
      : 'fp16';
  const kvCompact: KvPrecisionId = engine.supportedKvPrecisions.includes('q4')
    ? 'q4'
    : kvDefault;

  if (priority) {
    // A single alternative per engine keeps the catalog search bounded. Include
    // high-precision weights which the default fast-format shortlist skips.
    const quants = getCandidateQuantsForEngine(
      engine,
      model,
      plan.anySlotSupportsFp8,
      plan.anySlotSupportsNvfp4,
      plan.anySlotSupportsMxfp4,
    );
    const order = priority === 'quality' ? -1 : 1;
    quants.sort(
      (a, b) => order * (getEffectiveQualityRank(a, model) - getEffectiveQualityRank(b, model)),
    );
    const kvs = getCandidateKvPrecisionsForEngine(engine, plan.anySlotSupportsFp8, model);
    kvs.sort((a, b) => order * (KV_QUALITY_RANK[a] - KV_QUALITY_RANK[b]));
    for (const quantId of quants) {
      const weights = computeLabWeightBuckets(model, quantId, engine.id).totalWeightsGB;
      for (const kvPrecisionId of kvs) {
        const kvSize = kvQ8GB * (kvPrecisionId === 'fp16' ? 2 : kvPrecisionId === 'q4' ? 0.55 : 1);
        if (weights + kvSize + 0.8 <= budgetGB) return { quantId, kvPrecisionId };
      }
    }
    return null;
  }

  // First pass: find the first allowed quant fitting cleanly in budgetGB
  for (const quantId of preferredOrder) {
    if (
      !isEngineQuantAllowed(
        engine,
        quantId,
        model,
        plan.anySlotSupportsFp8,
        plan.anySlotSupportsNvfp4,
        plan.anySlotSupportsMxfp4,
      )
    ) {
      continue;
    }
    const buckets = computeLabWeightBuckets(model, quantId, engine.id);
    const wGB = buckets.totalWeightsGB;
    if (wGB + kvQ8GB + 0.8 <= budgetGB) {
      return { quantId, kvPrecisionId: kvDefault };
    }
    if (wGB + kvQ8GB * 0.55 + 0.6 <= budgetGB) {
      return { quantId, kvPrecisionId: kvCompact };
    }
  }

  return null;
}

/** Rank by the selected goal, retaining the balanced utility order when omitted. */
export function compareRankedModels(
  a: RankedModelEntry,
  b: RankedModelEntry,
  goal?: RecipeRole,
): number {
  const left = a.bestRecipe.simulation;
  const right = b.bestRecipe.simulation;
  const speed = right.estimatedTokPerSec - left.estimatedTokPerSec;
  const priority =
    goal === 'best_quality'
      ? b.qualityScore - a.qualityScore
      : goal === 'max_context'
        ? right.maxSafeContextTokens - left.maxSafeContextTokens
        : goal === 'max_speed'
          ? speed
          : 0;
  return (
    priority ||
    b.utilityScore - a.utilityScore ||
    speed ||
    b.model.totalParamsB - a.model.totalParamsB
  );
}

function rankRecipe(
  simulation: RigSimulationResult,
  role: RecipeRole,
  minTokPerSec: number,
): OptimalRecipe {
  const qualityFloorRelaxed = !meetsSpeedQualityFloor(simulation);
  return {
    role,
    title: isResidentFit(simulation) ? 'Recommended Setup' : 'Streaming Setup',
    qualityTierLabel: getQualityTierLabel(simulation.config.quantId, simulation.model),
    whyItWon: buildWhyItWon(role, simulation, {
      minUsableTokPerSec: minTokPerSec,
      qualityFloorRelaxed,
      speedFloorRelaxed: false,
    }),
    qualityFloorRelaxed,
    speedFloorRelaxed: false,
    simulation,
  };
}

function rankShortlist(
  model: ModelPreset,
  candidates: readonly RigSimulationResult[],
  balanced: RigSimulationResult,
  opts: ResolvedMode2Options,
): RankedModelEntry {
  let fastest = balanced;
  let quality = balanced;
  let longest = balanced;
  for (const sim of candidates) {
    if (sim.estimatedTokPerSec > fastest.estimatedTokPerSec) fastest = sim;
    const precision =
      getEffectiveQualityRank(sim.config.quantId, model) -
        getEffectiveQualityRank(quality.config.quantId, model) ||
      KV_QUALITY_RANK[sim.config.kvPrecisionId] - KV_QUALITY_RANK[quality.config.kvPrecisionId] ||
      sim.estimatedTokPerSec - quality.estimatedTokPerSec;
    if (precision > 0) quality = sim;
    const context =
      sim.maxSafeContextTokens - longest.maxSafeContextTokens ||
      Number(meetsSpeedQualityFloor(sim)) - Number(meetsSpeedQualityFloor(longest)) ||
      Number(isResidentFit(sim)) - Number(isResidentFit(longest)) ||
      sim.estimatedTokPerSec - longest.estimatedTokPerSec;
    if (context > 0) longest = sim;
  }

  const fastestRecipe = rankRecipe(fastest, 'max_speed', opts.minTokPerSec);
  const qualityRecipe = rankRecipe(quality, 'best_quality', opts.minTokPerSec);
  const bestRecipe =
    opts.goal === 'best_quality'
      ? qualityRecipe
      : opts.goal === 'max_context'
        ? rankRecipe(longest, 'max_context', opts.minTokPerSec)
        : opts.goal === 'max_speed' || balanced === fastest
          ? fastestRecipe
          : rankRecipe(balanced, 'max_speed', opts.minTokPerSec);
  const sim = bestRecipe.simulation;
  const ram = getRamOffloadGB(sim);
  const ssd = getSsdSpillGB(sim);
  const fidelity = Math.min(
    QUANT_QUALITY_TABLE[quality.config.quantId].fidelityScore,
    QUANT_QUALITY_TABLE[getModelNativeQuantId(model)].fidelityScore,
  );
  return {
    model,
    bucket: isResidentFit(sim) ? 'fits_in_vram' : 'unlocked_by_streaming',
    utilityScore: computeModelUtilityScore(model, sim, sim.config.contextLength, ssd),
    qualityScore: round2(100 * (CAPABILITY_TIER_WEIGHT[model.capabilityTier] ?? 0.64) * fidelity),
    bestRecipe,
    fastestRecipe,
    qualityRecipe,
    ramOffloadGB: ram,
    hostUsedGB: sim.hostMemory ? sim.requiredHostRamGB : ram,
    ssdSpillGB: ssd,
    streamingMethodLabel: getStreamingMethodLabel(sim),
  };
}

export function rankModelsForRig(
  rig: RigSpec,
  models?: readonly ModelPreset[],
  opts?: Mode2RankOptions,
): Mode2RankResult {
  const startMs = performance.now();

  const targetContext = Math.max(512, Math.round(opts?.targetContext ?? 16384));
  const promptTokens = Math.max(1, Math.min(targetContext, Math.round(opts?.promptTokens ?? 2048)));
  const batchSize = Math.max(1, Math.round(opts?.batchSize ?? 1));
  const minTokPerSec = Math.max(0, opts?.minTokPerSec ?? 0);
  const useCaseFilter: ModelUseCase | 'all' = opts?.useCaseFilter ?? 'all';
  const speculativePreference: Mode2SpeculativePreference = opts?.speculativePreference ?? 'auto';
  const speculativeWorkload: SpeculativeWorkload = opts?.speculativeWorkload ?? 'code';
  const extraModels = opts?.extraModels ?? [];

  const resolvedOpts: ResolvedMode2Options = {
    memoryPreference: opts?.memoryPreference ?? 'ssd',
    goal: opts?.goal,
    targetContext,
    promptTokens,
    batchSize,
    minTokPerSec,
    useCaseFilter,
    speculativePreference,
    speculativeWorkload,
    extraModelCount: extraModels.length,
  };

  // Merge base catalog + extraModels (deduplicated by model.id, extraModels win on collision)
  const baseModels = models ?? MODEL_PRESETS;
  const mergedMap = new Map<string, ModelPreset>();
  for (const m of baseModels) mergedMap.set(m.id, m);
  for (const m of extraModels) mergedMap.set(m.id, m);
  let candidateModels = [...mergedMap.values()];

  if (useCaseFilter !== 'all') {
    candidateModels = candidateModels.filter((m) => m.useCases.includes(useCaseFilter));
  }

  const topology = resolveRigTopology(rig);
  const plan = buildRigShortlistPlan(topology);
  const totalVramCap = topology.totalUsableVramGB;
  const usableRam = topology.usableHostRamGB;

  const fitsInVram: RankedModelEntry[] = [];
  const unlockedByStreaming: RankedModelEntry[] = [];
  const unavailable: UnavailableModelEntry[] = [];
  for (const model of candidateModels) {
    const effContext = Math.min(targetContext, model.maxContext);
    const effPrompt = Math.min(promptTokens, effContext);

    if (model.basalt) {
      // Only one engine and one weight precision. Use the same cache and
      // drafter search as Build, including when only a draft meets the target.
      const solve = solveOptimalRecipes(rig, model, {
        targetContext: effContext, promptTokens: effPrompt, batchSize,
        minUsableTokPerSec: minTokPerSec, speculativePreference, speculativeWorkload,
        memoryPreference: resolvedOpts.memoryPreference, includeAllCandidates: true,
      });
      const valid = solve.allCandidates.filter((s) => s.estimatedTokPerSec >= minTokPerSec);
      if (!valid.length) {
        const issue = solve.cannotFitDiagnostic;
        const incompatible = !topology.engineEligibility.basalt.eligible;
        unavailable.push({
          model,
          blockedBy: issue?.blockedTier ?? (incompatible ? 'runtime' : issue ? 'memory' : 'speed'),
          reason: issue?.explanation ?? `Below your ${minTokPerSec} tok/s target.`,
        });
      } else {
        const entry = rankShortlist(model, valid, fastestSimulation(valid, model), resolvedOpts);
        (entry.bucket === 'fits_in_vram' ? fitsInVram : unlockedByStreaming).push(entry);
      }
      continue;
    }

    // Quick O(1) lower-bound footprint prune before any full simulation
    const minWeightsEstGB = model.gguf
      ? (model.gguf.payloadBytes - (model.gguf.skippedDraftBytes ?? 0)) / GIB
      : (model.totalParamsB * 2.9) / 8.59; // ~IQ2_S lower bound in GiB
    const tableGB = model.offloadableTableGB ?? (model.sparseTableParamsB ?? model.pleParamsB ?? 0) * 0.5;
    const maxReachableMemoryGB = topology.isCpuOnlyRig
      ? usableRam + tableGB
      : topology.isUnifiedRig
        ? totalVramCap + tableGB
        : totalVramCap + usableRam * (model.isMoE ? 1.75 : 1.05) + (model.isMoE ? 4 : 0) + tableGB;

    if (minWeightsEstGB > maxReachableMemoryGB * 1.15) {
      unavailable.push({
        model,
        blockedBy: 'memory',
        reason: 'Weights exceed the available memory.',
      });
      continue;
    }

    const kvQ8GB = computeKvCacheGB(model, effContext, batchSize, 'q8');
    const memory = memoryFilter(resolvedOpts.memoryPreference);
    let tooSlow = false;
    let sawUnsupported = false;
    let sawCompatible = false;

    const trySim = (config: RigRunConfig): RigSimulationResult | null => {
      const sim = simulateRigRun(rig, model, config);
      if (sim.engineCompatible) sawCompatible = true;
      else sawUnsupported = true;
      if (!isSimulationPhysicallyFeasible(sim, topology)) return null;
      if (sim.estimatedTokPerSec < minTokPerSec) {
        tooSlow = true;
        return null;
      }
      if (!memory.accepts(sim)) return null;
      return sim;
    };

    const evaluateWithOptionalSpec = (baseConfig: RigRunConfig): RigSimulationResult | null => {
      const baseSim = trySim({ ...baseConfig, speculativeMode: 'off' });
      if (!baseSim) return null;
      if (speculativePreference === 'off') return baseSim;

      // Only test speculative decoding when model & engine support it and cache is not ultra-tight
      const eng = baseSim.engine;
      const isTightStreaming =
        baseSim.resolvedOffloadMode === 'moe_cache' &&
        baseSim.coldExpertsGB > 0.05 &&
        baseSim.usableVramPoolGB <= 12.5;
      if (isTightStreaming) return baseSim;

      let bestSim = baseSim;
      if (model.supportsDflash && eng.speculative.supportsDflash) {
        const dSim = trySim({ ...baseConfig, speculativeMode: 'dflash' });
        if (
          dSim &&
          dSim.estimatedTokPerSec > bestSim.estimatedTokPerSec * 1.03 &&
          !dSim.speculative.isTightCacheDegraded
        ) {
          bestSim = dSim;
        }
      } else if (model.mtpHeads > 0 && eng.speculative.supportsMtp) {
        const mSim = trySim({ ...baseConfig, speculativeMode: 'mtp' });
        if (
          mSim &&
          mSim.estimatedTokPerSec > bestSim.estimatedTokPerSec * 1.03 &&
          !mSim.speculative.isTightCacheDegraded
        ) {
          bestSim = mSim;
        }
      }
      return bestSim;
    };

    const resident: RigSimulationResult[] = [];
    const streaming: RigSimulationResult[] = [];
    const alternatives: RigSimulationResult[] = [];
    const record = (sim: RigSimulationResult) => {
      (isResidentFit(sim) ? resident : streaming).push(sim);
    };

    // 1. Check resident (100% VRAM / Unified / CPU-RAM without SSD spill)
    const residentBudgetGB = topology.isCpuOnlyRig ? usableRam : totalVramCap;
    // A file fixes the engine and weight encoding, even in the fast
    // shortlist. Evaluate it directly instead of trying a preferred quant.
    if (model.gguf) {
      for (const kvPrecisionId of ['fp16', 'q8', 'q4'] as const) {
        const sim = trySim({
          engineId: 'llamacpp',
          quantId: model.gguf.quantId,
          kvPrecisionId,
          contextLength: effContext,
          promptTokens: effPrompt,
          batchSize,
          offloadMode: initialOffloadMode(topology, model),
          speculativeMode: 'off',
          speculativeWorkload,
        });
        if (sim) record(sim);
      }
    }
    for (const engineId of model.gguf ? [] : plan.residentEngines) {
      const probe = (priority?: 'quality' | 'context') => {
        const choice = chooseBestQuantForEngineBudget(
          engineId,
          model,
          residentBudgetGB,
          kvQ8GB,
          plan,
          priority,
        );
        if (!choice) return;
        if (
          priority &&
          resident.some(
            ({ config }) =>
              config.engineId === engineId &&
              config.quantId === choice.quantId &&
              config.kvPrecisionId === choice.kvPrecisionId,
          )
        )
          return;

        const sim = evaluateWithOptionalSpec({
          engineId,
          quantId: choice.quantId,
          kvPrecisionId: choice.kvPrecisionId,
          contextLength: effContext,
          promptTokens: effPrompt,
          batchSize,
          offloadMode: topology.isCpuOnlyRig ? 'cpu_only' : 'vram_only',
          offloadTables: false,
          kvStreaming: false,
          speculativeMode: 'off',
          speculativeWorkload,
        });
        if (sim && isResidentFit(sim)) (priority ? alternatives : resident).push(sim);
      };
      probe();
      probe('quality');
      if (resolvedOpts.goal === 'max_context') probe('context');
    }

    // 2. If not resident, evaluate streaming / offload pathways (only when resident failed)
    if (!resident.length && !model.gguf) {
      // 2a. Unified or CPU-only SSD Direct I/O sparse table streaming
      if (
        (topology.isUnifiedRig || topology.isCpuOnlyRig) &&
        (model.sparseTableParamsB || model.pleParamsB || model.offloadableTableGB)
      ) {
        const dioEngine: InferenceEngineId = topology.isCpuOnlyRig
          ? (plan.residentEngines[0] ?? 'llamacpp')
          : 'llamacpp';
        const qList: LabQuantId[] =
          dioEngine === 'ik_llamacpp'
            ? ['iq4_xs', 'q4_k_m', 'iq2_s']
            : ['q4_k_m', 'q3_k_m', 'iq2_s'];
        for (const q of qList) {
          const sim = evaluateWithOptionalSpec({
            engineId: dioEngine,
            quantId: q,
            kvPrecisionId: 'q8',
            contextLength: effContext,
            promptTokens: effPrompt,
            batchSize,
            offloadMode: topology.isCpuOnlyRig ? 'cpu_only' : 'vram_only',
            offloadTables: true,
            kvStreaming: false,
            speculativeMode: 'off',
            speculativeWorkload,
          });
          if (sim) {
            record(sim);
            break;
          }
        }
      }

      // 2b. Discrete GPU MoE streaming / CPU MoE offload
      if (!resident.length && model.isMoE && plan.moeStreamingEngines.length > 0) {
        for (const engineId of plan.moeStreamingEngines) {
          const eng = INFERENCE_ENGINE_CATALOG.find((e) => e.id === engineId);
          if (!eng) continue;
          const streamQuants: LabQuantId[] =
            engineId === 'basalt'
              ? ['nvfp4', 'mxfp4', 'q4_k_m', 'q3_k_m', 'iq2_s']
              : engineId === 'ik_llamacpp'
                ? ['iq4_xs', 'q4_k_m', 'iq3_xxs', 'iq2_s']
                : engineId === 'ktransformers'
                  ? ['q4_k_m', 'q3_k_m', 'iq2_s']
                  : ['q4_k_m', 'q3_k_m', 'iq2_s'];

          for (const quantId of streamQuants) {
            if (
              !isEngineQuantAllowed(
                eng,
                quantId,
                model,
                plan.anySlotSupportsFp8,
                plan.anySlotSupportsNvfp4,
                plan.anySlotSupportsMxfp4,
              )
            ) {
              continue;
            }
            const buckets = computeLabWeightBuckets(model, quantId, eng.id);
            // Quick backbone + host RAM check before running full sim
            if (buckets.nonExpertWeightsGB > totalVramCap * 1.02) continue;
            const maxAllowedPool =
              totalVramCap +
              usableRam +
              (eng.supportsDynamicMoeCache && eng.supportsSsdTableDirectIo
                ? Math.max(4, usableRam * 0.75)
                : 0);
            if (buckets.totalWeightsGB - buckets.sparseTableGB > maxAllowedPool * 1.05) continue;

            const kvId: KvPrecisionId =
              eng.supportedKvPrecisions.includes('q4') && totalVramCap <= 12.5
                ? 'q4'
                : eng.supportedKvPrecisions.includes('q8')
                  ? 'q8'
                  : 'fp16';

            const sim = evaluateWithOptionalSpec({
              engineId,
              quantId,
              kvPrecisionId: kvId,
              contextLength: effContext,
              promptTokens: effPrompt,
              batchSize,
              offloadMode: 'auto',
              offloadTables: true,
              kvStreaming: false,
              speculativeMode: 'off',
              speculativeWorkload,
            });

            if (sim) {
              record(sim);
              break; // Found best-quality fitting streaming quant for this engine
            }
          }
        }
      }

      // 2c. Discrete GPU Dense layer offload (or fallback if sparse table offload enabled vram_only)
      if (!resident.length && !streaming.length && plan.denseOffloadEngine) {
        const denseQuants: LabQuantId[] =
          plan.denseOffloadEngine === 'ik_llamacpp'
            ? ['iq4_xs', 'q4_k_m', 'q3_k_m', 'iq2_s']
            : ['q4_k_m', 'q3_k_m', 'iq2_s'];
        for (const quantId of denseQuants) {
          const buckets = computeLabWeightBuckets(model, quantId);
          if (buckets.totalWeightsGB - buckets.sparseTableGB > totalVramCap + usableRam) continue;
          const sim = evaluateWithOptionalSpec({
            engineId: plan.denseOffloadEngine,
            quantId,
            kvPrecisionId: 'q8',
            contextLength: effContext,
            promptTokens: effPrompt,
            batchSize,
            offloadMode: 'auto',
            offloadTables: true,
            kvStreaming: false,
            speculativeMode: 'off',
            speculativeWorkload,
          });
          if (sim) {
            record(sim);
            break;
          }
        }
      }
    }

    // Keep the legacy resident-first utility winner for the default catalog.
    // Explicit goals can instead choose any permitted shortlisted configuration.
    const pool = resident.length ? resident : streaming;
    let balanced = pool[0] ?? alternatives[0];
    if (!balanced) {
      if (memory.blockedTier) {
        unavailable.push({
          model,
          blockedBy: memory.blockedTier,
          reason: blockedMemoryReason(memory.blockedTier),
        });
      } else if (tooSlow) {
        unavailable.push({
          model,
          blockedBy: 'speed',
          reason: `Below your ${minTokPerSec} tok/s target.`,
        });
      } else if ((sawUnsupported && !sawCompatible) || !plan.residentEngines.length) {
        unavailable.push({
          model,
          blockedBy: 'runtime',
          reason: 'No compatible runtime found on this rig.',
        });
      } else {
        unavailable.push({
          model,
          blockedBy: 'memory',
          reason: 'No fitting setup found at this context and batch size.',
        });
      }
      continue;
    }
    if (!model.gguf && pool.length > 1) {
      const utility = (sim: RigSimulationResult) =>
        computeModelUtilityScore(model, sim, effContext, getSsdSpillGB(sim));
      for (let i = 1; i < pool.length; i++) {
        if (utility(pool[i]) > utility(balanced)) balanced = pool[i];
      }
    }
    const entry = rankShortlist(
      model,
      [...resident, ...streaming, ...alternatives],
      balanced,
      resolvedOpts,
    );
    (entry.bucket === 'fits_in_vram' ? fitsInVram : unlockedByStreaming).push(entry);
  }

  const compare = (a: RankedModelEntry, b: RankedModelEntry) =>
    compareRankedModels(a, b, resolvedOpts.goal);
  fitsInVram.sort(compare);
  unlockedByStreaming.sort(compare);

  const elapsedMs = round2(performance.now() - startMs);

  return {
    topology,
    options: resolvedOpts,
    totalEvaluated: candidateModels.length,
    fitsInVram,
    unlockedByStreaming,
    unavailable,
    unrunnableCount: unavailable.length,
    elapsedMs,
  };
}
