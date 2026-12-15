// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { Suspense, lazy, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  CLUSTER_INTERCONNECTS,
  CPU_FAMILIES,
  DEFAULT_CALCULATOR_STATE,
  GPU_PRESETS,
  LAB_STORAGE_TIERS,
  MODEL_PRESETS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  RAM_GENERATIONS,
  formatContextLabel,
  getLabQuantFormat,
  getRamGenSpec,
  resolveModel,
  round1,
  serializeStateToQuery,
  type CalculatorState,
  type ClusterInterconnectId,
  type CpuFamilyId,
  type CustomModelSpec,
  type HostLinkId,
  type InferenceEngineId,
  type KvPrecisionId,
  type LabQuantId,
  type LabStorageTierId,
  type ModelPreset,
  type NumaModeId,
  type OsEnvId,
  type QuantId,
  type RamGenId,
  type RuntimeEngine,
} from '@lib/utils/llmVramEngine';
import {
  classifyRigPlacement,
  resolveRigTopology,
  simulateRigRun,
  type RigCpuOverrides,
  type RigGpuSlot,
  type RigSimulationResult,
  type RigSpec,
  type SpeculativeMode,
  type SpeculativeWorkload,
} from '@lib/utils/rigPhysicsEngine';
import type {
  Mode1SolveResult,
  OptimalRecipe,
  RecipeRole,
  RuntimeComparisonRow,
  SpeculativePreference,
} from '@lib/utils/rigSolver';
import { EmbedButton } from '@components/ui/EmbedButton';
import {
  RigWorkbenchCanvas,
  type InspectorTarget,
  type SnappedPartsState,
} from './rig-lab/RigWorkbenchCanvas';
import { RigSetupWizard, type SetupStep } from './rig-lab/RigSetupWizard';
import type { InspectorTab } from './rig-lab/ComponentInspector';

// Strict code splitting: inspector, assessment overlay, Mode 2, and Mode 3 stay in lazy chunks
const ComponentInspector = lazy(() => import('./rig-lab/ComponentInspector'));
const Mode2CatalogRankerView = lazy(() => import('./rig-lab/Mode2CatalogRankerView'));
const Mode3CostComparisonView = lazy(() => import('./rig-lab/Mode3CostComparisonView'));
const RuntimeAssessmentOverlay = lazy(() => import('./rig-lab/RuntimeAssessmentOverlay'));

export interface LlmRigLabProps {
  readonly embedMode?: boolean;
}

type LabMode = 'optimize' | 'rank' | 'cost';
type RigSolverModule = typeof import('@lib/utils/rigSolver');

const MAX_GPU_SLOTS = 8;

const BLANK_RIG: RigSpec = {
  osEnv: 'linux_desktop',
  cpuFamilyId: 'modern_standard',
  hostRamGB: 32,
  storageTier: 'nvme4',
  gpus: [],
  electricityUsdPerKwh: 0.16,
};

const EXAMPLE_PRESET_ID = 'gaming-pc-rtx4090';
const EXAMPLE_RIG: RigSpec = {
  label: 'Gaming PC (RTX 4090 24 GB + Ryzen 7000)',
  osEnv: 'windows_wddm',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'rtx-4090-24', linkType: 'pcie4_x16', isDisplayPrimary: true }],
  electricityUsdPerKwh: 0.16,
};

const NONE_SNAPPED: SnappedPartsState = {
  cpu: false,
  gpus: false,
  ramAndStorage: false,
  model: false,
};

const ALL_SNAPPED: SnappedPartsState = {
  cpu: true,
  gpus: true,
  ramAndStorage: true,
  model: true,
};

const DEFAULT_MODEL_ID = MODEL_PRESETS.some((m) => m.id === 'qwen-4-35b-a3b')
  ? 'qwen-4-35b-a3b'
  : MODEL_PRESETS[0].id;
const DEFAULT_CONTEXT = 16384;
const DEFAULT_PROMPT_TOKENS = 2048;
const DEFAULT_BATCH_SIZE = 1;
const DEFAULT_MIN_SPEED = 15;
const DEFAULT_SPEC_PREF: SpeculativePreference = 'auto';
const DEFAULT_SPEC_WORKLOAD: SpeculativeWorkload = 'code';

const DOCK_CONTEXT_STEPS: readonly number[] = [16384, 32768, 65536, 131072, 262144];
const DOCK_BATCH_STEPS: readonly number[] = [1, 2, 4, 8];

const LAB_HUD_STYLES = `
@keyframes hud-live-ping {
  0% { transform: scale(1); opacity: 0.7; }
  75%, 100% { transform: scale(2.1); opacity: 0; }
}
@media (prefers-reduced-motion: no-preference) {
  .hud-live-ring {
    animation: hud-live-ping 2.2s cubic-bezier(0, 0, 0.2, 1) infinite;
  }
}
`;

const LAB_MODES: readonly { readonly id: LabMode; readonly label: string }[] = [
  { id: 'optimize', label: 'Lab' },
  { id: 'rank', label: 'What Can I Run' },
  { id: 'cost', label: 'VPS vs. Buy' },
];

function recipeConfigKey(sim: RigSimulationResult): string {
  return [
    sim.config.engineId,
    sim.config.quantId,
    sim.config.kvPrecisionId,
    sim.resolvedOffloadMode,
    sim.speculative.effectiveMode,
  ].join('|');
}

function goalShortLabel(role: RecipeRole): string {
  switch (role) {
    case 'max_speed':
      return 'Fastest';
    case 'best_quality':
      return 'Best Quality';
    case 'max_context':
      return 'Max Context';
  }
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

function buildVramCalculatorDeepLink(
  sim: RigSimulationResult | null,
  rig: RigSpec,
  selectedModelId: string,
  customModelSpec: CustomModelSpec,
): string {
  if (!sim) return '/tools/llm-vram-calculator/';
  const topo = sim.topology;
  const isSingleOrHomoGpu =
    !topo.isCpuOnlyRig &&
    topo.activeGpuSlots.length > 0 &&
    topo.activeGpuSlots.every((s) => s.gpu.id === topo.activeGpuSlots[0].gpu.id);

  let gpuId = 'rtx-4090-24';
  let gpuCount = 1;
  let customGpu = {
    name: 'Custom Rig',
    vramGB: Math.max(2, round1(topo.totalRawVramGB)),
    bandwidthGBs: Math.max(15, Math.round(sim.rawHarmonicBandwidthGBs || topo.effectiveHostRamBwGBs)),
    isUnified: topo.isUnifiedRig,
    isCpuOnly: topo.isCpuOnlyRig,
  };

  if (topo.isCpuOnlyRig) {
    gpuId = 'custom';
    gpuCount = 1;
    customGpu = {
      name: topo.cpuFamily.shortLabel,
      vramGB: Math.max(8, Math.round(rig.hostRamGB)),
      bandwidthGBs: Math.max(15, Math.round(topo.effectiveHostRamBwGBs)),
      isUnified: false,
      isCpuOnly: true,
    };
  } else if (isSingleOrHomoGpu) {
    gpuId = topo.activeGpuSlots[0].gpu.id;
    gpuCount = topo.activeGpuSlots.length;
  } else {
    gpuId = 'custom';
    gpuCount = 1;
    const label = topo.activeGpuSlots.map((s) => s.gpu.shortName).join(' + ');
    customGpu = {
      name: label.slice(0, 42),
      vramGB: Math.max(2, round1(topo.totalRawVramGB)),
      bandwidthGBs: Math.max(15, Math.round(sim.rawHarmonicBandwidthGBs || 500)),
      isUnified: topo.isUnifiedRig,
      isCpuOnly: false,
    };
  }

  const customModel: CustomModelSpec =
    selectedModelId === 'custom'
      ? customModelSpec
      : DEFAULT_CALCULATOR_STATE.customModel;

  const calcState: CalculatorState = {
    ...DEFAULT_CALCULATOR_STATE,
    modelId: selectedModelId,
    customModel,
    quantId: mapLabQuantToCalculatorQuant(sim.config.quantId),
    kvPrecisionId: sim.config.kvPrecisionId,
    contextLength: sim.config.contextLength,
    batchSize: sim.config.batchSize ?? 1,
    mode: 'inference',
    runtime: mapEngineToCalculatorRuntime(sim.config.engineId),
    gpuId,
    customGpu,
    gpuCount,
    clusterInterconnect: rig.clusterInterconnect ?? 'auto',
    unifiedOverride: Boolean(rig.unifiedOverride),
    offloadLayers: sim.offloadLayersUsed,
    moeOffloadLayers: sim.moeOffloadLayersUsed,
    llamaMoeCache:
      sim.config.engineId === 'llamacpp' && sim.resolvedOffloadMode === 'moe_cache',
    offloadTables:
      sim.offloadedTableGB > 0.05 ||
      sim.ssdOffloadedTableGB > 0.05 ||
      Boolean(sim.config.offloadTables),
    hostRamGB: Math.round(rig.hostRamGB),
    ramType:
      topo.effectiveHostRamBwGBs >= 260
        ? 'ddr5_12ch'
        : topo.effectiveHostRamBwGBs >= 115
          ? 'ddr4_8ch'
          : getRamGenSpec(topo.ramGen).legacySystemRamType,
    storageType: topo.storageSpec.legacyStorageId,
    kvStreaming: Boolean(sim.config.kvStreaming),
  };

  return `/tools/llm-vram-calculator/?${serializeStateToQuery(calcState)}`;
}

function legacyCopy(text: string): boolean {
  const prev = document.activeElement as HTMLElement | null;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.cssText = 'position:fixed;inset-block-start:0;opacity:0;pointer-events:none';
  document.body.append(ta);
  ta.select();
  try {
    return document.execCommand('copy');
  } catch {
    return false;
  } finally {
    ta.remove();
    prev?.focus?.({ preventScroll: true });
  }
}

function serializeLabQuery(opts: {
  mode: LabMode;
  setupComplete: boolean;
  rig: RigSpec;
  activePresetId: string | null;
  selectedModelId: string;
  targetContext: number;
  promptTokens: number;
  batchSize: number;
  minQualitySpeed: number;
  speculativePreference: SpeculativePreference;
  speculativeWorkload: SpeculativeWorkload;
}): string {
  const params = new URLSearchParams();
  if (opts.mode !== 'optimize') params.set('mode', opts.mode);
  if (!opts.setupComplete) {
    if (opts.selectedModelId !== 'custom' && opts.selectedModelId !== DEFAULT_MODEL_ID) {
      params.set('model', opts.selectedModelId);
    }
    return params.toString();
  }

  if (opts.selectedModelId !== 'custom') {
    params.set('model', opts.selectedModelId);
  }
  if (opts.targetContext !== DEFAULT_CONTEXT) params.set('ctx', String(opts.targetContext));
  if (opts.promptTokens !== DEFAULT_PROMPT_TOKENS) params.set('ptok', String(opts.promptTokens));
  if (opts.batchSize !== DEFAULT_BATCH_SIZE) params.set('batch', String(opts.batchSize));
  if (opts.minQualitySpeed !== DEFAULT_MIN_SPEED) params.set('ms', String(opts.minQualitySpeed));
  if (opts.speculativePreference !== DEFAULT_SPEC_PREF) {
    params.set('spec', opts.speculativePreference);
  }
  if (opts.speculativeWorkload !== DEFAULT_SPEC_WORKLOAD) {
    params.set('wl', opts.speculativeWorkload);
  }

  const elec = opts.rig.electricityUsdPerKwh ?? 0.16;
  if (Math.abs(elec - 0.16) > 0.001) params.set('elec', String(elec));

  if (opts.activePresetId) {
    params.set('preset', opts.activePresetId);
  } else {
    params.set('os', opts.rig.osEnv);
    params.set('cpu', opts.rig.cpuFamilyId);
    params.set('ram', String(opts.rig.hostRamGB));
    params.set('ssd', opts.rig.storageTier);
    const gpuStr = opts.rig.gpus
      .map((g) => `${g.gpuId}@${g.linkType ?? 'auto'}${g.isDisplayPrimary ? '@1' : ''}`)
      .join(',');
    params.set('gpus', gpuStr || 'none');
    if (opts.rig.clusterInterconnect && opts.rig.clusterInterconnect !== 'auto') {
      params.set('ic', opts.rig.clusterInterconnect);
    }
    if (opts.rig.unifiedOverride) params.set('uo', '1');
    const ov = opts.rig.cpuOverrides;
    if (ov?.ramGen) params.set('rg', ov.ramGen);
    if (ov?.channels !== undefined) params.set('ch', String(ov.channels));
    if (ov?.sockets !== undefined) params.set('sk', String(ov.sockets));
    if (ov?.numaMode) params.set('nm', ov.numaMode);
    if (ov?.hostPcieGen !== undefined) params.set('pg', String(ov.hostPcieGen));
    if (ov?.customRamBwGBs) params.set('rbw', String(ov.customRamBwGBs));
    if (ov?.vcpuShareDerating !== undefined && ov.vcpuShareDerating < 0.999) {
      params.set('vsd', String(ov.vcpuShareDerating));
    }
  }

  return params.toString();
}

function InspectorLoadingSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex h-full min-h-[260px] w-full flex-col gap-3 rounded-2xl border border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-4"
    >
      <div className="h-9 animate-pulse rounded-xl bg-[var(--color-bg-subtle)]" />
      <div className="h-24 animate-pulse rounded-xl bg-[var(--color-bg-subtle)]" />
      <div className="flex-1 animate-pulse rounded-xl bg-[var(--color-bg-subtle)]" />
    </div>
  );
}

function ModeLoadingSkeleton({ label }: { readonly label: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex min-h-[480px] flex-col gap-4 rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_86%,transparent)] p-5 backdrop-blur-xl"
    >
      <div className="flex items-center justify-between gap-3">
        <div className="h-5 w-44 animate-pulse rounded-md bg-[var(--color-bg-elevated)]" />
        <span className="font-mono text-xs text-[var(--color-text-muted)]">Loading {label}...</span>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="h-32 animate-pulse rounded-xl bg-[var(--color-bg-elevated)]" />
        <div className="h-32 animate-pulse rounded-xl bg-[var(--color-bg-elevated)]" />
      </div>
      <div className="h-60 flex-1 animate-pulse rounded-xl bg-[var(--color-bg-elevated)]" />
    </div>
  );
}

export function LlmRigLab({ embedMode = false }: LlmRigLabProps) {
  const [activeMode, setActiveMode] = useState<LabMode>('optimize');

  // Step-by-step hardware onboarding state
  const [setupComplete, setSetupComplete] = useState<boolean>(false);
  const [isAssessing, setIsAssessing] = useState<boolean>(false);
  const [setupStep, setSetupStep] = useState<SetupStep>(1);
  const [snapped, setSnapped] = useState<SnappedPartsState>(NONE_SNAPPED);

  const [rig, setRig] = useState<RigSpec>(BLANK_RIG);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [matchedCpuChipLabel, setMatchedCpuChipLabel] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>(DEFAULT_MODEL_ID);
  const [customModel, setCustomModel] = useState<CustomModelSpec>(
    DEFAULT_CALCULATOR_STATE.customModel,
  );
  const [targetContext, setTargetContext] = useState<number>(DEFAULT_CONTEXT);
  const [promptTokens, setPromptTokens] = useState<number>(DEFAULT_PROMPT_TOKENS);
  const [batchSize, setBatchSize] = useState<number>(DEFAULT_BATCH_SIZE);
  const [minQualitySpeed, setMinQualitySpeed] = useState<number>(DEFAULT_MIN_SPEED);
  const [speculativePreference, setSpeculativePreference] =
    useState<SpeculativePreference>(DEFAULT_SPEC_PREF);
  const [speculativeWorkload, setSpeculativeWorkload] =
    useState<SpeculativeWorkload>(DEFAULT_SPEC_WORKLOAD);

  // Permanent Right Inspector Rail state: 3 permanent tabs + strict 1:1 contextual editor overlay
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('overview');
  const [editorTarget, setEditorTarget] = useState<InspectorTarget>(null);
  const [selectedRecipeRole, setSelectedRecipeRole] = useState<RecipeRole>('max_speed');
  const [selectedCandidateKey, setSelectedCandidateKey] = useState<string | null>(null);
  const [overrideSimulation, setOverrideSimulation] = useState<RigSimulationResult | null>(null);
  const [pinnedQuantId, setPinnedQuantId] = useState<LabQuantId | null>(null);
  const [pinnedKvPrecisionId, setPinnedKvPrecisionId] = useState<KvPrecisionId | null>(null);

  const [shareState, setShareState] = useState<'idle' | 'copied'>('idle');
  const [cliCopyState, setCliCopyState] = useState<'idle' | 'copied'>('idle');
  const [solverMod, setSolverMod] = useState<RigSolverModule | null>(null);
  const shareTimerRef = useRef<number | null>(null);
  const cliCopyTimerRef = useRef<number | null>(null);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const tablistId = useId();

  // Hydrate shared URLs on mount
  useEffect(() => {
    if (typeof window === 'undefined' || !window.location.search) return;
    const params = new URLSearchParams(window.location.search);

    const modeParam = params.get('mode');
    if (modeParam === 'optimize' || modeParam === 'cost') {
      setActiveMode(modeParam);
    } else if (modeParam === 'rank' || modeParam === 'catalog') {
      setActiveMode('rank');
    }

    const modelParam = params.get('model');
    const hasModelParam = Boolean(modelParam && MODEL_PRESETS.some((m) => m.id === modelParam));
    if (hasModelParam && modelParam) {
      setSelectedModelId(modelParam);
    }

    const ctxNum = Number(params.get('ctx'));
    if (Number.isFinite(ctxNum) && ctxNum >= 1024 && ctxNum <= 2097152) {
      setTargetContext(Math.round(ctxNum));
    }

    const ptokNum = Number(params.get('ptok'));
    if (Number.isFinite(ptokNum) && ptokNum >= 128 && ptokNum <= 131072) {
      setPromptTokens(Math.round(ptokNum));
    }

    const batchNum = Number(params.get('batch'));
    if (Number.isFinite(batchNum) && batchNum >= 1 && batchNum <= 64) {
      setBatchSize(Math.round(batchNum));
    }

    const msNum = Number(params.get('ms'));
    if (msNum === 10 || msNum === 15 || msNum === 30) {
      setMinQualitySpeed(msNum);
    }

    const specParam = params.get('spec');
    if (
      specParam === 'auto' ||
      specParam === 'off' ||
      specParam === 'mtp' ||
      specParam === 'dflash'
    ) {
      setSpeculativePreference(specParam);
    }

    const wlParam = params.get('wl');
    if (wlParam === 'code' || wlParam === 'prose') {
      setSpeculativeWorkload(wlParam);
    }

    const elecNum = Number(params.get('elec'));
    const validElec =
      Number.isFinite(elecNum) && elecNum >= 0.01 && elecNum <= 1.0 ? elecNum : 0.16;

    const presetParam = params.get('preset') ?? params.get('rig');
    if (presetParam) {
      void import('@lib/utils/rigSolver').then((mod) => {
        setSolverMod(mod);
        const found = mod.RIG_ARCHETYPE_PRESETS.find((p) => p.id === presetParam);
        if (found) {
          setRig({ ...found.rig, electricityUsdPerKwh: validElec });
          setActivePresetId(found.id);
        } else {
          setRig({ ...EXAMPLE_RIG, electricityUsdPerKwh: validElec });
          setActivePresetId(EXAMPLE_PRESET_ID);
        }
        setSnapped(ALL_SNAPPED);
        setSetupComplete(true);
      });
      return;
    }

    const gpusParam = params.get('gpus');
    const osParam = params.get('os');
    const cpuParam = params.get('cpu');
    const ramParam = params.get('ram');
    const ssdParam = params.get('ssd');
    const hasHardwareParams =
      gpusParam !== null ||
      osParam !== null ||
      cpuParam !== null ||
      ramParam !== null ||
      ssdParam !== null;

    if (hasHardwareParams) {
      const validOs: OsEnvId =
        osParam && OS_ENVIRONMENTS.some((o) => o.id === osParam)
          ? (osParam as OsEnvId)
          : EXAMPLE_RIG.osEnv;
      const validCpu: CpuFamilyId =
        cpuParam && CPU_FAMILIES.some((c) => c.id === cpuParam)
          ? (cpuParam as CpuFamilyId)
          : EXAMPLE_RIG.cpuFamilyId;
      const ramNum = Number(ramParam);
      const validRam =
        Number.isFinite(ramNum) && ramNum >= 16 && ramNum <= 2048
          ? Math.round(ramNum)
          : EXAMPLE_RIG.hostRamGB;
      const validSsd: LabStorageTierId =
        ssdParam && LAB_STORAGE_TIERS.some((s) => s.id === ssdParam)
          ? (ssdParam as LabStorageTierId)
          : EXAMPLE_RIG.storageTier;

      const parsedGpus: RigGpuSlot[] = [];
      if (gpusParam && gpusParam !== 'none') {
        for (const chunk of gpusParam.split(',').slice(0, MAX_GPU_SLOTS)) {
          const [gid, linkRaw, dispRaw] = chunk.split('@');
          if (!gid || !GPU_PRESETS.some((g) => g.id === gid)) continue;
          const validLink =
            linkRaw && PCIE_HOST_LINKS.some((l) => l.id === linkRaw)
              ? (linkRaw as HostLinkId)
              : undefined;
          parsedGpus.push({
            gpuId: gid,
            ...(validLink ? { linkType: validLink } : {}),
            ...(dispRaw === '1' ? { isDisplayPrimary: true } : {}),
          });
        }
      }

      const ov: Record<string, unknown> = {};
      const rgParam = params.get('rg');
      if (rgParam && RAM_GENERATIONS.some((r) => r.id === rgParam)) {
        ov.ramGen = rgParam as RamGenId;
      }
      const chNum = Number(params.get('ch'));
      if (Number.isFinite(chNum) && chNum >= 1 && chNum <= 16) ov.channels = Math.round(chNum);
      const skNum = Number(params.get('sk'));
      if (skNum === 1 || skNum === 2 || skNum === 4) ov.sockets = skNum;
      const nmParam = params.get('nm');
      if (nmParam === 'single' || nmParam === 'numa_aware' || nmParam === 'numa_unaware') {
        ov.numaMode = nmParam as NumaModeId;
      }
      const pgNum = Number(params.get('pg'));
      if (pgNum === 3 || pgNum === 4 || pgNum === 5) ov.hostPcieGen = pgNum;
      const rbwNum = Number(params.get('rbw'));
      if (Number.isFinite(rbwNum) && rbwNum >= 8 && rbwNum <= 4000) {
        ov.customRamBwGBs = Math.round(rbwNum);
      }
      const vsdNum = Number(params.get('vsd'));
      if (Number.isFinite(vsdNum) && vsdNum >= 0.1 && vsdNum <= 1.0) {
        ov.vcpuShareDerating = Number(vsdNum.toFixed(2));
      }

      const icParam = params.get('ic');
      const validIc: ClusterInterconnectId | undefined =
        icParam && CLUSTER_INTERCONNECTS.some((c) => c.id === icParam)
          ? (icParam as ClusterInterconnectId)
          : undefined;

      setRig({
        osEnv: validOs,
        cpuFamilyId: validCpu,
        hostRamGB: validRam,
        storageTier: validSsd,
        gpus: gpusParam === 'none' ? [] : parsedGpus.length > 0 ? parsedGpus : EXAMPLE_RIG.gpus,
        ...(validIc ? { clusterInterconnect: validIc } : {}),
        unifiedOverride: params.get('uo') === '1',
        electricityUsdPerKwh: validElec,
        ...(Object.keys(ov).length > 0 ? { cpuOverrides: ov as RigCpuOverrides } : {}),
      });
      setActivePresetId(null);
      setSnapped(ALL_SNAPPED);
      setSetupComplete(true);
      return;
    }

    if (hasModelParam) {
      setRig({ ...EXAMPLE_RIG, electricityUsdPerKwh: validElec });
      setActivePresetId(EXAMPLE_PRESET_ID);
      setSnapped(ALL_SNAPPED);
      setSetupComplete(true);
    } else if (Math.abs(validElec - 0.16) > 0.001) {
      setRig((prev) => ({ ...prev, electricityUsdPerKwh: validElec }));
    }
  }, []);

  useEffect(() => {
    return () => {
      if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
      if (cliCopyTimerRef.current !== null) window.clearTimeout(cliCopyTimerRef.current);
    };
  }, []);

  // Load rigSolver chunk dynamically on demand (prefetch once user enters Step 2+ or finishes setup)
  useEffect(() => {
    if (solverMod) return;
    if (setupStep < 2 && !setupComplete) return;
    let cancelled = false;
    void import('@lib/utils/rigSolver').then((mod) => {
      if (!cancelled) setSolverMod(mod);
    });
    return () => {
      cancelled = true;
    };
  }, [solverMod, setupStep, setupComplete]);

  // Prefetch inspector & assessment overlay before Step 4 completes
  useEffect(() => {
    if (setupStep >= 3 || setupComplete) {
      void import('./rig-lab/ComponentInspector');
      if (!setupComplete) {
        void import('./rig-lab/RuntimeAssessmentOverlay');
      }
    }
  }, [setupStep, setupComplete]);

  const topology = useMemo(() => resolveRigTopology(rig), [rig]);
  const resolvedModel = useMemo(
    () => resolveModel(selectedModelId, customModel),
    [selectedModelId, customModel],
  );

  // Solve optimal recipes once setup completes
  const solveResult: Mode1SolveResult | null = useMemo(() => {
    if (activeMode !== 'optimize' || !solverMod || !setupComplete) return null;
    return solverMod.solveOptimalRecipes(rig, resolvedModel, {
      targetContext,
      promptTokens,
      batchSize,
      minUsableTokPerSec: minQualitySpeed,
      speculativePreference,
      speculativeWorkload,
      includeAllCandidates: true,
    });
  }, [
    activeMode,
    solverMod,
    setupComplete,
    rig,
    resolvedModel,
    targetContext,
    promptTokens,
    batchSize,
    minQualitySpeed,
    speculativePreference,
    speculativeWorkload,
  ]);

  // Compare all 11 audited runtimes on current hardware + model
  const runtimeComparisonRows: readonly RuntimeComparisonRow[] = useMemo(() => {
    if (activeMode !== 'optimize' || !setupComplete || !solveResult || !solverMod) return [];
    return solverMod.compareAllRuntimesForRig(
      rig,
      resolvedModel,
      {
        targetContext,
        promptTokens,
        batchSize,
        minUsableTokPerSec: minQualitySpeed,
        speculativePreference,
        speculativeWorkload,
        includeAllCandidates: true,
      },
      solveResult,
    );
  }, [
    activeMode,
    setupComplete,
    solveResult,
    solverMod,
    rig,
    resolvedModel,
    targetContext,
    promptTokens,
    batchSize,
    minQualitySpeed,
    speculativePreference,
    speculativeWorkload,
  ]);

  // Resolve base recipe (solver pick OR user-selected runtime from Tab 2)
  const baseRecipe: OptimalRecipe | null = useMemo(() => {
    if (!solveResult || solveResult.recipes.length === 0) return null;
    const tierLabelFor = (sim: RigSimulationResult) =>
      solverMod
        ? solverMod.getQualityTierLabel(sim.config.quantId, resolvedModel)
        : sim.effectiveQuantLabel;

    if (selectedCandidateKey) {
      const matchedRecipe = solveResult.recipes.find(
        (r) => recipeConfigKey(r.simulation) === selectedCandidateKey,
      );
      if (matchedRecipe) return matchedRecipe;

      const matchedCompRow = runtimeComparisonRows.find(
        (row) => row.bestSimulation && recipeConfigKey(row.bestSimulation) === selectedCandidateKey,
      );
      if (matchedCompRow?.bestSimulation) {
        const sim = matchedCompRow.bestSimulation;
        const specNote =
          sim.speculative.effectiveMode !== 'off' ? ` + ${sim.speculative.label}` : '';
        return {
          role: selectedRecipeRole,
          title: `${sim.engine.shortLabel} ${sim.effectiveQuantLabel}`,
          qualityTierLabel: tierLabelFor(sim),
          whyItWon: `${sim.engine.shortLabel} (${sim.effectiveQuantLabel}, ${sim.config.kvPrecisionId.toUpperCase()} KV${specNote}) delivers ${sim.estimatedTokPerSec} tok/s with ${sim.ttftSeconds}s TTFT and up to ${formatContextLabel(sim.maxSafeContextTokens)} safe context.`,
          qualityFloorRelaxed: false,
          speedFloorRelaxed: false,
          simulation: sim,
        };
      }

      if (overrideSimulation && recipeConfigKey(overrideSimulation) === selectedCandidateKey) {
        return {
          role: selectedRecipeRole,
          title: `${overrideSimulation.engine.shortLabel} ${overrideSimulation.effectiveQuantLabel}`,
          qualityTierLabel: tierLabelFor(overrideSimulation),
          whyItWon: `Manually selected ${overrideSimulation.engine.shortLabel} runtime.`,
          qualityFloorRelaxed: false,
          speedFloorRelaxed: false,
          simulation: overrideSimulation,
        };
      }
    }
    return (
      solveResult.recipes.find((r) => r.role === selectedRecipeRole) ?? solveResult.recipes[0]
    );
  }, [
    solveResult,
    solverMod,
    runtimeComparisonRows,
    selectedCandidateKey,
    selectedRecipeRole,
    overrideSimulation,
    resolvedModel,
  ]);

  // Apply optional Tune Tab Quant / KV overrides live via simulateRigRun
  const activeRecipe: OptimalRecipe | null = useMemo(() => {
    if (!baseRecipe) return null;
    if (!pinnedQuantId && !pinnedKvPrecisionId) return baseRecipe;

    const baseSim = baseRecipe.simulation;
    const effContext = Math.min(targetContext, resolvedModel.maxContext);
    const effPrompt = Math.min(promptTokens, effContext);
    const nextSpecMode: SpeculativeMode =
      speculativePreference === 'off'
        ? 'off'
        : speculativePreference === 'mtp'
          ? 'mtp'
          : speculativePreference === 'dflash'
            ? 'dflash'
            : baseSim.speculative.effectiveMode;

    const tunedSim = simulateRigRun(rig, resolvedModel, {
      ...baseSim.config,
      quantId: pinnedQuantId ?? baseSim.config.quantId,
      kvPrecisionId: pinnedKvPrecisionId ?? baseSim.config.kvPrecisionId,
      contextLength: effContext,
      promptTokens: effPrompt,
      batchSize,
      offloadMode: 'auto',
      speculativeMode: nextSpecMode,
      speculativeWorkload,
    });

    const quantLabel = pinnedQuantId
      ? getLabQuantFormat(pinnedQuantId).shortLabel
      : tunedSim.effectiveQuantLabel;
    const placement = classifyRigPlacement(tunedSim);
    return {
      ...baseRecipe,
      title: `${tunedSim.engine.shortLabel} ${quantLabel} (Tuned)`,
      qualityTierLabel: solverMod
        ? solverMod.getQualityTierLabel(tunedSim.config.quantId, resolvedModel)
        : quantLabel,
      whyItWon:
        tunedSim.status === 'oom'
          ? `Pinned ${quantLabel} with ${tunedSim.config.kvPrecisionId.toUpperCase()} KV overflows available memory by ${round1(tunedSim.overflowGB)} GB. Switch to a smaller quant or click Reset.`
          : `Custom tuned ${tunedSim.engine.shortLabel} (${quantLabel}, ${tunedSim.config.kvPrecisionId.toUpperCase()} KV) running at ${tunedSim.estimatedTokPerSec} tok/s. ${placement.shortSummary}`,
      simulation: tunedSim,
    };
  }, [
    baseRecipe,
    pinnedQuantId,
    pinnedKvPrecisionId,
    rig,
    resolvedModel,
    targetContext,
    promptTokens,
    batchSize,
    speculativePreference,
    speculativeWorkload,
    solverMod,
  ]);

  const activeSim = activeRecipe?.simulation ?? null;
  const activePlacement = useMemo(
    () => (activeSim ? classifyRigPlacement(activeSim) : null),
    [activeSim],
  );

  // Exact deterministic speedouts matching internal engine & inspector 1:1 (zero artificial jitter)
  const displayTokPerSec =
    activeSim && activeSim.status !== 'oom' ? activeSim.estimatedTokPerSec : 0;
  const displayTotalTokPerSec =
    activeSim && activeSim.status !== 'oom' ? activeSim.batchedTokPerSec : 0;

  const handleChangeRig = useCallback((nextRig: RigSpec) => {
    setRig(nextRig);
    setActivePresetId(null);
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
    setEditorTarget((prev) => {
      if (
        prev &&
        (prev.kind === 'gpu' || prev.kind === 'cable') &&
        prev.slotIndex >= nextRig.gpus.length
      ) {
        return null;
      }
      return prev;
    });
  }, []);

  const handleCompleteSetup = useCallback(() => {
    setSnapped(ALL_SNAPPED);
    setSetupComplete(true);
    setIsAssessing(true);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleAssessmentComplete = useCallback(() => {
    setIsAssessing(false);
  }, []);

  const handleQuickExample = useCallback(() => {
    setRig(EXAMPLE_RIG);
    setActivePresetId(EXAMPLE_PRESET_ID);
    setMatchedCpuChipLabel(null);
    setSelectedModelId(DEFAULT_MODEL_ID);
    setTargetContext(DEFAULT_CONTEXT);
    setSnapped(ALL_SNAPPED);
    setSetupComplete(true);
    setIsAssessing(false);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleStartOver = useCallback(() => {
    setActiveMode('optimize');
    setSetupComplete(false);
    setIsAssessing(false);
    setSetupStep(1);
    setSnapped(NONE_SNAPPED);
    setRig(BLANK_RIG);
    setActivePresetId(null);
    setMatchedCpuChipLabel(null);
    setSelectedModelId(DEFAULT_MODEL_ID);
    setCustomModel(DEFAULT_CALCULATOR_STATE.customModel);
    setTargetContext(DEFAULT_CONTEXT);
    setPromptTokens(DEFAULT_PROMPT_TOKENS);
    setBatchSize(DEFAULT_BATCH_SIZE);
    setMinQualitySpeed(DEFAULT_MIN_SPEED);
    setSpeculativePreference(DEFAULT_SPEC_PREF);
    setSpeculativeWorkload(DEFAULT_SPEC_WORKLOAD);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSelectedRecipeRole('max_speed');
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
    if (typeof window !== 'undefined' && window.location.search) {
      try {
        window.history.replaceState(null, '', window.location.pathname);
      } catch {
        // Ignore sandboxed iframe history restrictions
      }
    }
  }, []);

  // Strict 1:1 Click-Target Mapping from 2D Canvas
  const handleSelectCanvasTarget = useCallback(
    (target: InspectorTarget) => {
      if (!setupComplete) {
        if (!target) return;
        if (target.kind === 'cpu') setSetupStep(1);
        else if (
          target.kind === 'gpu' ||
          target.kind === 'add_gpu' ||
          target.kind === 'cable' ||
          target.kind === 'cluster_link'
        ) {
          setSetupStep(topology.isUnifiedRig ? 1 : 2);
        } else if (target.kind === 'ram' || target.kind === 'storage') {
          setSetupStep(topology.isUnifiedRig ? 1 : 3);
        } else if (target.kind === 'model') {
          setSetupStep(4);
        }
        return;
      }
      setEditorTarget(target);
    },
    [setupComplete, topology.isUnifiedRig],
  );

  // Instant + Connect Box / Mac action directly from the 2D unified canvas
  const handleQuickConnectUnifiedBox = useCallback(() => {
    const first = topology.activeGpuSlots[0];
    if (!first || !first.isUnified || rig.gpus.length >= MAX_GPU_SLOTS) return;
    const nextQty = rig.gpus.length + 1;
    const defaultLink: ClusterInterconnectId =
      first.gpu.defaultInterconnect ?? (first.gpu.isAppleSilicon ? 'tb5_120g' : 'nic_200g');
    const nextRig: RigSpec = {
      ...rig,
      hostRamGB: first.gpu.vramGB * nextQty,
      clusterInterconnect:
        rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
          ? rig.clusterInterconnect
          : defaultLink,
      gpus: Array.from({ length: nextQty }, (_, idx) => ({
        gpuId: first.gpu.id,
        linkType: 'unified_soc' as const,
        isDisplayPrimary: idx === 0,
      })),
    };
    setRig(nextRig);
    setActivePresetId(null);
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setEditorTarget({ kind: 'gpu', slotIndex: 0 });
  }, [rig, topology.activeGpuSlots]);

  // Quick-Control Dock Quant & KV pill ALWAYS opens the Tune tab (NEVER Replace Model!)
  const handleOpenTuneTab = useCallback(() => {
    setEditorTarget(null);
    setInspectorTab('tune');
  }, []);

  const handleSelectModelById = useCallback((modelId: string) => {
    const found = MODEL_PRESETS.find((m) => m.id === modelId);
    if (!found) return;
    setSelectedModelId(found.id);
    setTargetContext((prev) => Math.min(prev, found.maxContext));
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleImportCustomModel = useCallback(
    (spec: CustomModelSpec, recommendedCtx?: number) => {
      setCustomModel(spec);
      setSelectedModelId('custom');
      setSelectedCandidateKey(null);
      setOverrideSimulation(null);
      setPinnedQuantId(null);
      setPinnedKvPrecisionId(null);
      if (recommendedCtx && recommendedCtx >= 2048) {
        setTargetContext((prev) => Math.min(prev, recommendedCtx));
      }
    },
    [],
  );

  const handleSelectRuntimeSimulation = useCallback((sim: RigSimulationResult) => {
    setSelectedCandidateKey(recipeConfigKey(sim));
    setOverrideSimulation(sim);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
  }, []);

  const handleSelectModelForMode1 = useCallback(
    (model: ModelPreset, customSpec?: CustomModelSpec) => {
      if (customSpec) {
        setCustomModel(customSpec);
        setSelectedModelId('custom');
      } else {
        setSelectedModelId(model.id);
      }
      setTargetContext((prev) => Math.min(prev, model.maxContext));
      setSelectedCandidateKey(null);
      setOverrideSimulation(null);
      setPinnedQuantId(null);
      setPinnedKvPrecisionId(null);
      setEditorTarget(null);
      setInspectorTab('overview');
      setSnapped(ALL_SNAPPED);
      setSetupComplete(true);
      setIsAssessing(false);
      setActiveMode('optimize');
    },
    [],
  );

  const handleLoadRigOntoBench = useCallback((nextRig: RigSpec, model: ModelPreset) => {
    setRig((prev) => ({
      ...nextRig,
      electricityUsdPerKwh: prev.electricityUsdPerKwh ?? nextRig.electricityUsdPerKwh ?? 0.16,
    }));
    setActivePresetId(null);
    setMatchedCpuChipLabel(null);
    if (MODEL_PRESETS.some((m) => m.id === model.id)) {
      setSelectedModelId(model.id);
    }
    setTargetContext((prev) => Math.min(prev, model.maxContext));
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
    setPinnedQuantId(null);
    setPinnedKvPrecisionId(null);
    setEditorTarget(null);
    setInspectorTab('overview');
    setSnapped(ALL_SNAPPED);
    setSetupComplete(true);
    setIsAssessing(false);
    setActiveMode('optimize');
  }, []);

  const handleChangeElectricity = useCallback((val: number) => {
    const clamped = Math.max(0.01, Math.min(1.0, Number(val.toFixed(2))));
    setRig((prev) => ({ ...prev, electricityUsdPerKwh: clamped }));
  }, []);

  const handleChangeTargetContext = useCallback((ctx: number) => {
    setTargetContext(ctx);
    setPromptTokens((prev) => Math.min(prev, ctx));
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
  }, []);

  const handleCopyShareLink = useCallback(async () => {
    if (typeof window === 'undefined') return;
    const qs = serializeLabQuery({
      mode: activeMode,
      setupComplete,
      rig,
      activePresetId,
      selectedModelId,
      targetContext,
      promptTokens,
      batchSize,
      minQualitySpeed,
      speculativePreference,
      speculativeWorkload,
    });
    const url = `${window.location.origin}${window.location.pathname}${qs ? `?${qs}` : ''}`;
    try {
      window.history.replaceState(null, '', `${window.location.pathname}${qs ? `?${qs}` : ''}`);
    } catch {
      // Ignore sandboxed iframe history restrictions
    }
    let ok = false;
    try {
      await navigator.clipboard.writeText(url);
      ok = true;
    } catch {
      ok = legacyCopy(url);
    }
    if (shareTimerRef.current !== null) window.clearTimeout(shareTimerRef.current);
    if (ok) {
      setShareState('copied');
      shareTimerRef.current = window.setTimeout(() => setShareState('idle'), 2200);
    }
  }, [
    activeMode,
    setupComplete,
    rig,
    activePresetId,
    selectedModelId,
    targetContext,
    promptTokens,
    batchSize,
    minQualitySpeed,
    speculativePreference,
    speculativeWorkload,
  ]);

  const handleCopyLaunchCommand = useCallback(async () => {
    if (!activeSim?.runCommand) return;
    let ok = false;
    try {
      await navigator.clipboard.writeText(activeSim.runCommand);
      ok = true;
    } catch {
      ok = legacyCopy(activeSim.runCommand);
    }
    if (cliCopyTimerRef.current !== null) window.clearTimeout(cliCopyTimerRef.current);
    if (ok) {
      setCliCopyState('copied');
      cliCopyTimerRef.current = window.setTimeout(() => setCliCopyState('idle'), 2200);
    }
  }, [activeSim]);

  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx: number | null = null;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % LAB_MODES.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + LAB_MODES.length) % LAB_MODES.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = LAB_MODES.length - 1;
    if (nextIdx !== null) {
      e.preventDefault();
      setActiveMode(LAB_MODES[nextIdx].id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  const mode2And3SpecPref: 'auto' | 'off' = speculativePreference === 'off' ? 'off' : 'auto';
  const electricityUsdPerKwh = rig.electricityUsdPerKwh ?? 0.16;

  const vramCalculatorUrl = useMemo(
    () => buildVramCalculatorDeepLink(activeSim, rig, selectedModelId, customModel),
    [activeSim, rig, selectedModelId, customModel],
  );

  const compactRigLabel = useMemo(() => {
    if (topology.isCpuOnlyRig) {
      return `${matchedCpuChipLabel ?? topology.cpuFamily.shortLabel} · ${Math.round(rig.hostRamGB)}G`;
    }
    if (topology.activeGpuSlots.length === 1) {
      return topology.activeGpuSlots[0].gpu.shortName;
    }
    if (topology.activeGpuSlots.length > 1) {
      const first = topology.activeGpuSlots[0].gpu.shortName;
      const allSame = topology.activeGpuSlots.every(
        (s) => s.gpu.id === topology.activeGpuSlots[0].gpu.id,
      );
      return allSame
        ? `${topology.activeGpuSlots.length}x ${first}`
        : `${first} +${topology.activeGpuSlots.length - 1}`;
    }
    return topology.cpuFamily.shortLabel;
  }, [topology, matchedCpuChipLabel, rig.hostRamGB]);

  const dotGridStyle = {
    backgroundColor: 'var(--color-bg)',
    backgroundImage:
      'radial-gradient(circle, color-mix(in srgb, var(--color-text-subtle) 18%, transparent) 1px, transparent 1px)',
    backgroundSize: '24px 24px',
    backgroundPosition: '12px 12px',
  } as const;

  const effectiveDockContexts = useMemo(() => {
    const base = DOCK_CONTEXT_STEPS.filter((c) => c <= resolvedModel.maxContext);
    const eff = Math.min(targetContext, resolvedModel.maxContext);
    const list = base.length > 0 ? [...base] : [resolvedModel.maxContext];
    if (!list.includes(eff)) {
      list.push(eff);
      list.sort((a, b) => a - b);
    }
    return list;
  }, [resolvedModel.maxContext, targetContext]);

  const activeSpecModeForDock: 'off' | 'prose' | 'code' =
    speculativePreference === 'off' ? 'off' : speculativeWorkload;

  const handleDockSpecToggle = (mode: 'off' | 'prose' | 'code') => {
    if (mode === 'off') {
      setSpeculativePreference('off');
    } else {
      if (speculativePreference === 'off') setSpeculativePreference('auto');
      setSpeculativeWorkload(mode);
    }
    setSelectedCandidateKey(null);
    setOverrideSimulation(null);
  };

  // Verdict pill styling for Zone 1 Top Slim Telemetry HUD
  const hudVerdictMeta = useMemo(() => {
    if (!activeSim || !activePlacement || activeSim.status === 'oom') {
      return {
        label: 'OOM',
        summary:
          solveResult?.cannotFitDiagnostic?.headline ??
          `${resolvedModel.shortName} exceeds available VRAM and system RAM.`,
        pillClass:
          'border-[var(--color-domain-6)]/45 bg-[color-mix(in_srgb,var(--color-domain-6)_15%,transparent)] text-[var(--color-domain-6)]',
        dotClass: 'bg-[var(--color-domain-6)]',
      };
    }
    if (activePlacement.isCoreInVram) {
      return {
        label: activePlacement.badgeLabel,
        summary: activePlacement.shortSummary,
        pillClass:
          'border-[var(--color-domain-4)]/45 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]',
        dotClass: 'bg-[var(--color-domain-4)]',
      };
    }
    if (activePlacement.hasWeightOrExpertSsdSpill) {
      return {
        label: activePlacement.badgeLabel,
        summary: activePlacement.shortSummary,
        pillClass:
          'border-[var(--color-domain-6)]/45 bg-[color-mix(in_srgb,var(--color-domain-6)_15%,transparent)] text-[var(--color-domain-6)]',
        dotClass: 'bg-[var(--color-domain-6)]',
      };
    }
    return {
      label: activePlacement.badgeLabel,
      summary: activePlacement.shortSummary,
      pillClass:
        'border-[var(--color-domain-5)]/45 bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]',
      dotClass: 'bg-[var(--color-domain-5)]',
    };
  }, [activeSim, activePlacement, solveResult, resolvedModel.shortName]);

  const activeSetupPillText = useMemo(() => {
    if (!activeSim) return '';
    const parts = [
      activeSim.engine.shortLabel,
      activeSim.effectiveQuantLabel,
      `${activeSim.config.kvPrecisionId.toUpperCase()} KV`,
    ];
    if (activeSim.speculative.effectiveMode !== 'off') {
      const specTag =
        activeSim.speculative.effectiveMode === 'dflash'
          ? activeSim.engine.speculative.supportsDflash2
            ? 'DFlash2'
            : 'DFlash'
          : 'MTP';
      parts.push(specTag);
    }
    return parts.join(' · ');
  }, [activeSim]);

  const isCustomOrAlternateSetup = Boolean(
    selectedCandidateKey || pinnedQuantId || pinnedKvPrecisionId || selectedRecipeRole !== 'max_speed',
  );

  const isSingleViewportCockpit = activeMode === 'optimize';

  return (
    <div
      ref={rootRef}
      style={dotGridStyle}
      className={`relative flex w-full flex-col overflow-x-clip ${
        embedMode
          ? 'overflow-hidden rounded-2xl border border-[var(--color-border-subtle)]'
          : 'scroll-mt-14'
      } ${
        isSingleViewportCockpit
          ? embedMode
            ? 'min-h-[640px] lg:h-[780px]'
            : 'min-h-[680px] lg:h-[calc(100vh-64px)] lg:max-h-[920px]'
          : 'min-h-[calc(100vh-64px)]'
      }`}
    >
      <style>{LAB_HUD_STYLES}</style>
      {/* Widescreen Centered Container (max-w-[1520px] across all 3 modes) */}
      <div
        className={`mx-auto flex w-full max-w-[1520px] flex-1 flex-col px-3 pb-3 pt-2.5 sm:px-4 lg:px-6 ${
          isSingleViewportCockpit ? 'min-h-0' : 'pb-12'
        }`}
      >
        {/* ── SLIM TOP APP BAR (~40px) ── */}
        <div className="mb-2.5 flex shrink-0 flex-col gap-2 sm:grid sm:grid-cols-[1fr_auto_1fr] sm:items-center sm:gap-3">
          {/* Left: Brand Status Pill & Quick Rig Crumb */}
          <div className="flex items-center justify-between gap-2 sm:justify-start">
            <div className="inline-flex min-w-0 items-center gap-2 rounded-full border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_88%,transparent)] px-3 py-1 backdrop-blur-xl">
              <span
                className={`h-2 w-2 shrink-0 rounded-full ${
                  !setupComplete ? 'bg-[var(--color-accent)]' : hudVerdictMeta.dotClass
                }`}
                aria-hidden="true"
              />
              <span className="text-xs font-bold tracking-tight text-[var(--color-text)]">
                LLM Rig Lab
              </span>
              {setupComplete && (
                <button
                  type="button"
                  onClick={() => {
                    setActiveMode('optimize');
                    setEditorTarget({ kind: 'model' });
                  }}
                  title="Replace AI model"
                  className="hidden max-w-[260px] cursor-pointer items-center gap-1.5 truncate border-l border-[var(--color-border-subtle)] pl-2 font-mono text-[11px] text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)] xl:inline-flex"
                >
                  <span className="truncate">{compactRigLabel}</span>
                  <span aria-hidden="true" className="opacity-45">
                    ·
                  </span>
                  <span className="truncate font-semibold text-[var(--color-text)]">
                    {resolvedModel.shortName}
                  </span>
                </button>
              )}
            </div>

            {/* Mobile right utilities */}
            <div className="flex items-center gap-1 sm:hidden">
              <button
                type="button"
                onClick={() => void handleCopyShareLink()}
                className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 text-[11px] font-medium text-[var(--color-text-muted)]"
              >
                <span>{shareState === 'copied' ? 'Copied' : 'Share'}</span>
              </button>
              {!embedMode && (
                <a
                  href="#lab-reference"
                  className="inline-flex h-7 items-center gap-1 rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 text-[11px] font-medium text-[var(--color-text-muted)] no-underline"
                >
                  <span>Docs ↓</span>
                </a>
              )}
            </div>
          </div>

          {/* Center: 3-Mode Segmented Control */}
          <div className="flex justify-center">
            <div
              role="tablist"
              aria-label="LLM Simulation Lab Views"
              className="inline-flex max-w-full items-center gap-0.5 rounded-full border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_90%,transparent)] p-0.5 shadow-xs backdrop-blur-xl"
            >
              {LAB_MODES.map((m, idx) => {
                const selected = activeMode === m.id;
                return (
                  <button
                    key={m.id}
                    ref={(el) => {
                      tabRefs.current[idx] = el;
                    }}
                    id={`${tablistId}-tab-${m.id}`}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    aria-controls={`${tablistId}-panel-${m.id}`}
                    tabIndex={selected ? 0 : -1}
                    onClick={() => setActiveMode(m.id)}
                    onKeyDown={(e) => handleTabKeyDown(e, idx)}
                    className={`min-h-[28px] cursor-pointer whitespace-nowrap rounded-full px-3 py-0.5 text-[11px] font-semibold tracking-tight transition-all sm:px-3.5 sm:text-xs ${
                      selected
                        ? 'bg-[var(--color-text)] text-[var(--color-bg)] shadow-xs'
                        : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Desktop Right Utilities */}
          <div className="hidden items-center justify-end gap-1.5 sm:flex">
            <button
              type="button"
              onClick={() => void handleCopyShareLink()}
              className="inline-flex h-7 cursor-pointer items-center gap-1.5 rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 text-[11px] font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-border)] hover:text-[var(--color-text)]"
            >
              <span>{shareState === 'copied' ? 'Link Copied' : 'Share'}</span>
            </button>
            {!embedMode && (
              <>
                <EmbedButton
                  embedId="llm-rig-lab"
                  title="LLM Simulation Lab: 2D Hardware Workbench, Optimizer & Cost Planner"
                  canonicalUrl="https://seeingml.com/tools/llm-rig-lab/"
                  compactHeight={700}
                  standardHeight={840}
                  tallHeight={1020}
                  className="!min-h-[28px] !rounded-full !border-[var(--color-border-subtle)] !bg-[var(--color-bg-subtle)] !px-3 !py-0.5 !text-[11px]"
                />
                <a
                  href="#lab-reference"
                  className="inline-flex h-7 items-center gap-1 rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 text-[11px] font-medium text-[var(--color-text-muted)] no-underline transition-colors hover:border-[var(--color-border)] hover:text-[var(--color-text)]"
                >
                  <span>Docs</span>
                  <span aria-hidden="true">↓</span>
                </a>
              </>
            )}
          </div>
        </div>

        {/* ═══════════════════════════════════════════════════════════════════ */}
        {/* MODE 1: SINGLE-VIEWPORT WIDESCREEN LAB                             */}
        {/* ═══════════════════════════════════════════════════════════════════ */}
        {activeMode === 'optimize' && (
          <div
            id={`${tablistId}-panel-optimize`}
            role="tabpanel"
            aria-labelledby={`${tablistId}-tab-optimize`}
            className="relative flex min-h-0 flex-1 flex-col gap-2.5"
          >
            {/* A. SPLIT-STAGE ONBOARDING (Left 1.15fr Live Blueprint + Right 0.85fr Setup Card) */}
            {!setupComplete && (
              <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-[1.15fr_0.85fr] lg:items-stretch">
                {/* Left: Crisp Centered 2D Live Rig Blueprint Canvas */}
                <div className="relative flex min-h-[260px] flex-col overflow-hidden rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_52%,transparent)] shadow-sm backdrop-blur-sm lg:min-h-0">
                  <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] px-4 py-2">
                    <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                      Live 2D Hardware Blueprint
                    </span>
                    <span className="font-mono text-[10.5px] text-[var(--color-text-subtle)]">
                      {snapped.cpu || snapped.gpus || snapped.ramAndStorage
                        ? `${topology.isUnifiedRig && topology.activeGpuSlots.length > 1 ? `${topology.activeGpuSlots.length}× Cluster · ` : `${topology.osSpec.shortLabel} · `}${round1(topology.totalUsableVramGB)}G ${topology.isUnifiedRig ? 'Unified' : topology.isCpuOnlyRig ? 'RAM' : 'VRAM'}`
                        : 'Parts snap into place as you pick'}
                    </span>
                  </div>
                  <div className="flex min-h-0 flex-1 items-center justify-center">
                    <RigWorkbenchCanvas
                      rig={rig}
                      topology={topology}
                      model={resolvedModel}
                      activeRecipe={null}
                      snapped={snapped}
                      setupComplete={false}
                      activeOnboardingStep={setupStep}
                      isAssessing={false}
                      selectedTarget={null}
                      onSelectTarget={handleSelectCanvasTarget}
                      matchedCpuChipLabel={matchedCpuChipLabel}
                    />
                  </div>
                </div>

                {/* Right: Spacious Zero-Clip Setup Card */}
                <div className="flex min-h-0 flex-col">
                  <RigSetupWizard
                    step={setupStep}
                    onStepChange={setSetupStep}
                    rig={rig}
                    onChangeRig={handleChangeRig}
                    snapped={snapped}
                    onChangeSnapped={setSnapped}
                    matchedCpuChipLabel={matchedCpuChipLabel}
                    onChangeMatchedCpuChipLabel={setMatchedCpuChipLabel}
                    modelId={selectedModelId}
                    onSelectModelId={handleSelectModelById}
                    onImportCustomModel={handleImportCustomModel}
                    onComplete={handleCompleteSetup}
                    onQuickExample={handleQuickExample}
                  />
                </div>
              </div>
            )}

            {/* B. ACTIVE 3-ZONE WIDESCREEN 2D COCKPIT (Fits cleanly in 1 desktop viewport!) */}
            {setupComplete && (
              <>
                {/* ZONE 1: HERO RESULT & LIVE SPEEDOMETER STRIP (Zero truncated prose) */}
                <section
                  aria-label="Live simulation telemetry"
                  role="status"
                  aria-live="off"
                  className="flex shrink-0 flex-col gap-2.5 rounded-2xl border border-[var(--color-border)] bg-[color-mix(in_srgb,var(--color-bg-elevated)_96%,transparent)] px-4 py-2.5 shadow-sm backdrop-blur-xl lg:flex-row lg:items-center lg:justify-between lg:gap-4"
                >
                  {/* LEFT: Prominent Live Speedometer (+ Explicit Batch Stream & Total Readout) */}
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                    {activeSim && activeSim.status !== 'oom' ? (
                      <>
                        <div
                          title={`Simulated baseline: ${activeSim.estimatedTokPerSec} tok/s${batchSize > 1 ? ` per stream (${activeSim.batchedTokPerSec} tok/s total across ${batchSize} streams)` : ''}`}
                          className="flex items-center gap-2.5"
                        >
                          <div className="flex flex-col items-center justify-center gap-0.5">
                            <span className="relative flex h-2.5 w-2.5 items-center justify-center">
                              <span
                                aria-hidden="true"
                                className="hud-live-ring absolute inline-flex h-full w-full rounded-full bg-[var(--color-domain-4)]"
                              />
                              <span
                                aria-hidden="true"
                                className="relative inline-flex h-2 w-2 rounded-full bg-[var(--color-domain-4)]"
                              />
                            </span>
                            <span className="font-mono text-[8.5px] font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
                              LIVE
                            </span>
                          </div>

                          <div className="flex items-baseline gap-1.5">
                            <span className="font-mono text-2xl font-extrabold leading-none tracking-tight tabular-nums text-[var(--color-text)] sm:text-[30px]">
                              ~{displayTokPerSec.toFixed(1)}
                            </span>
                            <span className="font-mono text-xs font-semibold text-[var(--color-text-muted)]">
                              {batchSize > 1 ? 'tok/s / stream' : 'tok/s'}
                            </span>
                          </div>
                        </div>

                        {batchSize > 1 && (
                          <span className="inline-flex items-center rounded-full border border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] px-2.5 py-1 font-mono text-[11px] font-bold tabular-nums text-[var(--color-domain-4)]">
                            ~{Math.round(displayTotalTokPerSec).toLocaleString()} tok/s total ({batchSize}×)
                          </span>
                        )}
                      </>
                    ) : (
                      <div className="flex items-center gap-2">
                        <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
                        <span className="font-mono text-xl font-extrabold leading-none text-[var(--color-domain-6)]">
                          OOM
                        </span>
                        <span className="text-xs font-medium text-[var(--color-text-muted)]">
                          Exceeds available memory
                        </span>
                      </div>
                    )}
                  </div>

                  {/* CENTER: Winning Recipe Spotlight Pill + Compact Status, TTFT & VRAM */}
                  <div className="flex flex-wrap items-center gap-2 sm:gap-2.5">
                    {activeSim && activeSim.status !== 'oom' && (
                      <button
                        type="button"
                        onClick={handleOpenTuneTab}
                        title="Click to tune quantization, KV cache, or speculative mode"
                        className="inline-flex max-w-full cursor-pointer flex-wrap items-center gap-x-1.5 gap-y-0.5 rounded-2xl border border-[var(--color-accent)]/50 bg-[color-mix(in_srgb,var(--color-accent)_14%,var(--color-bg))] px-2.5 py-1 font-mono text-[11px] font-bold text-[var(--color-text)] shadow-xs transition-colors hover:border-[var(--color-accent)] sm:flex-nowrap sm:rounded-full sm:px-3 sm:text-xs"
                      >
                        <span className="shrink-0 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                          {isCustomOrAlternateSetup ? 'Active:' : 'Best Setup:'}
                        </span>
                        <span className="break-words sm:truncate">{activeSetupPillText}</span>
                      </button>
                    )}

                    <span
                      className={`inline-flex max-w-full shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[10.5px] font-bold ${hudVerdictMeta.pillClass}`}
                    >
                      <span
                        className={`h-1.5 w-1.5 shrink-0 rounded-full ${hudVerdictMeta.dotClass}`}
                        aria-hidden="true"
                      />
                      <span className="truncate">{hudVerdictMeta.label}</span>
                    </span>

                    {activeSim && activeSim.status !== 'oom' && (
                      <div className="flex items-center gap-2.5 font-mono text-xs tabular-nums">
                        <div className="flex items-baseline gap-1">
                          <span className="text-[10px] uppercase text-[var(--color-text-subtle)]">
                            TTFT
                          </span>
                          <span className="font-bold text-[var(--color-text)]">
                            {activeSim.ttftSeconds}s
                          </span>
                        </div>
                        <span
                          aria-hidden="true"
                          className="h-3.5 w-px bg-[var(--color-border-subtle)]"
                        />
                        <div className="flex items-baseline gap-1">
                          <span className="text-[10px] uppercase text-[var(--color-text-subtle)]">
                            {topology.isUnifiedRig
                              ? 'Unified'
                              : topology.isCpuOnlyRig
                                ? 'RAM'
                                : 'VRAM'}
                          </span>
                          <span className="font-bold text-[var(--color-text)]">
                            {round1(activeSim.totalVramUsedGB)}/{round1(activeSim.usableVramPoolGB)}G
                          </span>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* RIGHT: De-Emphasized Secondary Ghost Actions */}
                  <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                    {activeSim && activeSim.status !== 'oom' ? (
                      <button
                        type="button"
                        onClick={() => void handleCopyLaunchCommand()}
                        title={activeSim.runCommand}
                        className={`inline-flex min-h-[32px] cursor-pointer items-center gap-1.5 rounded-xl border px-2.5 py-1 font-mono text-[11px] font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                          cliCopyState === 'copied'
                            ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                            : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                        }`}
                      >
                        <span aria-hidden="true">&gt;_</span>
                        <span>{cliCopyState === 'copied' ? 'Copied!' : 'Copy CLI'}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setActiveMode('rank')}
                        className="inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-xl border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)]"
                      >
                        <span>Models That Fit →</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={handleStartOver}
                      title="Reset lab and configure a new rig"
                      className="inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-xl border border-[var(--color-border-subtle)] bg-transparent px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-subtle)] transition-colors hover:border-[var(--color-border)] hover:bg-[var(--color-bg)] hover:text-[var(--color-text)]"
                    >
                      <span>Reset</span>
                    </button>
                  </div>
                </section>

                {/* ZONE 2 (~64% LEFT 2D STAGE + PINNED QUICK-CONTROL DOCK) + ZONE 3 (~36% PERMANENT RIGHT INSPECTOR RAIL) */}
                <div className="grid min-h-0 flex-1 grid-cols-1 gap-3.5 lg:grid-cols-[minmax(0,64fr)_minmax(0,36fr)]">
                  {/* ZONE 2: Left Main Stage */}
                  <div className="relative flex min-h-[360px] flex-col overflow-hidden rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_48%,transparent)] lg:min-h-0">
                    {/* Interactive 2D Canvas */}
                    <div className="flex min-h-0 flex-1 items-center justify-center">
                      <RigWorkbenchCanvas
                        rig={rig}
                        topology={topology}
                        model={resolvedModel}
                        activeRecipe={activeRecipe}
                        snapped={snapped}
                        setupComplete={true}
                        isAssessing={isAssessing || solveResult === null}
                        selectedTarget={editorTarget}
                        onSelectTarget={handleSelectCanvasTarget}
                        onQuickConnectBox={handleQuickConnectUnifiedBox}
                        matchedCpuChipLabel={matchedCpuChipLabel}
                      />
                    </div>

                    {/* Pinned Floating Bottom Quick-Control Dock inside Left Stage */}
                    <div className="shrink-0 px-3 pb-2.5 pt-1">
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--color-border)] bg-[color-mix(in_srgb,var(--color-bg-elevated)_95%,transparent)] px-2.5 py-1.5 shadow-md backdrop-blur-xl">
                        {/* Left Controls: Context, Batch, Quant & KV (opens Tune!), Speculative */}
                        <div className="flex flex-wrap items-center gap-2">
                          {/* Context quick pills */}
                          <div className="flex items-center gap-1">
                            <span className="font-mono text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">
                              Ctx
                            </span>
                            <div className="inline-flex rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-0.5">
                              {effectiveDockContexts.map((ctx) => {
                                const active =
                                  Math.min(targetContext, resolvedModel.maxContext) === ctx;
                                return (
                                  <button
                                    key={ctx}
                                    type="button"
                                    aria-pressed={active}
                                    onClick={() => handleChangeTargetContext(ctx)}
                                    className={`min-h-[24px] cursor-pointer rounded-md px-1.5 font-mono text-[10.5px] font-semibold transition-colors ${
                                      active
                                        ? 'bg-[var(--color-accent)] text-white'
                                        : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                                    }`}
                                  >
                                    {formatContextLabel(ctx)}
                                  </button>
                                );
                              })}
                            </div>
                          </div>

                          {/* Batch quick pills */}
                          <div className="flex items-center gap-1">
                            <span className="font-mono text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">
                              Batch
                            </span>
                            <div className="inline-flex rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-0.5">
                              {DOCK_BATCH_STEPS.map((b) => (
                                <button
                                  key={b}
                                  type="button"
                                  aria-pressed={batchSize === b}
                                  onClick={() => {
                                    setBatchSize(b);
                                    setSelectedCandidateKey(null);
                                    setOverrideSimulation(null);
                                  }}
                                  className={`min-h-[24px] min-w-[22px] cursor-pointer rounded-md px-1 font-mono text-[10.5px] font-semibold transition-colors ${
                                    batchSize === b
                                      ? 'bg-[var(--color-accent)] text-white'
                                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                                  }`}
                                >
                                  {b}
                                </button>
                              ))}
                            </div>
                          </div>

                          {/* Quant & KV pill: STRICTLY opens Tune tab, NEVER Replace Model! */}
                          <button
                            type="button"
                            onClick={handleOpenTuneTab}
                            aria-pressed={!editorTarget && inspectorTab === 'tune'}
                            className={`inline-flex min-h-[28px] cursor-pointer items-center gap-1 rounded-lg border px-2 py-0.5 font-mono text-[10.5px] font-semibold transition-colors ${
                              !editorTarget && inspectorTab === 'tune'
                                ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                            }`}
                          >
                            <span className="opacity-70">Quant &amp; KV:</span>
                            <span>
                              {activeSim
                                ? `${activeSim.effectiveQuantLabel} · ${activeSim.config.kvPrecisionId.toUpperCase()}`
                                : 'Tune'}
                            </span>
                          </button>

                          {/* Speculative / MTP quick toggle */}
                          <div className="flex items-center gap-1">
                            <span className="font-mono text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">
                              MTP
                            </span>
                            <div className="inline-flex rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-0.5">
                              {(
                                [
                                  { id: 'off' as const, label: 'Off' },
                                  { id: 'prose' as const, label: 'Prose' },
                                  { id: 'code' as const, label: 'Code' },
                                ] as const
                              ).map((opt) => (
                                <button
                                  key={opt.id}
                                  type="button"
                                  aria-pressed={activeSpecModeForDock === opt.id}
                                  onClick={() => handleDockSpecToggle(opt.id)}
                                  className={`min-h-[24px] cursor-pointer rounded-md px-1.5 font-mono text-[10.5px] font-semibold transition-colors ${
                                    activeSpecModeForDock === opt.id
                                      ? 'bg-[var(--color-accent)] text-white'
                                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                                  }`}
                                >
                                  {opt.label}
                                </button>
                              ))}
                            </div>
                          </div>
                        </div>

                        {/* Right: 3 Quick Preset Recipe Chips (Fastest · Best Quality · Max Context) */}
                        {solveResult && solveResult.recipes.length > 0 && (
                          <div
                            role="group"
                            aria-label="Optimization presets"
                            className="inline-flex items-center gap-1"
                          >
                            {solveResult.recipes.map((recipe) => {
                              const isActive =
                                !selectedCandidateKey &&
                                !pinnedQuantId &&
                                !pinnedKvPrecisionId &&
                                activeRecipe?.role === recipe.role;
                              return (
                                <button
                                  key={recipe.role}
                                  type="button"
                                  aria-pressed={isActive}
                                  onClick={() => {
                                    setSelectedRecipeRole(recipe.role);
                                    setSelectedCandidateKey(null);
                                    setOverrideSimulation(null);
                                    setPinnedQuantId(null);
                                    setPinnedKvPrecisionId(null);
                                  }}
                                  className={`min-h-[26px] cursor-pointer whitespace-nowrap rounded-lg border px-2 py-0.5 text-[11px] font-semibold transition-colors ${
                                    isActive
                                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                                      : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                                  }`}
                                >
                                  {goalShortLabel(recipe.role)}
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* ZONE 3: Permanent Docked Right Inspector Rail (~36% width, internally scrollable) */}
                  <div className="flex min-h-[420px] flex-col lg:min-h-0">
                    <Suspense fallback={<InspectorLoadingSkeleton />}>
                      <ComponentInspector
                        activeTab={inspectorTab}
                        onChangeTab={(tab) => {
                          setEditorTarget(null);
                          setInspectorTab(tab);
                        }}
                        editorTarget={editorTarget}
                        onCloseEditor={() => setEditorTarget(null)}
                        onSelectEditorTarget={(next) => setEditorTarget(next)}
                        rig={rig}
                        topology={topology}
                        onChangeRig={handleChangeRig}
                        matchedCpuChipLabel={matchedCpuChipLabel}
                        onChangeMatchedCpuChipLabel={setMatchedCpuChipLabel}
                        model={resolvedModel}
                        modelId={selectedModelId}
                        onSelectModelId={handleSelectModelById}
                        onImportCustomModel={handleImportCustomModel}
                        solveResult={solveResult}
                        activeRecipe={activeRecipe}
                        runtimeComparisonRows={runtimeComparisonRows}
                        onSelectRuntimeSimulation={handleSelectRuntimeSimulation}
                        pinnedQuantId={pinnedQuantId}
                        onChangePinnedQuantId={setPinnedQuantId}
                        pinnedKvPrecisionId={pinnedKvPrecisionId}
                        onChangePinnedKvPrecisionId={setPinnedKvPrecisionId}
                        targetContext={targetContext}
                        onChangeTargetContext={handleChangeTargetContext}
                        promptTokens={promptTokens}
                        onChangePromptTokens={(val) => {
                          setPromptTokens(val);
                          setSelectedCandidateKey(null);
                          setOverrideSimulation(null);
                        }}
                        batchSize={batchSize}
                        onChangeBatchSize={(val) => {
                          setBatchSize(val);
                          setSelectedCandidateKey(null);
                          setOverrideSimulation(null);
                        }}
                        minUsableTokPerSec={minQualitySpeed}
                        onChangeMinUsableTokPerSec={(val) => {
                          setMinQualitySpeed(val);
                          setSelectedCandidateKey(null);
                          setOverrideSimulation(null);
                        }}
                        speculativePreference={speculativePreference}
                        onChangeSpeculativePreference={(val) => {
                          setSpeculativePreference(val);
                          setSelectedCandidateKey(null);
                          setOverrideSimulation(null);
                        }}
                        speculativeWorkload={speculativeWorkload}
                        onChangeSpeculativeWorkload={(val) => {
                          setSpeculativeWorkload(val);
                          setSelectedCandidateKey(null);
                          setOverrideSimulation(null);
                        }}
                        vramCalcUrl={vramCalculatorUrl}
                        onOpenModelsTab={() => setActiveMode('rank')}
                      />
                    </Suspense>
                  </div>
                </div>
              </>
            )}

            {/* Runtime Assessment Loading Overlay (immediately after Step 4 completes) */}
            {setupComplete && isAssessing && (
              <div className="pointer-events-none absolute inset-0 z-30 flex items-center justify-center rounded-2xl bg-[color-mix(in_srgb,var(--color-bg)_48%,transparent)] px-3 py-8 backdrop-blur-[3px]">
                <Suspense fallback={null}>
                  <RuntimeAssessmentOverlay
                    rig={rig}
                    topology={topology}
                    model={resolvedModel}
                    onComplete={handleAssessmentComplete}
                  />
                </Suspense>
              </div>
            )}
          </div>
        )}

        {/* ═══════════════════════════════════════════════════════════════════ */}
        {/* MODE 2: WHAT CAN I RUN (Full 1520px Widescreen)                    */}
        {/* ═══════════════════════════════════════════════════════════════════ */}
        {activeMode === 'rank' && (
          <div
            id={`${tablistId}-panel-rank`}
            role="tabpanel"
            aria-labelledby={`${tablistId}-tab-rank`}
            className="flex w-full flex-1 flex-col pt-2"
          >
            {!setupComplete ? (
              <div className="flex flex-1 items-center justify-center py-10">
                <div className="flex w-full max-w-md flex-col items-center rounded-2xl border border-[var(--color-border-subtle)] bg-[color-mix(in_srgb,var(--color-bg-subtle)_88%,transparent)] p-8 text-center shadow-lg backdrop-blur-2xl">
                  <h2 className="text-base font-semibold tracking-tight text-[var(--color-text)]">
                    Set up your hardware first
                  </h2>
                  <p className="mt-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
                    Configure your machine in the Lab tab to rank all {MODEL_PRESETS.length}+ local
                    models across VRAM-resident and RAM/SSD streaming tiers.
                  </p>
                  <button
                    type="button"
                    onClick={() => {
                      setSetupStep(1);
                      setActiveMode('optimize');
                    }}
                    className="mt-5 inline-flex min-h-[38px] cursor-pointer items-center justify-center rounded-full bg-[var(--color-accent)] px-5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[var(--color-accent-hover)]"
                  >
                    Set up my hardware →
                  </button>
                  <button
                    type="button"
                    onClick={handleQuickExample}
                    className="mt-3 cursor-pointer text-[11px] font-medium text-[var(--color-text-subtle)] underline-offset-2 hover:text-[var(--color-text)] hover:underline"
                  >
                    Or preview with an RTX 4090 example rig
                  </button>
                </div>
              </div>
            ) : (
              <Suspense fallback={<ModeLoadingSkeleton label="Model Compatibility" />}>
                <Mode2CatalogRankerView
                  rig={rig}
                  topology={topology}
                  targetContext={targetContext}
                  promptTokens={promptTokens}
                  batchSize={batchSize}
                  speculativePreference={mode2And3SpecPref}
                  speculativeWorkload={speculativeWorkload}
                  onSelectModelForMode1={handleSelectModelForMode1}
                  onEditRigOnWorkbench={() => setActiveMode('optimize')}
                />
              </Suspense>
            )}
          </div>
        )}

        {/* ═══════════════════════════════════════════════════════════════════ */}
        {/* MODE 3: VPS VS. BUY (Full 1520px Widescreen)                       */}
        {/* ═══════════════════════════════════════════════════════════════════ */}
        {activeMode === 'cost' && (
          <div
            id={`${tablistId}-panel-cost`}
            role="tabpanel"
            aria-labelledby={`${tablistId}-tab-cost`}
            className="w-full flex-1 pt-2"
          >
            <Suspense fallback={<ModeLoadingSkeleton label="VPS vs. Buy Planner" />}>
              <Mode3CostComparisonView
                selectedModel={resolvedModel}
                onSelectModel={handleSelectModelById}
                targetContext={targetContext}
                promptTokens={promptTokens}
                batchSize={batchSize}
                electricityUsdPerKwh={electricityUsdPerKwh}
                onChangeElectricityUsdPerKwh={handleChangeElectricity}
                speculativePreference={mode2And3SpecPref}
                onLoadRigOntoBench={handleLoadRigOntoBench}
              />
            </Suspense>
          </div>
        )}
      </div>
    </div>
  );
}

export default LlmRigLab;
