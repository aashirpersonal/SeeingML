// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { precisionIssue } from '@lib/inference/compatibility';
import { llamaPlanIssue } from '@lib/inference/llamaLayers';
import { useEffect, useId, useMemo, useState } from 'react';
import type { HfGgufChoice } from '@lib/utils/hfGguf';
import {
  CLUSTER_INTERCONNECTS,
  CPU_FAMILIES,
  GPU_PRESETS,
  LAB_STORAGE_TIERS,
  MODEL_FAMILY_TABS,
  MODEL_PRESETS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  RAM_GENERATIONS,
  formatContextLabel,
  getGpuPreset,
  getInterconnectSpec,
  getLabQuantFormat,
  matchCpuFamilyFromQuery,
  round1,
  type ClusterInterconnectId,
  type CpuFamilyId,
  type CustomModelSpec,
  type GpuCategory,
  type GpuPreset,
  type HostLinkId,
  type KvPrecisionId,
  type LabQuantId,
  type ModelPreset,
  type NumaModeId,
  type OsEnvId,
  type RamGenId,
} from '@lib/utils/llmVramEngine';
import {
  classifyRigPlacement,
  type ResolvedRigTopology,
  type RigCpuOverrides,
  type RigGpuSlot,
  type RigSimulationResult,
  type RigSpec,
} from '@lib/utils/rigPhysicsEngine';
import {
  getAllowedKvPrecisionsForEngineOnRig,
  getAllowedQuantsForEngineOnRig,
  type Mode1SolveResult,
  type OptimalRecipe,
  type RuntimeComparisonRow,
} from '@lib/utils/rigSolver';
import { ResidentMemoryDetails } from '../ResidentMemoryDetails';
import type { HfParseResult } from '@lib/utils/hfConfigParser';
import type { InspectorTarget } from './RigWorkbenchCanvas';

export type InspectorTab = 'overview' | 'runtimes' | 'tune';

export interface ComponentInspectorProps {
  readonly activeTab: InspectorTab;
  readonly onChangeTab: (tab: InspectorTab) => void;
  readonly editorTarget: InspectorTarget;
  readonly onCloseEditor: () => void;
  readonly onSelectEditorTarget: (target: InspectorTarget) => void;
  readonly rig: RigSpec;
  readonly topology: ResolvedRigTopology;
  readonly onChangeRig: (next: RigSpec) => void;
  readonly matchedCpuChipLabel: string | null;
  readonly onChangeMatchedCpuChipLabel: (label: string | null) => void;
  readonly model: ModelPreset;
  readonly modelId: string;
  readonly onSelectModelId: (modelId: string) => void;
  readonly onImportCustomModel: (spec: CustomModelSpec, recommendedCtx?: number) => void;
  readonly solveResult: Mode1SolveResult | null;
  readonly activeRecipe: OptimalRecipe | null;
  readonly runtimeComparisonRows: readonly RuntimeComparisonRow[];
  readonly onSelectRuntimeSimulation: (sim: RigSimulationResult) => void;
  readonly pinnedQuantId: LabQuantId | null;
  readonly onChangePinnedQuantId: (quantId: LabQuantId | null) => void;
  readonly pinnedKvPrecisionId: KvPrecisionId | null;
  readonly onChangePinnedKvPrecisionId: (kvId: KvPrecisionId | null) => void;
  readonly targetContext: number;
  readonly onChangeTargetContext: (ctx: number) => void;
  readonly promptTokens: number;
  readonly onChangePromptTokens: (tokens: number) => void;
  readonly batchSize: number;
  readonly onChangeBatchSize: (batch: number) => void;
  readonly minUsableTokPerSec: number;
  readonly onChangeMinUsableTokPerSec: (speed: number) => void;
  readonly speculativePreference: 'auto' | 'off' | 'mtp' | 'dflash';
  readonly onChangeSpeculativePreference: (pref: 'auto' | 'off' | 'mtp' | 'dflash') => void;
  readonly speculativeWorkload: 'code' | 'prose';
  readonly onChangeSpeculativeWorkload: (workload: 'code' | 'prose') => void;
  readonly calculatorLink: import('../../../lib/utils/rigCalculatorLink').RigCalculatorLink;
  readonly onOpenModelsTab?: () => void;
}

const MAX_GPU_SLOTS = 8;

const GPU_CATEGORY_TABS: readonly ('All' | GpuCategory)[] = [
  'All',
  'Consumer GPU',
  'Unified Memory',
  'Workstation',
  'Data Center',
  'CPU / System RAM',
];

const HOST_RAM_PRESETS: readonly number[] = [
  16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024,
];

const CHANNEL_OPTIONS: readonly number[] = [1, 2, 4, 6, 8, 12, 16];
const SOCKET_OPTIONS: readonly number[] = [1, 2, 4];
const PCIE_GEN_OPTIONS: readonly (3 | 4 | 5)[] = [3, 4, 5];

const CONTEXT_OPTIONS: readonly number[] = [
  4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
];
const PROMPT_TOKEN_OPTIONS: readonly number[] = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];
const BATCH_SIZE_OPTIONS: readonly number[] = [1, 2, 4, 8, 16, 32, 64];
const MIN_SPEED_OPTIONS: readonly number[] = [10, 15, 30];

const FLAGSHIP_MODEL_IDS: readonly string[] = [
  'qwen-4-35b-a3b',
  'qwen-3.8-flash-next',
  'deepseek-r1-671b',
  'deepseek-v4.1-flash',
  'llama-3.3-70b',
  'qwen-3-32b',
  'gemma-4-e4b',
  'llama-3.1-8b',
];

const HF_EXAMPLE_REPOS = ['Qwen/Qwen3.5-35B-A3B', 'nvidia/Gemma-4-26B-A4B-NVFP4'] as const;

const DISCRETE_CABLE_LINKS = PCIE_HOST_LINKS.filter((l) => l.id !== 'unified_soc');
const UNIFIED_CLUSTER_LINKS = CLUSTER_INTERCONNECTS.filter((c) => c.id !== 'nvlink');

const CPU_EXTRA_KEYWORDS: Readonly<Record<CpuFamilyId, string>> = {
  modern_standard: 'not sure standard modern pc desktop laptop default ddr5',
  ryzen_7000_9000:
    'amd ryzen 7000 9000 7600 7700 7800 7900 7950 9600 9700 9800 9900 9950 am5 ddr5 zen4 zen5 ai laptop',
  ryzen_3000_5000:
    'amd ryzen 3000 5000 3600 3700 3800 3900 5600 5700 5800 5900 5950 am4 ddr4 zen2 zen3',
  intel_core_12_14_ultra:
    'intel core i3 i5 i7 i9 12th 13th 14th 12400 12600 12700 12900 13400 13600 13700 13900 14400 14600 14700 14900 ultra 5 7 9 ddr5 ddr4',
  older_pc:
    'older pre-2020 intel core i3 i5 i7 i9 4790k 6700k 7700k 8700k 9900k 10700k 11700k amd ryzen 1000 2000 fx xeon e5 ddr3 ddr4',
  mini_pc_low_power:
    'intel n95 n100 n150 n200 n305 mini pc ultrabook budget low power celeron pentium',
  workstation_hedt:
    'amd threadripper intel xeon w workstation hedt 7960x 7970x 7980x 7995wx 9980x ddr5',
  amd_epyc_server:
    'amd epyc server milan genoa turin rome 7763 9654 9754 9655 dual socket ddr5 ddr4',
  intel_xeon_server:
    'intel xeon server sapphire emerald granite rapids platinum gold amx dual socket ddr5',
};

const EXTRA_VRAM_VARIANTS: Readonly<Record<string, readonly number[]>> = {
  'rtx-4060-ti-16': [8],
  'rtx-3060-12': [8],
};

function compactNorm(str: string): string {
  return str.toLowerCase().replace(/[^a-z0-9]+/g, '');
}

function splitSearchTokens(raw: string): string[] {
  const base = raw
    .trim()
    .toLowerCase()
    .split(/[\s/_,-]+/)
    .filter(Boolean);
  const out: string[] = [];
  for (const tok of base) {
    const parts = tok.split(/(?<=[a-z])(?=\d)/).filter(Boolean);
    out.push(...parts);
  }
  return out;
}

function matchesSearchQuery(query: string, haystack: string): boolean {
  const trimmed = query.trim().toLowerCase();
  if (!trimmed) return true;
  const hayLower = haystack.toLowerCase();
  const hayCompact = compactNorm(haystack);
  const qCompact = compactNorm(trimmed);
  if (qCompact.length > 0 && hayCompact.includes(qCompact)) return true;

  const rawTokens = trimmed.split(/[\s/_,-]+/).filter(Boolean);
  if (
    rawTokens.length > 0 &&
    rawTokens.every((t) => hayLower.includes(t) || hayCompact.includes(compactNorm(t)))
  ) {
    return true;
  }

  const expanded = splitSearchTokens(trimmed);
  return (
    expanded.length > 0 &&
    expanded.every((t) => hayLower.includes(t) || hayCompact.includes(compactNorm(t)))
  );
}

function cleanShortGpuName(name: string): string {
  return name.replace(/\s*\(\d+\s*GB\)\s*$/i, '').trim();
}

function getGpuBaseKey(gpu: GpuPreset): string {
  return compactNorm(cleanShortGpuName(gpu.shortName));
}

function InspectorSearchIcon() {
  return (
    <svg
      width="13"
      height="13"
      viewBox="0 0 16 16"
      fill="none"
      aria-hidden="true"
      className="pointer-events-none shrink-0 text-[var(--color-text-subtle)]"
    >
      <circle cx="7" cy="7" r="4.75" stroke="currentColor" strokeWidth="1.5" />
      <path d="M10.75 10.75L14 14" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

function shortGpuCategory(cat: 'All' | GpuCategory): string {
  if (cat === 'Consumer GPU') return 'Consumer';
  if (cat === 'Unified Memory') return 'Mac / Unified';
  if (cat === 'CPU / System RAM') return 'CPU RAM';
  return cat;
}

function shortModelFamily(fam: string): string {
  switch (fam) {
    case 'All':
      return `All (${MODEL_PRESETS.length})`;
    case 'Meta Llama':
      return 'Llama';
    case 'Alibaba Qwen':
      return 'Qwen';
    case 'Google Gemma':
      return 'Gemma';
    case 'NVIDIA Nemotron':
      return 'Nemotron';
    case 'Mistral AI':
      return 'Mistral';
    case 'Kimi & Frontier CN':
      return 'Kimi / CN';
    case 'Frontier MoE':
      return 'Frontier';
    case 'OpenAI & Phi':
      return 'OpenAI / Phi';
    case 'Edge & Hybrid SSM':
      return 'Edge / SSM';
    case 'Global Open-Weight':
      return 'Global';
    default:
      return fam;
  }
}

function defaultDiscreteLinkForSlot(
  gpu: GpuPreset,
  hostPcieGen: 3 | 4 | 5,
  slotIndex: number,
): HostLinkId {
  if (gpu.isUnified || gpu.isCpuOnly) return 'unified_soc';
  if (gpu.id === 'dgx-station-gb300') return 'nvlink_c2c';
  const gen = Math.min(gpu.pcieGen, hostPcieGen) as 3 | 4 | 5;
  const lanes = slotIndex === 0 ? Math.min(gpu.pcieMaxLanes, 16) : Math.min(gpu.pcieMaxLanes, 8);
  if (gen === 5) return lanes >= 16 ? 'pcie5_x16' : 'pcie5_x8';
  if (gen === 4) return lanes >= 16 ? 'pcie4_x16' : lanes >= 8 ? 'pcie4_x8' : 'pcie4_x4';
  return lanes >= 16 ? 'pcie3_x16' : lanes >= 8 ? 'pcie3_x8' : 'pcie3_x4';
}

function cleanOverrides(ov: RigCpuOverrides | undefined): RigCpuOverrides | undefined {
  if (!ov) return undefined;
  const next: {
    ramGen?: RamGenId;
    channels?: number;
    sockets?: number;
    numaMode?: NumaModeId;
    hostPcieGen?: 3 | 4 | 5;
    customRamBwGBs?: number;
    vcpuShareDerating?: number;
  } = {};
  if (ov.ramGen !== undefined) next.ramGen = ov.ramGen;
  if (ov.channels !== undefined) next.channels = ov.channels;
  if (ov.sockets !== undefined) next.sockets = ov.sockets;
  if (ov.numaMode !== undefined) next.numaMode = ov.numaMode;
  if (ov.hostPcieGen !== undefined) next.hostPcieGen = ov.hostPcieGen;
  if (ov.customRamBwGBs !== undefined && ov.customRamBwGBs > 0) {
    next.customRamBwGBs = ov.customRamBwGBs;
  }
  if (ov.vcpuShareDerating !== undefined) next.vcpuShareDerating = ov.vcpuShareDerating;
  return Object.keys(next).length > 0 ? next : undefined;
}

function formatStructuredPlacement(
  sim: RigSimulationResult,
  placement: ReturnType<typeof classifyRigPlacement>,
  topology: ResolvedRigTopology,
): string {
  const ramLabel = topology.ramGen.toUpperCase();
  if (placement.kind === 'vram_resident') {
    if (sim.hostMemory)
      return `${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GiB VRAM + ${placement.ramUsedGB} GiB host RAM`;
    return `${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB VRAM (100% resident)`;
  }
  if (placement.kind === 'unified') {
    return `${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB Unified Memory`;
  }
  if (placement.kind === 'vram_plus_ram_table') {
    return `${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB VRAM + ${round1(sim.ramResidentTableGB)} GB ${placement.tableShortName} (${ramLabel} O(1))`;
  }
  if (placement.kind === 'vram_plus_ssd_table' || placement.kind === 'unified_plus_ssd_table') {
    const poolLabel = placement.kind === 'unified_plus_ssd_table' ? 'Unified' : 'VRAM';
    return `${round1(sim.totalVramUsedGB)} / ${round1(sim.usableVramPoolGB)} GB ${poolLabel} + ${round1(sim.nvmeTableGB)} GB ${placement.tableShortName} (${topology.storageSpec.shortLabel})`;
  }
  if (placement.kind === 'moe_streaming') {
    const hitPct = Math.round(sim.expertCacheHitRate * 100);
    const tableExtra =
      sim.ramResidentTableGB > 0.05
        ? ` + ${round1(sim.ramResidentTableGB)}G ${placement.tableShortName}`
        : '';
    return `${round1(sim.hotExpertCacheGB)} GB VRAM Cache (${hitPct}% hit) + ${round1(sim.coldExpertsGB)} GB ${ramLabel} Stream${tableExtra}`;
  }
  if (placement.kind === 'ram_offload') {
    return `${round1(sim.gpuWeightsGB)} GB VRAM + ${round1(placement.ramUsedGB)} GB ${ramLabel} Offload`;
  }
  if (placement.kind === 'cpu_only') {
    return `${round1(placement.ramUsedGB)} / ${round1(topology.usableHostRamGB)} GB ${ramLabel} (${Math.round(topology.effectiveHostRamBwGBs)} GB/s)`;
  }
  return `${round1(sim.totalVramUsedGB)}G VRAM + ${round1(placement.ramUsedGB)}G ${ramLabel} + ${round1(placement.ssdUsedGB)}G ${topology.storageSpec.shortLabel}`;
}

function formatMsDisplay(ms: number): string {
  if (ms < 10) return ms.toFixed(2);
  return ms.toFixed(1);
}

function formatCompactGb(gb: number): string {
  if (gb > 0 && gb < 0.095) return `${Math.max(1, Math.round(gb * 1024))}M`;
  return `${round1(gb)}G`;
}

function getEditorHeaderMeta(
  target: NonNullable<InspectorTarget>,
  rig: RigSpec,
  topology: ResolvedRigTopology,
  model: ModelPreset,
): { title: string; subtitle: string } {
  switch (target.kind) {
    case 'gpu': {
      const slot = topology.slots[target.slotIndex];
      const count = topology.activeGpuSlots.length;
      if (slot?.isUnified) {
        return {
          title: count > 1 ? `Unified Cluster (${count}× Nodes)` : 'Edit Unified Chip',
          subtitle: `${count > 1 ? `${count}× ` : ''}${slot.gpu.shortName} · ${round1(topology.totalUsableVramGB)} GB usable`,
        };
      }
      return {
        title: `Edit GPU ${target.slotIndex + 1}`,
        subtitle: slot
          ? `${slot.gpu.shortName} · ${round1(slot.usableVramGB)} GB usable`
          : 'Configure discrete graphics card',
      };
    }
    case 'add_gpu':
      return {
        title: `Add GPU (Slot ${rig.gpus.length + 1})`,
        subtitle: 'Pick a GPU to add for multi-GPU or mixed rig testing',
      };
    case 'cable': {
      const slot = topology.slots[target.slotIndex];
      return {
        title: 'Edit Bus / Link Speed',
        subtitle: slot
          ? `GPU ${target.slotIndex + 1} · ${slot.hostLink.shortLabel} (${round1(slot.effectiveLinkBwGBs)} GB/s DMA)`
          : 'PCIe, OCuLink, TB4 eGPU, or NVLink',
      };
    }
    case 'cluster_link': {
      const first = topology.activeGpuSlots[0];
      const linkId: ClusterInterconnectId =
        rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
          ? rig.clusterInterconnect
          : (first?.gpu.defaultInterconnect ??
            (first?.gpu.isAppleSilicon ? 'tb5_120g' : 'nic_200g'));
      const spec = getInterconnectSpec(linkId);
      return {
        title: 'Cluster Interconnect',
        subtitle: `${topology.activeGpuSlots.length}× Nodes · ${spec.shortLabel} (${spec.bandwidthGBs} GB/s)`,
      };
    }
    case 'cpu':
      return {
        title: 'Edit CPU & OS',
        subtitle: `${topology.cpuFamily.shortLabel} · ${topology.osSpec.shortLabel}`,
      };
    case 'ram':
      return {
        title: 'Edit RAM & Storage',
        subtitle: `${Math.round(rig.hostRamGB)} GB ${topology.ramGen.toUpperCase()} · ${Math.round(topology.effectiveHostRamBwGBs)} GB/s`,
      };
    case 'storage':
      return {
        title: 'Edit Storage & RAM',
        subtitle: `${topology.storageSpec.shortLabel} · ${topology.storageSpec.spillReadBwGBs} GB/s`,
      };
    case 'model':
      return {
        title: 'Replace Model',
        subtitle: `${model.shortName} · ${model.totalParamsB}B`,
      };
  }
}

export function ComponentInspector({
  activeTab,
  onChangeTab,
  editorTarget,
  onCloseEditor,
  onSelectEditorTarget,
  rig,
  topology,
  onChangeRig,
  matchedCpuChipLabel,
  onChangeMatchedCpuChipLabel,
  model,
  modelId,
  onSelectModelId,
  onImportCustomModel,
  solveResult,
  activeRecipe,
  runtimeComparisonRows,
  onSelectRuntimeSimulation,
  pinnedQuantId,
  onChangePinnedQuantId,
  pinnedKvPrecisionId,
  onChangePinnedKvPrecisionId,
  targetContext,
  onChangeTargetContext,
  promptTokens,
  onChangePromptTokens,
  batchSize,
  onChangeBatchSize,
  minUsableTokPerSec,
  onChangeMinUsableTokPerSec,
  speculativePreference,
  onChangeSpeculativePreference,
  speculativeWorkload,
  onChangeSpeculativeWorkload,
  calculatorLink,
  onOpenModelsTab,
}: ComponentInspectorProps) {
  const tabPrefix = useId();
  const gpuSearchId = useId();
  const gpuCustomVramId = useId();
  const cpuSearchId = useId();
  const ramCustomBwId = useId();
  const elecRateId = useId();
  const modelSearchId = useId();
  const hfRepoInputId = useId();
  const ctxSliderId = useId();

  const [gpuQuery, setGpuQuery] = useState('');
  const [gpuCat, setGpuCat] = useState<'All' | GpuCategory>('All');
  const [customVramDraft, setCustomVramDraft] = useState('');

  const [cpuChipInput, setCpuChipInput] = useState('');
  const [cpuMatchNote, setCpuMatchNote] = useState<string | null>(null);

  const [modelQuery, setModelQuery] = useState('');
  const [modelFamily, setModelFamily] = useState<string>('Popular');
  const pasteJsonId = useId();
  const [showHfImport, setShowHfImport] = useState(false);
  const [hfRepoInput, setHfRepoInput] = useState('');
  const [showPasteBox, setShowPasteBox] = useState(false);
  const [pasteJson, setPasteJson] = useState('');
  const [hfChoices, setHfChoices] = useState<readonly HfGgufChoice[]>([]);
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState('');
  const [hfEstimate, setHfEstimate] = useState<HfParseResult>();

  const activeSim = activeRecipe?.simulation ?? null;
  const placement = useMemo(
    () => (activeSim ? classifyRigPlacement(activeSim) : null),
    [activeSim],
  );

  const targetSlotIndex = editorTarget && 'slotIndex' in editorTarget ? editorTarget.slotIndex : -1;
  const activeSlotCustomVram =
    editorTarget?.kind === 'gpu' ? rig.gpus[editorTarget.slotIndex]?.customVramGB : undefined;

  useEffect(() => {
    setGpuQuery('');
    setModelQuery('');
    if (editorTarget?.kind === 'add_gpu') {
      setGpuCat('Consumer GPU');
    } else {
      setGpuCat('All');
    }
  }, [editorTarget?.kind, targetSlotIndex]);

  useEffect(() => {
    setCustomVramDraft(activeSlotCustomVram !== undefined ? String(activeSlotCustomVram) : '');
  }, [editorTarget?.kind, targetSlotIndex, activeSlotCustomVram]);

  // Escape exits contextual editor back to Results tabs
  useEffect(() => {
    if (!editorTarget) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onCloseEditor();
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [editorTarget, onCloseEditor]);

  const activeGpuId =
    editorTarget?.kind === 'gpu' ? (rig.gpus[editorTarget.slotIndex]?.gpuId ?? null) : null;

  const gpuSiblingsByBaseKey = useMemo(() => {
    const map = new Map<string, GpuPreset[]>();
    for (const g of GPU_PRESETS) {
      if (g.isCpuOnly || g.isAppleSilicon) continue;
      const key = getGpuBaseKey(g);
      const list = map.get(key) ?? [];
      list.push(g);
      map.set(key, list);
    }
    for (const list of map.values()) {
      list.sort((a, b) => a.vramGB - b.vramGB);
    }
    return map;
  }, []);

  const filteredGpus = useMemo(() => {
    const isAddMode = editorTarget?.kind === 'add_gpu';
    const hasQuery = gpuQuery.trim().length > 0;
    const list = GPU_PRESETS.filter((g) => {
      if (isAddMode && (g.isUnified || g.isCpuOnly)) return false;
      if (hasQuery) {
        const hay = `${g.name} ${g.shortName} ${g.id} ${g.category} ${g.vendor} ${g.arch} ${g.formFactor} ${g.vramGB}gb ${g.vramGB} gb ${g.extraNote ?? ''}`;
        return matchesSearchQuery(gpuQuery, hay);
      }
      return gpuCat === 'All' || g.category === gpuCat;
    });
    if (!hasQuery && activeGpuId && !isAddMode) {
      const idx = list.findIndex((g) => g.id === activeGpuId);
      if (idx > 0) {
        return [list[idx], ...list.slice(0, idx), ...list.slice(idx + 1)];
      }
    }
    return list;
  }, [gpuQuery, gpuCat, activeGpuId, editorTarget?.kind]);

  const filteredCpuFamilies = useMemo(() => {
    const trimmed = cpuChipInput.trim();
    if (!trimmed) return CPU_FAMILIES;
    const exactMatch = matchCpuFamilyFromQuery(trimmed);
    const list = CPU_FAMILIES.filter((fam) => {
      const hay = `${fam.label} ${fam.shortLabel} ${fam.description} ${fam.defaultRamGen} ${fam.aliases.join(' ')} ${CPU_EXTRA_KEYWORDS[fam.id]}`;
      return matchesSearchQuery(trimmed, hay);
    });
    if (exactMatch && !list.some((f) => f.id === exactMatch.family.id)) {
      return [exactMatch.family, ...list];
    }
    return list;
  }, [cpuChipInput]);

  const dedupedModelFamilies = useMemo(
    () => Array.from(new Set(['Popular', ...MODEL_FAMILY_TABS])),
    [],
  );

  const filteredModels = useMemo(() => {
    const hasQuery = modelQuery.trim().length > 0;
    if (!hasQuery && modelFamily === 'Popular') {
      const flagships = FLAGSHIP_MODEL_IDS.map((id) =>
        MODEL_PRESETS.find((m) => m.id === id),
      ).filter((m): m is ModelPreset => Boolean(m));
      const rest = MODEL_PRESETS.filter(
        (m) => (Boolean(m.isFeatured) || m.id === modelId) && !FLAGSHIP_MODEL_IDS.includes(m.id),
      );
      const combined = [...flagships, ...rest];
      const idx = combined.findIndex((m) => m.id === modelId);
      if (idx > 0) return [combined[idx], ...combined.slice(0, idx), ...combined.slice(idx + 1)];
      return combined;
    }
    const list = MODEL_PRESETS.filter((m) => {
      if (hasQuery) {
        const hay = `${m.name} ${m.shortName} ${m.aliases ?? ''} ${m.family} ${m.architectureNote} ${m.hfRepoId ?? ''} ${m.id} ${m.useCases.join(' ')} ${m.totalParamsB}b ${m.activeParamsB}b ${m.isMoE ? 'moe' : 'dense'} ${m.isVision ? 'vision multimodal' : ''}`;
        return matchesSearchQuery(modelQuery, hay);
      }
      if (modelFamily === 'All') return true;
      return m.family === modelFamily;
    });
    if (!hasQuery && modelId) {
      const idx = list.findIndex((m) => m.id === modelId);
      if (idx > 0) return [list[idx], ...list.slice(0, idx), ...list.slice(idx + 1)];
    }
    return list;
  }, [modelQuery, modelFamily, modelId]);

  const effectiveTargetCtx = Math.min(targetContext, model.maxContext);
  const availableCtxOptions = useMemo(() => {
    const filtered = CONTEXT_OPTIONS.filter((c) => c <= model.maxContext);
    if (filtered.length === 0) return [model.maxContext];
    if (!filtered.includes(effectiveTargetCtx)) {
      return [...filtered, effectiveTargetCtx].sort((a, b) => a - b);
    }
    return filtered;
  }, [model.maxContext, effectiveTargetCtx]);

  const ctxSliderIndex = Math.max(
    0,
    availableCtxOptions.findIndex((c) => c >= effectiveTargetCtx),
  );

  // Reconciled Token Latency Breakdown (BUG 2 FIX: effectiveMsPerTok = totalStepMs / expectedAcceptedTokens)
  const latencyMeta = useMemo(() => {
    if (!activeSim) return null;
    const wf = activeSim.latencyWaterfall;
    const acc = Math.max(1, wf.expectedAcceptedTokens);
    const totalStep = Math.max(0.01, wf.totalStepMs);
    const items = [
      { id: 'gpu_read', label: 'GPU Read', ms: wf.gpuReadMs / acc, color: 'var(--color-accent)' },
      {
        id: 'inter_gpu',
        label: 'Inter-GPU Hop',
        ms: wf.interGpuXferMs / acc,
        color: 'var(--color-domain-3)',
      },
      { id: 'pcie_dma', label: 'PCIe DMA', ms: wf.pcieDmaMs / acc, color: 'var(--color-domain-7)' },
      { id: 'cpu_ram', label: 'CPU RAM', ms: wf.cpuRamMs / acc, color: 'var(--color-domain-5)' },
      {
        id: 'ssd_spill',
        label: 'SSD Spill',
        ms: wf.ssdSpillMs / acc,
        color: 'var(--color-domain-6)',
      },
      {
        id: 'kernel',
        label: wf.expectedAcceptedTokens > 1.01 ? 'Kernel + Draft' : 'Kernel / Compute',
        ms: wf.overheadMs / acc,
        color: 'var(--color-domain-4)',
      },
    ];
    return {
      totalStepMs: wf.totalStepMs,
      expectedAcceptedTokens: wf.expectedAcceptedTokens,
      effectiveMsPerTok: wf.effectiveMsPerTok,
      isSpeculativeAmortized: wf.expectedAcceptedTokens > 1.01,
      specLabel: activeSim.speculative.label,
      segments: items.map((it) => ({
        ...it,
        pct: round1(((it.ms * acc) / totalStep) * 100),
      })),
    };
  }, [activeSim]);

  // Runtimes split for Tab 2 & Top-2 Runner-Ups for Tab 1 (Best Setup)
  const { fittingRuntimeRows, unavailableRuntimeRows, maxRuntimeTokPerSec, runnerUpRows } =
    useMemo(() => {
      const fitting: RuntimeComparisonRow[] = [];
      const unavailable: RuntimeComparisonRow[] = [];
      for (const row of runtimeComparisonRows) {
        if (row.fits && row.bestSimulation) fitting.push(row);
        else unavailable.push(row);
      }
      const maxTok =
        fitting.length > 0
          ? Math.max(...fitting.map((r) => r.bestSimulation?.estimatedTokPerSec ?? 1), 1)
          : 1;
      const runnerUps = fitting
        .map((row, idx) => ({ row, rank: idx + 1 }))
        .filter(({ row }) => row.engine.id !== activeSim?.engine.id)
        .slice(0, 2);
      return {
        fittingRuntimeRows: fitting,
        unavailableRuntimeRows: unavailable,
        maxRuntimeTokPerSec: maxTok,
        runnerUpRows: runnerUps,
      };
    }, [runtimeComparisonRows, activeSim?.engine.id]);

  const canMtp = model.mtpHeads > 0 && activeSim?.engine.speculative.supportsMtp;
  const canDflash =
    model.supportsDflash &&
    activeSim?.engine.speculative.supportsDflash &&
    !(activeSim.engine.id === 'llamacpp' && topology.osSpec.id === 'macos_metal');
  const canSpeculate = !model.gguf && (canMtp || canDflash);
  // Allowed Quants & KV for Tab 3 (Tune)
  const tunableQuants = useMemo(() => {
    if (!activeSim) return [];
    return getAllowedQuantsForEngineOnRig(topology, activeSim.engine, model).filter(
      (id) => !precisionIssue(activeSim.usedPrecision, id, undefined, model.nativeQuantId),
    );
  }, [topology, activeSim, model]);

  const tunableKvPrecisions = useMemo(() => {
    if (!activeSim) return [];
    return getAllowedKvPrecisionsForEngineOnRig(topology, activeSim.engine).filter(
      (id) =>
        (id !== 'fp8' || activeSim.usedPrecision.supportsFp8) &&
        (activeSim.engine.id !== 'llamacpp' || !llamaPlanIssue(model, id)),
    );
  }, [topology, activeSim, model]);

  const updateCpuOverrides = (patch: Partial<RigCpuOverrides>) => {
    const merged = cleanOverrides({
      ...rig.cpuOverrides,
      ...patch,
    });
    onChangeRig({
      ...rig,
      cpuOverrides: merged,
    });
  };

  const handleSelectGpuForSlot = (slotIndex: number, chosen: GpuPreset) => {
    if (chosen.isCpuOnly) {
      onChangeRig({
        ...rig,
        osEnv: rig.osEnv === 'macos_metal' ? 'linux_desktop' : rig.osEnv,
        hostRamGB: Math.max(16, chosen.vramGB),
        gpus: [],
      });
      onCloseEditor();
      return;
    }

    if (chosen.isUnified) {
      const nextOs: OsEnvId = chosen.isAppleSilicon
        ? 'macos_metal'
        : rig.osEnv === 'macos_metal'
          ? 'linux_headless'
          : rig.osEnv;
      const keepQty = topology.isUnifiedRig
        ? Math.max(1, Math.min(MAX_GPU_SLOTS, rig.gpus.length))
        : 1;
      const defaultLink: ClusterInterconnectId =
        chosen.defaultInterconnect ?? (chosen.isAppleSilicon ? 'tb5_120g' : 'nic_200g');
      onChangeRig({
        ...rig,
        osEnv: nextOs,
        hostRamGB: chosen.vramGB * keepQty,
        clusterInterconnect:
          keepQty > 1
            ? rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
              ? rig.clusterInterconnect
              : defaultLink
            : undefined,
        gpus: Array.from({ length: keepQty }, (_, idx) => ({
          gpuId: chosen.id,
          linkType: 'unified_soc' as const,
          isDisplayPrimary: idx === 0,
        })),
      });
      return;
    }

    const existingSlots: RigGpuSlot[] = rig.gpus.map((g) => ({ ...g }));
    const nextOs: OsEnvId = rig.osEnv === 'macos_metal' ? 'linux_desktop' : rig.osEnv;
    const prevSlot = existingSlots[slotIndex];
    const nextLink =
      prevSlot && prevSlot.linkType && prevSlot.linkType !== 'unified_soc'
        ? prevSlot.linkType
        : defaultDiscreteLinkForSlot(chosen, topology.hostPcieGen, slotIndex);

    const updatedSlot: RigGpuSlot = {
      gpuId: chosen.id,
      linkType: nextLink,
      isDisplayPrimary: prevSlot?.isDisplayPrimary ?? slotIndex === 0,
    };

    if (existingSlots.length === 0 || (existingSlots.length === 1 && topology.isUnifiedRig)) {
      onChangeRig({
        ...rig,
        osEnv: nextOs,
        gpus: [updatedSlot],
      });
      return;
    }

    existingSlots[slotIndex] = updatedSlot;
    onChangeRig({
      ...rig,
      osEnv: nextOs,
      gpus: existingSlots,
    });
  };

  const handleAppendGpu = (chosen: GpuPreset) => {
    if (rig.gpus.length >= MAX_GPU_SLOTS) return;
    const nextIdx = rig.gpus.length;
    const nextSlot: RigGpuSlot = {
      gpuId: chosen.id,
      linkType: defaultDiscreteLinkForSlot(chosen, topology.hostPcieGen, nextIdx),
      isDisplayPrimary: nextIdx === 0,
    };
    onChangeRig({
      ...rig,
      osEnv: rig.osEnv === 'macos_metal' ? 'linux_desktop' : rig.osEnv,
      gpus: [...rig.gpus, nextSlot],
    });
    onSelectEditorTarget({ kind: 'gpu', slotIndex: nextIdx });
  };

  const handleSetUnifiedNodeCount = (nextQty: number) => {
    const first = topology.activeGpuSlots[0];
    if (!first || !first.isUnified) return;
    const clamped = Math.max(1, Math.min(MAX_GPU_SLOTS, nextQty));
    const defaultLink: ClusterInterconnectId =
      first.gpu.defaultInterconnect ?? (first.gpu.isAppleSilicon ? 'tb5_120g' : 'nic_200g');
    onChangeRig({
      ...rig,
      hostRamGB: first.gpu.vramGB * clamped,
      clusterInterconnect:
        clamped > 1
          ? rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
            ? rig.clusterInterconnect
            : defaultLink
          : undefined,
      gpus: Array.from({ length: clamped }, (_, idx) => ({
        gpuId: first.gpu.id,
        linkType: 'unified_soc' as const,
        isDisplayPrimary: idx === 0,
      })),
    });
    if (editorTarget?.kind === 'gpu' && editorTarget.slotIndex >= clamped) {
      onSelectEditorTarget({ kind: 'gpu', slotIndex: Math.max(0, clamped - 1) });
    }
  };

  const handleSetClusterInterconnect = (ic: ClusterInterconnectId) => {
    onChangeRig({
      ...rig,
      clusterInterconnect: ic,
    });
  };

  const handleUpdateSlotLink = (slotIndex: number, linkType: HostLinkId) => {
    if (!rig.gpus[slotIndex]) return;
    onChangeRig({
      ...rig,
      gpus: rig.gpus.map((g, idx) => (idx === slotIndex ? { ...g, linkType } : g)),
    });
  };

  const handleUpdateSlotCustomVram = (slotIndex: number, customVramGB: number | undefined) => {
    const slot = rig.gpus[slotIndex];
    if (!slot) return;
    const preset = getGpuPreset(slot.gpuId);
    onChangeRig({
      ...rig,
      gpus: rig.gpus.map((g, idx) => {
        if (idx !== slotIndex) return g;
        const next: RigGpuSlot = {
          gpuId: g.gpuId,
          linkType: g.linkType,
          isDisplayPrimary: g.isDisplayPrimary,
          ...(customVramGB && customVramGB !== preset.vramGB ? { customVramGB } : {}),
        };
        return next;
      }),
    });
  };

  const handleRemoveSlot = (slotIndex: number) => {
    const nextSlots = rig.gpus.filter((_, idx) => idx !== slotIndex);
    onChangeRig({ ...rig, gpus: nextSlots });
    onCloseEditor();
  };

  const handleToggleDisplayPrimary = (slotIndex: number) => {
    onChangeRig({
      ...rig,
      gpus: rig.gpus.map((g, idx) => ({
        ...g,
        isDisplayPrimary: idx === slotIndex ? !g.isDisplayPrimary : false,
      })),
    });
  };

  const handleCpuChipSearchApply = (query: string) => {
    const trimmed = query.trim();
    if (!trimmed) {
      setCpuMatchNote(null);
      return;
    }
    const matched = matchCpuFamilyFromQuery(trimmed);
    if (!matched) {
      setCpuMatchNote('No exact chip alias matched. Pick a processor family below.');
      return;
    }
    const nextOv: RigCpuOverrides = {
      ...(matched.inferredRamGenOverride ? { ramGen: matched.inferredRamGenOverride } : {}),
      ...(matched.inferredChannelsOverride !== undefined
        ? { channels: matched.inferredChannelsOverride }
        : {}),
      ...(matched.inferredSocketsOverride !== undefined
        ? { sockets: matched.inferredSocketsOverride }
        : {}),
      ...(matched.inferredPcieGenOverride !== undefined
        ? { hostPcieGen: matched.inferredPcieGenOverride }
        : {}),
    };
    const cleanedOv = cleanOverrides(nextOv);
    const label = `${trimmed} (${matched.family.shortLabel})`;
    onChangeMatchedCpuChipLabel(label);
    setCpuMatchNote(
      `Matched ${matched.family.shortLabel}${matched.inferredRamGenOverride ? ` (${matched.inferredRamGenOverride.toUpperCase()})` : ''}`,
    );
    onChangeRig({
      ...rig,
      cpuFamilyId: matched.family.id,
      cpuOverrides: cleanedOv,
    });
  };

  const handleSelectCpuFamily = (familyId: CpuFamilyId) => {
    onChangeMatchedCpuChipLabel(null);
    setCpuMatchNote(null);
    onChangeRig({
      ...rig,
      cpuFamilyId: familyId,
      cpuOverrides: undefined,
    });
  };

  const applyHfModel = (res: HfParseResult) => {
    setHfEstimate(undefined);
    onImportCustomModel(res.spec, res.maxContext);
    onCloseEditor();
  };

  const handleHfFetch = async (overrideRepo?: string) => {
    const raw = (overrideRepo ?? hfRepoInput).trim();
    if (!raw) {
      setHfError('Enter a Hugging Face repo ID or URL.');
      return;
    }
    setHfError('');
    setHfEstimate(undefined);
    setHfChoices([]);
    // A closed or replaced import panel must not apply its pending response.
    const importField = document.getElementById(hfRepoInputId);
    setHfLoading(true);
    try {
      const { fetchHuggingFaceConfig, validateHfRepoInput } =
        await import('../../../lib/utils/hfConfigParser');
      if (!importField?.isConnected) return;
      const checked = validateHfRepoInput(raw);
      if (!checked.ok) {
        setHfError(checked.error);
        return;
      }
      const res = await fetchHuggingFaceConfig(raw);
      if (!importField?.isConnected) return;
      if (res.estimateNotice) setHfEstimate(res);
      else applyHfModel(res);
    } catch (err) {
      if (!importField?.isConnected) return;
      if (err instanceof Error && 'choices' in err && Array.isArray(err.choices)) {
        setHfChoices(err.choices);
        return;
      }
      setHfError(err instanceof Error ? err.message : 'Unable to read the model metadata.');
    } finally {
      setHfLoading(false);
    }
  };

  const handleHfPaste = async () => {
    setHfChoices([]);
    setHfError('');
    setHfEstimate(undefined);
    if (!pasteJson.trim()) {
      setHfError('Paste config.json contents first.');
      return;
    }
    const importField = document.getElementById(pasteJsonId);
    setHfLoading(true);
    try {
      const parsed = JSON.parse(pasteJson);
      const { parseHuggingFaceConfigJson } = await import('../../../lib/utils/hfConfigParser');
      if (!importField?.isConnected) return;
      const res = parseHuggingFaceConfigJson(parsed);
      applyHfModel(res);
    } catch (err) {
      if (!importField?.isConnected) return;
      setHfError(err instanceof Error ? err.message : 'Invalid JSON syntax.');
    } finally {
      setHfLoading(false);
    }
  };

  const renderClusterLinkEditor = () => {
    const first = topology.activeGpuSlots[0];
    if (!first) return null;
    const count = topology.activeGpuSlots.length;
    const nodeNoun = first.gpu.isAppleSilicon ? 'Mac' : 'Box';
    const nodePlural = first.gpu.isAppleSilicon ? 'Macs' : 'Boxes';
    const resolvedLinkId: ClusterInterconnectId =
      rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
        ? rig.clusterInterconnect
        : (first.gpu.defaultInterconnect ?? (first.gpu.isAppleSilicon ? 'tb5_120g' : 'nic_200g'));
    const activeSpec = getInterconnectSpec(resolvedLinkId);

    return (
      <div className="flex flex-col gap-3">
        <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <span className="block text-xs font-semibold text-[var(--color-text)]">
                Connected {nodePlural} ({count}×)
              </span>
              <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                {Math.round(topology.totalRawVramGB)} GB pooled ·{' '}
                {round1(topology.totalUsableVramGB)} GB usable
              </span>
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                aria-label={`Remove one ${nodeNoun}`}
                disabled={count <= 1}
                onClick={() => handleSetUnifiedNodeCount(count - 1)}
                className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-xs font-bold text-[var(--color-text)] disabled:opacity-40"
              >
                -
              </button>
              <span className="min-w-[26px] text-center font-mono text-xs font-bold text-[var(--color-text)]">
                {count}×
              </span>
              <button
                type="button"
                aria-label={`Add one ${nodeNoun}`}
                disabled={count >= MAX_GPU_SLOTS}
                onClick={() => handleSetUnifiedNodeCount(count + 1)}
                className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-xs font-bold text-[var(--color-text)] disabled:opacity-40"
              >
                +
              </button>
            </div>
          </div>
          <p className="mt-2 font-mono text-[10.5px] text-[var(--color-text-subtle)]">
            Active fabric: {activeSpec.label} ({activeSpec.bandwidthGBs} GB/s ·{' '}
            {activeSpec.hopLatencyMs} ms hop)
          </p>
        </div>

        <div className="flex flex-col gap-1.5">
          {UNIFIED_CLUSTER_LINKS.map((link) => {
            const active = resolvedLinkId === link.id;
            const isFast = link.bandwidthGBs >= 10;
            const isSlow = link.bandwidthGBs < 2;
            const pct = Math.min(100, Math.max(8, Math.round((link.bandwidthGBs / 22) * 100)));
            return (
              <button
                key={`cl-${link.id}`}
                type="button"
                aria-pressed={active}
                onClick={() => handleSetClusterInterconnect(link.id)}
                className={`flex min-h-[46px] cursor-pointer flex-col gap-1 rounded-xl border px-3 py-2 text-left transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                    : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
                }`}
              >
                <div className="flex w-full items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--color-text)]">
                    {link.label}
                  </span>
                  <span
                    className={`shrink-0 font-mono text-[11px] font-semibold ${
                      isFast
                        ? 'text-[var(--color-domain-4)]'
                        : isSlow
                          ? 'text-[var(--color-domain-5)]'
                          : 'text-[var(--color-accent-text)]'
                    }`}
                  >
                    {link.bandwidthGBs} GB/s
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <div className="h-1 flex-1 overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${pct}%`,
                        backgroundColor: isFast
                          ? 'var(--color-domain-4)'
                          : isSlow
                            ? 'var(--color-domain-5)'
                            : 'var(--color-accent)',
                      }}
                    />
                  </div>
                  <span className="font-mono text-[9.5px] text-[var(--color-text-subtle)]">
                    {link.hopLatencyMs} ms · {link.topology}
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>
    );
  };

  const renderCableEditor = (slotIndex: number) => {
    const resolvedSlot = topology.slots[slotIndex];
    if (!resolvedSlot) return null;
    return (
      <div className="flex flex-col gap-2.5">
        <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[var(--color-text)]">
              {resolvedSlot.gpu.shortName}
            </span>
            <span className="font-mono text-[11px] text-[var(--color-accent-text)]">
              {round1(resolvedSlot.effectiveLinkBwGBs)} GB/s DMA
            </span>
          </div>
          {resolvedSlot.linkClampedReason && (
            <p className="mt-1.5 text-[11px] leading-snug text-[var(--color-domain-5)]">
              {resolvedSlot.linkClampedReason}
            </p>
          )}
        </div>

        <div className="flex flex-col gap-1.5">
          {DISCRETE_CABLE_LINKS.map((link) => {
            const active = resolvedSlot.hostLink.id === link.id;
            const isSlow = link.isExternalEgpu || link.effectiveDmaGBs <= 7.0;
            const pct = Math.min(100, Math.max(6, Math.round((link.effectiveDmaGBs / 64) * 100)));
            return (
              <button
                key={link.id}
                type="button"
                aria-pressed={active}
                onClick={() => handleUpdateSlotLink(slotIndex, link.id)}
                className={`flex min-h-[44px] cursor-pointer flex-col gap-1 rounded-xl border px-3 py-2 text-left transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                    : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
                }`}
              >
                <div className="flex w-full items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--color-text)]">
                    {link.shortLabel}
                  </span>
                  <span
                    className={`font-mono text-[11px] font-semibold ${
                      link.isDirectFabric
                        ? 'text-[var(--color-domain-4)]'
                        : isSlow
                          ? 'text-[var(--color-domain-5)]'
                          : 'text-[var(--color-accent-text)]'
                    }`}
                  >
                    {link.effectiveDmaGBs} GB/s
                  </span>
                </div>
                <div className="h-1 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${pct}%`,
                      backgroundColor: link.isDirectFabric
                        ? 'var(--color-domain-4)'
                        : isSlow
                          ? 'var(--color-domain-5)'
                          : 'var(--color-accent)',
                    }}
                  />
                </div>
              </button>
            );
          })}
        </div>
      </div>
    );
  };

  const renderRamSection = () => (
    <div className="flex flex-col gap-3">
      <div>
        <div className="mb-1.5 flex items-center justify-between text-[11px]">
          <span className="font-semibold text-[var(--color-text)]">System RAM Capacity</span>
          <span className="font-mono text-[var(--color-text-muted)]">
            {round1(topology.usableHostRamGB)} GB usable
          </span>
        </div>
        <div className="grid grid-cols-4 gap-1.5">
          {HOST_RAM_PRESETS.map((gb) => (
            <button
              key={gb}
              type="button"
              aria-pressed={Math.round(rig.hostRamGB) === gb}
              onClick={() => onChangeRig({ ...rig, hostRamGB: gb })}
              className={`min-h-[30px] cursor-pointer rounded-lg border font-mono text-[11px] font-semibold transition-colors ${
                Math.round(rig.hostRamGB) === gb
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
              }`}
            >
              {gb >= 1024 ? `${gb / 1024}T` : `${gb}G`}
            </button>
          ))}
        </div>
      </div>

      <div>
        <span className="mb-1.5 block text-[11px] font-semibold text-[var(--color-text)]">
          RAM Generation
        </span>
        <div className="grid grid-cols-3 gap-1.5">
          {RAM_GENERATIONS.map((rg) => (
            <button
              key={rg.id}
              type="button"
              aria-pressed={topology.ramGen === rg.id}
              onClick={() => updateCpuOverrides({ ramGen: rg.id })}
              className={`min-h-[30px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-medium transition-colors ${
                topology.ramGen === rg.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                  : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
              }`}
            >
              {rg.shortLabel}
            </button>
          ))}
        </div>
      </div>

      <div>
        <span className="mb-1.5 block text-[11px] font-semibold text-[var(--color-text)]">
          Memory Channels
        </span>
        <div className="flex flex-wrap gap-1.5">
          {CHANNEL_OPTIONS.map((ch) => (
            <button
              key={ch}
              type="button"
              aria-pressed={topology.channels === ch}
              onClick={() => updateCpuOverrides({ channels: ch })}
              className={`min-h-[28px] min-w-[34px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-semibold ${
                topology.channels === ch
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
              }`}
            >
              {ch}
            </button>
          ))}
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
        <label htmlFor={ramCustomBwId} className="text-[11px] text-[var(--color-text-muted)]">
          Custom RAM BW (GB/s)
        </label>
        <input
          id={ramCustomBwId}
          type="number"
          min={8}
          max={4000}
          placeholder={String(Math.round(topology.effectiveHostRamBwGBs))}
          value={rig.cpuOverrides?.customRamBwGBs ?? ''}
          onChange={(e) => {
            const v = Number(e.target.value);
            updateCpuOverrides({
              customRamBwGBs: Number.isFinite(v) && v >= 8 ? Math.round(v) : undefined,
            });
          }}
          className="h-7 w-20 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2 text-right font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
        />
      </div>
    </div>
  );

  const renderStorageSection = () => (
    <div className="flex flex-col gap-2">
      <span className="text-[11px] font-semibold text-[var(--color-text)]">SSD Drive Tier</span>
      <div className="flex flex-col gap-1.5">
        {LAB_STORAGE_TIERS.map((st) => {
          const active = rig.storageTier === st.id;
          return (
            <button
              key={st.id}
              type="button"
              aria-pressed={active}
              onClick={() => onChangeRig({ ...rig, storageTier: st.id })}
              className={`flex min-h-[42px] cursor-pointer items-center justify-between gap-2 rounded-xl border px-3 py-2 text-left transition-colors ${
                active
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                  : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
              }`}
            >
              <div className="min-w-0">
                <span className="block truncate text-xs font-semibold text-[var(--color-text)]">
                  {st.shortLabel}
                </span>
                <span className="block truncate font-mono text-[10px] text-[var(--color-text-subtle)]">
                  {st.label}
                </span>
              </div>
              <span className="shrink-0 font-mono text-xs font-semibold text-[var(--color-accent-text)]">
                {st.spillReadBwGBs} GB/s
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );

  const editorMeta = editorTarget ? getEditorHeaderMeta(editorTarget, rig, topology, model) : null;

  return (
    <aside
      aria-label="Simulation inspector and hardware editor"
      className="flex h-full min-h-0 w-full flex-col overflow-hidden rounded-2xl border border-[var(--color-border)] bg-[color-mix(in_srgb,var(--color-bg-elevated)_95%,transparent)] shadow-lg backdrop-blur-2xl"
    >
      {/* ── TOP HEADER: EITHER CONTEXTUAL EDITOR BACK BAR OR 3-TAB SEGMENTED CONTROL ── */}
      {editorTarget && editorMeta ? (
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)]/50 px-3.5 py-2.5">
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={onCloseEditor}
              className="inline-flex min-h-[30px] shrink-0 cursor-pointer items-center gap-1 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 py-1 text-[11px] font-semibold text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span aria-hidden="true">←</span>
              <span>Back to Results</span>
            </button>
            <div className="min-w-0">
              <h3 className="truncate text-xs font-bold text-[var(--color-text)]">
                {editorMeta.title}
              </h3>
              <p className="truncate font-mono text-[10px] text-[var(--color-text-muted)]">
                {editorMeta.subtitle}
              </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="shrink-0 border-b border-[var(--color-border-subtle)] px-3 py-2">
          <div
            role="tablist"
            aria-label="Inspector views"
            onKeyDown={(e) => {
              const tabs = Array.from(
                e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]'),
              );
              const index = tabs.findIndex((tab) => tab.getAttribute('aria-selected') === 'true');
              const next =
                e.key === 'Home'
                  ? 0
                  : e.key === 'End'
                    ? tabs.length - 1
                    : e.key === 'ArrowLeft'
                      ? (index + tabs.length - 1) % tabs.length
                      : e.key === 'ArrowRight'
                        ? (index + 1) % tabs.length
                        : -1;
              if (next < 0) return;
              e.preventDefault();
              tabs[next].click();
              tabs[next].focus();
            }}
            className="grid grid-cols-3 gap-1 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-1"
          >
            {(
              [
                { id: 'overview' as const, label: 'Overview' },
                {
                  id: 'runtimes' as const,
                  label: `Runtimes (${runtimeComparisonRows.length || 11})`,
                },
                { id: 'tune' as const, label: 'Tune' },
              ] as const
            ).map((tab) => {
              const selected = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  tabIndex={selected ? 0 : -1}
                  id={tabPrefix + tab.id}
                  aria-controls={tabPrefix + '-panel'}
                  onClick={() => onChangeTab(tab.id)}
                  className={`min-h-[30px] cursor-pointer whitespace-nowrap rounded-lg px-2 py-1 text-[11px] font-semibold tracking-tight transition-all focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                    selected
                      ? 'bg-[var(--color-text)] text-[var(--color-bg)] shadow-xs'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* ── SCROLLABLE RAIL BODY ── */}
      <div
        className="min-h-0 flex-1 overflow-y-auto p-3.5"
        key={editorTarget?.kind ?? activeTab}
        id={tabPrefix + '-panel'}
        role={editorTarget ? undefined : 'tabpanel'}
        aria-labelledby={editorTarget ? undefined : tabPrefix + activeTab}
      >
        {/* ═══════════════════════════════════════════════════════════════ */}
        {/* DEFAULT 3-TAB MODE (editorTarget === null)                      */}
        {/* ═══════════════════════════════════════════════════════════════ */}
        {!editorTarget && activeTab === 'overview' && (
          <div className="flex flex-col gap-2.5">
            {activeRecipe && activeSim && placement ? (
              <>
                {/* 1. Recommended Configuration Card (Structured Spec Grid + Single Explanation Line) */}
                <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span
                      className={`inline-flex items-center rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                        placement.isCoreInVram
                          ? 'bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                          : placement.hasWeightOrExpertSsdSpill
                            ? 'bg-[color-mix(in_srgb,var(--color-domain-6)_15%,transparent)] text-[var(--color-domain-6)]'
                            : 'bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                      }`}
                    >
                      {placement.badgeLabel}
                    </span>
                    {pinnedQuantId || pinnedKvPrecisionId ? (
                      <button
                        type="button"
                        onClick={() => {
                          onChangePinnedQuantId(null);
                          onChangePinnedKvPrecisionId(null);
                        }}
                        className="cursor-pointer rounded-full border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] px-2 py-0.5 font-mono text-[10px] font-semibold text-[var(--color-accent-text)] transition-colors hover:brightness-110"
                      >
                        Custom Tune · Reset
                      </button>
                    ) : (
                      <span className="font-mono text-[10px] font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                        {activeRecipe.title}
                      </span>
                    )}
                  </div>

                  {activeSim.residentMemory && (
                    <ResidentMemoryDetails
                      memory={activeSim.residentMemory}
                      host={activeSim.hostMemory}
                    />
                  )}

                  {/* Structured 2-Column Spec Grid */}
                  <dl className="mt-2.5 grid grid-cols-2 gap-1.5">
                    <div className="rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-1.5">
                      <dt className="font-mono text-[9.5px] uppercase tracking-wide text-[var(--color-text-subtle)]">
                        Engine
                      </dt>
                      <dd className="truncate text-xs font-bold text-[var(--color-text)]">
                        {activeSim.engine.shortLabel}
                      </dd>
                    </div>
                    <div className="rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-1.5">
                      <dt className="font-mono text-[9.5px] uppercase tracking-wide text-[var(--color-text-subtle)]">
                        Quant
                      </dt>
                      <dd className="truncate font-mono text-xs font-bold text-[var(--color-accent-text)]">
                        {activeSim.effectiveQuantLabel}
                      </dd>
                    </div>
                    <div className="rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-1.5">
                      <dt className="font-mono text-[9.5px] uppercase tracking-wide text-[var(--color-text-subtle)]">
                        KV Cache
                      </dt>
                      <dd className="truncate font-mono text-xs font-semibold text-[var(--color-text)]">
                        {activeSim.config.kvPrecisionId.toUpperCase()} ·{' '}
                        {formatCompactGb(activeSim.kvCacheGB)}
                      </dd>
                    </div>
                    <div className="rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-1.5">
                      <dt className="font-mono text-[9.5px] uppercase tracking-wide text-[var(--color-text-subtle)]">
                        Speculative
                      </dt>
                      <dd className="truncate font-mono text-xs font-semibold text-[var(--color-text)]">
                        {activeSim.speculative.effectiveMode !== 'off'
                          ? activeSim.speculative.label
                              .replace(/\(code\)/i, '(Code)')
                              .replace(/\(prose\)/i, '(Prose)')
                          : 'Off'}
                      </dd>
                    </div>
                    <div className="col-span-2 rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-1.5">
                      <dt className="font-mono text-[9.5px] uppercase tracking-wide text-[var(--color-text-subtle)]">
                        Placement
                      </dt>
                      <dd className="font-mono text-[11px] font-semibold text-[var(--color-text)]">
                        {formatStructuredPlacement(activeSim, placement, topology)}
                      </dd>
                    </div>
                  </dl>

                  {/* Single Non-Repetitive Explanation Line */}
                  <p className="mt-2.5 text-[11.5px] leading-relaxed text-[var(--color-text-muted)]">
                    {activeRecipe.whyItWon}
                  </p>
                </div>

                {/* 2. Runner-Up Engines Preview (Top 2 Alternatives, Clickable Live Switch) */}
                {runnerUpRows.length > 0 && (
                  <div className="flex flex-col gap-1.5 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-[var(--color-text)]">
                        Runner-Up Engines
                      </span>
                      <button
                        type="button"
                        onClick={() => onChangeTab('runtimes')}
                        className="cursor-pointer font-mono text-[10.5px] font-semibold text-[var(--color-accent-text)] transition-colors hover:underline"
                      >
                        Compare all {runtimeComparisonRows.length || 11} →
                      </button>
                    </div>
                    <div className="flex flex-col gap-1.5">
                      {runnerUpRows.map(({ row, rank }) => {
                        const rSim = row.bestSimulation!;
                        const pct = Math.max(
                          8,
                          Math.min(
                            100,
                            Math.round((rSim.estimatedTokPerSec / maxRuntimeTokPerSec) * 100),
                          ),
                        );
                        return (
                          <button
                            key={row.engine.id}
                            type="button"
                            onClick={() => onSelectRuntimeSimulation(rSim)}
                            className="group flex w-full cursor-pointer flex-col gap-1 rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-2 text-left transition-all hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)] focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)]"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <div className="flex min-w-0 items-center gap-1.5">
                                <span className="shrink-0 font-mono text-[10px] font-bold text-[var(--color-text-subtle)]">
                                  {rank}.
                                </span>
                                <span className="truncate text-xs font-semibold text-[var(--color-text)] group-hover:text-[var(--color-accent-text)]">
                                  {row.engine.shortLabel}
                                </span>
                                <span className="truncate font-mono text-[10px] text-[var(--color-text-subtle)]">
                                  {rSim.effectiveQuantLabel} ·{' '}
                                  {rSim.config.kvPrecisionId.toUpperCase()}
                                </span>
                              </div>
                              <span className="shrink-0 font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                                {rSim.estimatedTokPerSec}{' '}
                                <span className="text-[10px] font-medium text-[var(--color-text-muted)]">
                                  {batchSize > 1 ? 'tok/s/str' : 'tok/s'}
                                </span>
                              </span>
                            </div>
                            <div className="h-1 w-full overflow-hidden rounded-full bg-[var(--color-bg)]">
                              <div
                                className="h-full rounded-full transition-all"
                                style={{
                                  width: `${pct}%`,
                                  backgroundColor: 'var(--color-domain-4)',
                                }}
                              />
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* 3. Prefill / KV / Power Telemetry Strip */}
                <div className="grid grid-cols-3 gap-1.5">
                  <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-2">
                    <span className="block font-mono text-[10px] text-[var(--color-text-subtle)]">
                      Prefill
                    </span>
                    <span className="font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                      {Math.round(activeSim.prefillTokPerSec).toLocaleString()} tok/s
                    </span>
                    <span className="block font-mono text-[9.5px] text-[var(--color-text-subtle)]">
                      {activeSim.ttftSeconds}s TTFT
                    </span>
                  </div>
                  <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-2">
                    <span className="block font-mono text-[10px] text-[var(--color-text-subtle)]">
                      KV Cache
                    </span>
                    <span className="font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                      {activeSim.config.kvPrecisionId.toUpperCase()} ·{' '}
                      {formatCompactGb(activeSim.kvCacheGB)}
                    </span>
                    <span className="block font-mono text-[9.5px] text-[var(--color-text-subtle)]">
                      Max {formatContextLabel(activeSim.maxSafeContextTokens)}
                    </span>
                  </div>
                  <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-2">
                    <span className="block font-mono text-[10px] text-[var(--color-text-subtle)]">
                      Est. Power
                    </span>
                    <span className="font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                      {Math.round(topology.power.loadWatts)}W
                    </span>
                    <span className="block font-mono text-[9.5px] text-[var(--color-text-subtle)]">
                      ${Math.round(topology.power.monthlyBlendedUsd)}/mo avg
                    </span>
                  </div>
                </div>

                {/* Reconciled Token Latency Breakdown Bar (BUG 2 FIX) */}
                {latencyMeta && (
                  <div className="flex flex-col gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-semibold text-[var(--color-text)]">
                        Token latency breakdown
                      </span>
                      <span className="font-mono text-[11px] font-bold tabular-nums text-[var(--color-accent-text)]">
                        {formatMsDisplay(latencyMeta.effectiveMsPerTok)} ms/tok
                      </span>
                    </div>

                    {latencyMeta.isSpeculativeAmortized && (
                      <div className="rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-1 font-mono text-[10px] text-[var(--color-text-muted)]">
                        {latencyMeta.totalStepMs.toFixed(1)} ms/step ÷{' '}
                        {latencyMeta.expectedAcceptedTokens.toFixed(2)} tok/step (
                        {latencyMeta.specLabel}) ={' '}
                        <strong className="text-[var(--color-text)]">
                          {formatMsDisplay(latencyMeta.effectiveMsPerTok)} ms/tok
                        </strong>{' '}
                        ({activeSim.estimatedTokPerSec} tok/s)
                      </div>
                    )}

                    <div className="flex h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                      {latencyMeta.segments.map((seg) =>
                        seg.pct > 0.5 ? (
                          <div
                            key={seg.id}
                            title={`${seg.label}: ${formatMsDisplay(seg.ms)} ms/tok (${seg.pct}%)`}
                            style={{
                              width: `${seg.pct}%`,
                              backgroundColor: seg.color,
                            }}
                          />
                        ) : null,
                      )}
                    </div>

                    <div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-0.5">
                      {latencyMeta.segments.map((seg) => (
                        <div
                          key={seg.id}
                          className="flex items-center justify-between gap-1 text-[11px]"
                        >
                          <span className="flex min-w-0 items-center gap-1.5 text-[var(--color-text-muted)]">
                            <span
                              className="h-2 w-2 shrink-0 rounded-full"
                              style={{ backgroundColor: seg.color }}
                            />
                            <span className="truncate">{seg.label}</span>
                          </span>
                          <span className="shrink-0 font-mono text-[10.5px] tabular-nums text-[var(--color-text-subtle)]">
                            {formatMsDisplay(seg.ms)}ms
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Active Advisories / Warnings */}
                {(activeSim.warnings.length > 0 || activeSim.advisories.length > 0) && (
                  <div className="flex flex-col gap-1.5">
                    {activeSim.warnings.slice(0, 2).map((w, i) => (
                      <div
                        key={`warn-${i}`}
                        className="rounded-xl border border-[var(--color-domain-5)]/35 bg-[var(--color-warning-subtle)] px-3 py-2 text-[11px] leading-snug text-[var(--color-text)]"
                      >
                        {w}
                      </div>
                    ))}
                    {activeSim.advisories.slice(0, 2).map((adv, i) => (
                      <div
                        key={`adv-${i}`}
                        className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-[11px] leading-snug text-[var(--color-text-muted)]"
                      >
                        {adv}
                      </div>
                    ))}
                  </div>
                )}

                {/* Deep Link to Companion VRAM Calculator */}
                <div className="flex flex-col gap-1">
                  {calculatorLink.differences.map((note) => (
                    <p
                      key={note}
                      className="text-[11px] leading-relaxed text-[var(--color-text-muted)]"
                    >
                      {note}
                    </p>
                  ))}
                  {calculatorLink.url && (
                    <a
                      href={calculatorLink.url}
                      className="inline-flex min-h-[38px] w-full items-center justify-center gap-1.5 rounded-xl border border-[var(--color-domain-7)]/45 bg-[var(--color-bg)] px-3 py-2 text-xs font-semibold text-[var(--color-domain-7)] no-underline transition-colors hover:border-[var(--color-domain-7)] hover:bg-[var(--color-bg-subtle)]"
                    >
                      <span>
                        {calculatorLink.differences.length
                          ? 'Open approximation in VRAM Calculator'
                          : 'Open in VRAM Calculator'}
                      </span>
                      <span aria-hidden="true">→</span>
                    </a>
                  )}
                </div>
              </>
            ) : (
              <div className="flex flex-col gap-3 rounded-xl border border-[var(--color-domain-6)]/45 bg-[var(--color-bg)] p-3.5">
                <p className="text-xs font-bold text-[var(--color-domain-6)]">
                  {solveResult?.cannotFitDiagnostic?.headline ?? 'Model exceeds available memory'}
                </p>
                {solveResult?.cannotFitDiagnostic && (
                  <>
                    <p className="text-xs leading-relaxed text-[var(--color-text-muted)]">
                      {solveResult.cannotFitDiagnostic.explanation}
                    </p>
                    {solveResult.cannotFitDiagnostic.suggestedUpgrades.length > 0 && (
                      <ul className="flex flex-col gap-1.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
                        {solveResult.cannotFitDiagnostic.suggestedUpgrades.map((tip, i) => (
                          <li key={i}>· {tip}</li>
                        ))}
                      </ul>
                    )}
                  </>
                )}
                {onOpenModelsTab && (
                  <button
                    type="button"
                    onClick={onOpenModelsTab}
                    className="mt-1 inline-flex min-h-[36px] cursor-pointer items-center justify-center gap-1.5 rounded-xl bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
                  >
                    <span>See Models That Fit</span>
                    <span aria-hidden="true">→</span>
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {/* ── TAB 2: INTERACTIVE RUNTIMES COMPARISON (11 ENGINES) ── */}
        {!editorTarget && activeTab === 'runtimes' && (
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--color-text-muted)]">
              <span>Click any fitting runtime to activate it live on the 2D workbench.</span>
              <span className="shrink-0 font-mono text-[10.5px] font-semibold text-[var(--color-domain-4)]">
                {fittingRuntimeRows.length} fit
              </span>
            </div>

            {fittingRuntimeRows.length === 0 ? (
              <div className="rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-center text-xs text-[var(--color-text-muted)]">
                No runtime fits this model at the current context length. Try lowering context in
                Tune or adding GPU/RAM.
              </div>
            ) : (
              <div className="flex flex-col gap-2">
                {fittingRuntimeRows.map((row) => {
                  const rSim = row.bestSimulation!;
                  const isActive = activeSim?.engine.id === row.engine.id;
                  const pct = Math.max(
                    8,
                    Math.min(
                      100,
                      Math.round((rSim.estimatedTokPerSec / maxRuntimeTokPerSec) * 100),
                    ),
                  );

                  return (
                    <button
                      key={row.engine.id}
                      type="button"
                      aria-pressed={isActive}
                      onClick={() => onSelectRuntimeSimulation(rSim)}
                      className={`flex w-full cursor-pointer flex-col gap-1.5 rounded-xl border p-2.5 text-left transition-all focus-visible:outline-[2px] focus-visible:outline-offset-1 focus-visible:outline-[var(--color-accent)] ${
                        isActive
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] shadow-xs'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70 hover:bg-[var(--color-bg-subtle)]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex min-w-0 items-center gap-1.5">
                          <span className="truncate text-xs font-bold text-[var(--color-text)]">
                            {row.engine.shortLabel}
                          </span>
                          {isActive && (
                            <span className="shrink-0 rounded-full bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-white">
                              Active
                            </span>
                          )}
                          {row.isRecommended && !isActive && (
                            <span className="shrink-0 rounded-full bg-[var(--color-tip-subtle)] px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[var(--color-domain-4)]">
                              Best
                            </span>
                          )}
                          {row.engine.kind === 'wrapper' && (
                            <span className="shrink-0 rounded-full border border-[var(--color-border)] px-1.5 py-0.5 font-mono text-[9px] text-[var(--color-text-subtle)]">
                              Wrapper
                            </span>
                          )}
                        </div>
                        <span className="shrink-0 font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                          {rSim.estimatedTokPerSec}{' '}
                          <span className="text-[10px] font-medium text-[var(--color-text-muted)]">
                            {batchSize > 1 ? 'tok/s/str' : 'tok/s'}
                          </span>
                        </span>
                      </div>

                      {/* Speed bar */}
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                        <div
                          className="h-full rounded-full transition-all"
                          style={{
                            width: `${pct}%`,
                            backgroundColor: isActive
                              ? 'var(--color-accent)'
                              : 'var(--color-domain-4)',
                          }}
                        />
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-1 font-mono text-[10px] text-[var(--color-text-muted)]">
                        <span>
                          {rSim.effectiveQuantLabel} · {rSim.config.kvPrecisionId.toUpperCase()} KV
                          {rSim.speculative.effectiveMode !== 'off'
                            ? ` · ${rSim.speculative.label}`
                            : ''}
                        </span>
                        <span>
                          {rSim.ttftSeconds}s TTFT · max{' '}
                          {formatContextLabel(rSim.maxSafeContextTokens)}
                        </span>
                      </div>

                      <p className="text-[10.5px] leading-snug text-[var(--color-text-subtle)]">
                        {row.reason}
                      </p>
                    </button>
                  );
                })}
              </div>
            )}

            {/* Collapsible Unavailable Runtimes Footer */}
            {unavailableRuntimeRows.length > 0 && (
              <details className="deep-dive rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
                <summary className="flex min-h-[34px] cursor-pointer items-center justify-between gap-2 px-3 py-1.5 text-[11px] font-medium text-[var(--color-text-muted)]">
                  <span>Unavailable on this rig ({unavailableRuntimeRows.length})</span>
                </summary>
                <div className="flex flex-col divide-y divide-[var(--color-border-subtle)] border-t border-[var(--color-border-subtle)] px-3 py-1">
                  {unavailableRuntimeRows.map((row) => (
                    <div
                      key={row.engine.id}
                      className="flex items-start justify-between gap-2 py-2"
                    >
                      <span className="shrink-0 text-[11px] font-semibold text-[var(--color-text-muted)]">
                        {row.engine.shortLabel}
                      </span>
                      <span className="text-right text-[10.5px] leading-snug text-[var(--color-text-subtle)]">
                        {row.reason}
                      </span>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </div>
        )}

        {/* ── TAB 3: TUNE (FULL QUANT, KV, CONTEXT SLIDER, BATCH, SPEC, OS/POWER) ── */}
        {!editorTarget && activeTab === 'tune' && (
          <div className="flex flex-col gap-4">
            {/* 1. Quantization Selector */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-[var(--color-text)]">
                  Weight Quantization
                </span>
                <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                  {activeSim ? `${activeSim.engine.shortLabel} active` : 'Auto'}
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  aria-pressed={pinnedQuantId === null}
                  onClick={() => onChangePinnedQuantId(null)}
                  className={`min-h-[28px] cursor-pointer rounded-lg border px-2.5 font-mono text-[11px] font-semibold transition-colors ${
                    pinnedQuantId === null
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                  }`}
                >
                  Auto
                </button>
                {tunableQuants.map((qId) => {
                  const qMeta = getLabQuantFormat(qId);
                  const active = pinnedQuantId === qId;
                  return (
                    <button
                      key={qId}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onChangePinnedQuantId(qId)}
                      className={`min-h-[28px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-semibold transition-colors ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {qMeta.shortLabel}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 2. KV Cache Precision */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold text-[var(--color-text)]">
                  KV Cache Precision
                </span>
                {activeSim && (
                  <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                    {round1(activeSim.kvCacheGB)} GB at {formatContextLabel(effectiveTargetCtx)}
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  aria-pressed={pinnedKvPrecisionId === null}
                  onClick={() => onChangePinnedKvPrecisionId(null)}
                  className={`min-h-[28px] cursor-pointer rounded-lg border px-2.5 font-mono text-[11px] font-semibold ${
                    pinnedKvPrecisionId === null
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                  }`}
                >
                  Auto
                </button>
                {tunableKvPrecisions.map((kv) => {
                  const active = pinnedKvPrecisionId === kv;
                  return (
                    <button
                      key={kv}
                      type="button"
                      aria-pressed={active}
                      onClick={() => onChangePinnedKvPrecisionId(kv)}
                      className={`min-h-[28px] cursor-pointer rounded-lg border px-2.5 font-mono text-[11px] font-semibold uppercase ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      {kv}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* 3. Context Length Slider + Quick Pills */}
            <div className="flex flex-col gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor={ctxSliderId}
                  className="text-[11px] font-semibold text-[var(--color-text)]"
                >
                  Target Context
                </label>
                <span className="font-mono text-xs font-bold text-[var(--color-accent-text)]">
                  {formatContextLabel(effectiveTargetCtx)} / {formatContextLabel(model.maxContext)}
                </span>
              </div>
              <input
                id={ctxSliderId}
                type="range"
                min={0}
                max={Math.max(0, availableCtxOptions.length - 1)}
                step={1}
                value={ctxSliderIndex}
                onChange={(e) => {
                  const nextCtx = availableCtxOptions[Number(e.target.value)];
                  if (nextCtx) onChangeTargetContext(nextCtx);
                }}
                className="w-full accent-[var(--color-accent)]"
              />
              <div className="flex flex-wrap gap-1">
                {availableCtxOptions.map((ctx) => (
                  <button
                    key={ctx}
                    type="button"
                    aria-pressed={effectiveTargetCtx === ctx}
                    onClick={() => onChangeTargetContext(ctx)}
                    className={`min-h-[24px] cursor-pointer rounded-md border px-2 font-mono text-[10.5px] font-semibold ${
                      effectiveTargetCtx === ctx
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                    }`}
                  >
                    {formatContextLabel(ctx)}
                  </button>
                ))}
              </div>
            </div>

            {/* 4. Batch Size & Prompt Length */}
            <div className="flex flex-col gap-2.5">
              <div>
                <span className="mb-1 block text-[11px] font-semibold text-[var(--color-text)]">
                  Concurrent users
                </span>
                <div className="flex flex-wrap gap-1">
                  {BATCH_SIZE_OPTIONS.filter((b) => !model.gguf || b === 1).map((b) => (
                    <button
                      key={b}
                      type="button"
                      aria-pressed={batchSize === b}
                      onClick={() => onChangeBatchSize(b)}
                      className={`min-h-[28px] min-w-[32px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-semibold ${
                        batchSize === b
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      {b}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <span className="mb-1 block text-[11px] font-semibold text-[var(--color-text)]">
                  Prompt Prefill Tokens
                </span>
                <div className="flex flex-wrap gap-1">
                  {PROMPT_TOKEN_OPTIONS.filter((p) => p <= effectiveTargetCtx).map((pt) => (
                    <button
                      key={pt}
                      type="button"
                      aria-pressed={promptTokens === pt}
                      onClick={() => onChangePromptTokens(pt)}
                      className={`min-h-[26px] cursor-pointer rounded-lg border px-2 font-mono text-[10.5px] font-semibold ${
                        promptTokens === pt
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                      }`}
                    >
                      {formatContextLabel(pt)}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* 5. Speculative Decoding & Workload Style */}
            <div className="grid grid-cols-1 gap-2.5 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
              {canSpeculate && (
                <div>
                  <span className="mb-1.5 block text-[11px] font-semibold text-[var(--color-text)]">
                    Speculative Decoding (MTP / DFlash)
                  </span>
                  <div className="grid grid-cols-4 gap-1">
                    {(
                      [
                        { id: 'auto', label: 'Auto' },
                        { id: 'off', label: 'Off' },
                        { id: 'mtp', label: 'MTP' },
                        { id: 'dflash', label: 'DFlash' },
                      ] as const
                    )
                      .filter((sp) =>
                        sp.id === 'mtp' ? canMtp : sp.id === 'dflash' ? canDflash : true,
                      )
                      .map((sp) => (
                        <button
                          key={sp.id}
                          type="button"
                          aria-pressed={speculativePreference === sp.id}
                          onClick={() => onChangeSpeculativePreference(sp.id)}
                          className={`min-h-[28px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-semibold ${
                            speculativePreference === sp.id
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                              : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                          }`}
                        >
                          {sp.label}
                        </button>
                      ))}
                  </div>
                </div>
              )}
              <div className="flex flex-col gap-2.5">
                {canSpeculate && speculativePreference !== 'off' && (
                  <div>
                    <span className="mb-1 block text-[10.5px] font-medium text-[var(--color-text-muted)]">
                      Acceptance Style
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {(
                        [
                          { id: 'code', label: 'Code (~0.80)' },
                          { id: 'prose', label: 'Prose (~0.60)' },
                        ] as const
                      ).map((wl) => (
                        <button
                          key={wl.id}
                          type="button"
                          aria-pressed={speculativeWorkload === wl.id}
                          onClick={() => onChangeSpeculativeWorkload(wl.id)}
                          className={`min-h-[26px] cursor-pointer rounded-lg border px-2.5 font-mono text-[10.5px] font-semibold ${
                            speculativeWorkload === wl.id
                              ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                              : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                          }`}
                        >
                          {wl.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                <div>
                  <span className="mb-1 block text-[10.5px] font-medium text-[var(--color-text-muted)]">
                    Min Speed (Quality Mode)
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {MIN_SPEED_OPTIONS.map((spd) => (
                      <button
                        key={spd}
                        type="button"
                        aria-pressed={minUsableTokPerSec === spd}
                        onClick={() => onChangeMinUsableTokPerSec(spd)}
                        className={`min-h-[26px] cursor-pointer rounded-lg border px-2 font-mono text-[10.5px] font-semibold ${
                          minUsableTokPerSec === spd
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                        }`}
                      >
                        {spd}+ tok/s
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {/* 6. OS Environment & Power Rate */}
            <div className="flex flex-col gap-2.5 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
              <div>
                <span className="mb-1.5 block text-[11px] font-semibold text-[var(--color-text)]">
                  Operating System
                </span>
                <div className="grid grid-cols-2 gap-1.5">
                  {OS_ENVIRONMENTS.map((os) => (
                    <button
                      key={os.id}
                      type="button"
                      aria-pressed={rig.osEnv === os.id}
                      onClick={() => onChangeRig({ ...rig, osEnv: os.id })}
                      className={`min-h-[30px] cursor-pointer rounded-lg border px-2 text-left text-[11px] font-medium ${
                        rig.osEnv === os.id
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                      }`}
                    >
                      {os.shortLabel}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center justify-between gap-2 pt-0.5">
                <label htmlFor={elecRateId} className="text-[11px] text-[var(--color-text-muted)]">
                  Electricity rate ($/kWh)
                </label>
                <input
                  id={elecRateId}
                  type="number"
                  min={0.01}
                  max={1.0}
                  step={0.01}
                  value={rig.electricityUsdPerKwh ?? 0.16}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v) && v >= 0.01 && v <= 1.0) {
                      onChangeRig({ ...rig, electricityUsdPerKwh: Number(v.toFixed(2)) });
                    }
                  }}
                  className="h-7 w-20 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2 text-right font-mono text-xs text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                />
              </div>
            </div>
          </div>
        )}

        {/* ═══════════════════════════════════════════════════════════════ */}
        {/* CONTEXTUAL 1:1 EDITORS (editorTarget !== null)                  */}
        {/* ═══════════════════════════════════════════════════════════════ */}

        {/* 1. EDIT GPU OR ADD GPU */}
        {(editorTarget?.kind === 'gpu' || editorTarget?.kind === 'add_gpu') &&
          (() => {
            const isAddMode = editorTarget.kind === 'add_gpu';
            const slotIndex = isAddMode ? rig.gpus.length : editorTarget.slotIndex;
            const resolvedSlot = !isAddMode ? topology.slots[slotIndex] : undefined;
            const rawSlot = !isAddMode ? rig.gpus[slotIndex] : undefined;

            return (
              <div className="flex flex-col gap-3">
                {!isAddMode && resolvedSlot && rawSlot && (
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5">
                      {!resolvedSlot.isUnified && (
                        <button
                          type="button"
                          onClick={() => onSelectEditorTarget({ kind: 'cable', slotIndex })}
                          className="min-h-[28px] cursor-pointer rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
                        >
                          Bus: {resolvedSlot.hostLink.shortLabel} →
                        </button>
                      )}
                      {!resolvedSlot.isUnified && rig.gpus.length < MAX_GPU_SLOTS && (
                        <button
                          type="button"
                          onClick={() => onSelectEditorTarget({ kind: 'add_gpu' })}
                          className="min-h-[28px] cursor-pointer rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-accent-text)] hover:border-[var(--color-accent)]"
                        >
                          + Add GPU
                        </button>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => handleRemoveSlot(slotIndex)}
                      className="min-h-[28px] cursor-pointer rounded-lg border border-[var(--color-domain-6)]/45 bg-[var(--color-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-domain-6)] hover:bg-[var(--color-domain-6)]/10"
                    >
                      Remove
                    </button>
                  </div>
                )}

                {/* Connected Nodes & Cluster Link Controls for Unified AI Boxes / Macs */}
                {!isAddMode &&
                  resolvedSlot &&
                  rawSlot &&
                  resolvedSlot.isUnified &&
                  (() => {
                    const count = topology.activeGpuSlots.length;
                    const nodePlural = resolvedSlot.gpu.isAppleSilicon ? 'Macs' : 'Boxes';
                    const resolvedLinkId: ClusterInterconnectId =
                      rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
                        ? rig.clusterInterconnect
                        : (resolvedSlot.gpu.defaultInterconnect ??
                          (resolvedSlot.gpu.isAppleSilicon ? 'tb5_120g' : 'nic_200g'));
                    const defaultPct = Math.round(
                      (resolvedSlot.gpu.defaultUsableRatio ?? 0.75) * 100,
                    );
                    const maxPct = Math.round((resolvedSlot.gpu.maxUsableRatio ?? 0.88) * 100);

                    return (
                      <div className="flex flex-col gap-2.5 rounded-xl border border-[var(--color-accent)]/35 bg-[var(--color-bg)] p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="min-w-0">
                            <span className="block text-[11px] font-semibold text-[var(--color-text)]">
                              Connected {nodePlural}
                            </span>
                            <span className="font-mono text-[10px] text-[var(--color-text-muted)]">
                              {count}× {resolvedSlot.gpu.vramGB} GB ={' '}
                              {Math.round(topology.totalRawVramGB)} GB pooled (
                              {round1(topology.totalUsableVramGB)} GB usable)
                            </span>
                          </div>
                          <div className="flex items-center gap-1">
                            {[1, 2, 3, 4].map((q) => (
                              <button
                                key={`ins-u-q-${q}`}
                                type="button"
                                aria-pressed={count === q}
                                onClick={() => handleSetUnifiedNodeCount(q)}
                                className={`min-h-[26px] cursor-pointer rounded-md border px-1.5 font-mono text-[10.5px] font-semibold ${
                                  count === q
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                                }`}
                              >
                                {q}×
                              </button>
                            ))}
                            <button
                              type="button"
                              aria-label={`Decrease connected ${nodePlural}`}
                              disabled={count <= 1}
                              onClick={() => handleSetUnifiedNodeCount(count - 1)}
                              className="flex h-[26px] w-[26px] cursor-pointer items-center justify-center rounded-md border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-xs font-bold text-[var(--color-text)] disabled:opacity-40"
                            >
                              -
                            </button>
                            <button
                              type="button"
                              aria-label={`Increase connected ${nodePlural}`}
                              disabled={count >= MAX_GPU_SLOTS}
                              onClick={() => handleSetUnifiedNodeCount(count + 1)}
                              className="flex h-[26px] w-[26px] cursor-pointer items-center justify-center rounded-md border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-xs font-bold text-[var(--color-text)] disabled:opacity-40"
                            >
                              +
                            </button>
                          </div>
                        </div>

                        {count > 1 && (
                          <div className="flex flex-col gap-1.5 border-t border-[var(--color-border-subtle)] pt-2">
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono text-[10px] font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                                Cluster Link
                              </span>
                              <button
                                type="button"
                                onClick={() => onSelectEditorTarget({ kind: 'cluster_link' })}
                                className="cursor-pointer font-mono text-[10px] font-semibold text-[var(--color-accent-text)] hover:underline"
                              >
                                Compare links →
                              </button>
                            </div>
                            <div className="flex flex-wrap gap-1">
                              {UNIFIED_CLUSTER_LINKS.map((ic) => {
                                const active = resolvedLinkId === ic.id;
                                return (
                                  <button
                                    key={`ins-ic-${ic.id}`}
                                    type="button"
                                    aria-pressed={active}
                                    onClick={() => handleSetClusterInterconnect(ic.id)}
                                    className={`min-h-[24px] cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                                      active
                                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                        : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                                    }`}
                                  >
                                    {ic.shortLabel}
                                  </button>
                                );
                              })}
                            </div>
                          </div>
                        )}

                        <div className="flex items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-2">
                          <span className="text-[11px] text-[var(--color-text-muted)]">
                            Usable GPU Pool (
                            {rig.unifiedOverride ? `${maxPct}% tuned` : `${defaultPct}% default`})
                          </span>
                          <button
                            type="button"
                            aria-pressed={Boolean(rig.unifiedOverride)}
                            onClick={() =>
                              onChangeRig({ ...rig, unifiedOverride: !rig.unifiedOverride })
                            }
                            className={`min-h-[26px] cursor-pointer rounded-full border px-2.5 py-0.5 font-mono text-[10.5px] font-semibold ${
                              rig.unifiedOverride
                                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                                : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                            }`}
                          >
                            {rig.unifiedOverride ? `Max (${maxPct}%)` : `Default (${defaultPct}%)`}
                          </button>
                        </div>
                      </div>
                    );
                  })()}

                {/* VRAM Variant + Custom VRAM Override (Cleanly tucked inside GPU Editor!) */}
                {!isAddMode &&
                  resolvedSlot &&
                  rawSlot &&
                  !resolvedSlot.isUnified &&
                  (() => {
                    const siblings = gpuSiblingsByBaseKey.get(getGpuBaseKey(resolvedSlot.gpu)) ?? [
                      resolvedSlot.gpu,
                    ];
                    const extraAlts = EXTRA_VRAM_VARIANTS[resolvedSlot.gpu.id] ?? [];
                    return (
                      <div className="flex flex-col gap-2">
                        <div className="flex flex-col gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                          <div className="flex items-center justify-between gap-2">
                            <label
                              htmlFor={gpuCustomVramId}
                              className="text-[11px] font-semibold text-[var(--color-text)]"
                            >
                              VRAM &amp; Custom Override
                            </label>
                            {rawSlot.customVramGB !== undefined && (
                              <button
                                type="button"
                                onClick={() => handleUpdateSlotCustomVram(slotIndex, undefined)}
                                className="cursor-pointer font-mono text-[10px] text-[var(--color-accent-text)] underline"
                              >
                                Reset ({resolvedSlot.gpu.vramGB} GB)
                              </button>
                            )}
                          </div>
                          <div className="flex flex-wrap items-center gap-1.5">
                            {extraAlts.map((altGb) => (
                              <button
                                key={`alt-${altGb}`}
                                type="button"
                                aria-pressed={rawSlot.customVramGB === altGb}
                                onClick={() => handleUpdateSlotCustomVram(slotIndex, altGb)}
                                className={`min-h-[26px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-semibold ${
                                  rawSlot.customVramGB === altGb
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                                }`}
                              >
                                {altGb} GB
                              </button>
                            ))}
                            {siblings.map((sib) => (
                              <button
                                key={sib.id}
                                type="button"
                                aria-pressed={
                                  rawSlot.gpuId === sib.id && rawSlot.customVramGB === undefined
                                }
                                onClick={() => handleSelectGpuForSlot(slotIndex, sib)}
                                className={`min-h-[26px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-semibold ${
                                  rawSlot.gpuId === sib.id && rawSlot.customVramGB === undefined
                                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                    : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                                }`}
                              >
                                {sib.vramGB} GB
                              </button>
                            ))}
                            <div className="ml-auto flex items-center gap-1">
                              <input
                                id={gpuCustomVramId}
                                type="number"
                                min={4}
                                max={512}
                                step={1}
                                value={customVramDraft}
                                placeholder={`${resolvedSlot.gpu.vramGB}`}
                                aria-label="Custom GPU VRAM in GB"
                                onChange={(e) => {
                                  const raw = e.target.value;
                                  setCustomVramDraft(raw);
                                  const trimmed = raw.trim();
                                  if (!trimmed) {
                                    handleUpdateSlotCustomVram(slotIndex, undefined);
                                    return;
                                  }
                                  const num = Math.round(Number(trimmed));
                                  if (Number.isFinite(num) && num >= 4 && num <= 512) {
                                    handleUpdateSlotCustomVram(slotIndex, num);
                                  }
                                }}
                                className="h-7 w-16 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2 font-mono text-[11px] text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                              />
                              <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                                GB
                              </span>
                            </div>
                          </div>
                        </div>

                        <div className="flex items-center justify-between gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
                          <span className="text-[11px] text-[var(--color-text-muted)]">
                            Display Primary (-{round1(resolvedSlot.osReserveGB)} GB OS)
                          </span>
                          <button
                            type="button"
                            aria-pressed={resolvedSlot.isDisplayPrimary}
                            onClick={() => handleToggleDisplayPrimary(slotIndex)}
                            className={`min-h-[26px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                              resolvedSlot.isDisplayPrimary
                                ? 'border-[var(--color-domain-5)] bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                                : 'border-[var(--color-border)] text-[var(--color-text-subtle)]'
                            }`}
                          >
                            {resolvedSlot.isDisplayPrimary ? 'Primary' : 'Secondary'}
                          </button>
                        </div>
                      </div>
                    );
                  })()}

                {/* Search & List GPUs */}
                <div className="relative flex items-center">
                  <label htmlFor={gpuSearchId} className="sr-only">
                    Search graphics cards
                  </label>
                  <span className="pointer-events-none absolute left-3 flex items-center">
                    <InspectorSearchIcon />
                  </span>
                  <input
                    id={gpuSearchId}
                    type="text"
                    value={gpuQuery}
                    onChange={(e) => setGpuQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && filteredGpus.length > 0) {
                        e.preventDefault();
                        if (isAddMode) handleAppendGpu(filteredGpus[0]);
                        else handleSelectGpuForSlot(slotIndex, filteredGpus[0]);
                      }
                    }}
                    placeholder={`Search ${GPU_PRESETS.length} GPUs: RTX 5090, 4090, 3060, M4 Max, H200...`}
                    className="min-h-[36px] w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] pl-8 pr-8 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
                  />
                  {gpuQuery && (
                    <button
                      type="button"
                      aria-label="Clear GPU search"
                      onClick={() => setGpuQuery('')}
                      className="absolute right-2 flex h-5 w-5 cursor-pointer items-center justify-center rounded-full bg-[var(--color-bg-elevated)] text-xs text-[var(--color-text-muted)]"
                    >
                      ×
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap gap-1">
                  {GPU_CATEGORY_TABS.filter(
                    (c) => !isAddMode || (c !== 'Unified Memory' && c !== 'CPU / System RAM'),
                  ).map((cat) => {
                    const active = !gpuQuery.trim() && gpuCat === cat;
                    return (
                      <button
                        key={cat}
                        type="button"
                        aria-pressed={active}
                        onClick={() => {
                          setGpuQuery('');
                          setGpuCat(cat);
                        }}
                        className={`min-h-[24px] cursor-pointer rounded-md border px-2 py-0.5 text-[10.5px] font-medium ${
                          active
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                        }`}
                      >
                        {shortGpuCategory(cat)}
                      </button>
                    );
                  })}
                </div>

                <div className="flex flex-col gap-1.5">
                  {filteredGpus.map((gpu) => {
                    const isSelected = !isAddMode && Boolean(rawSlot && gpu.id === rawSlot.gpuId);
                    return (
                      <button
                        key={gpu.id}
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() => {
                          if (isAddMode) handleAppendGpu(gpu);
                          else handleSelectGpuForSlot(slotIndex, gpu);
                        }}
                        className={`flex min-h-[42px] cursor-pointer items-center justify-between gap-2 rounded-xl border px-3 py-1.5 text-left transition-colors ${
                          isSelected
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                            : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
                        }`}
                      >
                        <div className="min-w-0">
                          <span className="block truncate text-xs font-semibold text-[var(--color-text)]">
                            {gpu.shortName}
                          </span>
                          <span className="block truncate font-mono text-[10px] text-[var(--color-text-subtle)]">
                            {gpu.bandwidthGBs.toLocaleString()} GB/s · {gpu.category}
                          </span>
                        </div>
                        <span className="shrink-0 font-mono text-xs font-semibold text-[var(--color-accent-text)]">
                          {isAddMode ? `+ ${gpu.vramGB}G` : `${gpu.vramGB} GB`}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            );
          })()}

        {/* 2. EDIT BUS / LINK SPEED OR CLUSTER INTERCONNECT */}
        {editorTarget?.kind === 'cable' && renderCableEditor(editorTarget.slotIndex)}
        {editorTarget?.kind === 'cluster_link' && renderClusterLinkEditor()}

        {/* 3. EDIT CPU & OS */}
        {editorTarget?.kind === 'cpu' && (
          <div className="flex flex-col gap-3.5">
            <div>
              <p className="mb-1.5 text-[11px] font-semibold text-[var(--color-text)]">
                Operating System
              </p>
              <div className="grid grid-cols-2 gap-1.5">
                {OS_ENVIRONMENTS.map((os) => {
                  const selected = rig.osEnv === os.id;
                  return (
                    <button
                      key={os.id}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => onChangeRig({ ...rig, osEnv: os.id })}
                      className={`min-h-[34px] cursor-pointer rounded-xl border px-2.5 py-1 text-left text-xs font-medium ${
                        selected
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                      }`}
                    >
                      {os.shortLabel}
                    </button>
                  );
                })}
              </div>
            </div>

            {topology.isUnifiedRig && rig.osEnv === 'macos_metal' && (
              <div className="flex items-center justify-between gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
                <span className="text-[11px] text-[var(--color-text-muted)]">
                  macOS wired memory limit (sysctl)
                </span>
                <button
                  type="button"
                  aria-pressed={Boolean(rig.unifiedOverride)}
                  onClick={() => onChangeRig({ ...rig, unifiedOverride: !rig.unifiedOverride })}
                  className={`min-h-[26px] cursor-pointer rounded-lg border px-2.5 font-mono text-[11px] font-semibold ${
                    rig.unifiedOverride
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {rig.unifiedOverride ? '88% Unlocked' : '75% Default'}
                </button>
              </div>
            )}

            <div className="flex flex-col gap-1.5">
              <label
                htmlFor={cpuSearchId}
                className="text-[11px] font-semibold text-[var(--color-text)]"
              >
                Chip-Alias Search
              </label>
              <div className="flex gap-1.5">
                <div className="relative flex min-w-0 flex-1 items-center">
                  <span className="pointer-events-none absolute left-3 flex items-center">
                    <InspectorSearchIcon />
                  </span>
                  <input
                    id={cpuSearchId}
                    type="text"
                    value={cpuChipInput}
                    onChange={(e) => setCpuChipInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && cpuChipInput.trim()) {
                        e.preventDefault();
                        const exact = matchCpuFamilyFromQuery(cpuChipInput);
                        if (exact) handleCpuChipSearchApply(cpuChipInput);
                        else if (filteredCpuFamilies.length > 0) {
                          handleSelectCpuFamily(filteredCpuFamilies[0].id);
                        }
                      }
                    }}
                    placeholder="7950X, i7-13700K, i7-4790K, EPYC 9654..."
                    className="min-h-[36px] w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] pl-8 pr-7 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => handleCpuChipSearchApply(cpuChipInput)}
                  className="min-h-[36px] shrink-0 cursor-pointer rounded-xl bg-[var(--color-accent)] px-3 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
                >
                  Match
                </button>
              </div>
              <div className="flex flex-wrap gap-1">
                {['7950X', 'i7-13700K', 'i7-4790K', 'EPYC 9654'].map((chip) => (
                  <button
                    key={chip}
                    type="button"
                    onClick={() => {
                      setCpuChipInput(chip);
                      handleCpuChipSearchApply(chip);
                    }}
                    className="cursor-pointer rounded-md border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2 py-0.5 font-mono text-[10px] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]"
                  >
                    {chip}
                  </button>
                ))}
              </div>
              {(matchedCpuChipLabel || cpuMatchNote) && (
                <div className="flex items-center justify-between gap-2 rounded-lg border border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] px-2.5 py-1.5 text-[11px]">
                  <span className="truncate">{matchedCpuChipLabel ?? cpuMatchNote}</span>
                  {matchedCpuChipLabel && (
                    <button
                      type="button"
                      onClick={() => {
                        onChangeMatchedCpuChipLabel(null);
                        setCpuMatchNote(null);
                        setCpuChipInput('');
                      }}
                      className="cursor-pointer font-mono text-[10px] underline"
                    >
                      Clear
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className="flex flex-col gap-1.5">
              <span className="text-[11px] font-semibold text-[var(--color-text)]">
                Processor Family
              </span>
              {filteredCpuFamilies.map((fam) => {
                const selected = rig.cpuFamilyId === fam.id;
                return (
                  <button
                    key={fam.id}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => handleSelectCpuFamily(fam.id)}
                    className={`flex min-h-[40px] cursor-pointer items-center justify-between gap-2 rounded-xl border px-3 py-1.5 text-left ${
                      selected
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
                    }`}
                  >
                    <span className="truncate text-xs font-semibold text-[var(--color-text)]">
                      {fam.shortLabel}
                    </span>
                    <span className="shrink-0 font-mono text-[10px] text-[var(--color-text-subtle)]">
                      {fam.defaultRamGen.toUpperCase()} · {fam.defaultEffectiveRamBwGBs} GB/s
                    </span>
                  </button>
                );
              })}
            </div>

            {/* Sockets, NUMA & Host PCIe Overrides */}
            <div className="flex flex-col gap-2.5 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
              <span className="text-[11px] font-semibold text-[var(--color-text)]">
                Platform Overrides (NUMA &amp; Host PCIe)
              </span>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-[var(--color-text-muted)]">CPU Sockets</span>
                <div className="flex gap-1">
                  {SOCKET_OPTIONS.map((sk) => (
                    <button
                      key={sk}
                      type="button"
                      aria-pressed={topology.sockets === sk}
                      onClick={() =>
                        updateCpuOverrides({
                          sockets: sk,
                          numaMode:
                            sk === 1 ? 'single' : (rig.cpuOverrides?.numaMode ?? 'numa_aware'),
                        })
                      }
                      className={`min-h-[26px] cursor-pointer rounded-md border px-2.5 font-mono text-[11px] font-semibold ${
                        topology.sockets === sk
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                      }`}
                    >
                      {sk}x
                    </button>
                  ))}
                </div>
              </div>

              {topology.sockets >= 2 && (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] text-[var(--color-text-muted)]">NUMA Mode</span>
                  <div className="flex gap-1">
                    {(
                      [
                        { id: 'numa_aware', label: 'Aware' },
                        { id: 'numa_unaware', label: 'Unaware' },
                      ] as const
                    ).map((mode) => (
                      <button
                        key={mode.id}
                        type="button"
                        aria-pressed={topology.numaMode === mode.id}
                        onClick={() => updateCpuOverrides({ numaMode: mode.id })}
                        className={`min-h-[26px] cursor-pointer rounded-md border px-2.5 text-[11px] font-medium ${
                          topology.numaMode === mode.id
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                        }`}
                      >
                        {mode.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-[var(--color-text-muted)]">Motherboard PCIe</span>
                <div className="flex gap-1">
                  {PCIE_GEN_OPTIONS.map((gen) => (
                    <button
                      key={gen}
                      type="button"
                      aria-pressed={topology.hostPcieGen === gen}
                      onClick={() => updateCpuOverrides({ hostPcieGen: gen })}
                      className={`min-h-[26px] cursor-pointer rounded-md border px-2 font-mono text-[11px] font-semibold ${
                        topology.hostPcieGen === gen
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                      }`}
                    >
                      Gen {gen}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* 4. EDIT RAM & STORAGE */}
        {(editorTarget?.kind === 'ram' || editorTarget?.kind === 'storage') && (
          <div className="flex flex-col gap-4">
            {editorTarget.kind === 'storage' ? (
              <>
                {renderStorageSection()}
                <div className="border-t border-[var(--color-border-subtle)] pt-3">
                  {renderRamSection()}
                </div>
              </>
            ) : (
              <>
                {renderRamSection()}
                <div className="border-t border-[var(--color-border-subtle)] pt-3">
                  {renderStorageSection()}
                </div>
              </>
            )}
          </div>
        )}

        {/* 5. REPLACE MODEL */}
        {editorTarget?.kind === 'model' && (
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold text-[var(--color-text)]">
                Select AI Model ({MODEL_PRESETS.length}+)
              </span>
              <button
                type="button"
                aria-expanded={showHfImport}
                onClick={() => setShowHfImport((v) => !v)}
                className="min-h-[26px] cursor-pointer rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 text-[10.5px] font-semibold text-[var(--color-accent-text)] hover:border-[var(--color-accent)]"
              >
                {showHfImport ? 'Close HF' : '+ HF Repo'}
              </button>
            </div>

            {showHfImport && (
              <div className="flex flex-col gap-2 rounded-xl border border-[var(--color-accent)]/40 bg-[var(--color-bg)] p-2.5">
                <label htmlFor={hfRepoInputId} className="sr-only">
                  Hugging Face repo ID or GGUF URL
                </label>
                <div className="flex gap-1.5">
                  <input
                    id={hfRepoInputId}
                    type="text"
                    value={hfRepoInput}
                    disabled={hfLoading}
                    onChange={(e) => {
                      setHfEstimate(undefined);
                      setHfChoices([]);
                      setHfError('');
                      setHfRepoInput(e.target.value);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !hfLoading) {
                        e.preventDefault();
                        void handleHfFetch();
                      }
                    }}
                    placeholder="org/model or GGUF URL"
                    className="min-h-[32px] flex-1 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-2.5 font-mono text-[11px] text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                  />
                  <button
                    type="button"
                    disabled={hfLoading}
                    onClick={() => void handleHfFetch()}
                    className="min-h-[32px] cursor-pointer rounded-lg bg-[var(--color-accent)] px-3 text-xs font-semibold text-white disabled:opacity-50"
                  >
                    {hfLoading ? '...' : 'Fetch'}
                  </button>
                </div>
                <div className="flex flex-wrap gap-1">
                  {HF_EXAMPLE_REPOS.map((repo) => (
                    <button
                      key={repo}
                      type="button"
                      disabled={hfLoading}
                      onClick={() => {
                        setHfRepoInput(repo);
                        void handleHfFetch(repo);
                      }}
                      className="cursor-pointer rounded-md border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-1.5 py-0.5 font-mono text-[9.5px] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]"
                    >
                      {repo}
                    </button>
                  ))}
                </div>
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setShowPasteBox((v) => !v)}
                    className="cursor-pointer text-[10.5px] text-[var(--color-text-subtle)] underline"
                  >
                    {showPasteBox ? 'Hide JSON paste' : 'Or paste config.json'}
                  </button>
                  {hfError && (
                    <span role="alert" className="text-[10.5px] text-[var(--color-domain-6)]">
                      {hfError}
                    </span>
                  )}
                </div>
                {hfChoices.length > 0 && (
                  <select
                    aria-label="Choose a GGUF file"
                    className="my-1 w-full min-w-0 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] p-2 text-xs"
                    value=""
                    disabled={hfLoading}
                    onChange={(e) => {
                      setHfRepoInput(e.target.value);
                      void handleHfFetch(e.target.value);
                    }}
                  >
                    <option value="" disabled>
                      Choose a GGUF file
                    </option>
                    {hfChoices.map((file) => (
                      <option key={file.url} value={file.url}>
                        {file.filename} ({(file.fileSize / 2 ** 30).toFixed(2)} GiB)
                      </option>
                    ))}
                  </select>
                )}
                {hfEstimate && (
                  <div role="status" className="text-xs leading-relaxed text-[var(--color-text)]">
                    {hfEstimate.estimateNotice}{' '}
                    <button
                      type="button"
                      onClick={() => applyHfModel(hfEstimate)}
                      className="min-h-[32px] cursor-pointer font-semibold text-[var(--color-accent-text)] underline"
                    >
                      Use estimate for {hfEstimate.spec.name}
                    </button>
                  </div>
                )}
                {showPasteBox && (
                  <div className="flex flex-col gap-1.5">
                    <textarea
                      rows={3}
                      id={pasteJsonId}
                      disabled={hfLoading}
                      value={pasteJson}
                      onChange={(e) => setPasteJson(e.target.value)}
                      placeholder='{"num_hidden_layers": 64, ...}'
                      className="w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-2 font-mono text-[10.5px] text-[var(--color-text)] focus:outline-none"
                    />
                    <button
                      type="button"
                      disabled={hfLoading}
                      onClick={() => void handleHfPaste()}
                      className="min-h-[28px] self-start cursor-pointer rounded-lg bg-[var(--color-accent)] px-3 text-[11px] font-semibold text-white"
                    >
                      Parse &amp; Load
                    </button>
                  </div>
                )}
              </div>
            )}

            <div className="relative flex items-center">
              <label htmlFor={modelSearchId} className="sr-only">
                Search AI models
              </label>
              <span className="pointer-events-none absolute left-3 flex items-center">
                <InspectorSearchIcon />
              </span>
              <input
                id={modelSearchId}
                type="text"
                value={modelQuery}
                onChange={(e) => setModelQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && filteredModels.length > 0) {
                    e.preventDefault();
                    onSelectModelId(filteredModels[0].id);
                  }
                }}
                placeholder="Search Qwen4, QFN, DeepSeek, Llama, Gemma 4..."
                className="min-h-[36px] w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] pl-8 pr-8 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
              />
              {modelQuery && (
                <button
                  type="button"
                  aria-label="Clear model search"
                  onClick={() => setModelQuery('')}
                  className="absolute right-2 flex h-5 w-5 cursor-pointer items-center justify-center rounded-full bg-[var(--color-bg-elevated)] text-xs text-[var(--color-text-muted)]"
                >
                  ×
                </button>
              )}
            </div>

            <div className="flex flex-wrap gap-1">
              {dedupedModelFamilies.map((fam) => {
                const active = !modelQuery.trim() && modelFamily === fam;
                return (
                  <button
                    key={fam}
                    type="button"
                    aria-pressed={active}
                    onClick={() => {
                      setModelQuery('');
                      setModelFamily(fam);
                    }}
                    className={`min-h-[24px] cursor-pointer rounded-md border px-2 py-0.5 text-[10.5px] font-medium ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                    }`}
                  >
                    {shortModelFamily(fam)}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-col gap-1.5">
              {filteredModels.slice(0, 40).map((m) => {
                const active = m.id === modelId;
                return (
                  <button
                    key={m.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => onSelectModelId(m.id)}
                    className={`flex min-h-[44px] cursor-pointer items-center justify-between gap-2 rounded-xl border px-3 py-1.5 text-left transition-colors ${
                      active
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-accent)]/70'
                    }`}
                  >
                    <div className="min-w-0">
                      <span className="block truncate text-xs font-semibold text-[var(--color-text)]">
                        {m.shortName}
                      </span>
                      <span className="block truncate font-mono text-[10px] text-[var(--color-text-subtle)]">
                        {m.isMoE
                          ? `${m.totalParamsB}B-A${m.activeParamsB}B MoE`
                          : `${m.totalParamsB}B Dense`}{' '}
                        · {formatContextLabel(m.maxContext)}
                      </span>
                    </div>
                    {active && (
                      <span className="shrink-0 rounded-full bg-[var(--color-accent)] px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase text-white">
                        Active
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}

export default ComponentInspector;
