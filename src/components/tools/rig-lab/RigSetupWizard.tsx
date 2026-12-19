// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  CLUSTER_INTERCONNECTS,
  CPU_FAMILIES,
  GPU_PRESETS,
  MODEL_PRESETS,
  formatContextLabel,
  getCpuFamily,
  getGpuPreset,
  matchCpuFamilyFromQuery,
  type ClusterInterconnectId,
  type CpuFamilyId,
  type CustomModelSpec,
  type GpuPreset,
  type HostLinkId,
  type LabStorageTierId,
  type ModelPreset,
  type ModelUseCase,
  type OsEnvId,
  type RamGenId,
} from '@lib/utils/llmVramEngine';
import {
  resolveRigTopology,
  type RigCpuOverrides,
  type RigGpuSlot,
  type RigSpec,
} from '@lib/utils/rigPhysicsEngine';
import type { HfParseResult } from '@lib/utils/hfConfigParser';
import type { SnappedPartsState } from './RigWorkbenchCanvas';

export type SetupStep = 1 | 2 | 3 | 4;

export interface RigSetupWizardProps {
  readonly step: SetupStep;
  readonly onStepChange: (step: SetupStep) => void;
  readonly rig: RigSpec;
  readonly onChangeRig: (next: RigSpec) => void;
  readonly snapped: SnappedPartsState;
  readonly onChangeSnapped: (next: SnappedPartsState) => void;
  readonly matchedCpuChipLabel: string | null;
  readonly onChangeMatchedCpuChipLabel: (label: string | null) => void;
  readonly modelId: string;
  readonly onSelectModelId: (modelId: string) => void;
  readonly onImportCustomModel: (spec: CustomModelSpec, recommendedCtx?: number) => void;
  readonly onComplete: () => void;
  readonly onQuickExample: () => void;
}

type SystemCategory = 'pick' | 'mac' | 'aibox' | 'windows' | 'linux';

interface GpuSlotGroup {
  readonly key: string;
  readonly gpuId: string;
  readonly preset: GpuPreset;
  readonly effectiveVramGB: number;
  readonly customVramGB?: number;
  readonly slotIndices: readonly number[];
}

const MAX_GPU_SLOTS = 8;
const UNIFIED_CLUSTER_LINKS = CLUSTER_INTERCONNECTS.filter((c) => c.id !== 'nvlink');

const WIZARD_STYLES = `
@keyframes wiz-slide-next {
  0% { opacity: 0; transform: translateX(12px); }
  100% { opacity: 1; transform: translateX(0); }
}
@keyframes wiz-slide-prev {
  0% { opacity: 0; transform: translateX(-12px); }
  100% { opacity: 1; transform: translateX(0); }
}
@keyframes wiz-pop-in {
  0% { opacity: 0; transform: translateY(5px) scale(0.985); }
  100% { opacity: 1; transform: translateY(0) scale(1); }
}
@media (prefers-reduced-motion: no-preference) {
  .wiz-panel-next {
    animation: wiz-slide-next 210ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  .wiz-panel-prev {
    animation: wiz-slide-prev 210ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
  .wiz-pop {
    animation: wiz-pop-in 180ms cubic-bezier(0.22, 1, 0.36, 1) both;
  }
}
`;

const APPLE_CHIP_ORDER: readonly string[] = [
  'M4',
  'M4 Pro',
  'M4 Max',
  'M5',
  'M5 Pro',
  'M5 Max',
  'M3 Ultra',
  'M5 Ultra',
  'Mac mini M4',
  'Mac mini M4 Pro',
  'M3 Max',
  'M3 Pro',
  'M2 Ultra',
  'M2 Max',
  'M1 Ultra',
  'M1 Max',
  'M1 Pro',
];

const AI_BOX_PRESET_IDS: readonly string[] = [
  'dgx-spark-128',
  'strix-halo-128',
  'strix-halo-64',
  'gorgon-halo-495-192',
  'jetson-agx-thor-128',
  'jetson-agx-orin-64',
  'jetson-orin-nano-super-8',
];

const POPULAR_GPU_IDS: readonly string[] = [
  'rtx-5090-32',
  'rtx-4090-24',
  'rtx-5060-ti-16',
  'rtx-4060-ti-16',
  'rtx-4060-8',
  'rtx-3060-12',
  'rx-7900-xtx-24',
  'rtx-3090-24',
  'arc-b580-12',
];

// Flagship 2026 models surfaced directly in Popular grid
const POPULAR_MODEL_IDS: readonly string[] = [
  'qwen-4-35b-a3b',
  'qwen-3.8-flash-next',
  'deepseek-r1-671b',
  'deepseek-v4.1-flash',
  'llama-3.3-70b',
  'qwen-3-32b',
  'gemma-4-e4b',
  'llama-3.1-8b',
];

const WINDOWS_CPU_FAMILY_IDS: readonly CpuFamilyId[] = [
  'ryzen_7000_9000',
  'intel_core_12_14_ultra',
  'ryzen_3000_5000',
  'older_pc',
  'mini_pc_low_power',
  'modern_standard',
];

const LINUX_CPU_FAMILY_IDS: readonly CpuFamilyId[] = [
  'ryzen_7000_9000',
  'intel_core_12_14_ultra',
  'amd_epyc_server',
  'intel_xeon_server',
  'workstation_hedt',
  'ryzen_3000_5000',
  'older_pc',
  'modern_standard',
];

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
  mini_pc_low_power: 'intel n95 n100 n150 n200 n305 mini pc ultrabook budget low power celeron pentium',
  workstation_hedt:
    'amd threadripper intel xeon w workstation hedt 7960x 7970x 7980x 7995wx 9980x ddr5',
  amd_epyc_server: 'amd epyc server milan genoa turin rome 7763 9654 9754 9655 dual socket ddr5 ddr4',
  intel_xeon_server:
    'intel xeon server sapphire emerald granite rapids platinum gold amx dual socket ddr5',
};

// Extra common retail VRAM variants for cards that have a single catalog entry
const EXTRA_VRAM_VARIANTS: Readonly<Record<string, readonly number[]>> = {
  'rtx-4060-ti-16': [8],
  'rtx-3060-12': [8],
};

const RAM_PILL_OPTIONS: readonly number[] = [16, 32, 64, 128, 256, 512];

const RAM_GEN_OPTIONS: readonly { readonly id: RamGenId; readonly label: string }[] = [
  { id: 'ddr5', label: 'DDR5' },
  { id: 'ddr4', label: 'DDR4' },
  { id: 'ddr3', label: 'DDR3' },
  { id: 'lpddr5x', label: 'LPDDR5X' },
  { id: 'mrdimm', label: 'MRDIMM' },
];

const CHANNEL_OPTIONS: readonly number[] = [1, 2, 4, 8, 12];

const STORAGE_PICK_OPTIONS: readonly {
  readonly id: LabStorageTierId;
  readonly title: string;
  readonly sub: string;
  readonly slow?: boolean;
}[] = [
  { id: 'nvme5', title: 'NVMe Gen5', sub: '10+ GB/s M.2' },
  { id: 'nvme4', title: 'NVMe Gen4', sub: '3.2 GB/s M.2' },
  { id: 'nvme3', title: 'NVMe Gen3', sub: '1.8 GB/s M.2' },
  { id: 'sata', title: 'SATA SSD', sub: '0.35 GB/s (slow)', slow: true },
];

const FULL_STEP_META: readonly { readonly id: SetupStep; readonly label: string }[] = [
  { id: 1, label: 'CPU' },
  { id: 2, label: 'GPU' },
  { id: 3, label: 'RAM & SSD' },
  { id: 4, label: 'Model' },
];

function compactNorm(str: string): string {
  return str.toLowerCase().replace(/[^a-z0-9]+/g, '');
}

function splitSearchTokens(raw: string): string[] {
  const base = raw.trim().toLowerCase().split(/[\s/_,-]+/).filter(Boolean);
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

function cleanShortChip(name: string): string {
  return name.replace(/\s*\(\d+\s*GB\)\s*$/i, '').trim();
}

function getGpuBaseKey(gpu: GpuPreset): string {
  return compactNorm(cleanShortChip(gpu.shortName));
}

function defaultDiscreteLink(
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

function resolveCpuFamilyLabel(id: CpuFamilyId): string {
  switch (id) {
    case 'modern_standard':
      return 'Standard Modern PC';
    case 'ryzen_7000_9000':
      return 'AMD Ryzen 7000 / 9000';
    case 'ryzen_3000_5000':
      return 'AMD Ryzen 3000 / 5000';
    case 'intel_core_12_14_ultra':
      return 'Intel Core 12-14 / Ultra';
    case 'older_pc':
      return 'Older PC (Pre-2020)';
    case 'mini_pc_low_power':
      return 'Mini PC (N100 / N150)';
    case 'workstation_hedt':
      return 'Threadripper / Xeon W';
    case 'amd_epyc_server':
      return 'AMD EPYC Server';
    case 'intel_xeon_server':
      return 'Intel Xeon Server';
    default:
      return getCpuFamily(id).shortLabel;
  }
}

function shortUseCaseLabel(uc: ModelUseCase): string {
  switch (uc) {
    case 'coding':
      return 'Coding';
    case 'reasoning':
      return 'Reasoning';
    case 'vision':
      return 'Vision';
    case 'agentic':
      return 'Agentic';
    case 'edge':
      return 'Edge';
    case 'math':
      return 'Math';
    case 'multilingual':
      return 'Multilingual';
    case 'general':
    default:
      return 'General';
  }
}

function SearchIcon() {
  return (
    <svg
      width="14"
      height="14"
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

export function RigSetupWizard({
  step,
  onStepChange,
  rig,
  onChangeRig,
  snapped,
  onChangeSnapped,
  matchedCpuChipLabel,
  onChangeMatchedCpuChipLabel,
  modelId,
  onSelectModelId,
  onImportCustomModel,
  onComplete,
  onQuickExample,
}: RigSetupWizardProps) {
  const macSearchId = useId();
  const cpuSearchId = useId();
  const gpuSearchId = useId();
  const modelSearchId = useId();
  const hfRepoId = useId();
  const gpuSearchInputRef = useRef<HTMLInputElement | null>(null);

  const [systemCategory, setSystemCategory] = useState<SystemCategory>('pick');
  const [selectedAppleChip, setSelectedAppleChip] = useState<string>('M4 Max');
  const [macQuery, setMacQuery] = useState('');
  const [cpuQuery, setCpuQuery] = useState('');
  const [gpuQuery, setGpuQuery] = useState('');
  const [addingExtraGpu, setAddingExtraGpu] = useState(false);
  const [showRamAdvanced, setShowRamAdvanced] = useState(false);

  const [modelQuery, setModelQuery] = useState('');
  const [showHfImport, setShowHfImport] = useState(false);
  const [hfInput, setHfInput] = useState('');
  const [showPasteJson, setShowPasteJson] = useState(false);
  const [pasteJson, setPasteJson] = useState('');
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState('');
  const [hfEstimate, setHfEstimate] = useState<HfParseResult>();

  // Track transition direction cleanly for smooth slide+fade animations
  const prevNavRef = useRef<{ step: SetupStep; cat: SystemCategory }>({
    step,
    cat: systemCategory,
  });
  const [slideDir, setSlideDir] = useState<'next' | 'prev'>('next');

  useEffect(() => {
    const prev = prevNavRef.current;
    if (prev.step !== step) {
      setSlideDir(step >= prev.step ? 'next' : 'prev');
    } else if (prev.cat !== systemCategory) {
      setSlideDir(systemCategory === 'pick' ? 'prev' : 'next');
    }
    prevNavRef.current = { step, cat: systemCategory };
  }, [step, systemCategory]);

  const liveTopology = useMemo(() => resolveRigTopology(rig), [rig]);

  const isUnifiedRig =
    rig.gpus.length >= 1 &&
    rig.gpus.every((g) => Boolean(getGpuPreset(g.gpuId).isUnified));
  const isUnifiedFlow =
    systemCategory === 'mac' || systemCategory === 'aibox' || isUnifiedRig;
  const activeUnifiedPreset: GpuPreset | null =
    isUnifiedRig && snapped.gpus ? getGpuPreset(rig.gpus[0].gpuId) : null;
  const unifiedNodeCount = isUnifiedRig ? rig.gpus.length : 1;
  const resolvedUnifiedLinkId: ClusterInterconnectId =
    rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
      ? rig.clusterInterconnect
      : (activeUnifiedPreset?.defaultInterconnect ??
        (activeUnifiedPreset?.isAppleSilicon ? 'tb5_120g' : 'nic_200g'));

  const applePresets = useMemo(
    () => GPU_PRESETS.filter((g) => Boolean(g.isAppleSilicon)),
    [],
  );

  const aiBoxPresets = useMemo(
    () =>
      AI_BOX_PRESET_IDS.map((id) => GPU_PRESETS.find((g) => g.id === id)).filter(
        (g): g is GpuPreset => Boolean(g),
      ),
    [],
  );

  // Group Apple Silicon chips by base chip name so users pick chip -> Unified Memory size
  const appleChipGroups = useMemo(() => {
    const map = new Map<string, GpuPreset[]>();
    for (const preset of applePresets) {
      const chipName = cleanShortChip(preset.shortName);
      const list = map.get(chipName) ?? [];
      list.push(preset);
      map.set(chipName, list);
    }
    for (const list of map.values()) {
      list.sort((a, b) => a.vramGB - b.vramGB);
    }
    const entries = Array.from(map.entries());
    entries.sort((a, b) => {
      const ia = APPLE_CHIP_ORDER.indexOf(a[0]);
      const ib = APPLE_CHIP_ORDER.indexOf(b[0]);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a[0].localeCompare(b[0]);
    });
    return entries;
  }, [applePresets]);

  const activeAppleChipOptions = useMemo(() => {
    const found = appleChipGroups.find(([name]) => name === selectedAppleChip);
    return found ? found[1] : (appleChipGroups[0]?.[1] ?? []);
  }, [appleChipGroups, selectedAppleChip]);

  const searchedApplePresets = useMemo(() => {
    if (!macQuery.trim()) return [];
    return applePresets.filter((g) => {
      const hay = `${g.name} ${g.shortName} ${g.id} ${g.vramGB}gb ${g.vramGB} gb unified ${g.bandwidthGBs}gb/s`;
      return matchesSearchQuery(macQuery, hay);
    });
  }, [applePresets, macQuery]);

  // CPU exact match + live-filtered CPU families
  const liveCpuMatch = useMemo(() => {
    const trimmed = cpuQuery.trim();
    if (trimmed.length < 2) return null;
    return matchCpuFamilyFromQuery(trimmed);
  }, [cpuQuery]);

  const visibleCpuFamilyIds = useMemo(() => {
    const baseList =
      systemCategory === 'linux' ? LINUX_CPU_FAMILY_IDS : WINDOWS_CPU_FAMILY_IDS;
    const trimmed = cpuQuery.trim();
    if (!trimmed) return baseList;
    const matched = CPU_FAMILIES.filter((fam) => {
      const hay = `${fam.label} ${fam.shortLabel} ${fam.description} ${fam.defaultRamGen} ${fam.aliases.join(' ')} ${CPU_EXTRA_KEYWORDS[fam.id]}`;
      return matchesSearchQuery(trimmed, hay);
    }).map((f) => f.id);
    if (liveCpuMatch && !matched.includes(liveCpuMatch.family.id)) {
      return [liveCpuMatch.family.id, ...matched];
    }
    return matched;
  }, [cpuQuery, systemCategory, liveCpuMatch]);

  // Discrete GPUs + sibling VRAM lookup map
  const discreteGpus = useMemo(
    () => GPU_PRESETS.filter((g) => !g.isCpuOnly && !g.isAppleSilicon && !g.isUnified),
    [],
  );

  const gpuSiblingsByBaseKey = useMemo(() => {
    const map = new Map<string, GpuPreset[]>();
    for (const g of discreteGpus) {
      const key = getGpuBaseKey(g);
      const list = map.get(key) ?? [];
      list.push(g);
      map.set(key, list);
    }
    for (const list of map.values()) {
      list.sort((a, b) => a.vramGB - b.vramGB);
    }
    return map;
  }, [discreteGpus]);

  const matchedDiscreteGpus = useMemo(() => {
    if (!gpuQuery.trim()) {
      return POPULAR_GPU_IDS.map((id) => discreteGpus.find((g) => g.id === id)).filter(
        (g): g is GpuPreset => Boolean(g),
      );
    }
    return discreteGpus.filter((g) => {
      const hay = `${g.name} ${g.shortName} ${g.id} ${g.vendor} ${g.category} ${g.arch} ${g.formFactor} ${g.vramGB}gb ${g.vramGB} gb ${g.extraNote ?? ''}`;
      return matchesSearchQuery(gpuQuery, hay);
    });
  }, [discreteGpus, gpuQuery]);

  const visibleGpus = useMemo(() => matchedDiscreteGpus.slice(0, 24), [matchedDiscreteGpus]);

  // Group active rig.gpus cleanly by gpuId + customVramGB for tactile quantity steppers
  const groupedGpuSlots = useMemo<readonly GpuSlotGroup[]>(() => {
    if (!snapped.gpus || rig.gpus.length === 0) return [];
    const map = new Map<
      string,
      {
        gpuId: string;
        preset: GpuPreset;
        effectiveVramGB: number;
        customVramGB?: number;
        slotIndices: number[];
      }
    >();
    rig.gpus.forEach((slot, idx) => {
      const preset = getGpuPreset(slot.gpuId);
      const effVram =
        slot.customVramGB && slot.customVramGB > 0 ? slot.customVramGB : preset.vramGB;
      const key = `${slot.gpuId}::${slot.customVramGB ?? 'native'}`;
      const existing = map.get(key);
      if (existing) {
        existing.slotIndices.push(idx);
      } else {
        map.set(key, {
          gpuId: slot.gpuId,
          preset,
          effectiveVramGB: effVram,
          customVramGB: slot.customVramGB,
          slotIndices: [idx],
        });
      }
    });
    return Array.from(map.entries()).map(([key, val]) => ({ key, ...val }));
  }, [rig.gpus, snapped.gpus]);

  const totalSelectedVramGB = useMemo(
    () =>
      groupedGpuSlots.reduce(
        (sum, grp) => sum + grp.effectiveVramGB * grp.slotIndices.length,
        0,
      ),
    [groupedGpuSlots],
  );

  // Normalized model search
  const matchedModels = useMemo(() => {
    if (!modelQuery.trim()) {
      return POPULAR_MODEL_IDS.map((id) => MODEL_PRESETS.find((m) => m.id === id)).filter(
        (m): m is ModelPreset => Boolean(m),
      );
    }
    return MODEL_PRESETS.filter((m) => {
      const hay = `${m.name} ${m.shortName} ${m.aliases ?? ''} ${m.family} ${m.hfRepoId ?? ''} ${m.id} ${m.useCases.join(' ')} ${m.totalParamsB}b ${m.activeParamsB}b ${m.isMoE ? 'moe' : 'dense'} ${m.isVision ? 'vision multimodal' : ''}`;
      return matchesSearchQuery(modelQuery, hay);
    });
  }, [modelQuery]);

  const visibleModels = useMemo(() => matchedModels.slice(0, 24), [matchedModels]);

  const activeCpuFamily = getCpuFamily(rig.cpuFamilyId);
  const hostPcieGen: 3 | 4 | 5 =
    rig.cpuOverrides?.hostPcieGen ?? activeCpuFamily.defaultHostPcieGen;

  // Step 1 handlers: immediately persist OS selection into rig.osEnv (no local drift!)
  const handlePickMachinePlatform = (cat: Exclude<SystemCategory, 'pick'>) => {
    setSystemCategory(cat);
    if (cat === 'windows') {
      onChangeRig({
        ...rig,
        osEnv: 'windows_wddm',
      });
    } else if (cat === 'linux') {
      const nextLinuxOs: OsEnvId =
        rig.osEnv === 'linux_headless' ? 'linux_headless' : 'linux_desktop';
      onChangeRig({
        ...rig,
        osEnv: nextLinuxOs,
      });
    } else if (cat === 'mac') {
      onChangeRig({
        ...rig,
        osEnv: 'macos_metal',
      });
    } else if (cat === 'aibox') {
      onChangeRig({
        ...rig,
        osEnv: 'linux_headless',
      });
    }
  };

  const handleToggleLinuxOs = (nextOs: 'linux_desktop' | 'linux_headless') => {
    onChangeRig({
      ...rig,
      osEnv: nextOs,
    });
  };

  const applyUnifiedCluster = (
    chip: GpuPreset,
    qty: number,
    interconnect?: ClusterInterconnectId,
    advanceToModel = false,
  ) => {
    const clampedQty = Math.max(1, Math.min(MAX_GPU_SLOTS, qty));
    onChangeMatchedCpuChipLabel(null);
    const nextOs: OsEnvId = chip.isAppleSilicon ? 'macos_metal' : 'linux_headless';
    const defaultLink: ClusterInterconnectId =
      chip.defaultInterconnect ?? (chip.isAppleSilicon ? 'tb5_120g' : 'nic_200g');
    const nextLink = interconnect ?? defaultLink;
    onChangeRig({
      ...rig,
      osEnv: nextOs,
      cpuFamilyId: 'modern_standard',
      cpuOverrides:
        chip.id === 'dgx-spark-128'
          ? { ramGen: 'lpddr5x', channels: 8, customRamBwGBs: chip.bandwidthGBs }
          : undefined,
      hostRamGB: chip.vramGB * clampedQty,
      storageTier: 'nvme4',
      clusterInterconnect: clampedQty > 1 ? nextLink : undefined,
      gpus: Array.from({ length: clampedQty }, (_, idx) => ({
        gpuId: chip.id,
        linkType: 'unified_soc' as const,
        isDisplayPrimary: idx === 0,
      })),
    });
    onChangeSnapped({
      cpu: true,
      gpus: true,
      ramAndStorage: true,
      model: false,
    });
    if (advanceToModel) {
      onStepChange(4);
    }
  };

  const handleSelectUnifiedSystem = (chip: GpuPreset, advanceToModel = false) => {
    const keepQty =
      isUnifiedRig &&
      snapped.gpus &&
      Boolean(activeUnifiedPreset?.isAppleSilicon) === Boolean(chip.isAppleSilicon)
        ? unifiedNodeCount
        : 1;
    applyUnifiedCluster(chip, keepQty, undefined, advanceToModel);
  };

  const handleSetUnifiedCount = (nextQty: number) => {
    if (!activeUnifiedPreset) return;
    applyUnifiedCluster(activeUnifiedPreset, nextQty, resolvedUnifiedLinkId, false);
  };

  const handleSetUnifiedLink = (ic: ClusterInterconnectId) => {
    if (!activeUnifiedPreset) return;
    applyUnifiedCluster(activeUnifiedPreset, unifiedNodeCount, ic, false);
  };

  const applyCpuSelection = (
    familyId: CpuFamilyId,
    overrides?: RigCpuOverrides,
    chipLabel?: string | null,
  ) => {
    const fam = getCpuFamily(familyId);
    // Preserve exact user-selected OS from rig.osEnv!
    const persistedOs: OsEnvId =
      rig.osEnv === 'macos_metal'
        ? systemCategory === 'linux'
          ? 'linux_desktop'
          : 'windows_wddm'
        : rig.osEnv;

    const wasUnified = rig.gpus.some((g) => Boolean(getGpuPreset(g.gpuId).isUnified));
    onChangeMatchedCpuChipLabel(chipLabel ?? null);
    onChangeRig({
      ...rig,
      osEnv: persistedOs,
      cpuFamilyId: familyId,
      cpuOverrides: overrides,
      hostRamGB: snapped.ramAndStorage && !wasUnified ? rig.hostRamGB : fam.defaultRamGB,
      gpus: wasUnified ? [] : rig.gpus,
    });
    onChangeSnapped({
      cpu: true,
      gpus: wasUnified ? false : snapped.gpus,
      ramAndStorage: wasUnified ? false : snapped.ramAndStorage,
      model: false,
    });
    setAddingExtraGpu(false);
    onStepChange(2);
  };

  const handleApplyLiveCpuMatch = () => {
    if (!liveCpuMatch) return;
    const ov: RigCpuOverrides = {
      ...(liveCpuMatch.inferredRamGenOverride
        ? { ramGen: liveCpuMatch.inferredRamGenOverride }
        : {}),
      ...(liveCpuMatch.inferredChannelsOverride !== undefined
        ? { channels: liveCpuMatch.inferredChannelsOverride }
        : {}),
      ...(liveCpuMatch.inferredSocketsOverride !== undefined
        ? { sockets: liveCpuMatch.inferredSocketsOverride }
        : {}),
      ...(liveCpuMatch.inferredPcieGenOverride !== undefined
        ? { hostPcieGen: liveCpuMatch.inferredPcieGenOverride }
        : {}),
    };
    const hasOv = Object.keys(ov).length > 0;
    applyCpuSelection(
      liveCpuMatch.family.id,
      hasOv ? ov : undefined,
      `${cpuQuery.trim()} (${liveCpuMatch.family.shortLabel})`,
    );
  };

  // Step 2 handlers: strictly preserve rig.osEnv!
  const handleSelectGpu = (gpu: GpuPreset) => {
    const baseSlots: RigGpuSlot[] = snapped.gpus
      ? rig.gpus.filter((g) => !getGpuPreset(g.gpuId).isUnified)
      : [];

    let nextSlots: RigGpuSlot[];
    if (addingExtraGpu && baseSlots.length < MAX_GPU_SLOTS) {
      const idx = baseSlots.length;
      nextSlots = [
        ...baseSlots,
        {
          gpuId: gpu.id,
          linkType: defaultDiscreteLink(gpu, hostPcieGen, idx),
          isDisplayPrimary: idx === 0,
        },
      ];
    } else if (baseSlots.length === 0) {
      nextSlots = [
        {
          gpuId: gpu.id,
          linkType: defaultDiscreteLink(gpu, hostPcieGen, 0),
          isDisplayPrimary: true,
        },
      ];
    } else if (groupedGpuSlots.length === 1 && !addingExtraGpu) {
      const qty = Math.min(MAX_GPU_SLOTS, baseSlots.length);
      nextSlots = Array.from({ length: qty }, (_, idx) => ({
        gpuId: gpu.id,
        linkType: defaultDiscreteLink(gpu, hostPcieGen, idx),
        isDisplayPrimary: idx === 0,
      }));
    } else {
      const targetIdx = baseSlots.length - 1;
      nextSlots = baseSlots.map((slot, idx) =>
        idx === targetIdx
          ? {
              gpuId: gpu.id,
              linkType: defaultDiscreteLink(gpu, hostPcieGen, idx),
              isDisplayPrimary: slot.isDisplayPrimary,
            }
          : slot,
      );
    }

    onChangeRig({
      ...rig,
      osEnv: rig.osEnv === 'macos_metal' ? 'linux_desktop' : rig.osEnv,
      gpus: nextSlots,
    });
    onChangeSnapped({
      ...snapped,
      cpu: true,
      gpus: true,
    });
    setAddingExtraGpu(false);
    setGpuQuery('');
  };

  const handleStepGroupQuantity = (group: GpuSlotGroup, delta: -1 | 1) => {
    if (delta === 1) {
      if (rig.gpus.length >= MAX_GPU_SLOTS) return;
      const nextIdx = rig.gpus.length;
      const nextSlot: RigGpuSlot = {
        gpuId: group.gpuId,
        linkType: defaultDiscreteLink(group.preset, hostPcieGen, nextIdx),
        isDisplayPrimary: nextIdx === 0,
        ...(group.customVramGB ? { customVramGB: group.customVramGB } : {}),
      };
      onChangeRig({ ...rig, gpus: [...rig.gpus, nextSlot] });
      onChangeSnapped({ ...snapped, cpu: true, gpus: true });
      return;
    }

    const removeIdx = group.slotIndices[group.slotIndices.length - 1];
    const nextSlots = rig.gpus.filter((_, idx) => idx !== removeIdx);
    onChangeRig({ ...rig, gpus: nextSlots });
    if (nextSlots.length === 0) {
      onChangeSnapped({ ...snapped, gpus: false });
      setAddingExtraGpu(false);
    }
  };

  const handleSwitchGroupToCatalogVariant = (group: GpuSlotGroup, sibling: GpuPreset) => {
    const idxSet = new Set(group.slotIndices);
    const nextSlots = rig.gpus.map((slot, idx) => {
      if (!idxSet.has(idx)) return slot;
      return {
        gpuId: sibling.id,
        linkType: defaultDiscreteLink(sibling, hostPcieGen, idx),
        isDisplayPrimary: slot.isDisplayPrimary,
      };
    });
    onChangeRig({ ...rig, gpus: nextSlots });
  };

  const handleSetGroupCustomVram = (group: GpuSlotGroup, vramGB: number | undefined) => {
    const idxSet = new Set(group.slotIndices);
    const nextSlots = rig.gpus.map((slot, idx) => {
      if (!idxSet.has(idx)) return slot;
      const next: RigGpuSlot = {
        gpuId: slot.gpuId,
        linkType: slot.linkType,
        isDisplayPrimary: slot.isDisplayPrimary,
        ...(vramGB && vramGB !== group.preset.vramGB ? { customVramGB: vramGB } : {}),
      };
      return next;
    });
    onChangeRig({ ...rig, gpus: nextSlots });
  };

  const handleCpuOnlyChoice = () => {
    onChangeRig({
      ...rig,
      osEnv: rig.osEnv === 'macos_metal' ? 'linux_desktop' : rig.osEnv,
      gpus: [],
    });
    onChangeSnapped({
      ...snapped,
      cpu: true,
      gpus: true,
    });
    setAddingExtraGpu(false);
    onStepChange(3);
  };

  // Step 3 handlers
  const handleSelectRam = (gb: number) => {
    onChangeRig({ ...rig, hostRamGB: gb });
    onChangeSnapped({ ...snapped, ramAndStorage: true });
  };

  const handleUpdateRamOverride = (patch: Partial<RigCpuOverrides>) => {
    onChangeRig({
      ...rig,
      cpuOverrides: {
        ...rig.cpuOverrides,
        ...patch,
      },
    });
    onChangeSnapped({ ...snapped, ramAndStorage: true });
  };

  const handleSelectStorage = (tier: LabStorageTierId) => {
    onChangeRig({ ...rig, storageTier: tier });
    onChangeSnapped({ ...snapped, ramAndStorage: true });
  };

  const handleContinueFromMemory = () => {
    onChangeSnapped({ ...snapped, ramAndStorage: true });
    onStepChange(4);
  };

  // Step 4 handlers
  const handlePickModel = (chosenId: string) => {
    onSelectModelId(chosenId);
    onChangeSnapped({
      cpu: true,
      gpus: true,
      ramAndStorage: true,
      model: true,
    });
    onComplete();
  };

  const applyHfModel = (res: HfParseResult) => {
    setHfEstimate(undefined);
    onImportCustomModel(res.spec, res.maxContext);
    onChangeSnapped({ cpu: true, gpus: true, ramAndStorage: true, model: true });
    onComplete();
  };

  // Strict dynamic import ONLY on Hugging Face submit
  const handleHfFetch = async () => {
    setHfError('');
    setHfEstimate(undefined);
    // A closed or replaced import panel must not apply its pending response.
    const importField = document.getElementById(hfRepoId);
    setHfLoading(true);
    try {
      const { fetchHuggingFaceConfig, validateHfRepoInput } = await import(
        '../../../lib/utils/hfConfigParser'
      );
      const checked = validateHfRepoInput(hfInput);
      if (!checked.ok) {
        setHfError(checked.error);
        return;
      }
      const res = await fetchHuggingFaceConfig(hfInput);
      if (!importField?.isConnected) return;
      if (res.estimateNotice) setHfEstimate(res);
      else applyHfModel(res);
    } catch (err) {
      if (!importField?.isConnected) return;
      setHfError(
        err instanceof Error ? err.message : 'Unable to load Hugging Face model config.',
      );
    } finally {
      setHfLoading(false);
    }
  };

  const handleHfPaste = async () => {
    setHfError('');
    setHfEstimate(undefined);
    if (!pasteJson.trim()) {
      setHfError('Paste config.json contents first.');
      return;
    }
    try {
      const parsed = JSON.parse(pasteJson);
      const { parseHuggingFaceConfigJson } = await import('../../../lib/utils/hfConfigParser');
      const res = parseHuggingFaceConfigJson(parsed, hfInput || undefined);
      applyHfModel(res);
    } catch (err) {
      setHfError(err instanceof Error ? err.message : 'Invalid JSON syntax.');
    }
  };

  const handleBack = () => {
    if (step === 1) {
      if (systemCategory !== 'pick') setSystemCategory('pick');
      return;
    }
    if (step === 4 && isUnifiedRig) {
      const isApple = rig.gpus[0] && Boolean(getGpuPreset(rig.gpus[0].gpuId).isAppleSilicon);
      setSystemCategory(isApple ? 'mac' : 'aibox');
      onStepChange(1);
      return;
    }
    onStepChange((step - 1) as SetupStep);
  };

  const renderUnifiedClusterBar = (preset: GpuPreset, label: string, quickCounts: readonly number[]) => (
    <div className="wiz-pop flex flex-col gap-2.5 rounded-xl border border-[var(--color-accent)]/45 bg-[var(--color-accent-subtle)]/40 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <span className="block truncate text-xs font-semibold text-[var(--color-text)]">
            {label}
          </span>
          <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
            {unifiedNodeCount}× {cleanShortChip(preset.shortName)} ·{' '}
            {preset.vramGB * unifiedNodeCount} GB pooled unified
          </span>
        </div>
        <div className="flex items-center gap-1">
          {quickCounts.map((q) => (
            <button
              key={`u-q-${q}`}
              type="button"
              aria-pressed={unifiedNodeCount === q}
              onClick={() => handleSetUnifiedCount(q)}
              className={`min-h-[28px] cursor-pointer rounded-lg border px-2 font-mono text-[11px] font-semibold transition-colors ${
                unifiedNodeCount === q
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
              }`}
            >
              {q}×
            </button>
          ))}
          <button
            type="button"
            aria-label={`Decrease ${label.toLowerCase()} count`}
            disabled={unifiedNodeCount <= 1}
            onClick={() => handleSetUnifiedCount(unifiedNodeCount - 1)}
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] font-mono text-xs font-bold text-[var(--color-text)] disabled:opacity-40"
          >
            -
          </button>
          <span className="min-w-[24px] text-center font-mono text-xs font-bold text-[var(--color-text)]">
            {unifiedNodeCount}×
          </span>
          <button
            type="button"
            aria-label={`Increase ${label.toLowerCase()} count`}
            disabled={unifiedNodeCount >= MAX_GPU_SLOTS}
            onClick={() => handleSetUnifiedCount(unifiedNodeCount + 1)}
            className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] font-mono text-xs font-bold text-[var(--color-text)] disabled:opacity-40"
          >
            +
          </button>
        </div>
      </div>

      {unifiedNodeCount > 1 && (
        <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--color-border-subtle)] pt-2">
          <span className="font-mono text-[10px] font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
            Interconnect:
          </span>
          {UNIFIED_CLUSTER_LINKS.map((ic) => {
            const active = resolvedUnifiedLinkId === ic.id;
            return (
              <button
                key={`u-ic-${ic.id}`}
                type="button"
                aria-pressed={active}
                onClick={() => handleSetUnifiedLink(ic.id)}
                className={`min-h-[24px] cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                }`}
              >
                {ic.shortLabel}
              </button>
            );
          })}
        </div>
      )}

      <button
        type="button"
        onClick={() => onStepChange(4)}
        className="min-h-[38px] w-full cursor-pointer rounded-xl bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-white shadow-xs transition-all hover:brightness-110 active:scale-[0.99]"
      >
        Continue to AI Model ({unifiedNodeCount}× {cleanShortChip(preset.shortName)}) →
      </button>
    </div>
  );

  const showBackButton = step > 1 || (step === 1 && systemCategory !== 'pick');
  const panelAnimClass = slideDir === 'next' ? 'wiz-panel-next' : 'wiz-panel-prev';

  const visibleStepMeta = isUnifiedFlow
    ? ([
        { id: 1 as SetupStep, num: 1, label: 'System' },
        { id: 4 as SetupStep, num: 2, label: 'Model' },
      ] as const)
    : FULL_STEP_META.map((m) => ({ id: m.id, num: m.id, label: m.label }));

  const stepHeadingLabel = isUnifiedFlow
    ? step === 1
      ? 'Step 1 of 2'
      : 'Step 2 of 2'
    : `Step ${step} of 4`;

  return (
    <section
      aria-label="Hardware setup assistant"
      className="relative z-20 flex h-full w-full flex-col overflow-hidden rounded-2xl border border-[var(--color-border)] bg-[color-mix(in_srgb,var(--color-bg-elevated)_94%,transparent)] shadow-xl backdrop-blur-2xl"
    >
      <style>{WIZARD_STYLES}</style>

      {/* Top Header Bar: Back + Clean Step Pills + Example Rig */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] px-4 py-2.5">
        <div className="flex min-w-[54px] shrink-0 items-center">
          {showBackButton ? (
            <button
              type="button"
              onClick={handleBack}
              className="inline-flex min-h-[28px] cursor-pointer items-center gap-1 whitespace-nowrap rounded-lg px-2 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:bg-[var(--color-bg)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              <span aria-hidden="true">←</span>
              <span>Back</span>
            </button>
          ) : (
            <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Setup
            </span>
          )}
        </div>

        <ol aria-label="Setup progress" className="flex min-w-0 items-center gap-1">
          {visibleStepMeta.map((item, idx) => {
            const isCurrent = item.id === step;
            const isDone =
              (item.id === 1 && snapped.cpu && step > 1) ||
              (item.id === 2 && snapped.gpus && step > 2) ||
              (item.id === 3 && snapped.ramAndStorage && step > 3);
            const canJump = isDone;
            return (
              <li key={item.id} className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  disabled={!canJump}
                  onClick={() => {
                    if (canJump) onStepChange(item.id);
                  }}
                  aria-current={isCurrent ? 'step' : undefined}
                  className={`inline-flex items-center gap-1 whitespace-nowrap rounded-full border px-2 py-0.5 text-[11px] transition-all ${
                    isCurrent
                      ? 'border-[var(--color-accent)]/60 bg-[var(--color-accent-subtle)] font-semibold text-[var(--color-text)]'
                      : isDone
                        ? 'border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)] hover:brightness-110'
                        : 'border-transparent text-[var(--color-text-subtle)] opacity-70'
                  } ${canJump ? 'cursor-pointer' : 'cursor-default'}`}
                >
                  <span className="font-mono text-[10px]">{isDone ? '✓' : `${item.num}.`}</span>
                  <span className="hidden sm:inline">{item.label}</span>
                </button>
                {idx < visibleStepMeta.length - 1 && (
                  <span aria-hidden="true" className="text-[10px] text-[var(--color-text-subtle)] opacity-40">
                    ·
                  </span>
                )}
              </li>
            );
          })}
        </ol>

        <div className="flex shrink-0 justify-end">
          <button
            type="button"
            onClick={onQuickExample}
            className="min-h-[28px] cursor-pointer whitespace-nowrap rounded-lg px-2 py-1 text-[11px] font-medium text-[var(--color-text-muted)] transition-colors hover:bg-[var(--color-bg)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          >
            Example rig
          </button>
        </div>
      </div>

      {/* Scroll-Safe Body (Internal scroll ONLY if list overflows; zero outer clipping!) */}
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4 sm:px-5">
        {/* STEP 1: MACHINE TYPE -> UNIFIED SYSTEM OR CPU */}
        {step === 1 && (
          <div key={`step-1-${systemCategory}`} className={`flex flex-col gap-3.5 ${panelAnimClass}`}>
            <div>
              <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                {stepHeadingLabel}
              </span>
              <h2 className="mt-0.5 text-base font-semibold tracking-tight text-[var(--color-text)] sm:text-lg">
                {systemCategory === 'pick'
                  ? 'What kind of machine are you simulating?'
                  : systemCategory === 'mac'
                    ? 'Which Apple Silicon Mac do you have?'
                    : systemCategory === 'aibox'
                      ? 'Which Unified AI Box do you have?'
                      : 'Which CPU is in your machine?'}
              </h2>
              <p className="mt-1 text-xs leading-relaxed text-[var(--color-text-muted)]">
                {systemCategory === 'pick'
                  ? 'Pick your platform once. Unified systems jump straight to model testing in 2 clicks.'
                  : systemCategory === 'mac'
                    ? 'Select your Apple chip and Unified Memory pool. Parts snap onto the blueprint live.'
                    : systemCategory === 'aibox'
                      ? 'Pick your unified AI box and optionally connect 2x to 8x boxes into a cluster.'
                      : 'Search an exact CPU model (like 7950X or i7-13700K) or tap a family below.'}
              </p>
            </div>

            {/* 4 Clean Merged Platform Cards (Zero duplicate OS step) */}
            {systemCategory === 'pick' && (
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {(
                  [
                    {
                      id: 'mac' as const,
                      title: 'Mac (Apple Silicon)',
                      badge: '2 steps',
                      sub: 'M1 to M5 Pro / Max / Ultra · Unified Memory',
                      icon: (
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <rect x="4" y="4" width="16" height="16" rx="4" stroke="currentColor" strokeWidth="1.6" />
                          <rect x="8.5" y="8.5" width="7" height="7" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
                        </svg>
                      ),
                    },
                    {
                      id: 'aibox' as const,
                      title: 'AI Box (Unified)',
                      badge: '2 steps',
                      sub: 'DGX Spark GB10, Strix Halo, Jetson Thor',
                      icon: (
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <path d="M12 3L20 7.5v9L12 21l-8-4.5v-9L12 3Z" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" />
                          <path d="M12 21v-9m0 0l8-4.5M12 12L4 7.5" stroke="currentColor" strokeWidth="1.4" />
                        </svg>
                      ),
                    },
                    {
                      id: 'windows' as const,
                      title: 'Windows PC',
                      badge: 'WDDM',
                      sub: 'Desktop or gaming laptop · Discrete GPU or CPU',
                      icon: (
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <rect x="3" y="4" width="18" height="12" rx="2.5" stroke="currentColor" strokeWidth="1.6" />
                          <path d="M8 20h8M12 16v4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
                        </svg>
                      ),
                    },
                    {
                      id: 'linux' as const,
                      title: 'Linux PC / Server',
                      badge: 'Desktop & Server',
                      sub: 'Linux desktop, multi-GPU workstation, EPYC, Xeon',
                      icon: (
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                          <rect x="4" y="4" width="16" height="6.5" rx="2" stroke="currentColor" strokeWidth="1.6" />
                          <rect x="4" y="13.5" width="16" height="6.5" rx="2" stroke="currentColor" strokeWidth="1.6" />
                          <circle cx="8" cy="7.25" r="1" fill="currentColor" />
                          <circle cx="8" cy="16.75" r="1" fill="currentColor" />
                        </svg>
                      ),
                    },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => handlePickMachinePlatform(opt.id)}
                    className="group flex min-h-[104px] cursor-pointer flex-col justify-between gap-2.5 rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] p-3.5 text-left transition-all hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)] active:scale-[0.985] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-[var(--color-bg-elevated)] text-[var(--color-accent-text)] transition-colors group-hover:bg-[var(--color-accent-subtle)]">
                        {opt.icon}
                      </span>
                      <span className="rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2 py-0.5 font-mono text-[10px] font-medium text-[var(--color-text-muted)]">
                        {opt.badge}
                      </span>
                    </div>
                    <div>
                      <span className="flex items-center justify-between text-sm font-semibold text-[var(--color-text)]">
                        <span>{opt.title}</span>
                        <span
                          aria-hidden="true"
                          className="text-xs text-[var(--color-text-subtle)] transition-transform group-hover:translate-x-0.5 group-hover:text-[var(--color-accent-text)]"
                        >
                          →
                        </span>
                      </span>
                      <span className="mt-0.5 block text-[11px] leading-snug text-[var(--color-text-muted)]">
                        {opt.sub}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            )}

            {/* Step 1A: Apple Silicon Chip + Unified Memory */}
            {systemCategory === 'mac' && (
              <div className="flex flex-col gap-3">
                <div className="relative flex items-center">
                  <label htmlFor={macSearchId} className="sr-only">
                    Search Apple Silicon chips and memory sizes
                  </label>
                  <span className="pointer-events-none absolute left-3 flex items-center">
                    <SearchIcon />
                  </span>
                  <input
                    id={macSearchId}
                    type="text"
                    value={macQuery}
                    onChange={(e) => setMacQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && searchedApplePresets.length > 0) {
                        e.preventDefault();
                        handleSelectUnifiedSystem(searchedApplePresets[0], false);
                        setMacQuery('');
                      }
                    }}
                    placeholder="Search M4 Max, M3 Ultra, M5, 64GB, 128GB..."
                    className="min-h-[38px] w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] pl-9 pr-20 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent)]/25"
                  />
                  {macQuery && (
                    <button
                      type="button"
                      aria-label="Clear Apple Silicon search"
                      onClick={() => setMacQuery('')}
                      className="absolute right-2 flex h-6 w-6 cursor-pointer items-center justify-center rounded-full bg-[var(--color-bg-elevated)] text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                    >
                      ×
                    </button>
                  )}
                </div>

                {macQuery.trim() ? (
                  <div className="grid max-h-[260px] grid-cols-2 gap-2 overflow-y-auto pr-0.5">
                    {searchedApplePresets.map((chip, idx) => (
                      <button
                        key={chip.id}
                        type="button"
                        onClick={() => {
                          handleSelectUnifiedSystem(chip, false);
                          setMacQuery('');
                        }}
                        className={`flex min-h-[56px] cursor-pointer flex-col justify-between rounded-xl border px-3 py-2 text-left transition-all active:scale-[0.98] ${
                          idx === 0
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                            : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)]'
                        }`}
                      >
                        <span className="truncate text-xs font-semibold text-[var(--color-text)]">
                          {cleanShortChip(chip.shortName)}
                        </span>
                        <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                          {chip.vramGB} GB · {chip.bandwidthGBs} GB/s
                        </span>
                      </button>
                    ))}
                    {searchedApplePresets.length === 0 && (
                      <p className="col-span-full py-4 text-center text-xs text-[var(--color-text-muted)]">
                        No Apple Silicon Mac matches &ldquo;{macQuery}&rdquo;.
                      </p>
                    )}
                  </div>
                ) : (
                  <>
                    <div>
                      <span className="mb-1.5 block text-[11px] font-medium text-[var(--color-text-muted)]">
                        1. Pick your Apple Silicon chip
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {appleChipGroups.map(([chipName]) => {
                          const active = selectedAppleChip === chipName;
                          return (
                            <button
                              key={chipName}
                              type="button"
                              aria-pressed={active}
                              onClick={() => setSelectedAppleChip(chipName)}
                              className={`min-h-[30px] cursor-pointer rounded-lg border px-2.5 py-1 text-xs font-medium transition-all ${
                                active
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white shadow-xs'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                              }`}
                            >
                              {chipName}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    <div
                      key={selectedAppleChip}
                      className="wiz-pop rounded-xl border border-[var(--color-accent)]/35 bg-[var(--color-bg)] p-3"
                    >
                      <div className="mb-2 flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[var(--color-text)]">
                          2. Unified Memory on {selectedAppleChip}
                        </span>
                        {activeAppleChipOptions[0] && (
                          <span className="font-mono text-[10.5px] text-[var(--color-text-subtle)]">
                            {activeAppleChipOptions[0].bandwidthGBs} GB/s
                          </span>
                        )}
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {activeAppleChipOptions.map((chip) => {
                          const isPicked = activeUnifiedPreset?.id === chip.id;
                          return (
                            <button
                              key={chip.id}
                              type="button"
                              aria-pressed={isPicked}
                              onClick={() => handleSelectUnifiedSystem(chip, false)}
                              className={`inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-xl border px-3 py-1.5 font-mono text-xs font-semibold transition-all active:scale-[0.97] ${
                                isPicked
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                  : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                              }`}
                            >
                              <span>{chip.vramGB} GB</span>
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {activeUnifiedPreset &&
                      activeUnifiedPreset.isAppleSilicon &&
                      renderUnifiedClusterBar(activeUnifiedPreset, 'Connected Macs', [1, 2, 4])}
                  </>
                )}
              </div>
            )}

            {/* Step 1B: AI Box (Unified: supports 1x to 8x connected boxes + cluster interconnect) */}
            {systemCategory === 'aibox' && (
              <div className="flex flex-col gap-3">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {aiBoxPresets.map((box) => {
                    const isPicked = activeUnifiedPreset?.id === box.id;
                    return (
                      <button
                        key={box.id}
                        type="button"
                        aria-pressed={isPicked}
                        onClick={() => handleSelectUnifiedSystem(box, false)}
                        className={`flex min-h-[60px] cursor-pointer flex-col justify-between rounded-xl border px-3 py-2 text-left transition-all active:scale-[0.985] ${
                          isPicked
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] shadow-xs'
                            : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-xs font-semibold text-[var(--color-text)]">
                            {cleanShortChip(box.shortName)}
                          </span>
                          <span className="shrink-0 font-mono text-[10px] font-semibold text-[var(--color-accent-text)]">
                            {box.vramGB} GB
                          </span>
                        </div>
                        <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                          {box.bandwidthGBs} GB/s · {box.clusterLinkLabel ?? box.vendor.toUpperCase()}
                        </span>
                      </button>
                    );
                  })}
                </div>

                {activeUnifiedPreset &&
                  !activeUnifiedPreset.isAppleSilicon &&
                  renderUnifiedClusterBar(activeUnifiedPreset, 'Connected AI Boxes', [1, 2, 3, 4])}
              </div>
            )}

            {/* Step 1C: Windows PC or Linux PC / Server CPU */}
            {(systemCategory === 'windows' || systemCategory === 'linux') && (
              <div className="flex flex-col gap-3">
                {/* Inline Linux Desktop vs Server toggle (writes directly to rig.osEnv!) */}
                {systemCategory === 'linux' ? (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
                    <span className="text-[11px] font-medium text-[var(--color-text-muted)]">
                      Linux mode
                    </span>
                    <div
                      role="group"
                      aria-label="Linux environment mode"
                      className="inline-flex rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-0.5"
                    >
                      {(
                        [
                          { id: 'linux_desktop' as const, label: 'Linux Desktop (~0.5G)' },
                          { id: 'linux_headless' as const, label: 'Linux Server (~0.2G)' },
                        ] as const
                      ).map((opt) => {
                        const active = rig.osEnv === opt.id;
                        return (
                          <button
                            key={opt.id}
                            type="button"
                            aria-pressed={active}
                            onClick={() => handleToggleLinuxOs(opt.id)}
                            className={`min-h-[26px] cursor-pointer rounded-md px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                              active
                                ? 'bg-[var(--color-accent)] text-white'
                                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                            }`}
                          >
                            {opt.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="flex items-center justify-between rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-1.5 text-[11px] text-[var(--color-text-muted)]">
                    <span>Windows (WDDM · ~1.1 GB display reserve)</span>
                    <button
                      type="button"
                      onClick={() => handlePickMachinePlatform('linux')}
                      className="cursor-pointer font-medium text-[var(--color-accent-text)] hover:underline"
                    >
                      Switch to Linux
                    </button>
                  </div>
                )}

                {/* Smart CPU Search */}
                <div className="relative flex items-center">
                  <label htmlFor={cpuSearchId} className="sr-only">
                    Search your CPU model or family
                  </label>
                  <span className="pointer-events-none absolute left-3 flex items-center">
                    <SearchIcon />
                  </span>
                  <input
                    id={cpuSearchId}
                    type="text"
                    value={cpuQuery}
                    onChange={(e) => setCpuQuery(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        if (liveCpuMatch) {
                          e.preventDefault();
                          handleApplyLiveCpuMatch();
                        } else if (visibleCpuFamilyIds.length > 0) {
                          e.preventDefault();
                          applyCpuSelection(visibleCpuFamilyIds[0]);
                        }
                      }
                    }}
                    placeholder="Type chip name: 7950X, i7-13700K, 5800X, EPYC 9654..."
                    className="min-h-[38px] w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] pl-9 pr-20 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent)]/25"
                  />
                  {cpuQuery && (
                    <button
                      type="button"
                      aria-label="Clear CPU search"
                      onClick={() => setCpuQuery('')}
                      className="absolute right-2 flex h-6 w-6 cursor-pointer items-center justify-center rounded-full bg-[var(--color-bg-elevated)] text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                    >
                      ×
                    </button>
                  )}
                </div>

                {liveCpuMatch && (
                  <button
                    type="button"
                    onClick={handleApplyLiveCpuMatch}
                    className="wiz-pop flex min-h-[58px] cursor-pointer items-center justify-between gap-3 rounded-xl border-2 border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3.5 py-2.5 text-left transition-all hover:brightness-105 active:scale-[0.99]"
                  >
                    <div className="min-w-0">
                      <span className="flex items-center gap-1.5 text-xs font-semibold text-[var(--color-text)]">
                        <strong className="font-mono text-[var(--color-accent-text)]">
                          {cpuQuery.trim()}
                        </strong>
                        <span aria-hidden="true" className="text-[var(--color-text-subtle)]">
                          →
                        </span>
                        <span className="truncate">
                          {resolveCpuFamilyLabel(liveCpuMatch.family.id)}
                        </span>
                      </span>
                      <span className="mt-0.5 block font-mono text-[10.5px] text-[var(--color-text-muted)]">
                        {(
                          liveCpuMatch.inferredRamGenOverride ?? liveCpuMatch.family.defaultRamGen
                        ).toUpperCase()}{' '}
                        · {liveCpuMatch.family.defaultEffectiveRamBwGBs} GB/s · PCIe{' '}
                        {liveCpuMatch.inferredPcieGenOverride ??
                          liveCpuMatch.family.defaultHostPcieGen}
                        .0
                      </span>
                    </div>
                    <span className="shrink-0 rounded-lg bg-[var(--color-accent)] px-2.5 py-1 text-[11px] font-semibold text-white">
                      Select →
                    </span>
                  </button>
                )}

                {(() => {
                  const gridCpuFamilyIds = liveCpuMatch
                    ? visibleCpuFamilyIds.filter((id) => id !== liveCpuMatch.family.id)
                    : visibleCpuFamilyIds;
                  if (liveCpuMatch && gridCpuFamilyIds.length === 0) return null;
                  return (
                    <div className="grid max-h-[250px] grid-cols-2 gap-2 overflow-y-auto pr-0.5">
                      {gridCpuFamilyIds.map((famId) => {
                        const fam = getCpuFamily(famId);
                        const isSelected =
                          snapped.cpu && rig.cpuFamilyId === famId && !matchedCpuChipLabel;
                        return (
                          <button
                            key={famId}
                            type="button"
                            onClick={() => applyCpuSelection(famId)}
                            className={`flex min-h-[58px] cursor-pointer flex-col justify-between rounded-xl border px-3 py-2 text-left transition-all active:scale-[0.98] ${
                              isSelected
                                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                                : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)]'
                            }`}
                          >
                            <span className="truncate text-xs font-semibold text-[var(--color-text)]">
                              {resolveCpuFamilyLabel(famId)}
                            </span>
                            <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                              {fam.defaultRamGen.toUpperCase()} · {fam.defaultEffectiveRamBwGBs} GB/s
                            </span>
                          </button>
                        );
                      })}
                      {!liveCpuMatch && gridCpuFamilyIds.length === 0 && (
                        <p className="col-span-full py-4 text-center text-xs text-[var(--color-text-muted)]">
                          No CPU family matches &ldquo;{cpuQuery}&rdquo;.
                        </p>
                      )}
                    </div>
                  );
                })()}
              </div>
            )}
          </div>
        )}

        {/* STEP 2: GRAPHICS CARD (GPU), CLEAN VARIANT PILLS (ONLY WHEN VARIANTS EXIST) & QUANTITY */}
        {step === 2 && (
          <div key="step-2" className={`flex flex-col gap-3 ${panelAnimClass}`}>
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                  {stepHeadingLabel}
                </span>
                <h2 className="mt-0.5 text-base font-semibold tracking-tight text-[var(--color-text)] sm:text-lg">
                  {addingExtraGpu
                    ? `Add another GPU (Slot #${rig.gpus.length + 1})`
                    : 'What graphics card (GPU) do you have?'}
                </h2>
                <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                  Search {discreteGpus.length} GPUs or pick a popular card below.
                </p>
              </div>
              <button
                type="button"
                onClick={handleCpuOnlyChoice}
                className="min-h-[30px] shrink-0 cursor-pointer whitespace-nowrap rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
              >
                No GPU (CPU only)
              </button>
            </div>

            {addingExtraGpu && (
              <div className="wiz-pop flex items-center justify-between gap-2 rounded-xl border border-[var(--color-accent)]/50 bg-[var(--color-accent-subtle)] px-3 py-2 text-xs text-[var(--color-text)]">
                <span>
                  <strong>Mixed Rig:</strong> Tap any GPU below to add alongside Card 1.
                </span>
                <button
                  type="button"
                  onClick={() => setAddingExtraGpu(false)}
                  className="shrink-0 cursor-pointer font-semibold text-[var(--color-accent-text)] underline"
                >
                  Cancel
                </button>
              </div>
            )}

            <div className="relative flex items-center">
              <label htmlFor={gpuSearchId} className="sr-only">
                Search graphics cards
              </label>
              <span className="pointer-events-none absolute left-3 flex items-center">
                <SearchIcon />
              </span>
              <input
                ref={gpuSearchInputRef}
                id={gpuSearchId}
                type="text"
                value={gpuQuery}
                onChange={(e) => setGpuQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && visibleGpus.length > 0) {
                    e.preventDefault();
                    handleSelectGpu(visibleGpus[0]);
                  }
                }}
                placeholder="Search RTX 5090, 4090, 5060 Ti, RX 7900, A100, B580..."
                className="min-h-[38px] w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] pl-9 pr-20 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent)]/25"
              />
              {gpuQuery && (
                <button
                  type="button"
                  aria-label="Clear GPU search"
                  onClick={() => setGpuQuery('')}
                  className="absolute right-2 flex h-6 w-6 cursor-pointer items-center justify-center rounded-full bg-[var(--color-bg-elevated)] text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                >
                  ×
                </button>
              )}
            </div>

            <div
              className={`grid grid-cols-2 gap-1.5 overflow-y-auto pr-0.5 sm:grid-cols-3 ${
                groupedGpuSlots.length > 0 && !addingExtraGpu && !gpuQuery.trim()
                  ? 'max-h-[156px]'
                  : 'max-h-[248px]'
              }`}
            >
              {visibleGpus.map((gpu) => {
                const isActive =
                  !addingExtraGpu && snapped.gpus && rig.gpus.some((s) => s.gpuId === gpu.id);
                return (
                  <button
                    key={gpu.id}
                    type="button"
                    onClick={() => handleSelectGpu(gpu)}
                    className={`flex min-h-[50px] cursor-pointer flex-col justify-between rounded-xl border px-2.5 py-1.5 text-left transition-all active:scale-[0.98] ${
                      isActive
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)]'
                    }`}
                  >
                    <span className="truncate text-xs font-semibold text-[var(--color-text)]">
                      {cleanShortChip(gpu.shortName)}
                    </span>
                    <span className="font-mono text-[10.5px] text-[var(--color-text-muted)]">
                      {gpu.vramGB} GB · {gpu.bandwidthGBs.toLocaleString()} GB/s
                    </span>
                  </button>
                );
              })}
              {visibleGpus.length === 0 && (
                <p className="col-span-full py-4 text-center text-xs text-[var(--color-text-muted)]">
                  No GPU matches &ldquo;{gpuQuery}&rdquo;.
                </p>
              )}
            </div>

            {/* Clean Selected GPU Tray: Only shows VRAM variant pills if 2+ variants exist! */}
            {groupedGpuSlots.length > 0 && (
              <div className="wiz-pop flex flex-col gap-2 rounded-xl border border-[var(--color-accent)]/35 bg-[var(--color-bg)] p-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-semibold uppercase tracking-wide text-[var(--color-text-muted)]">
                    Installed GPU{rig.gpus.length > 1 ? 's' : ''}
                  </span>
                  <span className="font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">
                    {rig.gpus.length} {rig.gpus.length === 1 ? 'card' : 'cards'} · {totalSelectedVramGB} GB VRAM
                  </span>
                </div>

                <div className="flex flex-col gap-1.5">
                  {groupedGpuSlots.map((grp) => {
                    const baseKey = getGpuBaseKey(grp.preset);
                    const catalogSiblings = gpuSiblingsByBaseKey.get(baseKey) ?? [grp.preset];
                    const extraVramSizes = EXTRA_VRAM_VARIANTS[grp.preset.id] ?? [];
                    const hasVramVariants = catalogSiblings.length + extraVramSizes.length > 1;
                    const qty = grp.slotIndices.length;

                    return (
                      <div
                        key={`gpu-group-${grp.slotIndices[0]}`}
                        className="flex flex-col gap-1.5 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2.5 py-2"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="min-w-0">
                            <span className="block truncate text-xs font-semibold text-[var(--color-text)]">
                              {cleanShortChip(grp.preset.shortName)}
                            </span>
                            <span className="font-mono text-[10.5px] text-[var(--color-text-subtle)]">
                              {grp.effectiveVramGB} GB · {grp.preset.bandwidthGBs.toLocaleString()} GB/s
                            </span>
                          </div>

                          <div
                            role="group"
                            aria-label={`Quantity for ${cleanShortChip(grp.preset.shortName)}`}
                            className="inline-flex shrink-0 items-center rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5"
                          >
                            <button
                              type="button"
                              aria-label={`Decrease quantity of ${cleanShortChip(grp.preset.shortName)}`}
                              onClick={() => handleStepGroupQuantity(grp, -1)}
                              className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-xs font-bold text-[var(--color-text-muted)] hover:bg-[var(--color-bg-elevated)] hover:text-[var(--color-text)]"
                            >
                              -
                            </button>
                            <span className="min-w-[30px] text-center font-mono text-xs font-bold tabular-nums text-[var(--color-text)]">
                              {qty}x
                            </span>
                            <button
                              type="button"
                              disabled={rig.gpus.length >= MAX_GPU_SLOTS}
                              aria-label={`Increase quantity of ${cleanShortChip(grp.preset.shortName)}`}
                              onClick={() => handleStepGroupQuantity(grp, 1)}
                              className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-md text-xs font-bold text-[var(--color-text-muted)] hover:bg-[var(--color-accent)] hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
                            >
                              +
                            </button>
                          </div>
                        </div>

                        {hasVramVariants && (
                          <div className="flex flex-wrap items-center gap-1.5 border-t border-[var(--color-border-subtle)] pt-1.5">
                            <span className="text-[10.5px] font-medium text-[var(--color-text-subtle)]">
                              VRAM variant:
                            </span>
                            {extraVramSizes.map((altGb) => {
                              const active = grp.customVramGB === altGb;
                              return (
                                <button
                                  key={`alt-${altGb}`}
                                  type="button"
                                  aria-pressed={active}
                                  onClick={() => handleSetGroupCustomVram(grp, altGb)}
                                  className={`min-h-[24px] cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10.5px] font-semibold transition-colors ${
                                    active
                                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                                  }`}
                                >
                                  {altGb} GB
                                </button>
                              );
                            })}
                            {catalogSiblings.map((sib) => {
                              const active =
                                grp.gpuId === sib.id && grp.customVramGB === undefined;
                              return (
                                <button
                                  key={sib.id}
                                  type="button"
                                  aria-pressed={active}
                                  onClick={() => handleSwitchGroupToCatalogVariant(grp, sib)}
                                  className={`min-h-[24px] cursor-pointer rounded-md border px-2 py-0.5 font-mono text-[10.5px] font-semibold transition-colors ${
                                    active
                                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                                  }`}
                                >
                                  {sib.vramGB} GB
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                <div className="flex items-center justify-between gap-2 pt-1">
                  {rig.gpus.length < MAX_GPU_SLOTS ? (
                    <button
                      type="button"
                      onClick={() => {
                        setAddingExtraGpu((v) => !v);
                        window.setTimeout(() => gpuSearchInputRef.current?.focus(), 20);
                      }}
                      className={`min-h-[30px] cursor-pointer rounded-lg border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                        addingExtraGpu
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                          : 'border-dashed border-[var(--color-border)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {addingExtraGpu ? 'Cancel' : '+ Add different GPU'}
                    </button>
                  ) : (
                    <span className="font-mono text-[10.5px] text-[var(--color-text-subtle)]">
                      Max 8 GPUs
                    </span>
                  )}

                  <button
                    type="button"
                    onClick={() => {
                      setAddingExtraGpu(false);
                      onStepChange(3);
                    }}
                    className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-xl bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white shadow-xs transition-all hover:bg-[var(--color-accent-hover)]"
                  >
                    <span>Continue to RAM &amp; SSD</span>
                    <span aria-hidden="true">→</span>
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {/* STEP 3: DE-JARGONIZED RAM CAPACITY + AUTO-INFERRED RAM PILL + SSD TIER */}
        {step === 3 && (
          <div key="step-3" className={`flex flex-col gap-4 ${panelAnimClass}`}>
            <div>
              <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                {stepHeadingLabel}
              </span>
              <h2 className="mt-0.5 text-base font-semibold tracking-tight text-[var(--color-text)] sm:text-lg">
                System RAM &amp; SSD Storage
              </h2>
              <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                Large models and lookup tables spill into system RAM and SSD when VRAM is full.
              </p>
            </div>

            {/* 1. RAM Capacity */}
            <div>
              <span className="mb-2 block text-xs font-semibold text-[var(--color-text)]">
                1. How much System RAM is installed?
              </span>
              <div className="grid grid-cols-3 gap-2">
                {RAM_PILL_OPTIONS.map((gb) => {
                  const active = Math.round(rig.hostRamGB) === gb;
                  return (
                    <button
                      key={gb}
                      type="button"
                      aria-pressed={active}
                      onClick={() => handleSelectRam(gb)}
                      className={`min-h-[38px] cursor-pointer rounded-xl border px-2 py-1.5 font-mono text-xs font-semibold transition-all ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white shadow-xs'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {gb} GB
                    </button>
                  );
                })}
              </div>

              {/* Clean Auto-Inferred RAM Generation Pill (expands DDR/channel/socket overrides ONLY on click) */}
              <div className="mt-2.5 flex flex-col gap-2">
                <div className="flex items-center justify-between gap-2 rounded-xl border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-[11px]">
                  <span className="font-mono text-[var(--color-text-muted)]">
                    <span className="font-semibold text-[var(--color-text)]">
                      {rig.cpuOverrides?.ramGen || rig.cpuOverrides?.channels ? 'Custom:' : 'Auto:'}
                    </span>{' '}
                    {liveTopology.ramGen.toUpperCase()} · {liveTopology.channels}-ch (~
                    {Math.round(liveTopology.effectiveHostRamBwGBs)} GB/s)
                    {liveTopology.sockets > 1 ? ` · ${liveTopology.sockets} CPUs` : ''}
                  </span>
                  <button
                    type="button"
                    aria-expanded={showRamAdvanced}
                    onClick={() => setShowRamAdvanced((v) => !v)}
                    className="shrink-0 cursor-pointer font-semibold text-[var(--color-accent-text)] hover:underline"
                  >
                    {showRamAdvanced ? 'Done' : 'Change'}
                  </button>
                </div>

                {showRamAdvanced && (
                  <div className="wiz-pop flex flex-col gap-2.5 rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
                    <div>
                      <span className="mb-1 block text-[10.5px] font-medium text-[var(--color-text-muted)]">
                        RAM Generation
                      </span>
                      <div className="flex flex-wrap gap-1">
                        {RAM_GEN_OPTIONS.map((gen) => {
                          const active =
                            liveTopology.ramGen === gen.id ||
                            (gen.id === 'ddr5' && liveTopology.ramGen === 'ddr5_6400');
                          return (
                            <button
                              key={gen.id}
                              type="button"
                              aria-pressed={active}
                              onClick={() => handleUpdateRamOverride({ ramGen: gen.id })}
                              className={`min-h-[26px] cursor-pointer rounded-md border px-2 font-mono text-[11px] font-semibold ${
                                active
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                  : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                              }`}
                            >
                              {gen.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <span className="mb-1 block text-[10.5px] font-medium text-[var(--color-text-muted)]">
                          Memory Channels
                        </span>
                        <div className="flex flex-wrap gap-1">
                          {CHANNEL_OPTIONS.map((ch) => (
                            <button
                              key={ch}
                              type="button"
                              aria-pressed={liveTopology.channels === ch}
                              onClick={() => handleUpdateRamOverride({ channels: ch })}
                              className={`min-h-[26px] min-w-[30px] cursor-pointer rounded-md border px-1.5 font-mono text-[11px] font-semibold ${
                                liveTopology.channels === ch
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                  : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                              }`}
                            >
                              {ch}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div>
                        <span className="mb-1 block text-[10.5px] font-medium text-[var(--color-text-muted)]">
                          CPU Sockets
                        </span>
                        <div className="flex gap-1">
                          {([1, 2] as const).map((sk) => (
                            <button
                              key={sk}
                              type="button"
                              aria-pressed={liveTopology.sockets === sk}
                              onClick={() =>
                                handleUpdateRamOverride({
                                  sockets: sk,
                                  numaMode: sk === 2 ? 'numa_aware' : 'single',
                                })
                              }
                              className={`min-h-[26px] cursor-pointer rounded-md border px-2 font-mono text-[11px] font-semibold ${
                                liveTopology.sockets === sk
                                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                                  : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                              }`}
                            >
                              {sk}x
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* 2. SSD Tier */}
            <div>
              <span className="mb-2 block text-xs font-semibold text-[var(--color-text)]">
                2. Which SSD drive do you have?
              </span>
              <div className="grid grid-cols-2 gap-2">
                {STORAGE_PICK_OPTIONS.map((opt) => {
                  const active = rig.storageTier === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => handleSelectStorage(opt.id)}
                      className={`flex min-h-[54px] cursor-pointer flex-col justify-between rounded-xl border px-3 py-2 text-left transition-all ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)]'
                      }`}
                    >
                      <span className="text-xs font-semibold text-[var(--color-text)]">
                        {opt.title}
                      </span>
                      <span
                        className={`font-mono text-[10.5px] ${
                          opt.slow ? 'text-[var(--color-domain-5)]' : 'text-[var(--color-text-muted)]'
                        }`}
                      >
                        {opt.sub}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex justify-end border-t border-[var(--color-border-subtle)] pt-3">
              <button
                type="button"
                onClick={handleContinueFromMemory}
                className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-xl bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white shadow-xs transition-all hover:bg-[var(--color-accent-hover)]"
              >
                <span>Continue to AI Model</span>
                <span aria-hidden="true">→</span>
              </button>
            </div>
          </div>
        )}

        {/* STEP 4: CHOOSE AI MODEL (Flagship 2026 Popular Grid + Clean Unclipped Badges) */}
        {step === 4 && (
          <div key="step-4" className={`flex flex-col gap-3 ${panelAnimClass}`}>
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <span className="font-mono text-[10.5px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                  {stepHeadingLabel}
                </span>
                <h2 className="mt-0.5 text-base font-semibold tracking-tight text-[var(--color-text)] sm:text-lg">
                  Which AI model do you want to simulate?
                </h2>
                <p className="mt-0.5 text-xs text-[var(--color-text-muted)]">
                  Pick a flagship 2026 model, search {MODEL_PRESETS.length}+ presets, or import from Hugging Face.
                </p>
              </div>
              <button
                type="button"
                aria-expanded={showHfImport}
                onClick={() => setShowHfImport((v) => !v)}
                className="min-h-[28px] shrink-0 cursor-pointer whitespace-nowrap rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-accent-text)] transition-colors hover:border-[var(--color-accent)]"
              >
                {showHfImport ? 'Close HF' : '+ HF Repo'}
              </button>
            </div>

            {showHfImport && (
              <div className="wiz-pop flex flex-col gap-2 rounded-xl border border-[var(--color-accent)]/40 bg-[var(--color-bg)] p-3">
                <label htmlFor={hfRepoId} className="sr-only">
                  Hugging Face repo ID or URL
                </label>
                <div className="flex gap-2">
                  <input
                    id={hfRepoId}
                    type="text"
                    value={hfInput}
                    disabled={hfLoading}
                    onChange={(e) => {
                      setHfEstimate(undefined);
                      setHfInput(e.target.value);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !hfLoading) {
                        e.preventDefault();
                        void handleHfFetch();
                      }
                    }}
                    placeholder="org/model or Hugging Face GGUF URL"
                    className="min-h-[34px] flex-1 rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 font-mono text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none"
                  />
                  <button
                    type="button"
                    disabled={hfLoading}
                    onClick={() => void handleHfFetch()}
                    className="min-h-[34px] cursor-pointer rounded-lg bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)] disabled:opacity-55"
                  >
                    {hfLoading ? '...' : 'Load'}
                  </button>
                </div>
                <div className="flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setShowPasteJson((v) => !v)}
                    className="cursor-pointer text-[11px] text-[var(--color-text-subtle)] underline hover:text-[var(--color-text)]"
                  >
                    {showPasteJson ? 'Hide config.json paste' : 'Or paste config.json'}
                  </button>
                  {hfError && (
                    <span role="alert" className="text-[11px] text-[var(--color-domain-6)]">
                      {hfError}
                    </span>
                  )}
                </div>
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
                {showPasteJson && (
                  <div className="flex flex-col gap-1.5">
                    <textarea
                      rows={3}
                      value={pasteJson}
                      onChange={(e) => setPasteJson(e.target.value)}
                      placeholder='{"num_hidden_layers": 64, ...}'
                      className="w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-2 font-mono text-[11px] text-[var(--color-text)] focus:border-[var(--color-accent)] focus:outline-none"
                    />
                    <button
                      type="button"
                      disabled={hfLoading}
                      onClick={() => void handleHfPaste()}
                      className="min-h-[28px] self-start cursor-pointer rounded-lg bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
                    >
                      Parse &amp; Simulate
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
                <SearchIcon />
              </span>
              <input
                id={modelSearchId}
                type="text"
                value={modelQuery}
                onChange={(e) => setModelQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && visibleModels.length > 0) {
                    e.preventDefault();
                    handlePickModel(visibleModels[0].id);
                  }
                }}
                placeholder={`Search ${MODEL_PRESETS.length}+ models: Qwen4, QFN, DeepSeek, Llama, Gemma 4...`}
                className="min-h-[38px] w-full rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] pl-9 pr-24 text-xs text-[var(--color-text)] placeholder:text-[var(--color-text-subtle)] focus:border-[var(--color-accent)] focus:outline-none focus:ring-2 focus:ring-[var(--color-accent)]/25"
              />
              <div className="absolute right-2 flex items-center gap-1">
                <span className="rounded-md bg-[var(--color-bg-elevated)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--color-text-muted)]">
                  {modelQuery.trim() ? `${matchedModels.length}` : 'Popular'}
                </span>
                {modelQuery && (
                  <button
                    type="button"
                    aria-label="Clear model search"
                    onClick={() => setModelQuery('')}
                    className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-full bg-[var(--color-bg-elevated)] text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                  >
                    ×
                  </button>
                )}
              </div>
            </div>

            {/* 2-Column Flagship Model Grid: Zero Clipped Category Pills */}
            <div className="grid max-h-[296px] grid-cols-1 gap-2 overflow-y-auto pr-0.5 sm:grid-cols-2">
              {visibleModels.map((m) => {
                const isSelected = m.id === modelId && snapped.model;
                const primaryUc = m.useCases[0];
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => handlePickModel(m.id)}
                    className={`flex min-h-[62px] cursor-pointer flex-col justify-between gap-1.5 rounded-xl border px-3 py-2 text-left transition-all active:scale-[0.985] ${
                      isSelected
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] hover:border-[var(--color-accent)] hover:bg-[var(--color-bg-subtle)]'
                    }`}
                  >
                    <div className="flex min-w-0 items-center justify-between gap-2">
                      <span className="min-w-0 flex-1 truncate text-xs font-semibold text-[var(--color-text)]">
                        {m.shortName}
                      </span>
                      {primaryUc && (
                        <span className="shrink-0 whitespace-nowrap rounded-md border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--color-text-muted)]">
                          {shortUseCaseLabel(primaryUc)}
                        </span>
                      )}
                    </div>
                    <div className="flex items-center justify-between gap-2 font-mono text-[10.5px] text-[var(--color-text-muted)]">
                      <span className="truncate">
                        {m.isMoE ? `${m.totalParamsB}B-A${m.activeParamsB}B` : `${m.totalParamsB}B`}
                      </span>
                      <span className="shrink-0 text-[var(--color-text-subtle)]">
                        {formatContextLabel(m.maxContext)}
                      </span>
                    </div>
                  </button>
                );
              })}
              {visibleModels.length === 0 && (
                <p className="col-span-full py-4 text-center text-xs text-[var(--color-text-muted)]">
                  No catalog model matches &ldquo;{modelQuery}&rdquo;. Try HF import above.
                </p>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

export default RigSetupWizard;
