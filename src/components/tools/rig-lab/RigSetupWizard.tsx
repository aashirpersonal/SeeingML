// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  capacityGB,
  configureUnifiedRig,
  vramGB,
  cleanShortChip,
  defaultDiscreteLink,
  findGpuChoices,
  gpuChoice,
  gpuSlotForChoice,
  selectCpuFamily,
  gpuVariants,
  matchesSearchQuery,
  reassignSlots,
  type GpuChoice,
  type GpuFilter,
} from './rigSetupHardware';
import {
  CLUSTER_INTERCONNECTS,
  CPU_FAMILIES,
  GPU_PRESETS,
  getCpuFamily,
  getGpuPreset,
  matchCpuFamilyFromQuery,
  type ClusterInterconnectId,
  type CpuFamilyId,
  type GpuPreset,
  type LabStorageTierId,
  type RamGenId,
} from '@lib/utils/llmVramEngine';
import {
  resolveRigTopology,
  type RigCpuOverrides,
  type RigGpuSlot,
  type RigSpec,
} from '@lib/utils/rigPhysicsEngine';
import { ToolIcon } from '../ToolControls';
import './RigSetupWizard.css';
import type { SnappedPartsState } from './RigWorkbenchCanvas';

export type SetupStep = 1 | 2 | 3;

export interface RigSetupWizardProps {
  readonly hardwareOnly?: boolean;
  readonly step: SetupStep;
  readonly onStepChange: (step: SetupStep) => void;
  readonly rig: RigSpec;
  readonly onChangeRig: (next: RigSpec) => void;
  readonly snapped: SnappedPartsState;
  readonly onChangeSnapped: (next: SnappedPartsState) => void;
  readonly matchedCpuChipLabel: string | null;
  readonly onChangeMatchedCpuChipLabel: (label: string | null) => void;
  readonly editing?: boolean;
  readonly continueLabel?: string;
  readonly allowSsd?: boolean;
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

const PLATFORMS = [
  { id: 'windows', title: 'Windows PC', detail: 'Desktop or laptop' },
  { id: 'mac', title: 'Mac', detail: 'Apple silicon' },
  { id: 'linux', title: 'Linux', detail: 'Desktop or server' },
  { id: 'aibox', title: 'AI box', detail: 'DGX Spark, Strix Halo' },
] as const;

function MachineIcon({ platform }: { platform: Exclude<SystemCategory, 'pick'> }) {
  return (
    <svg
      width="50"
      height="36"
      viewBox="0 0 50 36"
      stroke="currentColor"
      fill="none"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {platform === 'windows' && (
        <>
          <rect x="2" y="6" width="32" height="21" rx="2" fill="var(--color-accent-subtle)" />
          <path d="M2 22h32M13 32h10m-7-5-1 5m5-5 1 5" />
          <rect x="38" y="3" width="10" height="29" rx="2" />
          <path d="M41 7h4m-4 3h4m-2 17v1" />
        </>
      )}
      {platform === 'mac' && (
        <>
          <rect x="6" y="5" width="38" height="24" rx="2.5" fill="var(--color-accent-subtle)" />
          <path d="M21 5v2h8V5M2 29h46l-3 3H5z" />
          <path d="M11 23c9 1 11-11 27-9m-21 9c6-1 11-7 21-5" />
        </>
      )}
      {platform === 'linux' && (
        <>
          {[4, 20].map((y) => (
            <g key={y} transform={`translate(0 ${y})`}>
              <rect x="4" width="42" height="12" rx="2.5" fill="var(--color-accent-subtle)" />
              <path d="M10 4v4m4-4v4m4-4v4m4-4v4m13-2h.1M40 6h.1" strokeWidth="2" />
            </g>
          ))}
        </>
      )}
      {platform === 'aibox' && (
        <>
          <path d="m4 12 13-8h28L33 12z" fill="var(--color-accent-subtle)" />
          <path d="M4 12v18h29l12-8V4M33 12v18m5-15v8m3-10v8M9 18h14M9 21h14M9 24h14m5 0h.1" />
        </>
      )}
    </svg>
  );
}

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
  mini_pc_low_power:
    'intel n95 n100 n150 n200 n305 mini pc ultrabook budget low power celeron pentium',
  workstation_hedt:
    'amd threadripper intel xeon w workstation hedt 7960x 7970x 7980x 7995wx 9980x ddr5',
  amd_epyc_server:
    'amd epyc server milan genoa turin rome 7763 9654 9754 9655 dual socket ddr5 ddr4',
  intel_xeon_server:
    'intel xeon server sapphire emerald granite rapids platinum gold amx dual socket ddr5',
};

const RAM_PILL_OPTIONS = [8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024];

const RAM_GEN_OPTIONS: readonly { readonly id: RamGenId; readonly label: string }[] = [
  { id: 'ddr5', label: 'DDR5' },
  { id: 'ddr5_6400', label: 'DDR5-6400' },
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
}[] = [
  { id: 'nvme5', title: 'NVMe Gen5', sub: '10+ GB/s M.2' },
  { id: 'nvme4', title: 'NVMe Gen4', sub: '3.2 GB/s M.2' },
  { id: 'nvme3', title: 'NVMe Gen3', sub: '1.8 GB/s M.2' },
  { id: 'sata', title: 'SATA SSD', sub: '0.35 GB/s (slow)' },
];

const FULL_STEP_META: readonly { readonly id: SetupStep; readonly label: string }[] = [
  { id: 1, label: 'CPU' },
  { id: 2, label: 'GPU' },
  { id: 3, label: 'RAM' },
];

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
  editing = false,
  allowSsd = true,
  continueLabel = 'Continue',
  onStepChange,
  rig,
  onChangeRig,
  snapped,
  onChangeSnapped,
  matchedCpuChipLabel,
  onChangeMatchedCpuChipLabel,
  onComplete,
  onQuickExample,
}: RigSetupWizardProps) {
  const ramId = useId();
  const currentGpu = snapped.gpus && rig.gpus[0] ? getGpuPreset(rig.gpus[0].gpuId) : null;
  const [systemCategory, setSystemCategory] = useState<SystemCategory>(() => {
    if (!editing && !snapped.cpu && step === 1) return 'pick';
    if (currentGpu?.isAppleSilicon) return 'mac';
    if (currentGpu?.isUnified) return 'aibox';
    return rig.osEnv === 'windows_wddm' ? 'windows' : 'linux';
  });
  const [linuxOs, setLinuxOs] = useState<'linux_desktop' | 'linux_headless'>(
    rig.osEnv === 'linux_headless' ? 'linux_headless' : 'linux_desktop',
  );
  const [selectedAppleChip, setSelectedAppleChip] = useState(() =>
    currentGpu?.isAppleSilicon ? cleanShortChip(currentGpu.shortName) : '',
  );
  const [macQuery, setMacQuery] = useState('');
  const [cpuQuery, setCpuQuery] = useState('');
  const [gpuQuery, setGpuQuery] = useState('');
  const [gpuFilter, setGpuFilter] = useState<GpuFilter>('All');
  const [gpuTarget, setGpuTarget] = useState<'add' | GpuSlotGroup | null>(null);
  const [ramInput, setRamInput] = useState<string | null>(null);
  const [vramInputs, setVramInputs] = useState<Record<number, string>>({});
  const ramInvalid = !capacityGB(ramInput ?? String(rig.hostRamGB), 32768, 4);
  const vramInvalid = Object.values(vramInputs).some((value) => !vramGB(value));
  const liveTopology = useMemo(() => resolveRigTopology(rig), [rig]);

  const isUnifiedRig =
    rig.gpus.length >= 1 && rig.gpus.every((g) => Boolean(getGpuPreset(g.gpuId).isUnified));
  const isUnifiedFlow =
    step === 1 ? systemCategory === 'mac' || systemCategory === 'aibox' : isUnifiedRig;

  const activeUnifiedPreset: GpuPreset | null =
    isUnifiedRig && snapped.gpus ? getGpuPreset(rig.gpus[0].gpuId) : null;
  const unifiedNodeCount = isUnifiedRig ? rig.gpus.length : 1;
  const resolvedUnifiedLinkId: ClusterInterconnectId =
    rig.clusterInterconnect && rig.clusterInterconnect !== 'auto'
      ? rig.clusterInterconnect
      : (activeUnifiedPreset?.defaultInterconnect ??
        (activeUnifiedPreset?.isAppleSilicon ? 'tb5_120g' : 'nic_200g'));

  const applePresets = useMemo(() => GPU_PRESETS.filter((g) => Boolean(g.isAppleSilicon)), []);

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
    return found?.[1] ?? [];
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
    const baseList = systemCategory === 'linux' ? LINUX_CPU_FAMILY_IDS : WINDOWS_CPU_FAMILY_IDS;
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

  const visibleGpus = useMemo(() => findGpuChoices(gpuQuery, gpuFilter), [gpuQuery, gpuFilter]);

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
      groupedGpuSlots.reduce((sum, grp) => sum + grp.effectiveVramGB * grp.slotIndices.length, 0),
    [groupedGpuSlots],
  );

  const activeCpuFamily = getCpuFamily(rig.cpuFamilyId);
  const hostPcieGen: 3 | 4 | 5 =
    rig.cpuOverrides?.hostPcieGen ?? activeCpuFamily.defaultHostPcieGen;

  const handlePickMachinePlatform = (cat: Exclude<SystemCategory, 'pick'>) => {
    setSystemCategory(cat);
    // Exploring PC options must not change the OS of a Mac or AI box when the user goes back.
    if (!activeUnifiedPreset && (cat === 'windows' || cat === 'linux')) {
      onChangeRig({ ...rig, osEnv: cat === 'windows' ? 'windows_wddm' : linuxOs });
    }
  };

  const handleToggleLinuxOs = (nextOs: 'linux_desktop' | 'linux_headless') => {
    setLinuxOs(nextOs);
    if (!activeUnifiedPreset) onChangeRig({ ...rig, osEnv: nextOs });
  };

  const applyUnifiedCluster = (
    chip: GpuPreset,
    qty: number,
    interconnect?: ClusterInterconnectId,
  ) => {
    const clampedQty = Math.max(1, Math.min(MAX_GPU_SLOTS, qty));
    const next = configureUnifiedRig(rig, activeUnifiedPreset, chip, clampedQty, interconnect);
    if (activeUnifiedPreset?.id !== chip.id) onChangeMatchedCpuChipLabel(null);
    if (next !== rig) onChangeRig(next);
    onChangeSnapped({
      cpu: true,
      gpus: true,
      ramAndStorage: true,
      model: snapped.model,
    });
  };

  const handleSelectUnifiedSystem = (chip: GpuPreset) => {
    if (chip.isAppleSilicon) setSelectedAppleChip(cleanShortChip(chip.shortName));
    const keepQty =
      isUnifiedRig &&
      snapped.gpus &&
      Boolean(activeUnifiedPreset?.isAppleSilicon) === Boolean(chip.isAppleSilicon)
        ? unifiedNodeCount
        : 1;
    applyUnifiedCluster(chip, keepQty);
  };

  const handleSetUnifiedCount = (nextQty: number) => {
    if (!activeUnifiedPreset) return;
    applyUnifiedCluster(activeUnifiedPreset, nextQty);
  };

  const handleSetUnifiedLink = (ic: ClusterInterconnectId) => {
    if (!activeUnifiedPreset) return;
    applyUnifiedCluster(activeUnifiedPreset, unifiedNodeCount, ic);
  };

  const applyCpuSelection = (
    familyId: CpuFamilyId,
    overrides?: RigCpuOverrides,
    chipLabel?: string | null,
  ) => {
    const fam = getCpuFamily(familyId);
    const wasUnified = rig.gpus.some((g) => Boolean(getGpuPreset(g.gpuId).isUnified));
    const { cpuOverrides, chipLabel: nextLabel } = selectCpuFamily(
      snapped.cpu && !wasUnified ? rig : null,
      matchedCpuChipLabel,
      familyId,
      overrides,
      chipLabel,
    );
    const nextGen = cpuOverrides?.hostPcieGen ?? fam.defaultHostPcieGen;
    onChangeMatchedCpuChipLabel(nextLabel);
    onChangeRig({
      ...rig,
      osEnv: systemCategory === 'linux' ? linuxOs : 'windows_wddm',
      cpuFamilyId: familyId,
      cpuOverrides,
      hostRamGB: snapped.ramAndStorage && !wasUnified ? rig.hostRamGB : fam.defaultRamGB,
      gpus: wasUnified || !snapped.gpus ? [] : reassignSlots(rig.gpus, hostPcieGen, nextGen),
      clusterInterconnect: wasUnified ? undefined : rig.clusterInterconnect,
      unifiedOverride: wasUnified ? undefined : rig.unifiedOverride,
    });
    onChangeSnapped({
      cpu: true,
      gpus: wasUnified ? false : snapped.gpus,
      ramAndStorage: wasUnified ? false : snapped.ramAndStorage,
      model: snapped.model,
    });
    setGpuTarget(null);
    setCpuQuery('');
    setRamInput(null);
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

  const updateGpus = (gpus: readonly RigGpuSlot[], confirmed = gpus.length > 0) => {
    onChangeRig({ ...rig, gpus });
    onChangeSnapped({ ...snapped, gpus: confirmed });
    setVramInputs({});
  };

  const updateGroup = (group: GpuSlotGroup, choice: GpuChoice) => {
    updateGpus(
      rig.gpus.map((slot, idx) => {
        if (!group.slotIndices.includes(idx)) return slot;
        return gpuSlotForChoice(choice, hostPcieGen, idx, slot);
      }),
    );
  };

  const closeGpuPicker = () => {
    setGpuTarget(null);
    setGpuQuery('');
    setGpuFilter('All');
  };

  const selectGpu = (choice: GpuChoice) => {
    if (gpuTarget && gpuTarget !== 'add') {
      updateGroup(gpuTarget, choice);
    } else {
      const base = snapped.gpus ? rig.gpus : [];
      if (base.length >= MAX_GPU_SLOTS) return;
      updateGpus([...base, gpuSlotForChoice(choice, hostPcieGen, base.length)]);
    }
    closeGpuPicker();
  };

  const stepQuantity = (group: GpuSlotGroup, delta: -1 | 1) => {
    if (delta < 0) {
      updateGpus(reassignSlots(rig.gpus, hostPcieGen, hostPcieGen, group.slotIndices.at(-1)));
      return;
    }
    if (rig.gpus.length >= MAX_GPU_SLOTS) return;
    updateGpus([
      ...rig.gpus,
      {
        ...rig.gpus[group.slotIndices[0]],
        linkType: defaultDiscreteLink(group.preset, hostPcieGen, rig.gpus.length),
        isDisplayPrimary: false,
      },
    ]);
  };

  const setRam = (value: string) => {
    setRamInput(value);
    const gb = capacityGB(value, 32768, 4);
    if (!gb) return;
    onChangeRig({ ...rig, hostRamGB: gb });
    onChangeSnapped({ ...snapped, ramAndStorage: true });
  };

  const updateRamOverride = (patch: Partial<RigCpuOverrides>) => {
    onChangeRig({ ...rig, cpuOverrides: { ...rig.cpuOverrides, ...patch } });
  };

  const goTo = (next: SetupStep) => {
    closeGpuPicker();
    setVramInputs({});
    setRamInput(null);
    setCpuQuery('');
    onStepChange(next);
  };

  const headingRef = useRef<HTMLHeadingElement>(null);
  const screenKey =
    step === 1
      ? systemCategory
      : step === 3
        ? 'ram'
        : gpuTarget === 'add'
          ? 'gpu-add'
          : gpuTarget
            ? 'gpu-change'
            : groupedGpuSlots.length
              ? 'gpu-check'
              : 'gpu-pick';
  const previousScreen = useRef(screenKey);
  useEffect(() => {
    if (previousScreen.current === screenKey) return;
    previousScreen.current = screenKey;
    headingRef.current?.focus();
  }, [screenKey]);
  const pickingPlatform = step === 1 && systemCategory === 'pick';
  const choosingGpu = !groupedGpuSlots.length || !!gpuTarget;
  const showCurrentCpu = snapped.cpu && !isUnifiedRig;
  const cpuFamilies = visibleCpuFamilyIds.filter(
    (id) => id !== 'modern_standard' && id !== liveCpuMatch?.family.id,
  );
  const unifiedReady =
    activeUnifiedPreset &&
    (systemCategory === 'mac'
      ? activeUnifiedPreset.isAppleSilicon &&
        cleanShortChip(activeUnifiedPreset.shortName) === selectedAppleChip &&
        !macQuery.trim()
      : systemCategory === 'aibox' && !activeUnifiedPreset.isAppleSilicon);
  const storage = STORAGE_PICK_OPTIONS.find((item) => item.id === rig.storageTier);
  const storageOptions = allowSsd && (
    <details className="rw-details">
      <summary>SSD type · {storage?.title}</summary>
      <p className="rw-muted">Only affects speed when model data spills to storage.</p>
      <div className="rw-grid">
        {STORAGE_PICK_OPTIONS.map((opt) => (
          <button
            type="button"
            key={opt.id}
            aria-pressed={rig.storageTier === opt.id}
            onClick={() => onChangeRig({ ...rig, storageTier: opt.id })}
          >
            {opt.title}
            <small>{opt.sub}</small>
          </button>
        ))}
      </div>
    </details>
  );

  return (
    <section aria-label="Hardware setup assistant" className="rig-wizard">
      {!pickingPlatform && (
        <div className="rw-nav">
          <button
            type="button"
            onClick={() => {
              if (step === 1) {
                setSystemCategory('pick');
                setMacQuery('');
                setCpuQuery('');
              } else if (step === 2 && gpuTarget) closeGpuPicker();
              else goTo(step === 3 ? 2 : 1);
            }}
          >
            <span aria-hidden="true">←</span> Back
          </button>
          {!isUnifiedFlow && (
            <ol aria-label="Hardware steps">
              {FULL_STEP_META.map(({ id, label }) => {
                const available =
                  id === 1 || (showCurrentCpu && (id === 2 || (snapped.gpus && !vramInvalid)));
                return (
                  <li key={id}>
                    <button
                      type="button"
                      disabled={id === step || !available}
                      aria-current={step === id ? 'step' : undefined}
                      onClick={() => goTo(id)}
                    >
                      {label}
                    </button>
                  </li>
                );
              })}
            </ol>
          )}
          {!editing && (
            <button type="button" onClick={onQuickExample}>
              Example rig
            </button>
          )}
        </div>
      )}

      <div key={screenKey} className="rw-panel">
        <div>
          <h2 ref={headingRef} tabIndex={-1}>
            {step === 3
              ? 'How much RAM do you have?'
              : step === 2
                ? gpuTarget === 'add'
                  ? 'Add a GPU'
                  : gpuTarget
                    ? 'Replace a GPU'
                    : choosingGpu
                      ? 'Choose your GPU'
                      : 'Check your GPU memory'
                : pickingPlatform
                  ? 'Choose your computer'
                  : systemCategory === 'mac'
                    ? 'Mac chip and memory'
                    : systemCategory === 'aibox'
                      ? 'Choose an AI box'
                      : 'Choose your CPU'}
          </h2>
          <p>
            {step === 3
              ? 'Enter your total installed system memory. GPU memory is separate.'
              : step === 2
                ? gpuTarget && gpuTarget !== 'add'
                  ? `Replacing ${gpuTarget.slotIndices.length} × ${gpuChoice(gpuTarget.preset, gpuTarget.effectiveVramGB).label} (${gpuTarget.effectiveVramGB} GB).${rig.gpus.length > gpuTarget.slotIndices.length ? ' Other cards stay in place.' : ''}`
                  : choosingGpu
                    ? 'Check the card name and dedicated memory (VRAM).'
                    : 'Confirm the VRAM on each card or enter the exact size.'
                : pickingPlatform
                  ? 'Choose the system you’ll run your model on.'
                  : isUnifiedFlow
                    ? 'The CPU and GPU share one pool of memory.'
                    : 'Search by chip name or choose a processor family.'}
          </p>
        </div>

        {pickingPlatform && (
          <>
            <div className="rw-machines">
              {PLATFORMS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handlePickMachinePlatform(opt.id)}
                >
                  <span>
                    <MachineIcon platform={opt.id} />
                    <ToolIcon name="arrow" />
                  </span>
                  <strong>{opt.title}</strong>
                  <span>{opt.detail}</span>
                </button>
              ))}
            </div>
            {!editing && (
              <button type="button" onClick={onQuickExample} className="rw-example">
                <strong>Try an example rig</strong>
                <span>RTX 4090 · 64 GB RAM</span>
                <ToolIcon name="arrow" />
              </button>
            )}
          </>
        )}

        {step === 1 && systemCategory === 'mac' && (
          <>
            <HardwareSearch
              label="Search Apple silicon chips"
              placeholder="Search chip or memory"
              value={macQuery}
              onChange={setMacQuery}
              onSelect={() => {
                if (searchedApplePresets.length === 1) {
                  handleSelectUnifiedSystem(searchedApplePresets[0]);
                  setMacQuery('');
                }
              }}
            />
            {macQuery.trim() ? (
              <div className="rw-grid rw-results">
                {searchedApplePresets.map((chip) => (
                  <button
                    type="button"
                    key={chip.id}
                    onClick={() => {
                      handleSelectUnifiedSystem(chip);
                      setMacQuery('');
                    }}
                  >
                    {cleanShortChip(chip.shortName)}
                    <small>
                      {chip.vramGB} GB · {chip.bandwidthGBs} GB/s
                    </small>
                  </button>
                ))}
                {!searchedApplePresets.length && <p>No matching Mac. Try the chip name alone.</p>}
              </div>
            ) : (
              <>
                <fieldset className="rw-options">
                  <legend>Apple silicon chip</legend>
                  {appleChipGroups.map(([name]) => (
                    <button
                      type="button"
                      key={name}
                      aria-pressed={selectedAppleChip === name}
                      onClick={() => setSelectedAppleChip(name)}
                    >
                      {name}
                    </button>
                  ))}
                </fieldset>
                {selectedAppleChip && (
                  <fieldset className="rw-options">
                    <legend>Unified memory on {selectedAppleChip}</legend>
                    {activeAppleChipOptions.map((chip) => (
                      <button
                        type="button"
                        key={chip.id}
                        aria-pressed={activeUnifiedPreset?.id === chip.id}
                        onClick={() => handleSelectUnifiedSystem(chip)}
                      >
                        {chip.vramGB} GB
                      </button>
                    ))}
                  </fieldset>
                )}
              </>
            )}
          </>
        )}

        {step === 1 && systemCategory === 'aibox' && (
          <div className="rw-grid">
            {aiBoxPresets.map((box) => (
              <button
                key={box.id}
                type="button"
                aria-pressed={activeUnifiedPreset?.id === box.id}
                onClick={() => handleSelectUnifiedSystem(box)}
              >
                {cleanShortChip(box.shortName)}
                <small>
                  {box.vramGB} GB · {box.bandwidthGBs} GB/s
                </small>
              </button>
            ))}
          </div>
        )}

        {step === 1 && unifiedReady && activeUnifiedPreset && (
          <>
            <details className="rw-details">
              <summary>
                Advanced ·{' '}
                {unifiedNodeCount === 1
                  ? 'Connect more devices'
                  : `${unifiedNodeCount} devices · ${rig.hostRamGB} GB total`}
              </summary>
              <fieldset className="rw-options">
                <legend>
                  {activeUnifiedPreset.isAppleSilicon ? 'Connected Macs' : 'Connected AI boxes'}
                </legend>
                {Array.from({ length: MAX_GPU_SLOTS }, (_, i) => i + 1).map((n) => (
                  <button
                    type="button"
                    key={n}
                    aria-pressed={unifiedNodeCount === n}
                    onClick={() => handleSetUnifiedCount(n)}
                  >
                    {n}×
                  </button>
                ))}
              </fieldset>
              {unifiedNodeCount > 1 && (
                <fieldset className="rw-options">
                  <legend>Interconnect</legend>
                  {UNIFIED_CLUSTER_LINKS.map((link) => (
                    <button
                      type="button"
                      key={link.id}
                      aria-pressed={resolvedUnifiedLinkId === link.id}
                      onClick={() => handleSetUnifiedLink(link.id)}
                    >
                      {link.shortLabel}
                    </button>
                  ))}
                </fieldset>
              )}
            </details>
            {storageOptions}
            <button type="button" className="tw-primary" onClick={onComplete}>
              {continueLabel} <ToolIcon name="arrow" />
            </button>
          </>
        )}

        {step === 1 && !pickingPlatform && !isUnifiedFlow && (
          <>
            {systemCategory === 'linux' ? (
              <div className="tw-segments" role="group" aria-label="Linux environment mode">
                <button
                  type="button"
                  aria-pressed={linuxOs === 'linux_desktop'}
                  onClick={() => handleToggleLinuxOs('linux_desktop')}
                >
                  Linux desktop
                </button>
                <button
                  type="button"
                  aria-pressed={linuxOs === 'linux_headless'}
                  onClick={() => handleToggleLinuxOs('linux_headless')}
                >
                  Server (headless)
                </button>
              </div>
            ) : (
              <div className="rw-row rw-muted">
                <span>Windows · ~1.1 GB display reserve</span>
                <button
                  type="button"
                  className="rw-link"
                  onClick={() => handlePickMachinePlatform('linux')}
                >
                  Switch to Linux
                </button>
              </div>
            )}
            {showCurrentCpu && !cpuQuery && (
              <button type="button" className="rw-choice" onClick={() => goTo(2)}>
                <span>
                  Keep {matchedCpuChipLabel ?? resolveCpuFamilyLabel(rig.cpuFamilyId)}
                  <small>
                    {liveTopology.ramGen.toUpperCase().replace('_', '-')} · {liveTopology.channels}{' '}
                    channels · PCIe {hostPcieGen}.0
                  </small>
                </span>
                <ToolIcon name="arrow" />
              </button>
            )}
            <HardwareSearch
              label="Search your CPU model or family"
              placeholder="Search CPUs, e.g. Ryzen 7 5800H"
              value={cpuQuery}
              onChange={setCpuQuery}
              onSelect={() => {
                if (liveCpuMatch) handleApplyLiveCpuMatch();
                else if (cpuFamilies.length === 1) applyCpuSelection(cpuFamilies[0]);
              }}
            />
            {liveCpuMatch && (
              <button type="button" className="rw-choice" onClick={handleApplyLiveCpuMatch}>
                <span>
                  {cpuQuery.trim()} · {resolveCpuFamilyLabel(liveCpuMatch.family.id)}
                  <small>
                    Estimated{' '}
                    {(
                      liveCpuMatch.inferredRamGenOverride ?? liveCpuMatch.family.defaultRamGen
                    ).toUpperCase()}{' '}
                    · PCIe{' '}
                    {liveCpuMatch.inferredPcieGenOverride ?? liveCpuMatch.family.defaultHostPcieGen}
                    .0
                  </small>
                </span>
                <ToolIcon name="arrow" />
              </button>
            )}
            {cpuFamilies.length > 0 ? (
              <div className="rw-grid">
                {cpuFamilies.map((id) => {
                  const current = showCurrentCpu && rig.cpuFamilyId === id;
                  const family = getCpuFamily(id);
                  return (
                    <button
                      type="button"
                      key={id}
                      aria-pressed={current}
                      onClick={() => applyCpuSelection(id)}
                    >
                      {resolveCpuFamilyLabel(id)}
                      <small>
                        {(current ? liveTopology.ramGen : family.defaultRamGen).toUpperCase()} ·
                        PCIe {current ? hostPcieGen : family.defaultHostPcieGen}.0
                      </small>
                    </button>
                  );
                })}
              </div>
            ) : (
              !liveCpuMatch && (
                <p className="rw-muted">
                  No matching CPU. Try just the model number or use the defaults below.
                </p>
              )
            )}
            <button
              type="button"
              className="rw-choice"
              onClick={() => applyCpuSelection('modern_standard')}
            >
              <span>
                I’m not sure · Skip CPU
                <small>Estimate with a standard PC, dual-channel DDR5 and PCIe 4.0.</small>
              </span>
              <ToolIcon name="arrow" />
            </button>
          </>
        )}

        {step === 2 && choosingGpu && (
          <>
            {gpuTarget ? (
              <button type="button" className="rw-link" onClick={closeGpuPicker}>
                Cancel · Keep installed GPUs
              </button>
            ) : (
              <button
                type="button"
                className="rw-choice"
                aria-pressed={snapped.gpus && !rig.gpus.length}
                onClick={() => {
                  updateGpus([], true);
                  goTo(3);
                }}
              >
                <span>
                  CPU only<small>Use system RAM without a dedicated GPU</small>
                </span>
                <ToolIcon name="arrow" />
              </button>
            )}
            <HardwareSearch
              label="Search graphics cards"
              placeholder="Search GPUs, e.g. RTX 3060 Laptop"
              value={gpuQuery}
              onChange={setGpuQuery}
              onSelect={() => {
                if (visibleGpus.length === 1) selectGpu(visibleGpus[0]);
              }}
            />
            <div className="tw-segments" role="group" aria-label="GPU type">
              {(['All', 'Desktop', 'Laptop'] as const).map((filter) => (
                <button
                  key={filter}
                  type="button"
                  aria-pressed={gpuFilter === filter}
                  onClick={() => setGpuFilter(filter)}
                >
                  {filter}
                </button>
              ))}
            </div>
            <div className="rw-grid rw-results rw-gpus" key={gpuFilter + gpuQuery}>
              {visibleGpus.map((choice) => (
                <button
                  key={choice.preset.id + '-' + choice.vramGB}
                  type="button"
                  onClick={() => selectGpu(choice)}
                >
                  {choice.label}
                  <small>
                    {choice.vramGB} GB ·{' '}
                    {choice.kind === 'Laptop' && choice.vramGB !== choice.preset.vramGB
                      ? 'Capacity only'
                      : choice.kind}
                  </small>
                </button>
              ))}
              {!visibleGpus.length && (
                <p>
                  No match. Try a shorter card name or change the filter. You can enter the exact
                  VRAM after selecting a card.
                </p>
              )}
            </div>
          </>
        )}

        {step === 2 && !choosingGpu && (
          <>
            {groupedGpuSlots.map((group) => {
              const first = group.slotIndices[0];
              const choice = gpuChoice(group.preset, group.effectiveVramGB);
              const variants = gpuVariants(group.preset);
              const entered = vramInputs[first] ?? String(group.effectiveVramGB);
              const invalid = !vramGB(entered);
              return (
                <div className="rw-installed" key={first}>
                  <div className="rw-row">
                    <div>
                      <strong>{choice.label}</strong>
                      <button type="button" className="rw-link" onClick={() => setGpuTarget(group)}>
                        Change
                      </button>
                    </div>
                    <div className="rw-stepper">
                      <button
                        type="button"
                        aria-label={`Decrease quantity of ${choice.label}`}
                        onClick={() => stepQuantity(group, -1)}
                      >
                        −
                      </button>
                      <span>{group.slotIndices.length}×</span>
                      <button
                        type="button"
                        aria-label={`Increase quantity of ${choice.label}`}
                        disabled={rig.gpus.length >= MAX_GPU_SLOTS || vramInvalid}
                        onClick={() => stepQuantity(group, 1)}
                      >
                        +
                      </button>
                    </div>
                  </div>
                  <div className="rw-row">
                    <span>VRAM per card</span>
                    <label className="rw-number">
                      <input
                        type="number"
                        aria-label={`VRAM per card for ${choice.label} in GB`}
                        inputMode="decimal"
                        min={1}
                        max={4096}
                        step="any"
                        aria-invalid={invalid}
                        value={entered}
                        onChange={(event) => {
                          const input = event.target.value;
                          const next = vramGB(input);
                          if (next) {
                            const variant = variants.find((item) => item.vramGB === next);
                            updateGroup(group, variant ?? gpuChoice(group.preset, next));
                          }
                          setVramInputs((prev) => ({ ...prev, [first]: input }));
                        }}
                      />
                      GB
                    </label>
                  </div>
                  {invalid && <p role="alert">Enter a value from 1 to 4,096 GB.</p>}
                  {variants.length > 1 && (
                    <div className="rw-options" role="group" aria-label="VRAM variants">
                      {variants.map((item) => (
                        <button
                          type="button"
                          key={item.preset.id + '-' + item.vramGB}
                          aria-pressed={!invalid && item.vramGB === group.effectiveVramGB}
                          onClick={() => updateGroup(group, item)}
                        >
                          {item.vramGB} GB{item.kind === 'Laptop' ? ' Laptop' : ''}
                        </button>
                      ))}
                    </div>
                  )}
                  {group.customVramGB && !rig.gpus[first].customBandwidthGBs && !invalid && (
                    <p className="rw-muted">
                      Capacity estimate only. Speed is unavailable for this VRAM variant.
                    </p>
                  )}
                </div>
              );
            })}
            <div className="rw-row">
              <span className="rw-muted" aria-live="polite">
                {rig.gpus.length} {rig.gpus.length === 1 ? 'card' : 'cards'} ·{' '}
                {vramInvalid ? 'Check VRAM' : `${totalSelectedVramGB} GB VRAM`}
              </span>
              {rig.gpus.length < MAX_GPU_SLOTS && (
                <button
                  type="button"
                  className="tw-action tw-bordered"
                  disabled={vramInvalid}
                  onClick={() => setGpuTarget('add')}
                >
                  + Add GPU
                </button>
              )}
            </div>
            <button
              type="button"
              className="tw-primary"
              disabled={vramInvalid}
              onClick={() => goTo(3)}
            >
              Continue to RAM <ToolIcon name="arrow" />
            </button>
            <button
              type="button"
              className="rw-link"
              onClick={() => {
                updateGpus([], true);
                goTo(3);
              }}
            >
              Remove {rig.gpus.length === 1 ? 'GPU' : 'all GPUs'} and use CPU only
            </button>
          </>
        )}

        {step === 3 && (
          <>
            <div className="rw-row">
              <label htmlFor={ramId}>
                System RAM {!snapped.ramAndStorage && <span className="rw-muted">· Suggested</span>}
              </label>
              <div className="rw-number">
                <input
                  id={ramId}
                  aria-label="System RAM in GB"
                  type="number"
                  inputMode="numeric"
                  min={4}
                  max={32768}
                  step={1}
                  value={ramInput ?? String(rig.hostRamGB)}
                  aria-invalid={ramInvalid}
                  onChange={(event) => setRam(event.target.value)}
                />
                GB
              </div>
            </div>
            {ramInvalid && <p role="alert">Enter a whole number from 4 to 32,768 GB.</p>}
            <div className="rw-options rw-memory" role="group" aria-label="System RAM presets">
              {RAM_PILL_OPTIONS.map((gb) => (
                <button
                  type="button"
                  key={gb}
                  aria-pressed={!ramInvalid && rig.hostRamGB === gb}
                  onClick={() => setRam(String(gb))}
                >
                  {gb} GB
                </button>
              ))}
            </div>
            <details className="rw-details">
              <summary>
                Memory settings · {liveTopology.ramGen.toUpperCase().replace('_', '-')} ·{' '}
                {liveTopology.channels} channels
              </summary>
              <p className="rw-muted">
                Estimated bandwidth ~{Math.round(liveTopology.effectiveHostRamBwGBs)} GB/s ·{' '}
                {liveTopology.sockets} {liveTopology.sockets === 1 ? 'socket' : 'sockets'}
              </p>
              <fieldset className="rw-options">
                <legend>RAM generation</legend>
                {RAM_GEN_OPTIONS.map((gen) => (
                  <button
                    key={gen.id}
                    type="button"
                    aria-pressed={liveTopology.ramGen === gen.id}
                    onClick={() => updateRamOverride({ ramGen: gen.id })}
                  >
                    {gen.label}
                  </button>
                ))}
              </fieldset>
              <fieldset className="rw-options">
                <legend>Memory channels</legend>
                {Array.from(new Set([...CHANNEL_OPTIONS, liveTopology.channels]))
                  .sort((a, b) => a - b)
                  .map((ch) => (
                    <button
                      key={ch}
                      type="button"
                      aria-pressed={liveTopology.channels === ch}
                      onClick={() => updateRamOverride({ channels: ch })}
                    >
                      {ch}
                    </button>
                  ))}
              </fieldset>
              {(activeCpuFamily.maxSockets > 1 || liveTopology.sockets > 1) && (
                <fieldset className="rw-options">
                  <legend>CPU sockets</legend>
                  {Array.from(new Set([1, 2, liveTopology.sockets])).map((n) => (
                    <button
                      key={n}
                      type="button"
                      aria-pressed={liveTopology.sockets === n}
                      onClick={() =>
                        updateRamOverride({
                          sockets: n,
                          numaMode:
                            n === 1
                              ? 'single'
                              : rig.cpuOverrides?.numaMode === 'numa_unaware'
                                ? 'numa_unaware'
                                : 'numa_aware',
                        })
                      }
                    >
                      {n}×
                    </button>
                  ))}
                </fieldset>
              )}
            </details>
            {storageOptions}
            <button
              type="button"
              className="tw-primary"
              disabled={ramInvalid}
              onClick={() => {
                onChangeSnapped({ ...snapped, ramAndStorage: true });
                onComplete();
              }}
            >
              {continueLabel} <ToolIcon name="arrow" />
            </button>
          </>
        )}
      </div>
    </section>
  );
}

function HardwareSearch({
  label,
  placeholder,
  value,
  onChange,
  onSelect,
}: {
  label: string;
  placeholder: string;
  value: string;
  onChange: (value: string) => void;
  onSelect: () => void;
}) {
  return (
    <div className="rw-search">
      <SearchIcon />
      <input
        aria-label={label}
        type="text"
        value={value}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && value.trim() && !event.nativeEvent.isComposing) {
            event.preventDefault();
            onSelect();
          } else if (event.key === 'Escape' && value) onChange('');
        }}
      />
      {value && (
        <button type="button" aria-label="Clear search" onClick={() => onChange('')}>
          ×
        </button>
      )}
    </div>
  );
}
