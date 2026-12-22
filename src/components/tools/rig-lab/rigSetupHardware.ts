// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import {
  GPU_PRESETS,
  getGpuPreset,
  type ClusterInterconnectId,
  type CpuFamilyId,
  type GpuPreset,
  type HostLinkId,
} from '@lib/utils/llmVramEngine';
import type { RigCpuOverrides, RigGpuSlot, RigSpec } from '@lib/utils/rigPhysicsEngine';

export function cleanShortChip(name: string): string {
  return name.replace(/\s*\(\d+\s*GB\)\s*$/i, '').trim();
}

function compactNorm(str: string): string {
  return str.toLowerCase().replace(/[^a-z0-9]+/g, '');
}

export function matchesSearchQuery(query: string, haystack: string): boolean {
  const hay = compactNorm(haystack);
  const tokens = query
    .toLowerCase()
    .split(/[\s/_,-]+|(?<=[a-z])(?=\d)/)
    .filter(Boolean);
  return tokens.every((token) => hay.includes(compactNorm(token)));
}

export type GpuFilter = 'All' | 'Desktop' | 'Laptop';
export interface GpuChoice {
  readonly preset: GpuPreset;
  readonly label: string;
  readonly vramGB: number;
  readonly kind: 'Desktop' | 'Laptop' | 'Workstation' | 'Server';
}

// Alternate capacities have no independent performance profile in the catalog.
const capacityVariants: Readonly<Record<string, readonly number[]>> = {
  'rtx-4060-ti-16': [8],
  'rtx-3060-12': [8, 6],
};

export function gpuChoice(preset: GpuPreset, vramGB = preset.vramGB): GpuChoice {
  const laptop3060 = preset.id === 'rtx-3060-12' && vramGB === 6;
  const label = cleanShortChip(preset.shortName) + (laptop3060 ? ' Laptop' : '');
  const kind =
    laptop3060 || preset.formFactor === 'laptop'
      ? 'Laptop'
      : preset.formFactor === 'desktop'
        ? 'Desktop'
        : preset.formFactor === 'workstation'
          ? 'Workstation'
          : 'Server';
  return { preset, label, kind, vramGB };
}

const choices = GPU_PRESETS.filter(
  (gpu) => !gpu.isCpuOnly && !gpu.isUnified && !gpu.isAppleSilicon,
).flatMap((gpu) =>
  [gpu.vramGB, ...(capacityVariants[gpu.id] ?? [])].map((gb) => gpuChoice(gpu, gb)),
);

const popular = [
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

export function findGpuChoices(query: string, filter: GpuFilter): GpuChoice[] {
  const search = query
    .trim()
    .replace(/\b(geforce|gpu|graphics|card)\b/gi, ' ')
    .replace(/(\d+)\s+gb\b/gi, '$1GB');
  const size = search.match(/\b(\d+)gb\b/i);
  const rank = (choice: GpuChoice) => {
    if (search && compactNorm(choice.label) === compactNorm(search)) return -2;
    if (search && compactNorm(choice.label).endsWith(compactNorm(search))) return -1;
    const idx = popular.indexOf(choice.preset.id);
    return idx < 0 ? popular.length : idx;
  };
  return choices
    .filter(({ preset, label, kind, vramGB }) => {
      if (size && Number(size[1]) !== vramGB) return false;
      if (filter !== 'All' && filter !== kind) return false;
      const tags = kind === 'Laptop' ? 'mobile notebook' : '';
      return matchesSearchQuery(
        search,
        `${label} ${vramGB}GB ${kind} ${tags} ${preset.vendor} ${preset.arch} ${preset.category}`,
      );
    })
    .sort((a, b) => rank(a) - rank(b));
}

export function gpuVariants(preset: GpuPreset): GpuChoice[] {
  const name = cleanShortChip(preset.shortName);
  return choices
    .filter((item) => cleanShortChip(item.preset.shortName) === name)
    .sort((a, b) => a.vramGB - b.vramGB);
}

export function capacityGB(value: string, limit: number, minimum = 1): number | undefined {
  const gb = Number(value);
  return /^\d+$/.test(value) && gb >= minimum && gb <= limit ? gb : undefined;
}

type Generation = 3 | 4 | 5;

export function defaultDiscreteLink(
  gpu: GpuPreset,
  hostPcieGen: Generation,
  slotIndex: number,
): HostLinkId {
  if (gpu.isUnified || gpu.isCpuOnly) return 'unified_soc';
  if (gpu.id === 'dgx-station-gb300') return 'nvlink_c2c';
  const gen = Math.min(gpu.pcieGen, hostPcieGen);
  const lanes = Math.min(gpu.pcieMaxLanes, slotIndex === 0 ? 16 : 8);
  if (gen === 5) return lanes >= 16 ? 'pcie5_x16' : 'pcie5_x8';
  if (gen === 4) return lanes >= 16 ? 'pcie4_x16' : lanes >= 8 ? 'pcie4_x8' : 'pcie4_x4';
  return lanes >= 16 ? 'pcie3_x16' : lanes >= 8 ? 'pcie3_x8' : 'pcie3_x4';
}

export function gpuSlotForChoice(
  choice: GpuChoice,
  hostPcieGen: Generation,
  index: number,
  previous?: RigGpuSlot,
): RigGpuSlot {
  const slot =
    previous?.gpuId === choice.preset.id
      ? previous
      : {
          gpuId: choice.preset.id,
          linkType: defaultDiscreteLink(choice.preset, hostPcieGen, index),
          isDisplayPrimary: previous ? previous.isDisplayPrimary : index === 0,
        };
  return {
    ...slot,
    customVramGB: choice.vramGB !== choice.preset.vramGB ? choice.vramGB : undefined,
  };
}

// A user may search the same chip again using a shorter name (e.g. 5800H).
function chipName(label: string): string {
  return compactNorm(
    label
      .split(' (')[0]
      .replace(/^(?:amd\s+|intel\s+)?(?:ryzen\s+\d\s+|epyc\s+|core\s+|xeon\s+)?/i, ''),
  );
}

export function selectCpuFamily(
  previous: RigSpec | null,
  previousLabel: string | null,
  familyId: CpuFamilyId,
  overrides?: RigCpuOverrides,
  label?: string | null,
) {
  const sameCpu =
    previous?.cpuFamilyId === familyId &&
    (!label || !previousLabel || chipName(previousLabel) === chipName(label));
  return {
    chipLabel: label ?? (sameCpu ? previousLabel : null),
    cpuOverrides:
      sameCpu && previous.cpuOverrides ? { ...overrides, ...previous.cpuOverrides } : overrides,
  };
}

export function configureUnifiedRig(
  rig: RigSpec,
  current: GpuPreset | null,
  chip: GpuPreset,
  count: number,
  link?: ClusterInterconnectId,
): RigSpec {
  const sameDevice = current?.id === chip.id;
  const samePlatform = current && Boolean(current.isAppleSilicon) === Boolean(chip.isAppleSilicon);
  const interconnect = link ?? (samePlatform ? rig.clusterInterconnect : undefined);
  if (sameDevice && rig.gpus.length === count) {
    return link === undefined ? rig : { ...rig, clusterInterconnect: link };
  }
  const gpus = Array.from({ length: count }, (_, index) => {
    if (sameDevice && rig.gpus[index]) return rig.gpus[index];
    return { gpuId: chip.id, linkType: 'unified_soc' as const, isDisplayPrimary: index === 0 };
  });
  if (sameDevice) {
    return {
      ...rig,
      gpus,
      hostRamGB: Math.round(
        gpus.reduce((sum, slot) => sum + (slot.customVramGB ?? getGpuPreset(slot.gpuId).vramGB), 0),
      ),
      clusterInterconnect: count > 1 ? interconnect : undefined,
    };
  }
  const preserveWindows =
    samePlatform && rig.osEnv === 'windows_wddm' && chip.id !== 'dgx-spark-128';
  return {
    ...rig,
    osEnv: chip.isAppleSilicon
      ? 'macos_metal'
      : preserveWindows || rig.osEnv === 'linux_desktop'
        ? rig.osEnv
        : 'linux_headless',
    cpuFamilyId: 'modern_standard',
    cpuOverrides:
      chip.id === 'dgx-spark-128'
        ? { ramGen: 'lpddr5x', channels: 8, customRamBwGBs: chip.bandwidthGBs }
        : undefined,
    hostRamGB: chip.vramGB * count,
    clusterInterconnect: count > 1 ? interconnect : undefined,
    unifiedOverride: samePlatform ? rig.unifiedOverride : undefined,
    gpus,
  };
}

export function vramGB(value: string): number | undefined {
  const size = Number(value);
  return /^\d+(?:\.\d+)?$/.test(value) && size >= 1 && size <= 4096 ? size : undefined;
}

// Only reassign inferred links. A custom link and explicit display assignment travel with the GPU.
export function reassignSlots(
  slots: readonly RigGpuSlot[],
  oldGen: Generation,
  nextGen: Generation,
  removeIndex?: number,
): RigGpuSlot[] {
  const kept = slots.filter((_, idx) => idx !== removeIndex);
  const promote =
    removeIndex !== undefined &&
    !kept.some((slot) => slot.isDisplayPrimary) &&
    (slots[removeIndex]?.isDisplayPrimary ?? removeIndex === 0);
  return kept.map((slot, idx) => {
    const oldIdx = removeIndex !== undefined && idx >= removeIndex ? idx + 1 : idx;
    const gpu = getGpuPreset(slot.gpuId);
    const inferred = slot.linkType === defaultDiscreteLink(gpu, oldGen, oldIdx);
    return {
      ...slot,
      ...(inferred ? { linkType: defaultDiscreteLink(gpu, nextGen, idx) } : {}),
      ...(promote && idx === 0 ? { isDisplayPrimary: true } : {}),
    };
  });
}
