// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { getGpuPreset } from '@lib/utils/llmVramEngine';
import type { RigSpec } from '@lib/utils/rigPhysicsEngine';
import { rigPlatformIssue } from '@lib/utils/rigPlatform';
import type { LabMemoryPreference } from '@lib/utils/labMemory';
import { reassignSlots } from './rigSetupHardware';

export type SlotKind = 'cpu' | 'gpu' | 'storage' | 'ram' | 'unified';
export type SlotFlags = Record<Exclude<SlotKind, 'unified'> | 'os', boolean> & {
  // An inferred Linux installation on a DGX is valid only for that platform.
  autoOS?: boolean;
};
export const emptySlots: SlotFlags = {
  os: false,
  cpu: false,
  gpu: false,
  ram: false,
  storage: false,
};
export const fullSlots: SlotFlags = { os: true, cpu: true, gpu: true, ram: true, storage: true };
export const partLabels = {
  gpu: 'GPU',
  cpu: 'CPU',
  ram: 'RAM',
  storage: 'Storage',
  unified: 'Mac or AI box',
};
export const defaultRig: RigSpec = {
  cpuFamilyId: 'modern_standard',
  osEnv: 'windows_wddm',
  gpus: [],
  hostRamGB: 32,
  storageTier: 'nvme4',
  electricityUsdPerKwh: 0.16,
};

// An explicit CPU-only choice is different from a GPU socket nobody has touched.
export function missingParts(slots: SlotFlags, memory: LabMemoryPreference) {
  return (['gpu', 'os', 'cpu', 'ram', 'storage'] as const).filter(
    (key) => !slots[key] && (key !== 'storage' || memory === 'ssd'),
  );
}

function confirmedOS(slots: SlotFlags, previous: RigSpec, next: RigSpec) {
  // CPU-only PCs have no graphics device for rigPlatformIssue to check.
  if (!slots.os || slots.autoOS || previous.osEnv === 'macos_metal') return undefined;
  const osEnv = previous.osEnv;
  return rigPlatformIssue({ ...next, osEnv }) ? undefined : osEnv;
}

function leaveUnified(slots: SlotFlags, previous: RigSpec, next: RigSpec, computeChosen: boolean) {
  const osEnv = confirmedOS(slots, previous, next);
  return {
    rig: { ...next, osEnv: osEnv ?? defaultRig.osEnv },
    slots: { ...emptySlots, gpu: computeChosen, os: !!osEnv, storage: slots.storage },
  };
}

// A compute change can replace three separate components with a unified system.
export function withInstalled(slots: SlotFlags, part: SlotKind, next: RigSpec, previous: RigSpec) {
  const gpu = next.gpus[0] && getGpuPreset(next.gpus[0].gpuId);
  if (gpu?.isUnified) {
    const selected = confirmedOS(slots, previous, next);
    const inferLinux = gpu.id === 'dgx-spark-128' && !selected;
    const osEnv = gpu.isAppleSilicon
      ? 'macos_metal'
      : inferLinux
        ? 'linux_headless'
        : (selected ?? next.osEnv);
    return {
      rig: osEnv === next.osEnv ? next : { ...next, osEnv },
      slots: {
        ...fullSlots,
        storage: slots.storage || part === 'storage',
        os: !!(gpu.isAppleSilicon || inferLinux || selected),
        ...(inferLinux && { autoOS: true }),
      },
    };
  }
  if (previous.gpus[0] && getGpuPreset(previous.gpus[0].gpuId).isUnified) {
    return leaveUnified(slots, previous, next, true);
  }
  return { rig: next, slots: { ...slots, [part]: true } };
}

export function withoutPart(
  rig: RigSpec,
  slots: SlotFlags,
  part: SlotKind,
  index: number,
  hostGen: 3 | 4 | 5,
) {
  const next = { ...rig };
  const flags = { ...slots };
  if (part === 'unified') {
    const pc = {
      ...defaultRig,
      storageTier: rig.storageTier,
      electricityUsdPerKwh: rig.electricityUsdPerKwh,
    };
    return leaveUnified(slots, rig, pc, false);
  }
  flags[part] = false;
  if (part === 'cpu') {
    next.gpus = reassignSlots(rig.gpus, hostGen, 4);
    next.cpuFamilyId = defaultRig.cpuFamilyId;
    next.cpuOverrides = undefined;
  }
  if (part === 'gpu') {
    next.gpus = reassignSlots(rig.gpus, hostGen, hostGen, index);
    flags.gpu = next.gpus.length > 0;
  }
  if (part === 'ram') {
    next.hostRamGB = defaultRig.hostRamGB;
  }
  if (part === 'storage') next.storageTier = defaultRig.storageTier;
  return { rig: next, slots: flags };
}
