// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  getCpuFamily,
  getGpuPreset,
  type CpuFamilyMatchResult,
  type CpuFamilySpec,
  type GpuPreset,
  type HostLinkSpec,
} from '@lib/utils/llmVramEngine';
import { MAX_GPU_SLOTS } from '@lib/utils/rigLabQuery';
import { defaultRig } from './deskState';
import type { RigCpuOverrides, RigSpec } from '@lib/utils/rigPhysicsEngine';
import {
  configureUnifiedRig,
  gpuSlotForChoice,
  reassignSlots,
  selectCpuFamily,
  type GpuChoice,
} from './rigSetupHardware';

export function hostGen(rig: RigSpec) {
  return rig.cpuOverrides?.hostPcieGen ?? getCpuFamily(rig.cpuFamilyId).defaultHostPcieGen;
}

export function installCpu(
  rig: RigSpec,
  cpuInstalled: boolean,
  chipLabel: string | null,
  family: CpuFamilySpec,
  match?: CpuFamilyMatchResult,
  label?: string,
) {
  const inferred: RigCpuOverrides = {
    ...(match?.inferredRamGenOverride && { ramGen: match.inferredRamGenOverride }),
    ...(match?.inferredChannelsOverride && { channels: match.inferredChannelsOverride }),
    ...(match?.inferredSocketsOverride && { sockets: match.inferredSocketsOverride }),
    ...(match?.inferredPcieGenOverride && { hostPcieGen: match.inferredPcieGenOverride }),
    // A first CPU can be installed after the user already configured RAM.
    ...(!cpuInstalled && rig.cpuOverrides),
  };
  const next = selectCpuFamily(
    cpuInstalled ? rig : null,
    chipLabel,
    family.id,
    Object.keys(inferred).length ? inferred : undefined,
    label,
  );
  const newRig = { ...rig, cpuFamilyId: family.id, cpuOverrides: next.cpuOverrides };
  return {
    chipLabel: next.chipLabel,
    rig: { ...newRig, gpus: reassignSlots(rig.gpus, hostGen(rig), hostGen(newRig)) },
  };
}

export function installCard(rig: RigSpec, choice: GpuChoice, index: number): RigSpec {
  const slots = rig.gpus.filter((g) => !getGpuPreset(g.gpuId).isCpuOnly);
  const target = Math.min(index, slots.length);
  if (target < 0 || target >= MAX_GPU_SLOTS) return rig;
  slots[target] = gpuSlotForChoice(choice, hostGen(rig), target, slots[target]);
  return { ...rig, gpus: slots };
}

export function availableLink(rig: RigSpec, gpu: GpuPreset, link: HostLinkSpec): boolean {
  if (link.id === 'unified_soc') return false;
  if (link.id === 'nvlink_c2c') return gpu.id === 'dgx-station-gb300';
  if (link.id === 'nvlink_4_5') return gpu.supportsNvlink;
  if (link.isExternalEgpu) return true;
  const direct = /^pcie(\d)_x(\d+)$/.exec(link.id);
  return Boolean(
    direct && +direct[1] <= Math.min(hostGen(rig), gpu.pcieGen) && +direct[2] <= gpu.pcieMaxLanes,
  );
}

export function pcFromUnified(rig: RigSpec): RigSpec {
  return {
    ...defaultRig,
    storageTier: rig.storageTier,
    electricityUsdPerKwh: rig.electricityUsdPerKwh,
  };
}

export function nodeCounts(chip: GpuPreset) {
  const max = Math.min(chip.maxClusterNodes ?? MAX_GPU_SLOTS, MAX_GPU_SLOTS);
  return Array.from({ length: max }, (_, i) => i + 1).filter(
    (n) => n === 1 || !chip.validClusterCounts || chip.validClusterCounts.includes(n),
  );
}

export function installUnified(rig: RigSpec, current: GpuPreset | null, chip: GpuPreset) {
  const samePlatform = current && Boolean(current.isAppleSilicon) === Boolean(chip.isAppleSilicon);
  const count = samePlatform && nodeCounts(chip).includes(rig.gpus.length) ? rig.gpus.length : 1;
  return configureUnifiedRig(rig, current, chip, count);
}
