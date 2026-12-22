// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { LabSetup, LabUseCase } from '@lib/utils/rigLabQuery';
import type { ResolvedGpuSlot, ResolvedRigTopology, RigSpec } from '@lib/utils/rigPhysicsEngine';
import { getGpuPreset, formatContextLabel } from '@lib/utils/llmVramEngine';
import { gpuChoice } from './rigSetupHardware';

export type Workload = Pick<
  LabSetup,
  'useCase' | 'targetContext' | 'batchSize' | 'memoryPreference' | 'selectedRecipeRole'
>;
export const tasks: Record<LabUseCase, string> = {
  general: 'General',
  chat: 'Chat',
  coding: 'Coding',
  reasoning: 'Reasoning',
  documents: 'Documents',
};
export const goals = {
  balanced: 'Balanced',
  max_speed: 'Speed',
  best_quality: 'Quality',
  max_context: 'Max context',
};
export const memoryLabels = { device: 'GPU only', ram: 'GPU + RAM', ssd: 'GPU + RAM + SSD' };

export function capacityOnly(rig: RigSpec) {
  return rig.gpus.some(
    (g) =>
      g.customVramGB != null &&
      g.customVramGB !== getGpuPreset(g.gpuId).vramGB &&
      !g.customBandwidthGBs,
  );
}
export function slotName(slot: ResolvedGpuSlot) {
  const { gpu, rawVramGB } = slot;
  return rawVramGB === gpu.vramGB
    ? gpu.shortName
    : gpuChoice(gpu, rawVramGB).label + ' (' + rawVramGB + ' GB)';
}
export function hardwareName(topology: ResolvedRigTopology) {
  if (topology.isCpuOnlyRig) return 'CPU only';
  const names = topology.activeGpuSlots.map(slotName);
  if (!names.length) return topology.cpuFamily.shortLabel;
  if (names.length === 1) return names[0];
  return names.every((name) => name === names[0])
    ? names.length + '× ' + names[0]
    : names[0] + ' + ' + (names.length - 1) + ' more';
}
export function contextName(tokens: number) {
  // Keep selectable lengths exact. A rounded label can hide a custom value
  // beside a preset or a slightly larger model limit (e.g. 262,400 vs 256K).
  const unit = tokens >= 1048576 ? 1048576 : 1024;
  return tokens % unit === 0
    ? formatContextLabel(tokens)
    : tokens.toLocaleString('en-US') + ' tokens';
}
