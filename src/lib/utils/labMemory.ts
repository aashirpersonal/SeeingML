// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { isQwenBasalt } from './rigBasalt';
import { round2 } from './llmVramEngine';
import type { RigSimulationResult } from './rigPhysicsEngine';

/** Highest memory tier the user permits. Allowing SSD also allows RAM and device-only runs. */
export type LabMemoryPreference = 'device' | 'ram' | 'ssd';

export function getRamOffloadGB(sim: RigSimulationResult): number {
  if (sim.topology.isCpuOnlyRig || sim.topology.isUnifiedRig) return 0;
  if (sim.resolvedOffloadMode === 'cpu_only' || isQwenBasalt(sim.model, sim.engine.id))
    return round2(sim.requiredHostRamGB);
  // Expert spill is already counted on SSD. Match classifyRigPlacement's RAM total.
  const expertsInRam = Math.max(0, sim.coldExpertsGB - sim.nvmeExpertSpillGB);
  return round2(expertsInRam + sim.ramResidentTableGB + sim.ramStreamedKvGB);
}

export function getSsdSpillGB(sim: RigSimulationResult): number {
  return round2(sim.nvmeExpertSpillGB + Math.max(sim.nvmeTableGB, sim.ssdOffloadedTableGB));
}

/** Use actual placement. A resident llama.cpp setup can still hold input embeddings on the host. */
export function labMemoryTier(sim: RigSimulationResult): LabMemoryPreference {
  if (getSsdSpillGB(sim) > 0.05) return 'ssd';
  if (sim.topology.isCpuOnlyRig || sim.topology.isUnifiedRig) return 'device';
  if (
    sim.resolvedOffloadMode === 'cpu_only' ||
    sim.offloadLayersUsed > 0 ||
    sim.moeOffloadLayersUsed > 0 ||
    getRamOffloadGB(sim) > 0.05
  ) {
    return 'ram';
  }
  return 'device';
}

export function allowsLabMemory(
  sim: RigSimulationResult,
  preference: LabMemoryPreference,
): boolean {
  if (preference === 'ssd') return true;
  const tier = labMemoryTier(sim);
  return tier === 'device' || tier === preference;
}
