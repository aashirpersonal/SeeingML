// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { KvPrecisionId, LabQuantId, ModelPreset } from '@lib/utils/llmVramEngine';
import {
  simulateRigRun,
  type RigSimulationResult,
  type RigSpec,
  type SpeculativeWorkload,
} from '@lib/utils/rigPhysicsEngine';
import type { SpeculativePreference } from '@lib/utils/rigSolver';

export function contextOptions(maxContext: number, current: number): number[] {
  const values = new Set([Math.min(current, maxContext), maxContext]);
  for (let n = 1024; n < maxContext; n *= 2) values.add(n);
  return [...values].sort((a, b) => a - b);
}

export function userOptions(current: number, fixed: boolean): number[] {
  return [...new Set(fixed ? [1, current] : [1, 2, 4, 8, 16, 32, 64, current])].sort(
    (a, b) => a - b,
  );
}

export interface TuneOptions {
  pinnedQuantId: LabQuantId | null;
  pinnedKvPrecisionId: KvPrecisionId | null;
  targetContext: number;
  promptTokens: number;
  batchSize: number;
  speculativePreference: SpeculativePreference;
  speculativeWorkload: SpeculativeWorkload;
}

// Previews and committed selections must use the very same placement policy.
// Clearing the last pin restores the solver's exact placement, including its device split.
export function simulateTunedRun(
  rig: RigSpec,
  model: ModelPreset,
  baseSim: RigSimulationResult,
  options: TuneOptions,
): RigSimulationResult {
  if (!options.pinnedQuantId && !options.pinnedKvPrecisionId) return baseSim;
  const contextLength = Math.min(options.targetContext, model.maxContext);
  return simulateRigRun(rig, model, {
    ...baseSim.config,
    quantId: options.pinnedQuantId ?? baseSim.config.quantId,
    kvPrecisionId: options.pinnedKvPrecisionId ?? baseSim.config.kvPrecisionId,
    contextLength,
    promptTokens: Math.min(options.promptTokens, contextLength),
    batchSize: options.batchSize,
    offloadMode: 'auto',
    speculativeMode:
      options.speculativePreference === 'auto'
        ? baseSim.speculative.effectiveMode
        : options.speculativePreference,
    speculativeWorkload: options.speculativeWorkload,
  });
}

export function memoryMargin(sim: RigSimulationResult, omitPool = false): string {
  if (!sim.engineCompatible) return 'Unsupported setup';
  const cpu = sim.resolvedOffloadMode === 'cpu_only';
  const host = sim.cpuLlama?.host ?? sim.hostMemory;
  const failed = sim.status === 'oom';
  const hostShort =
    host?.status === 'oom' ||
    (failed && !host && sim.requiredHostRamGB > sim.topology.usableHostRamGB && !cpu);
  const pool = cpu
    ? 'RAM'
    : hostShort
      ? 'Host RAM'
      : sim.topology.isUnifiedRig
        ? 'Unified memory'
        : sim.devicePlan
          ? 'GPU ' + (sim.devicePlan.limitingSlot + 1)
          : 'VRAM';
  const hostMargin =
    host?.marginBytes != null
      ? Math.abs(host.marginBytes) / 2 ** 30
      : Math.max(0, sim.requiredHostRamGB - sim.topology.usableHostRamGB);
  const amount =
    hostShort || (sim.cpuLlama && host?.marginBytes != null)
      ? hostMargin
      : failed
        ? sim.overflowGB
        : sim.headroomGB;
  if (failed && !amount && !hostShort && !sim.devicePlan && !sim.residentMemory && !host)
    return 'Exceeds available memory';
  const size =
    amount < 0.01 && (failed || amount > 0) ? '<0.01' : String(Number(amount.toFixed(2)));
  return (omitPool && !failed ? '' : pool + ' · ') + size + ' GiB ' + (failed ? 'short' : 'free');
}

export function fitsTune(sim: RigSimulationResult) {
  return sim.engineCompatible && sim.status !== 'oom';
}

// Offer adjacent precision levels that actually fit. A manually selected format
// remains available even when a later workload change makes it too large.
export function featuredFormats(
  automatic: RigSimulationResult,
  candidates: readonly RigSimulationResult[],
  pinned: LabQuantId | null = null,
) {
  const options = candidates.filter(
    (candidate) => fitsTune(candidate) && candidate.config.quantId !== automatic.config.quantId,
  );
  const higher = options
    .filter((sim) => sim.effectiveBpw > automatic.effectiveBpw)
    .sort((a, b) => a.effectiveBpw - b.effectiveBpw)[0];
  const smaller = options
    .filter((sim) => sim.totalWeightsGB < automatic.totalWeightsGB)
    .sort((a, b) => b.totalWeightsGB - a.totalWeightsGB)[0];
  const ids = new Set<LabQuantId>();
  if (pinned && candidates.some((sim) => sim.config.quantId === pinned)) ids.add(pinned);
  if (higher) ids.add(higher.config.quantId);
  if (smaller && ids.size < 2) ids.add(smaller.config.quantId);
  return ids;
}
