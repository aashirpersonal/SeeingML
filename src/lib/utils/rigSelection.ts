// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { KV_PRECISIONS, LAB_QUANT_FORMATS } from './llmVramEngine';
import {
  getRecipeConfigKey,
  INFERENCE_ENGINE_CATALOG,
  simulateRigRun,
  type RigRunConfig,
  type RigSimulationResult,
} from './rigPhysicsEngine';
import type { LabSetup } from './rigLabQuery';
import type { Mode1SolveResult, RuntimeComparisonRow } from './rigSolver';

// The catalogue can return a configuration outside the solver's top candidates.
// Only replay validated inputs. A saved throughput or launch string is never authoritative.
function savedConfig(key: string, contextLength: number): RigRunConfig | undefined {
  const [id, quant, kv, placement, spec] = key.split('|');
  const engine = INFERENCE_ENGINE_CATALOG.find((e) => e.id === id);
  const quantId = quant === 'native' ? 'native' : LAB_QUANT_FORMATS.find((q) => q.id === quant)?.id;
  const kvPrecisionId = KV_PRECISIONS.find((k) => k.id === kv)?.id;
  if (
    !engine ||
    !quantId ||
    !kvPrecisionId ||
    (spec !== 'mtp' && spec !== 'dflash' && spec !== 'off') ||
    (placement !== 'cpu_only' &&
      placement !== 'layer_offload' &&
      placement !== 'vram_only' &&
      placement !== 'moe_cache' &&
      placement !== 'moe_cpu_offload')
  )
    return;
  return {
    engineId: engine.id,
    quantId,
    kvPrecisionId,
    contextLength,
    offloadMode: placement,
    speculativeMode: spec,
  };
}

// Legacy links without placement flags keep the existing solver lookup path.
export function restoreManualConfig(setup: LabSetup): RigRunConfig | null {
  const { selectedCandidateKey, candidatePlacement, targetContext } = setup;
  if (!selectedCandidateKey) return null;
  const config = savedConfig(selectedCandidateKey, targetContext);
  if (!config) return null;
  // The key records the resolved placement. Clearing a separate expert pin
  // should release that placement, including after a shared-link replay.
  const pinned = config.engineId === 'llamacpp' && setup.rig.cpuExpertLayers !== undefined;
  if (!candidatePlacement && !pinned) return null;
  return {
    ...config,
    offloadMode: pinned ? 'auto' : config.offloadMode,
    offloadTables: candidatePlacement?.offloadTables,
    kvStreaming: candidatePlacement?.kvStreaming,
    promptTokens: Math.min(setup.promptTokens, targetContext),
    batchSize: setup.batchSize,
    speculativeWorkload: setup.speculativeWorkload,
  };
}

export function manualRuntime(
  solution: Mode1SolveResult,
  rows: readonly RuntimeComparisonRow[],
  key: string,
  requested?: RigRunConfig | null,
): RigSimulationResult | null {
  const { options, topology, model } = solution;
  const { targetContext, promptTokens, batchSize, speculativePreference, speculativeWorkload } =
    options;
  const exact =
    rows.find((row) => row.bestSimulation && getRecipeConfigKey(row.bestSimulation) === key)
      ?.bestSimulation ?? solution.allCandidates.find((sim) => getRecipeConfigKey(sim) === key);
  if (!requested && exact) return exact;
  const config = requested ?? savedConfig(key, targetContext);
  if (!config) return null;

  const newLoad =
    config.contextLength !== targetContext ||
    (config.batchSize ?? 1) !== batchSize ||
    config.promptTokens !== promptTokens ||
    config.speculativeWorkload !== speculativeWorkload;
  // Re-evaluate the chosen engine for the current workload. Placement can
  // adapt to new memory pressure without replacing the user's runtime.
  const automatic = rows.find((row) => row.engine.id === config.engineId)?.bestSimulation;
  return simulateRigRun(topology.rig, model, {
    ...config,
    contextLength: targetContext,
    promptTokens,
    batchSize,
    offloadMode: newLoad && requested ? 'auto' : config.offloadMode,
    speculativeMode:
      speculativePreference === 'auto'
        ? newLoad && requested
          ? (automatic?.speculative.effectiveMode ?? config.speculativeMode)
          : config.speculativeMode
        : speculativePreference,
    speculativeWorkload,
  });
}

export function fasterAlternative(
  active: RigSimulationResult,
  rows: readonly RuntimeComparisonRow[],
  includeSameEngine = false,
): RigSimulationResult | null {
  if (!active.engineCompatible || active.status === 'oom') return null;
  let best: RigSimulationResult | null = null;
  for (const row of rows) {
    const sim = row.bestSimulation;
    if (
      !row.fits ||
      !sim?.engineCompatible ||
      sim.status === 'oom' ||
      (!includeSameEngine && sim.engine.id === active.engine.id)
    )
      continue;
    if (
      sim.config.contextLength !== active.config.contextLength ||
      (sim.config.batchSize ?? 1) !== (active.config.batchSize ?? 1) ||
      sim.config.promptTokens !== active.config.promptTokens
    )
      continue;
    if (sim.estimatedTokPerSec > (best ?? active).estimatedTokPerSec) best = sim;
  }
  return best;
}
