// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { ModelPreset } from '@lib/utils/llmVramEngine';
import type { LabUseCase } from '@lib/utils/rigLabQuery';
import { contextName } from './labWorkflow';
import { labMemoryTier } from '@lib/utils/labMemory';
import { getRecipeConfigKey, type RigSimulationResult } from '@lib/utils/rigPhysicsEngine';
import {
  compareRankedModels,
  type Mode2RankResult,
  type RankedModelEntry,
  type RecipeRole,
} from '@lib/utils/rigSolver';

export type CatalogUse = LabUseCase;
export type CatalogSort = 'recommended' | 'speed' | 'context' | 'size';

export type CatalogIssue =
  | Mode2RankResult['unavailable'][number]
  | { model: ModelPreset; reason: string; blockedBy: 'workload' }
  | {
      model: ModelPreset;
      reason: string;
      blockedBy: 'context';
      simulation: RigSimulationResult;
    };

export function groupRankedModels(result: Mode2RankResult) {
  const groups = {
    device: [] as RankedModelEntry[],
    ram: [] as RankedModelEntry[],
    ssd: [] as RankedModelEntry[],
    unavailable: result.unavailable.map(
      (issue): CatalogIssue =>
        issue.model.gguf && result.options.batchSize > 1
          ? {
              model: issue.model,
              reason:
                'This GGUF file supports one user in the Lab. Set concurrent users to 1 to test it.',
              blockedBy: 'workload',
            }
          : issue.model.maxContext < result.options.targetContext
            ? {
                model: issue.model,
                reason: `This model supports up to ${contextName(issue.model.maxContext)} context. ${issue.reason}`,
                blockedBy: 'workload',
              }
            : issue,
    ),
  };

  // A model can be feasible at its native limit but fail the requested workload.
  // Keep that configuration available for a deliberate, labelled handoff only.
  for (const entry of [...result.fitsInVram, ...result.unlockedByStreaming]) {
    const { simulation } = entry.bestRecipe;
    const tested = simulation.config.contextLength;
    if (tested < result.options.targetContext) {
      groups.unavailable.push({
        model: entry.model,
        blockedBy: 'context',
        reason: `This model supports up to ${contextName(tested)} context. You requested ${contextName(result.options.targetContext)}.`,
        simulation,
      });
    } else {
      groups[labMemoryTier(simulation)].push(entry);
    }
  }
  return groups;
}

// An architecture import or a capacity estimate has no grounded throughput figure.
export function canShowSpeed(model: ModelPreset, capacityOnly: boolean) {
  return !capacityOnly && (!model.sourceKind || !!model.gguf || !!model.basalt);
}

export interface CatalogPreferences {
  readonly goal: RecipeRole | 'balanced';
  readonly useCase: CatalogUse;
  readonly capacityOnly: boolean;
  readonly minContext: number;
  readonly minSpeed: number;
}

export function matchesThresholds(sim: RigSimulationResult, prefs: CatalogPreferences) {
  return (
    sim.maxSafeContextTokens >= prefs.minContext &&
    (prefs.capacityOnly ||
      !prefs.minSpeed ||
      (canShowSpeed(sim.model, false) && sim.estimatedTokPerSec >= prefs.minSpeed))
  );
}

export function useMatch(sim: RigSimulationResult, useCase: CatalogUse) {
  switch (useCase) {
    case 'coding':
    case 'reasoning':
      return sim.model.useCases.includes(useCase);
    case 'chat':
      return sim.model.useCases.includes('general');
    case 'documents':
      return sim.maxSafeContextTokens >= Math.max(32768, sim.config.contextLength);
    default:
      return false;
  }
}

export function compareEntries(
  a: RankedModelEntry,
  b: RankedModelEntry,
  prefs: CatalogPreferences,
  sort: CatalogSort,
) {
  const left = a.bestRecipe.simulation;
  const right = b.bestRecipe.simulation;
  if (sort === 'size') return b.model.totalParamsB - a.model.totalParamsB;
  if (sort === 'context') return right.maxSafeContextTokens - left.maxSafeContextTokens;
  if (sort === 'speed' && !prefs.capacityOnly) {
    const speed = (sim: RigSimulationResult) =>
      canShowSpeed(sim.model, false) ? sim.estimatedTokPerSec : -1;
    return speed(right) - speed(left);
  }

  const match = Number(useMatch(right, prefs.useCase)) - Number(useMatch(left, prefs.useCase));
  if (match) return match;
  if (prefs.capacityOnly) {
    const context =
      prefs.goal === 'max_context' ? right.maxSafeContextTokens - left.maxSafeContextTokens : 0;
    return context || b.qualityScore - a.qualityScore || a.model.name.localeCompare(b.model.name);
  }
  // Keep the default balanced order across models. The separate Fastest pick
  // lets a user choose pure speed without relegating all larger models.
  return compareRankedModels(a, b, prefs.goal === 'balanced' ? undefined : prefs.goal);
}

export interface CatalogPick {
  readonly labels: string[];
  readonly simulation: RigSimulationResult;
}

export function catalogPicks(entries: readonly RankedModelEntry[], prefs: CatalogPreferences) {
  const picks = new Map<string, CatalogPick>();
  function add(label: string, sim: RigSimulationResult | undefined) {
    if (!sim) return;
    const key = [
      sim.model.id,
      getRecipeConfigKey(sim),
      sim.config.offloadTables,
      sim.config.kvStreaming,
    ].join('/');
    const existing = picks.get(key);
    if (existing) existing.labels.push(label);
    else picks.set(key, { labels: [label], simulation: sim });
  }

  // Speed and quality winners can use a different recipe (and memory tier) to
  // the one in the table. Recheck filters on the exact recipe being opened.
  // Prefer task-specific models when available. A search can still return a
  // different family, and its fitting configurations should remain actionable.
  const matches = entries.filter((entry) => useMatch(entry.bestRecipe.simulation, prefs.useCase));
  const suitable = matches.length ? matches : entries;
  const visible = [...suitable].sort((a, b) => compareEntries(a, b, prefs, 'recommended'));
  const fastest = visible
    .map((entry) => entry.fastestRecipe.simulation)
    .filter((sim) => canShowSpeed(sim.model, prefs.capacityOnly) && matchesThresholds(sim, prefs))
    .sort((a, b) => b.estimatedTokPerSec - a.estimatedTokPerSec)[0];
  const quality = visible
    .filter((entry) => matchesThresholds(entry.qualityRecipe.simulation, prefs))
    .sort((a, b) => b.qualityScore - a.qualityScore)[0]?.qualityRecipe.simulation;
  if (prefs.goal === 'max_context' || (prefs.capacityOnly && !quality)) {
    const longest = [...visible].sort((a, b) => compareEntries(a, b, prefs, 'context'))[0];
    add('Most context', longest?.bestRecipe.simulation);
  }
  if (prefs.goal === 'best_quality' || prefs.capacityOnly) add('Highest quality', quality);
  if (!prefs.capacityOnly) {
    const balanced = { ...prefs, goal: 'balanced' as const };
    const overall = [...visible].sort((a, b) => compareEntries(a, b, balanced, 'recommended'))[0];
    if (prefs.goal === 'max_speed') add('Fastest', fastest);
    add('Best overall', overall?.bestRecipe.simulation);
    if (prefs.goal !== 'max_speed') add('Fastest', fastest);
  }
  if (prefs.goal !== 'best_quality' && !prefs.capacityOnly) add('Highest quality', quality);
  return [...picks.values()];
}
