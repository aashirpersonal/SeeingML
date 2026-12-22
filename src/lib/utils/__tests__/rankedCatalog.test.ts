// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_PRESETS } from '../llmVramEngine';
import { RIG_ARCHETYPE_PRESETS, rankModelsForRig } from '../rigSolver';
import {
  canShowSpeed,
  catalogPicks,
  compareEntries,
  groupRankedModels,
  matchesThresholds,
  useMatch,
} from '../../../components/tools/rig-lab/rankedCatalog';

const rig = RIG_ARCHETYPE_PRESETS.find((item) => item.id === 'gaming-pc-rtx4090')!.rig;
const model = (id: string) => MODEL_PRESETS.find((item) => item.id === id)!;
const options = { targetContext: 16384, batchSize: 2, promptTokens: 1200 };
const prefs = {
  useCase: 'general',
  goal: 'max_speed',
  capacityOnly: false,
  minSpeed: 0,
  minContext: 0,
} as const;

test('the safe-context filter never changes the run, and a shorter native limit is a separate option', () => {
  const llama = model('llama-3.1-8b');
  const limited = { ...llama, id: 'limit-8k', maxContext: 8192 };
  const groups = groupRankedModels(rankModelsForRig(rig, [llama, limited], options));
  assert.equal(groups.device.length, 1);
  const { simulation } = groups.device[0].bestRecipe;
  assert.ok(matchesThresholds(simulation, { ...prefs, minContext: 8192 }));
  assert.ok(
    !matchesThresholds(simulation, { ...prefs, minContext: simulation.maxSafeContextTokens + 1 }),
  );
  assert.equal(simulation.config.contextLength, options.targetContext);
  assert.equal(simulation.config.promptTokens, options.promptTokens);
  assert.equal(simulation.config.batchSize, options.batchSize);
  const [short] = groups.unavailable;
  assert.equal(short.blockedBy, 'context');
  assert.equal(short.simulation.config.contextLength, 8192);
  assert.equal(short.model, limited);
});

test('recommendation actions use exact simulations, including alternate recipes and filter limits', () => {
  const groups = groupRankedModels(rankModelsForRig(rig, [model('llama-3.1-8b')], options));
  const [row] = groups.device;
  const picks = catalogPicks(groups.device, prefs);
  assert.equal(
    picks.find((pick) => pick.labels.includes('Best overall'))?.simulation,
    row.bestRecipe.simulation,
  );
  assert.equal(
    picks.find((pick) => pick.labels.includes('Fastest'))?.simulation,
    row.fastestRecipe.simulation,
  );
  assert.equal(
    picks.find((pick) => pick.labels.includes('Highest quality'))?.simulation,
    row.qualityRecipe.simulation,
  );
  const minContext = row.qualityRecipe.simulation.maxSafeContextTokens + 1;
  if (row.bestRecipe.simulation.maxSafeContextTokens >= minContext) {
    assert.ok(
      catalogPicks(groups.device, { ...prefs, minContext }).every(
        (pick) => pick.simulation.maxSafeContextTokens >= minContext,
      ),
    );
  }
});

test('task matches come first without removing alternatives from the model list', () => {
  const llama = model('llama-3.1-8b');
  const coder = { ...llama, id: 'coder', useCases: ['coding'] as const };
  const general = { ...llama, id: 'chat', useCases: ['general'] as const };
  const { device } = groupRankedModels(rankModelsForRig(rig, [coder, general], options));
  for (const useCase of ['coding', 'chat'] as const) {
    const task = { ...prefs, useCase };
    const sorted = [...device].sort((a, b) => compareEntries(a, b, task, 'recommended'));
    assert.equal(sorted.length, 2);
    assert.ok(useMatch(sorted[0].bestRecipe.simulation, useCase));
    assert.ok(!useMatch(sorted[1].bestRecipe.simulation, useCase));
    const picks = catalogPicks(device, task);
    assert.ok(picks.length);
    assert.ok(picks.every((pick) => useMatch(pick.simulation, useCase)));
  }
});

test('capacity-only rigs and architecture-only imports never get fastest picks', () => {
  const llama = model('llama-3.1-8b');
  for (const capacityOnly of [true, false]) {
    const candidate = capacityOnly ? llama : { ...llama, sourceKind: 'hub-config' as const };
    const { device } = groupRankedModels(rankModelsForRig(rig, [candidate], options));
    assert.equal(canShowSpeed(candidate, capacityOnly), false);
    const picks = catalogPicks(device, { ...prefs, capacityOnly });
    assert.ok(picks.some((pick) => pick.labels.includes('Highest quality')));
    assert.ok(!picks.some((pick) => pick.labels.includes('Fastest')));
  }
});

test('speed and balanced priorities put the corresponding recommendation first', () => {
  const { device } = groupRankedModels(
    rankModelsForRig(rig, [model('llama-3.1-8b'), model('qwen-3-32b')], options),
  );
  assert.ok(device.length > 0);
  for (const [goal, label] of [
    ['max_speed', 'Fastest'],
    ['balanced', 'Best overall'],
    ['best_quality', 'Highest quality'],
  ] as const) {
    const [first] = catalogPicks(device, { ...prefs, goal });
    assert.equal(first.labels[0], label);
  }
});
