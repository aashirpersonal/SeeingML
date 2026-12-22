// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { allowsLabMemory, labMemoryTier } from '../labMemory';
import { MODEL_PRESETS } from '../llmVramEngine';
import { classifyRigPlacement } from '../rigPhysicsEngine';
import {
  RIG_ARCHETYPE_PRESETS,
  compareAllRuntimesForRig,
  compareRankedModels,
  rankModelsForRig,
  solveOptimalRecipes,
} from '../rigSolver';

const rig = (id: string) => RIG_ARCHETYPE_PRESETS.find((p) => p.id === id)!.rig;
const model = (id: string) => MODEL_PRESETS.find((m) => m.id === id)!;
const laptop = rig('budget-laptop-rtx4060');
const desktop = rig('gaming-pc-rtx4090');
const small = model('llama-3.1-8b');
const experts = model('gpt-oss-20b');
const heavy = model('qwen-4-35b-a3b');
const workload = { targetContext: 16384 };

test('single-pool rigs count CPU RAM or unified memory as device memory', () => {
  for (const id of ['cpu-only-pc-32g', 'mac-studio-m4-max-128']) {
    const result = rankModelsForRig(rig(id), [small], { ...workload, memoryPreference: 'device' });
    assert.equal(result.fitsInVram.length, 1);
    const sim = result.fitsInVram[0].bestRecipe.simulation;
    assert.equal(labMemoryTier(sim), 'device');
    assert.equal(labMemoryTier({ ...sim, nvmeTableGB: 2 }), 'ssd');
    assert.equal(allowsLabMemory({ ...sim, nvmeTableGB: 2 }, 'ram'), false);
  }
});

test('device only still permits input embeddings, but excludes layer, KV and table offload', () => {
  const sim = rankModelsForRig(desktop, [small]).fitsInVram[0].bestRecipe.simulation;
  assert.equal(labMemoryTier({ ...sim, requiredHostRamGB: 1 }), 'device');
  for (const placement of [
    { offloadLayersUsed: 1 },
    { moeOffloadLayersUsed: 1 },
    { ramStreamedKvGB: 1 },
    { ramResidentTableGB: 1 },
  ]) {
    assert.equal(labMemoryTier({ ...sim, ...placement }), 'ram');
  }
  assert.equal(labMemoryTier({ ...sim, nvmeExpertSpillGB: 1 }), 'ssd');
});

test('catalog searches lower tiers before rejecting a model and explains each exclusion', () => {
  const models = [small, experts, heavy, model('gpt-oss-120b')];
  const full = rankModelsForRig(laptop, models, workload);
  const onRam = rankModelsForRig(laptop, models, { ...workload, memoryPreference: 'ram' });
  const device = rankModelsForRig(laptop, models, { ...workload, memoryPreference: 'device' });
  const spilled = full.unlockedByStreaming.find((e) => e.model === experts)!;
  assert.equal(labMemoryTier(spilled.bestRecipe.simulation), 'ssd');
  assert.equal(spilled.hostUsedGB, classifyRigPlacement(spilled.bestRecipe.simulation).ramUsedGB);
  const fallback = onRam.unlockedByStreaming.find((e) => e.model === experts)!;
  assert.equal(labMemoryTier(fallback.bestRecipe.simulation), 'ram');
  assert.equal(device.unavailable.find((e) => e.model === experts)?.blockedBy, 'ram');
  assert.equal(onRam.unavailable.find((e) => e.model === heavy)?.blockedBy, 'ssd');
  assert.equal(device.unlockedByStreaming.length, 0);
  assert.equal(device.unavailable.find((e) => e.model.id === 'gpt-oss-120b')?.blockedBy, 'memory');
  for (const result of [full, onRam, device]) {
    assert.equal(result.unavailable.length, result.unrunnableCount);
    assert.ok(result.unavailable.every((e) => e.reason.length > 0));
    const available = [...result.fitsInVram, ...result.unlockedByStreaming];
    assert.equal(available.length + result.unavailable.length, models.length);
    for (const entry of available) {
      for (const recipe of [entry.bestRecipe, entry.qualityRecipe, entry.fastestRecipe]) {
        assert.ok(allowsLabMemory(recipe.simulation, result.options.memoryPreference));
      }
    }
  }
  const tooSlow = rankModelsForRig(laptop, [small], { minTokPerSec: 1000000 });
  assert.equal(tooSlow.unavailable[0].blockedBy, 'speed');
});

test('goal selects the exact shortlisted recipe and controls ordering across models', () => {
  const models = [small, experts, heavy];
  const balanced = rankModelsForRig(desktop, models, workload);
  const llama = balanced.fitsInVram.find((entry) => entry.model === small)!;
  assert.ok(
    llama.qualityRecipe.simulation.effectiveBpw > llama.fastestRecipe.simulation.effectiveBpw,
  );
  for (const goal of ['max_speed', 'best_quality', 'max_context'] as const) {
    const entries = rankModelsForRig(desktop, models, { ...workload, goal }).fitsInVram;
    assert.equal(entries.length, models.length);
    assert.deepEqual(
      entries,
      [...entries].sort((a, b) => compareRankedModels(a, b, goal)),
    );
    const metric = entries.map((e) =>
      goal === 'max_speed'
        ? e.bestRecipe.simulation.estimatedTokPerSec
        : goal === 'best_quality'
          ? e.qualityScore
          : e.bestRecipe.simulation.maxSafeContextTokens,
    );
    assert.deepEqual(
      metric,
      [...metric].sort((a, b) => b - a),
    );
    for (const entry of entries) {
      assert.equal(entry.bestRecipe.role, goal);
      if (goal === 'max_speed') assert.equal(entry.bestRecipe, entry.fastestRecipe);
      if (goal === 'best_quality') assert.equal(entry.bestRecipe, entry.qualityRecipe);
      assert.ok(
        entry.fastestRecipe.simulation.estimatedTokPerSec >=
          entry.bestRecipe.simulation.estimatedTokPerSec,
      );
    }
  }
});

test('recipe selection and runtime fallback sweeps cannot bypass the memory preference', () => {
  const memoryPreference = 'device';
  const result = solveOptimalRecipes(laptop, small, { ...workload, memoryPreference });
  assert.ok(result.recipes.length);
  assert.ok(result.allCandidates.every((sim) => allowsLabMemory(sim, memoryPreference)));
  assert.ok(result.recipes.every((recipe) => allowsLabMemory(recipe.simulation, memoryPreference)));

  const opts = { ...workload, memoryPreference: 'ram' as const, includeAllCandidates: false };
  const restricted = solveOptimalRecipes(laptop, heavy, opts);
  assert.equal(restricted.feasibleCount, 0);
  assert.match(restricted.cannotFitDiagnostic!.explanation, /SSD/);
  const unrestricted = solveOptimalRecipes(laptop, heavy, workload);
  assert.ok(unrestricted.recipes.length);
  for (const precomputed of [restricted, unrestricted]) {
    const rows = compareAllRuntimesForRig(laptop, heavy, opts, precomputed);
    assert.ok(rows.every((row) => !row.fits && !row.bestSimulation && !row.isRecommended));
    assert.ok(rows.some((row) => row.reason.includes('SSD')));
  }
  const rows = compareAllRuntimesForRig(laptop, experts, opts);
  assert.ok(rows.some((row) => row.fits));
  assert.ok(rows.every((row) => !row.bestSimulation || allowsLabMemory(row.bestSimulation, 'ram')));
});
