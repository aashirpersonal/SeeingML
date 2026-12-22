// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_PRESETS } from '../llmVramEngine';
import { parseLabQuery, recipeConfigKey, serializeLabQuery } from '../rigLabQuery';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { rigPlatformIssue } from '../rigPlatform';
import { fasterAlternative, manualRuntime, restoreManualConfig } from '../rigSelection';
import {
  RIG_ARCHETYPE_PRESETS,
  compareAllRuntimesForRig,
  rankModelsForRig,
  solveOptimalRecipes,
} from '../rigSolver';
import { simulateTunedRun } from '../../../components/tools/rig-lab/tuneFormats';

const setup = parseLabQuery(
  new URLSearchParams({ preset: 'gaming-pc-rtx4090', model: 'gemma-4-26b-a4b' }),
  RIG_ARCHETYPE_PRESETS,
);
const model = MODEL_PRESETS.find((m) => m.id === setup.selectedModelId)!;
function solve(users: number, context: number, rig = setup.rig) {
  const opts = { ...setup, targetContext: context, batchSize: users, includeAllCandidates: true };
  const solutions = solveOptimalRecipes(rig, model, opts);
  const rows = compareAllRuntimesForRig(rig, model, opts, solutions);
  return { solutions, rows, opts };
}

test('a ranked 128K configuration opens and replays with the same command and cache', () => {
  const targetContext = 131072;
  const { rows, solutions, opts } = solve(1, targetContext);
  const sim = rankModelsForRig(setup.rig, [model], { ...opts, speculativePreference: 'auto' })
    .fitsInVram[0].bestRecipe.simulation;
  const selectedCandidateKey = recipeConfigKey(sim);
  const encoded = serializeLabQuery({ ...setup, targetContext, selectedCandidateKey });
  const restored = parseLabQuery(new URLSearchParams(encoded), RIG_ARCHETYPE_PRESETS);
  assert.equal(restoreManualConfig(restored), null);
  assert.equal(restored.targetContext, targetContext);
  for (const config of [sim.config, null]) {
    const result = manualRuntime(solutions, rows, restored.selectedCandidateKey!, config)!;
    assert.equal(result.config.contextLength, targetContext);
    assert.equal(result.runCommand, sim.runCommand);
    assert.equal(result.estimatedTokPerSec, sim.estimatedTokPerSec);
    assert.equal(result.config.kvPrecisionId, sim.config.kvPrecisionId);
  }
});

test('editing users or electricity retains EXL3 and suggests a faster runtime separately', () => {
  const ex = solve(1, 16384).rows.find((r) => r.engine.id === 'exllamav3')!.bestSimulation!;
  const key = recipeConfigKey(ex);
  for (const electricityUsdPerKwh of [0.16, 0.17]) {
    const rig = { ...setup.rig, electricityUsdPerKwh };
    const { solutions, rows, opts } = solve(2, 16384, rig);
    const selected = manualRuntime(solutions, rows, key, ex.config)!;
    const manual = simulateTunedRun(rig, model, selected, { ...opts, pinnedQuantId: 'exl3_6bpw' });
    assert.equal(manual.engine.id, ex.engine.id);
    assert.equal(manual.engineCompatible, true);
    assert.equal(manual.config.batchSize, 2);
    assert.equal(manual.config.quantId, 'exl3_6bpw');
    assert.equal(manual.topology.rig.electricityUsdPerKwh, electricityUsdPerKwh);
    const presets = rows.filter((row) => row.engine.id === manual.engine.id);
    assert.equal(fasterAlternative(manual, presets), null);
    assert.equal(fasterAlternative(manual, presets, true)?.engine.id, manual.engine.id);
    assert.equal(fasterAlternative(manual, solve(1, 8192, rig).rows, true), null);
    const other = fasterAlternative(manual, rows)!;
    assert.notEqual(other.engine.id, ex.engine.id);
    assert(other.estimatedTokPerSec > manual.estimatedTokPerSec);
    assert.equal(other.config.batchSize, 2);
    assert.equal(fasterAlternative(manual, solve(1, 8192, rig).rows), null);
  }
});

test('an unsupported server platform cannot produce a launch command', () => {
  const mac: RigSpec = {
    ...setup.rig,
    cpuFamilyId: 'modern_standard',
    osEnv: 'macos_metal',
    gpus: [{ gpuId: 'mac-m4-max-36' }],
  };
  assert.equal(rigPlatformIssue(mac), null);
  assert.equal(rigPlatformIssue(setup.rig), null);
  for (const rig of [
    { ...setup.rig, osEnv: mac.osEnv },
    { ...mac, osEnv: setup.rig.osEnv },
  ]) {
    assert.match(rigPlatformIssue(rig)!, /macOS/);
    const sim = simulateRigRun(rig, model, {
      engineId: 'llamacpp',
      quantId: 'q4_k_m',
      kvPrecisionId: 'q4',
      contextLength: 8192,
    });
    assert.equal(sim.engineCompatible, false);
    assert.doesNotMatch(sim.runCommand, /llama-cli/);
    assert.equal(solveOptimalRecipes(rig, model).recipes.length, 0);
  }
});

test('a shared catalog pick retains its RAM lookup table even with a VRAM-only runtime key', () => {
  const sparse = MODEL_PRESETS.find((m) => m.id === 'longcat-flash-lite')!;
  const options = {
    ...setup,
    targetContext: 16384,
    speculativeWorkload: 'prose',
    speculativePreference: 'auto',
    memoryPreference: 'ram',
    selectedModelId: sparse.id,
    selectedRecipeRole: 'max_context',
  } as const;
  const ranked = rankModelsForRig(setup.rig, [sparse], { ...options, goal: 'max_context' });
  const expected = ranked.unlockedByStreaming[0].bestRecipe.simulation;
  assert.ok(expected.ramResidentTableGB > 0);
  assert.equal(expected.resolvedOffloadMode, 'vram_only');
  const selectedCandidateKey = recipeConfigKey(expected);
  const encoded = serializeLabQuery({
    ...options,
    selectedCandidateKey,
    candidatePlacement: expected.config,
  });
  const restored = parseLabQuery(new URLSearchParams(encoded), RIG_ARCHETYPE_PRESETS);
  assert.deepEqual(restored.candidatePlacement, { offloadTables: true, kvStreaming: false });
  const result = solveOptimalRecipes(restored.rig, sparse, restored);
  const rows = compareAllRuntimesForRig(restored.rig, sparse, restored, result);
  const replay = manualRuntime(result, rows, selectedCandidateKey, restoreManualConfig(restored))!;
  assert.equal(replay.ramResidentTableGB, expected.ramResidentTableGB);
  assert.equal(replay.estimatedTokPerSec, expected.estimatedTokPerSec);
  assert.equal(replay.runCommand, expected.runCommand);
});

test('KV streaming is explicit on replay even when the runtime key also matches a resident run', () => {
  const { solutions, rows, opts } = solve(1, 131072);
  const expected = simulateRigRun(setup.rig, model, {
    engineId: 'strata',
    quantId: 'q4_k_m',
    kvPrecisionId: 'q8',
    contextLength: opts.targetContext,
    promptTokens: opts.promptTokens,
    batchSize: opts.batchSize,
    speculativeWorkload: opts.speculativeWorkload,
    offloadTables: false,
    kvStreaming: true,
  });
  assert.ok(expected.ramStreamedKvGB > 0);
  const selectedCandidateKey = recipeConfigKey(expected);
  const params = new URLSearchParams(
    serializeLabQuery({ ...opts, selectedCandidateKey, candidatePlacement: expected.config }),
  );
  const restored = parseLabQuery(params, RIG_ARCHETYPE_PRESETS);
  assert.deepEqual(restored.candidatePlacement, { offloadTables: false, kvStreaming: true });
  const replay = manualRuntime(
    solutions,
    rows,
    selectedCandidateKey,
    restoreManualConfig(restored),
  )!;
  assert.equal(replay.ramStreamedKvGB, expected.ramStreamedKvGB);
  assert.equal(replay.runCommand, expected.runCommand);
  for (const field of ['tables', 'streamkv']) {
    const invalid = new URLSearchParams(params);
    invalid.set(field, '2');
    assert.throws(() => parseLabQuery(invalid, RIG_ARCHETYPE_PRESETS), /Cannot restore/);
  }
});
