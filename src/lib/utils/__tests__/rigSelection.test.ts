// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_PRESETS } from '../llmVramEngine';
import { parseLabQuery, recipeConfigKey, serializeLabQuery } from '../rigLabQuery';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { rigPlatformIssue } from '../rigPlatform';
import { fasterAlternative, manualRuntime } from '../rigSelection';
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
