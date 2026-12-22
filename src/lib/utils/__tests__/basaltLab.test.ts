// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { emptyImports, updateImports } from '../../../components/tools/rig-lab/labImports';
import { buildTuneChoices } from '../../../components/tools/rig-lab/tuneChoices';
import { basaltSpec } from '../hfBasalt';
import { getRamOffloadGB } from '../labMemory';
import { MODEL_PRESETS, resolveModel } from '../llmVramEngine';
import { classifyRigPlacement, simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { fasterAlternative, manualRuntime } from '../rigSelection';
import {
  compareAllRuntimesForRig,
  getRecipeConfigKey,
  rankModelsForRig,
  solveOptimalRecipes,
  RIG_ARCHETYPE_PRESETS,
} from '../rigSolver';

const qwen = MODEL_PRESETS.find((m) => m.id === 'qwen-4-35b-a3b')!;
const file = resolveModel('custom', basaltSpec('nvfp4'));
const desktop: RigSpec = {
  osEnv: 'linux_desktop',
  cpuFamilyId: 'ryzen_7000_9000',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'rtx-5060-ti-16', linkType: 'pcie5_x8', isDisplayPrimary: true }],
};
const opts = {
  targetContext: 16384,
  batchSize: 1,
  promptTokens: 2048,
  speculativePreference: 'auto',
  speculativeWorkload: 'code',
  includeAllCandidates: true,
} as const;

test('Three and four 5090s keep the same speed leader, cache, and selected Strata alternative', () => {
  const options = { ...opts, targetContext: 262144 };
  const winners = [3, 4].map((count) => {
    const rig: RigSpec = {
      osEnv: 'windows_wddm',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 64,
      storageTier: 'nvme5',
      gpus: Array.from({ length: count }, (_, i) => ({
        gpuId: 'rtx-5090-32',
        isDisplayPrimary: i === 0,
        linkType: i === 0 ? 'pcie4_x16' : 'pcie4_x8',
      })),
    };
    const sol = solveOptimalRecipes(rig, qwen, options);
    const rows = compareAllRuntimesForRig(rig, qwen, options, sol);
    const winner = sol.recipes.find((r) => r.role === 'max_speed')!.simulation;
    assert.equal(rows[0].bestSimulation, winner);
    assert.equal(winner.engine.id, 'basalt');
    assert.equal(winner.config.kvPrecisionId, 'q4');
    assert.deepEqual(winner.usedSlotIndices, [1]);
    assert.equal(fasterAlternative(winner, rows, true), null);
    const strata = rows.find((r) => r.engine.id === 'strata')!.bestSimulation!;
    const manual = manualRuntime(sol, rows, getRecipeConfigKey(strata), strata.config)!;
    assert.equal(manual.engine.id, 'strata');
    assert.deepEqual(manual.usedSlotIndices, [1]);
    assert.equal(fasterAlternative(manual, rows), winner);
    return winner.estimatedTokPerSec;
  });
  assert.equal(winners[0], winners[1]);
});

test('A 16 GiB Blackwell card uses the same verified NVFP4 profile from the catalog and the file', () => {
  const solution = solveOptimalRecipes(desktop, file, opts);
  const rows = compareAllRuntimesForRig(desktop, file, opts, solution);
  assert.deepEqual(
    rows.filter((row) => row.fits).map((row) => row.engine.id),
    ['basalt'],
  );
  const sim = rows.find((row) => row.fits)!.bestSimulation!;
  const catalog = compareAllRuntimesForRig(desktop, qwen, opts).find(
    (row) => row.engine.id === 'basalt',
  )!.bestSimulation!;
  assert.equal(sim.effectiveQuantLabel, 'NVFP4');
  assert.equal(sim.estimatedTokPerSec, catalog.estimatedTokPerSec);
  assert.equal(sim.speculative.effectiveMode, 'dflash');
  assert.equal(sim.speculative.draftTokens, 7);
  assert.equal(sim.ramResidentTableGB, 10.73);
  assert.equal(getRamOffloadGB(sim), 27.6);
  assert.equal(classifyRigPlacement(sim).ramUsedGB, sim.requiredHostRamGB);
  assert.equal(sim.mtpHeadVramGB, 0.51);
  assert.equal(sim.runCommand, catalog.runCommand);
  assert.match(
    sim.runCommand,
    /^basalt serve models\/Qwen4-35B-A3B-NVFP4\.basalt --gpu 0 --max-context 16384 --kv nvfp4 --ple-io ram --drafter dflash2 --spec 7 --max-running 1$/,
  );
  const choices = buildTuneChoices(desktop, sim, {
    ...opts,
    pinnedQuantId: null,
    pinnedKvPrecisionId: null,
  });
  assert.deepEqual(choices.cache, ['fp16', 'q8', 'q4']);
  assert.equal(choices.candidates.length, 0);
  assert.equal(
    simulateRigRun(desktop, file, { ...sim.config, engineId: 'strata' }).engineCompatible,
    false,
  );
  assert.equal(
    simulateRigRun(desktop, file, { ...sim.config, kvPrecisionId: 'fp8' }).engineCompatible,
    false,
  );
  assert.equal(
    simulateRigRun(desktop, qwen, { ...sim.config, quantId: 'mxfp4' }).engineCompatible,
    false,
  );
  const base = simulateRigRun(desktop, file, {
    ...sim.config,
    kvPrecisionId: 'q8',
    speculativeMode: 'off',
  });
  assert.match(base.runCommand, /--kv int8 .*--spec 0/);
  assert.equal(base.mtpHeadVramGB, 0);
  assert(base.vramKvGB > sim.vramKvGB);
  const long = simulateRigRun(desktop, file, { ...sim.config, contextLength: 262144 });
  const filled = simulateRigRun(desktop, file, { ...long.config, promptTokens: 262144 });
  assert.equal(long.vramKvGB, filled.vramKvGB);
  assert(long.vramKvGB > sim.vramKvGB);
  assert(long.estimatedTokPerSec > filled.estimatedTokPerSec);
});

test('Basalt locks the full lookup table or uses direct I/O, with no SSD substitution for pinned experts', () => {
  const smaller = { ...desktop, hostRamGB: 24 };
  const direct = solveOptimalRecipes(smaller, file, opts).recipes[0].simulation;
  assert.equal(direct.ramResidentTableGB, 0);
  assert.equal(direct.requiredHostRamGB, 16.88);
  assert.equal(direct.nvmeTableGB, 10.73);
  assert.match(direct.runCommand, /--ple-io direct/);
  assert.equal(
    solveOptimalRecipes(smaller, file, { ...opts, memoryPreference: 'ram' }).recipes.length,
    0,
  );
  const short = solveOptimalRecipes({ ...desktop, hostRamGB: 16 }, file, opts);
  assert.equal(short.recipes.length, 0);
  assert.match(short.cannotFitDiagnostic!.explanation, /expert pool/);
});

test('Two files at one Hub revision remain distinct and ranked speeds agree with Build', () => {
  const state = updateImports(
    updateImports(emptyImports, { kind: 'add', spec: basaltSpec('nvfp4') }),
    { kind: 'add', spec: basaltSpec('mxfp8') },
  );
  assert.equal(state.records.length, 2);
  const extraModels = state.records.map((r) => r.model);
  const results = rankModelsForRig(desktop, [], { ...opts, extraModels, minTokPerSec: 100 });
  assert.equal(results.unlockedByStreaming.length, 2);
  for (const row of results.unlockedByStreaming) {
    const best = solveOptimalRecipes(desktop, row.model, opts).recipes[0].simulation;
    assert.equal(row.bestRecipe.simulation.estimatedTokPerSec, best.estimatedTokPerSec);
    assert.equal(best.engine.id, 'basalt');
    assert(best.runCommand.includes(row.model.basalt!.filename));
  }
  const restricted = rankModelsForRig(desktop, [], {
    ...opts,
    extraModels,
    memoryPreference: 'device',
  });
  assert(restricted.unavailable.every((row) => row.blockedBy === 'ram'));
});

test('A sub-0.5 tok/s gain still ranks first in Max Speed and an explicit Q8 choice survives', () => {
  const rig = RIG_ARCHETYPE_PRESETS.find((p) => p.id === 'mac-studio-m4-max-128')!.rig;
  const llama = MODEL_PRESETS.find((m) => m.id === 'llama-3.3-70b')!;
  const result = solveOptimalRecipes(rig, llama, opts);
  const rows = compareAllRuntimesForRig(rig, llama, opts, result);
  const winner = result.recipes[0].simulation;
  const q8 = result.allCandidates.find(
    (sim) => sim.config.quantId === winner.config.quantId && sim.config.kvPrecisionId === 'q8',
  )!;
  assert(winner.estimatedTokPerSec > q8.estimatedTokPerSec);
  assert(winner.estimatedTokPerSec - q8.estimatedTokPerSec < 0.5);
  assert.match(winner.runCommand, /--kv-bits 4/);
  assert.match(
    manualRuntime(result, rows, getRecipeConfigKey(q8), q8.config)!.runCommand,
    /--kv-bits 8/,
  );
});
