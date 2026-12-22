// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { allowsLabMemory, labMemoryTier, type LabMemoryPreference } from '../labMemory';
import { MODEL_PRESETS } from '../llmVramEngine';
import { compareVpsVsBuyNew } from '../rigCostSolver';
import {
  DEFAULT_LAB_SETUP,
  parseLabQuery,
  recipeConfigKey,
  serializeLabQuery,
  type LabSetup,
} from '../rigLabQuery';
import { rigPlatformIssue } from '../rigPlatform';
import { manualRuntime, restoreManualConfig } from '../rigSelection';
import {
  compareAllRuntimesForRig,
  meetsSpeedQualityFloor,
  solveOptimalRecipes,
} from '../rigSolver';

const model = MODEL_PRESETS.find((m) => m.id === 'qwen-4-35b-a3b')!;
const workload = {
  targetContext: 16384,
  promptTokens: 1024,
  batchSize: 2,
  speculativeWorkload: 'prose',
  minTokPerSec: 10,
} as const;

function comparison(memoryPreference: LabMemoryPreference) {
  const result = compareVpsVsBuyNew(model, { ...workload, memoryPreference });
  assert.equal(result.options.memoryPreference, memoryPreference);
  const options = [...result.qualifyingVpsOptions, ...result.qualifyingRetailOptions];
  for (const option of options) {
    const sim = option.winningRecipe.simulation;
    assert.ok(allowsLabMemory(sim, memoryPreference));
    assert.ok(meetsSpeedQualityFloor(sim));
    assert.ok(sim.maxSafeContextTokens >= workload.targetContext);
    assert.ok(sim.estimatedTokPerSec >= workload.minTokPerSec);
  }
  return options;
}

function share(setup: LabSetup) {
  return parseLabQuery(new URLSearchParams(serializeLabQuery(setup)));
}

test('CPU, Mac and GPU cost winners replay the selected run directly and from a shared Lab setup', () => {
  const cost = share({
    ...DEFAULT_LAB_SETUP,
    ...workload,
    mode: 'cost',
    useCase: 'chat',
    selectedModelId: model.id,
    memoryPreference: 'device',
    costSettings: { ...DEFAULT_LAB_SETUP.costSettings, minTokPerSec: workload.minTokPerSec },
  });
  assert.equal(cost.setupComplete, false);
  assert.equal(cost.memoryPreference, 'device');
  assert.equal(cost.useCase, 'chat');
  assert.equal(cost.costSettings.minTokPerSec, workload.minTokPerSec);

  const options = comparison(cost.memoryPreference);
  const cpu = options.find((o) => 'plan' in o && o.winningRecipe.simulation.topology.isCpuOnlyRig);
  const mac = options.find((o) => 'build' in o && o.build.rig.osEnv === 'macos_metal');
  const gpu = options.find(
    (o) =>
      'build' in o &&
      o.winningRecipe.simulation.topology.backendMode === 'cuda' &&
      !o.winningRecipe.simulation.topology.isUnifiedRig,
  );
  for (const option of [cpu, mac, gpu]) {
    assert.ok(option);
    const { rig, id } = 'plan' in option ? option.plan : option.build;
    const expected = option.winningRecipe.simulation;
    const bench: LabSetup = {
      ...cost,
      mode: 'optimize',
      setupComplete: true,
      rig: { ...rig, label: id, electricityUsdPerKwh: 0.27 },
      selectedCandidateKey: recipeConfigKey(expected),
      candidatePlacement: expected.config,
    };

    // Sharing preserves only validated inputs, never the calculated verdict or command.
    const restored = share(bench);
    for (const [setup, config] of [
      [bench, expected.config],
      [restored, restoreManualConfig(restored)],
    ] as const) {
      assert.equal(rigPlatformIssue(setup.rig), null);
      assert.equal(setup.memoryPreference, 'device');
      assert.equal(setup.selectedModelId, model.id);
      const solve = solveOptimalRecipes(setup.rig, model, setup);
      const rows = compareAllRuntimesForRig(setup.rig, model, setup, solve);
      const active = manualRuntime(solve, rows, setup.selectedCandidateKey!, config);
      assert.ok(active, id);
      assert.equal(recipeConfigKey(active), recipeConfigKey(expected), id);
      assert.equal(active.config.contextLength, workload.targetContext, id);
      assert.equal(active.config.promptTokens, workload.promptTokens, id);
      assert.equal(active.config.batchSize, workload.batchSize, id);
      assert.equal(active.config.speculativeWorkload, workload.speculativeWorkload, id);
      assert.equal(active.runCommand, expected.runCommand, id);
      assert.equal(active.estimatedTokPerSec, expected.estimatedTokPerSec, id);
      assert.equal(labMemoryTier(active), 'device', id);
    }
  }
});

test('disabling SSD excludes spill-only VPS plans and re-solves retail builds that fit in RAM', () => {
  const unrestricted = comparison('ssd');
  const memoryOnly = comparison('ram');
  const cpuSpill = unrestricted.find(
    (o) =>
      'plan' in o &&
      o.winningRecipe.simulation.topology.isCpuOnlyRig &&
      labMemoryTier(o.winningRecipe.simulation) === 'ssd',
  );
  assert.ok(cpuSpill && 'plan' in cpuSpill);
  assert.ok(!memoryOnly.some((o) => 'plan' in o && o.plan.id === cpuSpill.plan.id));

  const replacement = memoryOnly.find(
    (o) =>
      'build' in o &&
      labMemoryTier(o.winningRecipe.simulation) === 'ram' &&
      unrestricted.some(
        (other) =>
          'build' in other &&
          other.build.id === o.build.id &&
          labMemoryTier(other.winningRecipe.simulation) === 'ssd',
      ),
  );
  assert.ok(replacement);
  const sim = replacement.winningRecipe.simulation;
  assert.equal(allowsLabMemory(sim, 'device'), false);
  assert.equal(sim.nvmeExpertSpillGB, 0);
  assert.equal(sim.ssdOffloadedTableGB, 0);
  assert.equal(sim.nvmeTableGB, 0);
});
