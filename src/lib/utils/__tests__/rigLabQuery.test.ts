// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_PRESETS, parseStateFromSearch } from '../llmVramEngine';
import { resolveRigTopology, simulateRigRun } from '../rigPhysicsEngine';
import { RIG_ARCHETYPE_PRESETS, compareAllRuntimesForRig, solveOptimalRecipes } from '../rigSolver';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import {
  DEFAULT_LAB_SETUP,
  parseLabQuery,
  recipeConfigKey,
  serializeLabQuery,
  type LabSetup,
} from '../rigLabQuery';

function parse(search: string) {
  return parseLabQuery(new URLSearchParams(search), RIG_ARCHETYPE_PRESETS);
}

function solve(setup: LabSetup) {
  const { targetContext, promptTokens, batchSize, speculativePreference, speculativeWorkload } =
    setup;
  const model = MODEL_PRESETS.find((m) => m.id === setup.selectedModelId)!;
  const settings = {
    targetContext,
    promptTokens,
    batchSize,
    speculativePreference,
    speculativeWorkload,
    minUsableTokPerSec: setup.minQualitySpeed,
    includeAllCandidates: true,
  };
  return { model, settings, result: solveOptimalRecipes(setup.rig, model, settings) };
}

test('All four guide setups replay the same capacity, verdict and command', () => {
  for (const [preset, model] of [
    ['gaming-pc-rtx4090', 'qwen-4-35b-a3b'],
    ['budget-laptop-rtx4060', 'qwen-4-35b-a3b'],
    ['frankenstein-4090-3060', 'qwen-3-32b'],
    ['mac-studio-m4-max-128', 'llama-3.3-70b'],
  ]) {
    const setup = parse('preset=' + preset + '&model=' + model);
    assert.equal(setup.selectedModelId, model);
    assert.equal(setup.activePresetId, preset);
    const link = serializeLabQuery(setup);
    assert.equal(new URLSearchParams(link).get('v'), '1');
    const replay = parse(link);
    assert.deepEqual(replay, setup);
    const summarize = (s: LabSetup) =>
      solve(s).result.recipes.map(({ role, simulation: sim }) => ({
        role,
        status: sim.status,
        command: sim.runCommand,
        usable: sim.usableVramPoolGB,
        allocated: sim.totalVramUsedGB,
        key: recipeConfigKey(sim),
      }));
    const before = summarize(setup);
    assert.ok(before.length > 0 && before.every((r) => r.command));
    assert.deepEqual(summarize(replay), before);
  }
});

test('Legacy aliases, requested speculation and a non-default runtime with pins survive', () => {
  const legacy = parse(
    'rig=gaming-pc-rtx4090&mode=catalog&ptok=4096&spec=off&wl=prose&ctx=32768&batch=2&ms=10',
  );
  assert.equal(legacy.mode, 'rank');
  assert.equal(legacy.promptTokens, 4096);
  assert.equal(legacy.speculativePreference, 'off');
  assert.equal(legacy.speculativeWorkload, 'prose');
  assert.deepEqual(parse(serializeLabQuery(legacy)), legacy);
  const rows = (s: LabSetup) => {
    const { model, settings, result } = solve(s);
    return compareAllRuntimesForRig(s.rig, model, settings, result);
  };
  const row = rows(legacy)
    .filter((r) => r.bestSimulation)
    .at(-1)!.bestSimulation!;
  const setup: LabSetup = {
    ...legacy,
    mode: 'optimize',
    selectedRecipeRole: 'best_quality',
    selectedCandidateKey: recipeConfigKey(row),
    pinnedQuantId: 'q6_k',
    pinnedKvPrecisionId: 'q8',
  };
  const replay = parse(serializeLabQuery(setup));
  assert.deepEqual(replay, setup);
  const match = rows(replay).find(
    (r) => r.bestSimulation && recipeConfigKey(r.bestSimulation) === replay.selectedCandidateKey,
  );
  assert.equal(match?.bestSimulation?.runCommand, row.runCommand);
});

test('Hardware retains explicit display flags, custom capacity, device links, CPU and CPU-only settings', () => {
  for (const gpus of ['none', 'rtx-4090-24@pcie4_x16@0@16@760,rtx-3060-12@pcie4_x8@1']) {
    const setup = parse(
      'os=linux_desktop&cpu=modern_standard&ram=128&ssd=nvme4&rg=ddr5&ch=2&sk=1&nm=single&pg=4&rbw=78&vsd=0.625&gpus=' +
        gpus,
    );
    const replay = parse(serializeLabQuery(setup));
    assert.deepEqual(replay, setup);
    const topo = resolveRigTopology(replay.rig);
    assert.equal(topo.isCpuOnlyRig, gpus === 'none');
    if (gpus !== 'none') {
      assert.equal(topo.totalRawVramGB, 28);
      assert.equal(topo.activeGpuSlots[0].isDisplayPrimary, false);
      assert.equal(topo.activeGpuSlots[0].bandwidthGBs, 760);
    }
  }
});

test('A pre-setup cost comparison retains prices, power, duty and horizon without adding demo hardware', () => {
  const setup: LabSetup = {
    ...DEFAULT_LAB_SETUP,
    mode: 'cost',
    selectedModelId: 'gemma-3-27b',
    rig: { ...DEFAULT_LAB_SETUP.rig, electricityUsdPerKwh: 0.38 },
    costSettings: {
      pricingMode: 'promo',
      includeElectricity: false,
      minTokPerSec: 30,
      horizonMonths: 36,
      amazonRegion: 'uk',
      dutyCyclePct: 75,
    },
  };
  assert.deepEqual(parse(serializeLabQuery(setup)), setup);
  assert.equal(parse('model=gemma-3-27b').activePresetId, 'gaming-pc-rtx4090');
});

test('Unsupported hardware, unknown versions and imported models cannot become plausible default setups', () => {
  for (const link of [
    'preset=unknown',
    'model=missing',
    'v=2&gpus=none',
    'gpus=2',
    'gpus=rtx-4090-24,unknown',
    'gpus=rtx-4090-24@unknown',
    'gpus=rtx-4090-24@auto@0@Infinity',
    'gpus=none&pinq=unknown',
    'gpus=none&pinkv=unknown',
    'gpus=none&duty=123',
    'mode=cost&months=17',
  ]) {
    assert.throws(() => parse(link), /Cannot restore/);
  }
  assert.throws(
    () => serializeLabQuery({ ...DEFAULT_LAB_SETUP, selectedModelId: 'custom' }),
    /stay local/,
  );
  assert.throws(() => serializeLabQuery(DEFAULT_LAB_SETUP), /Finish setting up/);
});

test('Calculator transfer discloses each changed engine, format and device before navigation', () => {
  const model = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
  for (const [preset, engineId, quantId, expectedRuntime, expectedNote] of [
    ['epyc-server-5090-512g', 'basalt', 'q4_k_m', 'strata', /Basalt changes to Strata/],
    ['mac-studio-m4-max-128', 'mlx', 'mlx_4bit', 'llamacpp', /MLX.*changes to Q4_K_M/],
    ['frankenstein-4090-3060', 'exllamav3', 'exl3_4bpw', 'llamacpp', /EXL3.*changes to Q4_K_M/],
  ] as const) {
    const { rig } = parse('preset=' + preset);
    const sim = simulateRigRun(rig, model, {
      engineId,
      quantId,
      kvPrecisionId: 'q8',
      contextLength: 8192,
    });
    const { url, differences } = buildRigCalculatorLink(sim, rig, model.id);
    assert.ok(url);
    const calc = parseStateFromSearch(new URL(url, 'https://seeingml.com').search);
    assert.equal(calc.runtime, expectedRuntime);
    assert.equal(calc.quantId, 'q4_k_m');
    assert.match(differences.join(' '), expectedNote);
    if (rig.gpus.length > 1) {
      assert.deepEqual(sim.usedSlotIndices, [0]);
      assert.equal(calc.gpuId, 'rtx-4090-24');
      assert.equal(calc.gpuCount, 1);
      assert.match(differences.join(' '), /mask/i);
    }
    assert.equal(buildRigCalculatorLink(sim, rig, 'custom').url, null);
  }
});
