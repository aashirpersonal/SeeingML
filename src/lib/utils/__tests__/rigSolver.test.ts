// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  DEFAULT_CUSTOM_MODEL,
  MODEL_PRESETS,
  getGpuPreset,
  resolveModel,
  type ModelPreset,
} from '../llmVramEngine';
import type { RigSpec } from '../rigPhysicsEngine';
import {
  RIG_ARCHETYPE_PRESETS,
  compareAllRuntimesForRig,
  getRecipeConfigKey,
  rankModelsForRig,
  solveOptimalRecipes,
  type Mode1SolveResult,
} from '../rigSolver';
import {
  compareVpsVsBuyNew,
  type VpsProviderId,
} from '../rigCostSolver';

const EM_DASH = '\u2014';

const APPROVED_PROVIDERS = new Set<VpsProviderId>([
  'databasemart',
  'contabo',
  'hostinger',
  'cherryservers',
  'alphavps',
]);

function getModel(id: string): ModelPreset {
  const found = MODEL_PRESETS.find((m) => m.id === id);
  assert.ok(found, `Expected model "${id}" in MODEL_PRESETS`);
  return found;
}

function getArchetype(id: string): RigSpec {
  const found = RIG_ARCHETYPE_PRESETS.find((p) => p.id === id);
  assert.ok(found, `Expected rig archetype "${id}" in RIG_ARCHETYPE_PRESETS`);
  return found.rig;
}

function assertValidRecipes(result: Mode1SolveResult, label: string): void {
  assert.ok(result.recipes.length >= 1 && result.recipes.length <= 3, `${label}: expected 1..3 recipes, got ${result.recipes.length}`);
  assert.equal(result.cannotFitDiagnostic, undefined, `${label}: unexpected cannotFitDiagnostic`);

  const keys = new Set<string>();
  const roles = new Set<string>();
  for (const recipe of result.recipes) {
    const sim = recipe.simulation;
    assert.notEqual(sim.status, 'oom', `${label} [${recipe.role}]: recipe must not be OOM`);
    assert.equal(sim.engineCompatible, true, `${label} [${recipe.role}]: engine must be compatible`);
    assert.ok(sim.estimatedTokPerSec >= 0.5, `${label} [${recipe.role}]: tok/s must be usable (${sim.estimatedTokPerSec})`);
    assert.ok(sim.runCommand.trim().length > 12, `${label} [${recipe.role}]: CLI command must be populated`);
    assert.ok(recipe.whyItWon.trim().length > 10, `${label} [${recipe.role}]: whyItWon must be populated`);
    assert.ok(!recipe.whyItWon.includes(EM_DASH), `${label} [${recipe.role}]: em dash in whyItWon`);
    assert.ok(!recipe.qualityTierLabel.includes(EM_DASH), `${label} [${recipe.role}]: em dash in qualityTierLabel`);
    assert.ok(!sim.runCommand.includes(EM_DASH), `${label} [${recipe.role}]: em dash in runCommand`);

    const key = getRecipeConfigKey(sim);
    assert.ok(!keys.has(key), `${label}: duplicate recipe config key "${key}"`);
    keys.add(key);

    assert.ok(!roles.has(recipe.role), `${label}: duplicate role "${recipe.role}"`);
    roles.add(recipe.role);
  }
}

// -----------------------------------------------------------------------------
// 1. RIG_ARCHETYPE_PRESETS Integrity
// -----------------------------------------------------------------------------

test('0. RIG_ARCHETYPE_PRESETS exposes all 7 valid one-click Lab templates', () => {
  assert.equal(RIG_ARCHETYPE_PRESETS.length, 7);
  const ids = new Set<string>();
  for (const preset of RIG_ARCHETYPE_PRESETS) {
    assert.ok(!ids.has(preset.id), `Duplicate preset id ${preset.id}`);
    ids.add(preset.id);
    assert.ok(preset.name.length > 0 && preset.shortName.length > 0 && preset.summary.length > 0);
    assert.ok(!preset.name.includes(EM_DASH));
    assert.ok(!preset.summary.includes(EM_DASH));
    for (const slot of preset.rig.gpus) {
      const gpu = getGpuPreset(slot.gpuId);
      assert.equal(gpu.id, slot.gpuId, `GPU preset "${slot.gpuId}" must exist in GPU_PRESETS`);
    }
  }
});

// -----------------------------------------------------------------------------
// 2. Mode 1: solveOptimalRecipes Across 6+ Diverse Rigs & Impossible Combo
// -----------------------------------------------------------------------------

test('1a. Mode 1 returns distinct non-OOM Pareto recipes across 7 diverse rigs', () => {
  const rtx5090Standalone: RigSpec = {
    label: 'RTX 5090 32 GB Desktop',
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 128,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' }],
  };

  const matrix: Array<{ label: string; rig: RigSpec; modelId: string; expect3?: boolean }> = [
    { label: 'RTX 4060 8G x Llama 3.1 8B', rig: getArchetype('budget-laptop-rtx4060'), modelId: 'llama-3.1-8b', expect3: true },
    { label: 'RTX 5090 32G x Qwen 4 35B-A3B', rig: rtx5090Standalone, modelId: 'qwen-4-35b-a3b', expect3: true },
    { label: 'Mac Studio M4 Max 128G x Llama 3.3 70B', rig: getArchetype('mac-studio-m4-max-128'), modelId: 'llama-3.3-70b', expect3: true },
    { label: 'Frankenstein 4090+3060 x Qwen 3 32B', rig: getArchetype('frankenstein-4090-3060'), modelId: 'qwen-3-32b', expect3: true },
    { label: '2x EPYC 512G + RTX 5090 x DeepSeek R1 671B', rig: getArchetype('epyc-server-5090-512g'), modelId: 'deepseek-r1-671b', expect3: true },
    { label: 'CPU-Only 32G DDR5 x Llama 3.1 8B', rig: getArchetype('cpu-only-pc-32g'), modelId: 'llama-3.1-8b', expect3: true },
    { label: 'DGX Spark 128G x gpt-oss 120B', rig: getArchetype('ai-box-dgx-spark-128'), modelId: 'gpt-oss-120b', expect3: true },
  ];

  // Warm up JIT once before measuring Mode 1 latency
  solveOptimalRecipes(rtx5090Standalone, getModel('llama-3.1-8b'));

  for (const item of matrix) {
    const model = getModel(item.modelId);
    const t0 = performance.now();
    const res = solveOptimalRecipes(item.rig, model, { targetContext: 16384 });
    const dtMs = performance.now() - t0;

    assertValidRecipes(res, item.label);
    if (item.expect3) {
      assert.equal(res.recipes.length, 3, `${item.label}: expected 3 distinct recipes`);
    }
    assert.ok(dtMs < 50, `${item.label}: expected fast solve (<50ms in Node), took ${dtMs.toFixed(2)}ms`);
    assert.ok(res.allCandidates.length >= res.recipes.length, `${item.label}: allCandidates should include recipes`);
  }

  // Verify Blackwell RTX 5090 exploits Basalt + Blackwell FP4/DFlash2 for Qwen 4 35B
  const res5090 = solveOptimalRecipes(rtx5090Standalone, getModel('qwen-4-35b-a3b'), {
    targetContext: 16384,
    speculativePreference: 'auto',
    speculativeWorkload: 'code',
  });
  const speed5090 = res5090.recipes.find((r) => r.role === 'max_speed')!;
  assert.equal(speed5090.simulation.engine.id, 'basalt');
  assert.ok(speed5090.simulation.estimatedTokPerSec > 400, `Expected >400 tok/s on 5090 Basalt, got ${speed5090.simulation.estimatedTokPerSec}`);

  // Verify Mac Studio uses MLX on Apple Silicon
  const resMac = solveOptimalRecipes(getArchetype('mac-studio-m4-max-128'), getModel('llama-3.3-70b'));
  assert.ok(resMac.recipes.every((r) => r.simulation.engine.id === 'mlx' || r.simulation.engine.id === 'llamacpp'));
  assert.equal(resMac.recipes[0].simulation.engine.id, 'mlx');

  // Verify CPU-only rig runs strictly cpu_only mode
  const resCpu = solveOptimalRecipes(getArchetype('cpu-only-pc-32g'), getModel('llama-3.1-8b'));
  assert.ok(resCpu.recipes.every((r) => r.simulation.resolvedOffloadMode === 'cpu_only'));
  assert.ok(resCpu.recipes.every((r) => r.simulation.runCommand.includes('-ngl 0')));

  // Verify Frankenstein 4090 + 3060 generates either --tensor-split (spanning) or CUDA_VISIBLE_DEVICES (fast-subset)
  const resFrank = solveOptimalRecipes(getArchetype('frankenstein-4090-3060'), getModel('qwen-3-32b'));
  const hasSpanning = resFrank.recipes.some(
    (r) => r.simulation.usedSlotIndices.length === 2 && (r.simulation.runCommand.includes('--tensor-split') || r.simulation.runCommand.includes('--gpu-split')),
  );
  assert.ok(hasSpanning, 'Frankenstein 4090+3060 on Qwen 3 32B should include a multi-GPU split recipe');

  // Verify speculativePreference='off' strictly disables MTP/DFlash
  const resOff = solveOptimalRecipes(rtx5090Standalone, getModel('qwen-4-35b-a3b'), {
    speculativePreference: 'off',
  });
  assert.ok(resOff.recipes.every((r) => r.simulation.speculative.effectiveMode === 'off'));
});

test('1b. Mode 1 emits honest cannotFitDiagnostic on impossible combo (Kimi K3.1 Pro 2.8T on 8 GB GPU + 16 GB RAM)', () => {
  const budgetRig = getArchetype('budget-laptop-rtx4060');
  const kimi = getModel('kimi-k3.1-pro');

  const res = solveOptimalRecipes(budgetRig, kimi, { targetContext: 16384 });
  assert.equal(res.recipes.length, 0);
  assert.equal(res.feasibleCount, 0);
  assert.equal(res.allCandidates.length, 0);
  assert.ok(res.cannotFitDiagnostic, 'Expected cannotFitDiagnostic when zero configs fit');

  const diag = res.cannotFitDiagnostic;
  assert.ok(diag.headline.includes('Kimi'), `Unexpected headline: ${diag.headline}`);
  assert.ok(diag.minVramNeededGB !== null && diag.minVramNeededGB > diag.currentUsableVramGB);
  assert.ok(diag.minRamNeededGB !== null && diag.minRamNeededGB > diag.currentUsableRamGB);
  assert.ok(diag.suggestedUpgrades.length >= 2, 'Expected concrete actionable upgrade suggestions');
  assert.ok(!diag.headline.includes(EM_DASH));
  assert.ok(!diag.explanation.includes(EM_DASH));
  for (const tip of diag.suggestedUpgrades) {
    assert.ok(!tip.includes(EM_DASH));
  }
});

test('1c. Mode 1 auto-disables MTP on VRAM-starved 8 GB MoE streaming rig (tight-cache guard)', () => {
  const laptop8g: RigSpec = {
    label: 'RTX 4070 Laptop 8 GB + 16 GB RAM',
    osEnv: 'windows_wddm',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 16,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4070-laptop-8', linkType: 'pcie4_x8', isDisplayPrimary: true }],
  };
  const qwen35 = getModel('qwen-4-35b-a3b');
  const res = solveOptimalRecipes(laptop8g, qwen35, {
    targetContext: 16384,
    speculativePreference: 'auto',
  });
  assertValidRecipes(res, '8G Laptop x Qwen4 35B');
  const fastest = res.recipes.find((r) => r.role === 'max_speed')!;
  // Because MTP degrades tight 8 GB MoE hot cache, auto solver must pick speculative OFF
  assert.equal(fastest.simulation.speculative.effectiveMode, 'off');
  assert.equal(fastest.simulation.speculative.isTightCacheDegraded, false);
});

test('1d. Verifier regression: unified & CPU-only rigs keep sparse tables resident without forcing SSD offload when model fits', () => {
  const macStudio = getArchetype('mac-studio-m4-max-128');
  const dgxSpark = getArchetype('ai-box-dgx-spark-128');

  const macQwen4 = solveOptimalRecipes(macStudio, getModel('qwen-4-35b-a3b'), { targetContext: 16384 });
  assertValidRecipes(macQwen4, 'Mac Studio 128G x Qwen 4 35B-A3B');
  const macSpeed = macQwen4.recipes.find((r) => r.role === 'max_speed')!;
  assert.equal(macSpeed.simulation.engine.id, 'mlx');
  assert.equal(macSpeed.simulation.ssdOffloadedTableGB, 0);
  assert.equal(macSpeed.simulation.nvmeTableGB, 0);
  assert.ok(!macSpeed.simulation.runCommand.includes('--load-mode dio'));

  const macGemma4 = solveOptimalRecipes(macStudio, getModel('gemma-4-e4b'), { targetContext: 16384 });
  assertValidRecipes(macGemma4, 'Mac Studio 128G x Gemma 4 E4B');
  assert.equal(macGemma4.recipes[0].simulation.engine.id, 'mlx');
  assert.equal(macGemma4.recipes[0].simulation.ssdOffloadedTableGB, 0);

  const sparkQwen4 = solveOptimalRecipes(dgxSpark, getModel('qwen-4-35b-a3b'), { targetContext: 16384 });
  assertValidRecipes(sparkQwen4, 'DGX Spark 128G x Qwen 4 35B-A3B');
  assert.equal(sparkQwen4.recipes[0].simulation.ssdOffloadedTableGB, 0);
  assert.ok(!sparkQwen4.recipes[0].simulation.runCommand.includes('--load-mode dio'));
});

test('1e. compareAllRuntimesForRig benchmarks all 11 engines across RTX 4090 (Win), Mac M4 Max (macOS), and RTX 5090 (Linux)', () => {
  const rtx4090Win = getArchetype('gaming-pc-rtx4090');
  const macM4Max = getArchetype('mac-studio-m4-max-128');
  const rtx5090Linux: RigSpec = {
    label: 'RTX 5090 32 GB Linux Desktop',
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 128,
    storageTier: 'nvme5',
    gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16' }],
  };

  const model35b = getModel('qwen-4-35b-a3b');
  const model70b = getModel('llama-3.3-70b');

  // 1. RTX 4090 (Windows) x Qwen 4 35B-A3B
  const solve4090 = solveOptimalRecipes(rtx4090Win, model35b, {
    targetContext: 16384,
    includeAllCandidates: true,
  });
  const rows4090 = compareAllRuntimesForRig(rtx4090Win, model35b, { targetContext: 16384 }, solve4090);
  assert.equal(rows4090.length, 11, 'RTX 4090 (Windows): must return all 11 engines');

  const byId4090 = new Map(rows4090.map((r) => [r.engine.id, r]));
  assert.equal(byId4090.get('ollama')?.eligible, true);
  assert.equal(byId4090.get('ollama')?.fits, true);
  assert.ok(byId4090.get('ollama')?.badges.includes('Wrapper'), 'Ollama must be labeled Wrapper');
  assert.ok((byId4090.get('ollama')?.bestSimulation?.runCommand ?? '').includes('ollama run'));
  assert.equal(byId4090.get('mlx')?.eligible, false, 'MLX must be ineligible on Windows NVIDIA');
  assert.equal(byId4090.get('basalt')?.eligible, false, 'Basalt must be ineligible on Ada RTX 4090');
  assert.equal(byId4090.get('vllm')?.eligible, false, 'vLLM must be ineligible on Windows');
  assert.equal(byId4090.get('sglang')?.eligible, false, 'SGLang must be ineligible on Windows');
  assert.equal(byId4090.get('trtllm')?.eligible, false, 'TensorRT-LLM must be ineligible on Windows');
  assert.equal(byId4090.get('exllamav3')?.eligible, true);
  assert.equal(byId4090.get('exllamav3')?.fits, true);
  assert.equal(byId4090.get('llamacpp')?.eligible, true);
  assert.equal(byId4090.get('llamacpp')?.fits, true);

  // 2. Apple M4 Max (macOS) x Llama 3.3 70B
  const solveMac = solveOptimalRecipes(macM4Max, model70b, {
    targetContext: 16384,
    includeAllCandidates: true,
  });
  const rowsMac = compareAllRuntimesForRig(macM4Max, model70b, { targetContext: 16384 }, solveMac);
  assert.equal(rowsMac.length, 11, 'Apple M4 Max (macOS): must return all 11 engines');

  const byIdMac = new Map(rowsMac.map((r) => [r.engine.id, r]));
  assert.equal(byIdMac.get('mlx')?.eligible, true, 'MLX must be eligible on Apple Silicon');
  assert.equal(byIdMac.get('mlx')?.fits, true, 'MLX must fit Llama 3.3 70B on 128 GB M4 Max');
  assert.equal(byIdMac.get('mlx')?.isRecommended, true);
  assert.equal(byIdMac.get('llamacpp')?.eligible, true);
  assert.equal(byIdMac.get('llamacpp')?.fits, true);
  assert.equal(byIdMac.get('ollama')?.eligible, true);
  assert.equal(byIdMac.get('ollama')?.fits, true);
  assert.ok(byIdMac.get('ollama')?.badges.includes('Wrapper'));
  assert.equal(byIdMac.get('basalt')?.eligible, false, 'Basalt must be ineligible on Apple Silicon');
  assert.equal(byIdMac.get('exllamav3')?.eligible, false, 'ExLlamaV3 must be ineligible on Apple Silicon');

  // 3. RTX 5090 (Linux) x Qwen 4 35B-A3B
  const solve5090 = solveOptimalRecipes(rtx5090Linux, model35b, {
    targetContext: 16384,
    includeAllCandidates: true,
  });
  const rows5090 = compareAllRuntimesForRig(rtx5090Linux, model35b, { targetContext: 16384 }, solve5090);
  assert.equal(rows5090.length, 11, 'RTX 5090 (Linux): must return all 11 engines');

  const byId5090 = new Map(rows5090.map((r) => [r.engine.id, r]));
  assert.equal(byId5090.get('basalt')?.eligible, true, 'Basalt must be eligible on Blackwell RTX 5090');
  assert.equal(byId5090.get('basalt')?.fits, true);
  assert.equal(byId5090.get('basalt')?.isRecommended, true);
  assert.equal(byId5090.get('mlx')?.eligible, false, 'MLX must be ineligible on Linux RTX 5090');
  // Each serving command keeps the sparse table on-device. Even the compact
  // weights exceed one card. A second card gives a positive control.
  const twoCards = { ...rtx5090Linux, gpus: [...rtx5090Linux.gpus, ...rtx5090Linux.gpus] };
  const rowsTwo = compareAllRuntimesForRig(twoCards, model35b, { targetContext: 16384 });
  for (const id of ['vllm', 'sglang', 'trtllm'] as const) {
    assert.equal(byId5090.get(id)?.eligible, true);
    assert.equal(byId5090.get(id)?.fits, false);
    assert.equal(byId5090.get(id)?.bestSimulation, null);
    const two = rowsTwo.find((row) => row.engine.id === id)!;
    assert.equal(two.fits, true);
    assert.equal(two.bestSimulation?.offloadedTableGB, 0);
    assert.equal(two.bestSimulation?.usedSlotIndices.length, 2);
  }
  assert.equal(byId5090.get('ollama')?.eligible, true);
  assert.equal(byId5090.get('ollama')?.fits, true);
  assert.ok(byId5090.get('ollama')?.badges.includes('Wrapper'));

  // 4. QA regression setups: M4 Max 36 GB x Qwen 3 32B & RTX 4060 Ti 16 GB x Qwen 3 32B
  const model32b = getModel('qwen-3-32b');
  const macM4Max36: RigSpec = {
    label: 'MacBook Pro M4 Max 36 GB',
    osEnv: 'macos_metal',
    cpuFamilyId: 'modern_standard',
    hostRamGB: 36,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'mac-m4-max-36', linkType: 'unified_soc', isDisplayPrimary: true }],
  };
  const rtx4060Ti16: RigSpec = {
    label: 'RTX 4060 Ti 16 GB + 64 GB DDR5',
    osEnv: 'windows_wddm',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-4060-ti-16', linkType: 'pcie4_x8', isDisplayPrimary: true }],
  };
  const rowsMac36 = compareAllRuntimesForRig(macM4Max36, model32b, { targetContext: 16384 });
  const rows4060Ti = compareAllRuntimesForRig(rtx4060Ti16, model32b, { targetContext: 16384 });

  // Verify sorting invariant (fitting desc by tok/s -> eligible OOM -> ineligible), badge consistency, & zero em dashes
  for (const [label, rows] of [
    ['RTX 4090 Win', rows4090],
    ['Mac M4 Max 128G', rowsMac],
    ['RTX 5090 Linux', rows5090],
    ['Mac M4 Max 36G x Qwen3 32B', rowsMac36],
    ['RTX 4060 Ti 16G x Qwen3 32B', rows4060Ti],
  ] as const) {
    assert.equal(rows.length, 11, `${label}: expected all 11 audited engines`);
    let seenTier = 0;
    let prevTok = Infinity;
    let recommendedCount = 0;

    const fittingRows = rows.filter((r) => r.fits && r.bestSimulation !== null);
    assert.ok(fittingRows.length >= 1, `${label}: expected at least 1 fitting engine`);
    const maxTokAcrossRows = Math.max(...fittingRows.map((r) => r.bestSimulation!.estimatedTokPerSec));
    const maxCtxAcrossRows = Math.max(...fittingRows.map((r) => r.bestSimulation!.maxSafeContextTokens));

    for (const row of rows) {
      const tier = row.fits ? 0 : row.eligible ? 1 : 2;
      assert.ok(tier >= seenTier, `${label}: row ordering violated at ${row.engine.id}`);
      seenTier = tier;

      if (row.fits) {
        assert.ok(row.bestSimulation !== null, `${label}: fitting row ${row.engine.id} missing simulation`);
        assert.ok(
          row.bestSimulation.estimatedTokPerSec <= prevTok + 0.05,
          `${label}: fitting rows not sorted descending by speed at ${row.engine.id}`,
        );
        prevTok = row.bestSimulation.estimatedTokPerSec;
        assert.ok(row.bestSimulation.runCommand.trim().length > 8);

        if (row.badges.includes('Fastest')) {
          assert.ok(
            row.bestSimulation.estimatedTokPerSec >= maxTokAcrossRows - 0.05,
            `${label}: Fastest badge on ${row.engine.id} (${row.bestSimulation.estimatedTokPerSec}) below max (${maxTokAcrossRows})`,
          );
        }
        if (row.badges.includes('Max Context')) {
          assert.equal(
            row.bestSimulation.maxSafeContextTokens,
            maxCtxAcrossRows,
            `${label}: Max Context badge on ${row.engine.id} (${row.bestSimulation.maxSafeContextTokens}) below max (${maxCtxAcrossRows})`,
          );
        }
      } else {
        assert.equal(row.bestSimulation, null, `${label}: non-fitting row ${row.engine.id} must have null simulation`);
        assert.equal(row.isRecommended, false);
        assert.ok(!row.badges.includes('Fastest'));
        assert.ok(!row.badges.includes('Max Context'));
        assert.ok(!row.badges.includes('Best Quality'));
      }
      if (row.isRecommended) recommendedCount++;

      assert.ok(row.reason.trim().length > 5, `${label}: missing reason for ${row.engine.id}`);
      assert.ok(!row.reason.includes(EM_DASH), `${label}: em dash in reason: ${row.reason}`);
      for (const b of row.badges) {
        assert.ok(!b.includes(EM_DASH), `${label}: em dash in badge: ${b}`);
      }
    }
    assert.equal(recommendedCount, 1, `${label}: expected exactly 1 recommended runtime`);
    assert.equal(
      fittingRows.filter((r) => r.badges.includes('Max Context')).length,
      1,
      `${label}: expected exactly 1 Max Context badge`,
    );
    assert.equal(
      fittingRows.filter((r) => r.badges.includes('Best Quality')).length,
      1,
      `${label}: expected exactly 1 Best Quality badge`,
    );
  }
});

// -----------------------------------------------------------------------------
// 3. Mode 2: rankModelsForRig Across All 145 Models + Extra Custom Model
// -----------------------------------------------------------------------------

test('2a. Mode 2 cleanly partitions fitsInVram vs unlockedByStreaming across all 148 models in < 150 ms', () => {
  assert.ok(MODEL_PRESETS.length >= 148, `Expected >= 148 curated models in MODEL_PRESETS, got ${MODEL_PRESETS.length}`);

  const rigsToVerify = [
    { name: 'Gaming PC 4090', rig: getArchetype('gaming-pc-rtx4090'), expectStreaming: true },
    { name: 'Budget Laptop 4060 8G', rig: getArchetype('budget-laptop-rtx4060'), expectStreaming: true },
    { name: 'EPYC Server 5090 + 512G', rig: getArchetype('epyc-server-5090-512g'), expectStreaming: true },
    { name: 'Mac Studio M4 Max 128G', rig: getArchetype('mac-studio-m4-max-128'), expectStreaming: false },
    { name: 'CPU-Only 32G DDR5', rig: getArchetype('cpu-only-pc-32g'), expectStreaming: false },
  ];

  for (const item of rigsToVerify) {
    const res = rankModelsForRig(item.rig, undefined, { targetContext: 16384 });

    assert.equal(res.totalEvaluated, MODEL_PRESETS.length, `${item.name}: should evaluate all 145 models`);
    assert.equal(
      res.fitsInVram.length + res.unlockedByStreaming.length + res.unrunnableCount,
      res.totalEvaluated,
      `${item.name}: partition counts must sum exactly to totalEvaluated`,
    );
    assert.ok(
      res.elapsedMs < 150,
      `${item.name}: Mode 2 across 145 models took ${res.elapsedMs}ms (limit < 150ms, target < 100ms)`,
    );
    assert.ok(res.fitsInVram.length > 10, `${item.name}: expected many models fitting cleanly`);
    if (item.expectStreaming) {
      assert.ok(res.unlockedByStreaming.length > 5, `${item.name}: expected streaming-unlocked models`);
    }

    // Strict zero-overlap check between fitsInVram and unlockedByStreaming
    const vramIds = new Set(res.fitsInVram.map((e) => e.model.id));
    for (const sEntry of res.unlockedByStreaming) {
      assert.ok(!vramIds.has(sEntry.model.id), `${item.name}: overlap detected for model "${sEntry.model.id}"`);
      assert.equal(sEntry.bucket, 'unlocked_by_streaming');
      assert.ok(
        sEntry.ramOffloadGB > 0.05 || sEntry.ssdSpillGB > 0.05,
        `${item.name}: streaming entry "${sEntry.model.id}" must offload RAM or SSD`,
      );
      assert.ok(sEntry.streamingMethodLabel && sEntry.streamingMethodLabel.length > 0);
      assert.ok(!sEntry.streamingMethodLabel.includes(EM_DASH));
    }

    for (const vEntry of res.fitsInVram) {
      assert.equal(vEntry.bucket, 'fits_in_vram');
      assert.ok(vEntry.ramOffloadGB <= 0.05, `${item.name}: VRAM entry "${vEntry.model.id}" has ramOffloadGB=${vEntry.ramOffloadGB}`);
      assert.ok(vEntry.ssdSpillGB <= 0.05, `${item.name}: VRAM entry "${vEntry.model.id}" has ssdSpillGB=${vEntry.ssdSpillGB}`);
      assert.equal(vEntry.streamingMethodLabel, null);
      const sim = vEntry.bestRecipe.simulation;
      if (sim.singleLlama) {
        assert.equal(sim.singleLlama.hostLayers, 0);
        assert.equal(vEntry.hostUsedGB, sim.requiredHostRamGB);
      }
    }

    // Verify monotonic descending sort by utilityScore
    for (let i = 1; i < res.fitsInVram.length; i++) {
      assert.ok(
        res.fitsInVram[i - 1].utilityScore >= res.fitsInVram[i].utilityScore,
        `${item.name}: fitsInVram not sorted descending at index ${i}`,
      );
    }
    for (let i = 1; i < res.unlockedByStreaming.length; i++) {
      assert.ok(
        res.unlockedByStreaming[i - 1].utilityScore >= res.unlockedByStreaming[i].utilityScore,
        `${item.name}: unlockedByStreaming not sorted descending at index ${i}`,
      );
    }

    // Top ranked models must be genuinely usable (never a 1 tok/s giant on top)
    assert.ok(
      res.fitsInVram[0].bestRecipe.simulation.estimatedTokPerSec >= 15,
      `${item.name}: top VRAM pick should be fast (>=15 tok/s), got ${res.fitsInVram[0].bestRecipe.simulation.estimatedTokPerSec}`,
    );
  }
});

test('2b. Mode 2 supports extraModels (custom Hugging Face model) and respects useCaseFilter & minTokPerSec', () => {
  const rig = getArchetype('gaming-pc-rtx4090');
  const customHfModel = resolveModel('custom', {
    ...DEFAULT_CUSTOM_MODEL,
    name: 'Custom HF Coder 12B',
    hfRepoId: 'acme/custom-hf-coder-12b',
    totalParamsB: 12,
    activeParamsB: 12,
    layers: 40,
    hiddenDim: 4096,
    numHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    attentionType: 'gqa',
    maxContext: 65536,
  });

  const resWithCustom = rankModelsForRig(rig, MODEL_PRESETS, {
    extraModels: [customHfModel],
  });
  assert.equal(resWithCustom.totalEvaluated, MODEL_PRESETS.length + 1);
  assert.equal(resWithCustom.options.extraModelCount, 1);
  const foundCustom =
    resWithCustom.fitsInVram.find((e) => e.model.id === customHfModel.id) ??
    resWithCustom.unlockedByStreaming.find((e) => e.model.id === customHfModel.id);
  assert.ok(foundCustom, 'Custom imported HF model must appear in Mode 2 ranked output');
  assert.equal(foundCustom.bucket, 'fits_in_vram');

  // Filter by useCase='coding' and minTokPerSec=50
  const filtered = rankModelsForRig(rig, MODEL_PRESETS, {
    useCaseFilter: 'coding',
    minTokPerSec: 50,
  });
  assert.ok(filtered.totalEvaluated < MODEL_PRESETS.length);
  for (const entry of [...filtered.fitsInVram, ...filtered.unlockedByStreaming]) {
    assert.ok(entry.model.useCases.includes('coding'), `Expected coding useCase on ${entry.model.id}`);
    assert.ok(
      entry.bestRecipe.simulation.estimatedTokPerSec >= 50,
      `Expected >= 50 tok/s on ${entry.model.id}, got ${entry.bestRecipe.simulation.estimatedTokPerSec}`,
    );
  }
});

// -----------------------------------------------------------------------------
// 4. Mode 3: compareVpsVsBuyNew (5 Providers, New Retail Only, Math, Geo URLs)
// -----------------------------------------------------------------------------

test('3a. Mode 3 enforces 5 approved VPS providers, new-retail-only hardware, accurate electricity & break-even math, and monotonic 0..36 TCO curve', () => {
  const model32B = getModel('qwen-3-32b');
  const electricityUsdPerKwh = 0.2;
  const dutyCycleFraction = 0.3;

  const res = compareVpsVsBuyNew(model32B, {
    targetContext: 16384,
    minTokPerSec: 15,
    electricityUsdPerKwh,
    dutyCycleFraction,
    includeElectricity: true,
    pricingMode: 'standard',
    amazonRegion: 'us',
  });

  assert.ok(res.qualifyingVpsOptions.length >= 4, 'Expected multiple qualifying VPS options for 32B');
  assert.ok(res.qualifyingRetailOptions.length >= 4, 'Expected multiple qualifying retail builds for 32B');
  assert.ok(res.bestVps && res.bestRetail, 'Expected both bestVps and bestRetail winners');

  // Strictly 5 approved VPS providers
  for (const opt of res.qualifyingVpsOptions) {
    assert.ok(
      APPROVED_PROVIDERS.has(opt.plan.providerId),
      `Unapproved VPS provider "${opt.plan.providerId}"`,
    );
    assert.ok(opt.providerUrl.startsWith('https://'));
    assert.ok(opt.winningRecipe.simulation.estimatedTokPerSec >= 15);
    assert.ok(opt.winningRecipe.simulation.maxSafeContextTokens >= 16384);
    assert.ok(!opt.caveat.includes(EM_DASH));
  }

  // Strictly sorted ascending by effectiveMonthlyUsd
  for (let i = 1; i < res.qualifyingVpsOptions.length; i++) {
    assert.ok(
      res.qualifyingVpsOptions[i - 1].effectiveMonthlyUsd <=
        res.qualifyingVpsOptions[i].effectiveMonthlyUsd,
    );
  }

  // Strictly isNewRetailAvailable === true on every GPU in every qualifying retail build
  for (const opt of res.qualifyingRetailOptions) {
    for (const slot of opt.build.rig.gpus) {
      const gpu = getGpuPreset(slot.gpuId);
      assert.equal(
        gpu.isNewRetailAvailable,
        true,
        `Non-retail / used GPU "${slot.gpuId}" leaked into Mode 3 retail build "${opt.build.id}"`,
      );
    }
    // Verify exact electricity formula: 730 * ((duty * load + (1 - duty) * idle) / 1000) * kwh
    const expectedBlendedW =
      dutyCycleFraction * opt.build.loadWatts + (1 - dutyCycleFraction) * opt.build.idleWatts;
    const expectedElec = Number(((730 * (expectedBlendedW / 1000)) * electricityUsdPerKwh).toFixed(2));
    assert.equal(opt.monthlyElectricityUsd, expectedElec);
    assert.equal(
      opt.tco24MonthUsd,
      Number((opt.totalUpfrontUsd + 24 * expectedElec).toFixed(2)),
    );
    assert.ok(opt.winningRecipe.simulation.estimatedTokPerSec >= 15);
  }

  // Rank both sides over the same period (24 months by default).
  for (let i = 1; i < res.qualifyingRetailOptions.length; i++) {
    assert.ok(
      res.qualifyingRetailOptions[i - 1].tco24MonthUsd <=
        res.qualifyingRetailOptions[i].tco24MonthUsd,
    );
  }

  // With a flat rate, no setup and a crossing inside 36 months, simple payback also agrees.
  const expectedBreakEven = Number(
    (
      res.bestRetail.totalUpfrontUsd /
      (res.bestVps.effectiveMonthlyUsd - res.bestRetail.monthlyElectricityUsd)
    ).toFixed(1),
  );
  assert.equal(res.breakEvenMonths, expectedBreakEven);

  // Verify monotonic 0..36 month TCO crossover curve
  assert.equal(res.tcoCurve.length, 37);
  assert.equal(res.tcoCurve[0].month, 0);
  assert.equal(res.tcoCurve[36].month, 36);
  assert.equal(res.tcoCurve[0].retailCumulativeUsd, res.bestRetail.totalUpfrontUsd);
  assert.equal(res.tcoCurve[36].retailCumulativeUsd, res.bestRetail.tco36MonthUsd);
  for (let m = 1; m <= 36; m++) {
    assert.equal(res.tcoCurve[m].month, m);
    assert.ok(
      res.tcoCurve[m].vpsCumulativeUsd > res.tcoCurve[m - 1].vpsCumulativeUsd,
      `VPS TCO curve must increase monotonically at month ${m}`,
    );
    assert.ok(
      res.tcoCurve[m].retailCumulativeUsd >= res.tcoCurve[m - 1].retailCumulativeUsd,
      `Retail TCO curve must be monotonically non-decreasing at month ${m}`,
    );
  }

  // Verify includeElectricity=false zeros monthly power cost cleanly
  const noPower = compareVpsVsBuyNew(model32B, {
    includeElectricity: false,
  });
  assert.ok(noPower.qualifyingRetailOptions.every((o) => o.monthlyElectricityUsd === 0));

  // Verify promo pricingMode applies discounted monthly rates and remains monotonic across renewal
  const promoRes = compareVpsVsBuyNew(model32B, {
    pricingMode: 'promo',
  });
  assert.ok(promoRes.bestVps);
  assert.ok(promoRes.bestVps.effectiveMonthlyUsd <= res.bestVps.standardMonthlyUsd);
  for (let m = 1; m <= 36; m++) {
    assert.ok(
      promoRes.tcoCurve[m].vpsCumulativeUsd > promoRes.tcoCurve[m - 1].vpsCumulativeUsd,
    );
  }

  // Verify breakEvenMonths === null when local electricity exceeds VPS monthly cost
  const extremePower = compareVpsVsBuyNew(getModel('llama-3.1-8b'), {
    electricityUsdPerKwh: 5.0,
    dutyCycleFraction: 1.0,
    includeElectricity: true,
  });
  assert.ok(extremePower.bestVps && extremePower.bestRetail);
  assert.ok(extremePower.bestRetail.monthlyElectricityUsd >= extremePower.bestVps.effectiveMonthlyUsd);
  assert.equal(extremePower.breakEvenMonths, null);
});

test('3b. Mode 3 generates clean geo-routed Amazon search URLs (US/UK/DE/CA, zero /dp/ ASINs, zero affiliate tags)', () => {
  const model = getModel('llama-3.1-8b');
  const expectedDomains: Record<'us' | 'uk' | 'de' | 'ca', string> = {
    us: 'https://www.amazon.com/s?',
    uk: 'https://www.amazon.co.uk/s?',
    de: 'https://www.amazon.de/s?',
    ca: 'https://www.amazon.ca/s?',
  };

  for (const region of ['us', 'uk', 'de', 'ca'] as const) {
    const res = compareVpsVsBuyNew(model, { amazonRegion: region });
    assert.ok(res.qualifyingRetailOptions.length > 0);
    for (const opt of res.qualifyingRetailOptions) {
      assert.ok(
        opt.amazonUrl.startsWith(expectedDomains[region]),
        `Expected ${region} Amazon URL to start with ${expectedDomains[region]}, got ${opt.amazonUrl}`,
      );
      assert.ok(!opt.amazonUrl.includes('/dp/'), `ASIN /dp/ link forbidden: ${opt.amazonUrl}`);
      assert.ok(!opt.amazonUrl.includes('tag='), `Default affiliate tag must be empty: ${opt.amazonUrl}`);
      assert.ok(opt.amazonUrl.includes('k='), `Search query param k= missing: ${opt.amazonUrl}`);
    }
  }
});

// -----------------------------------------------------------------------------
// 5. Strict Zero Em-Dash Audit (Source Files + Runtime Outputs)
// -----------------------------------------------------------------------------

test('4. Zero em dashes (U+2014) in rigSolver.ts, rigCostSolver.ts, rigSolver.test.ts, and generated outputs', () => {
  const repoRoot = path.resolve(import.meta.dirname, '../../../..');
  const filesToCheck = [
    path.join(repoRoot, 'src/lib/utils/rigSolver.ts'),
    path.join(repoRoot, 'src/lib/utils/rigCostSolver.ts'),
    path.join(repoRoot, 'src/lib/utils/__tests__/rigSolver.test.ts'),
  ];

  for (const filePath of filesToCheck) {
    const content = fs.readFileSync(filePath, 'utf8');
    assert.equal(
      content.includes(EM_DASH),
      false,
      `Found forbidden em dash (U+2014) in ${filePath}`,
    );
  }

  // Runtime string sweep across all 3 modes
  const stringsToAudit: string[] = [];
  for (const p of RIG_ARCHETYPE_PRESETS) {
    stringsToAudit.push(p.name, p.shortName, p.badge, p.summary);
  }

  const m1Fit = solveOptimalRecipes(getArchetype('gaming-pc-rtx4090'), getModel('qwen-3-32b'));
  for (const r of m1Fit.recipes) {
    stringsToAudit.push(r.title, r.qualityTierLabel, r.whyItWon, r.simulation.runCommandLabel, r.simulation.runCommand);
    stringsToAudit.push(...r.simulation.warnings, ...r.simulation.advisories);
  }
  const cmpRows = compareAllRuntimesForRig(getArchetype('gaming-pc-rtx4090'), getModel('qwen-3-32b'), undefined, m1Fit);
  for (const row of cmpRows) {
    stringsToAudit.push(row.reason, ...row.badges);
    if (row.bestSimulation) {
      stringsToAudit.push(row.bestSimulation.runCommandLabel, row.bestSimulation.runCommand);
    }
  }

  const m1Impossible = solveOptimalRecipes(getArchetype('budget-laptop-rtx4060'), getModel('kimi-k3.1-pro'));
  if (m1Impossible.cannotFitDiagnostic) {
    stringsToAudit.push(
      m1Impossible.cannotFitDiagnostic.headline,
      m1Impossible.cannotFitDiagnostic.explanation,
      ...m1Impossible.cannotFitDiagnostic.suggestedUpgrades,
    );
  }

  const m2 = rankModelsForRig(getArchetype('epyc-server-5090-512g'));
  for (const e of [...m2.fitsInVram.slice(0, 10), ...m2.unlockedByStreaming.slice(0, 10)]) {
    stringsToAudit.push(e.bestRecipe.title, e.bestRecipe.qualityTierLabel, e.bestRecipe.whyItWon);
    if (e.streamingMethodLabel) stringsToAudit.push(e.streamingMethodLabel);
  }

  const m3 = compareVpsVsBuyNew(getModel('llama-3.3-70b'));
  stringsToAudit.push(m3.verdictSummary);
  for (const v of m3.qualifyingVpsOptions) {
    stringsToAudit.push(v.caveat, v.winningRecipe.whyItWon);
  }
  for (const r of m3.qualifyingRetailOptions) {
    stringsToAudit.push(r.winningRecipe.whyItWon);
  }

  for (const s of stringsToAudit) {
    assert.equal(s.includes(EM_DASH), false, `Em dash found in runtime string: ${s}`);
  }
});

test('14. Qwen4 35B-A3B on RTX 5090 + 32 GB DDR5 reports accurate RAM lookup table & effective avg bpw explanation', () => {
  const qwen4 = getModel('qwen-4-35b-a3b');
  const rig5090: RigSpec = {
    osEnv: 'linux_desktop',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 32,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-5090-32', linkType: 'pcie5_x16', isDisplayPrimary: true }],
  };
  const solve = solveOptimalRecipes(rig5090, qwen4, { targetContext: 16384 });
  const maxSpeed = solve.recipes.find((r) => r.role === 'max_speed');
  assert.ok(maxSpeed, 'Expected max_speed recipe for Qwen4 35B-A3B on RTX 5090');
  assert.ok(
    maxSpeed.whyItWon.includes('effective avg incl. lookup table'),
    `Expected clarified effective avg bpw copy, got: ${maxSpeed.whyItWon}`,
  );
  assert.ok(
    maxSpeed.whyItWon.includes('100% in VRAM') && maxSpeed.whyItWon.includes('N-gram table'),
    `Expected accurate VRAM + RAM lookup table phrasing, got: ${maxSpeed.whyItWon}`,
  );
  assert.equal(
    maxSpeed.simulation.config.quantId,
    'nvfp4',
    `Blackwell RTX 5090 Auto quant should prefer native NVFP4 over MXFP4, got ${maxSpeed.simulation.config.quantId}`,
  );
  assert.ok(!maxSpeed.whyItWon.includes(EM_DASH));
});
