// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_PRESETS } from '../llmVramEngine';
import { parseLabQuery } from '../rigLabQuery';
import { RIG_ARCHETYPE_PRESETS, solveOptimalRecipes } from '../rigSolver';
import { buildTuneChoices } from '../../../components/tools/rig-lab/tuneChoices';
import {
  contextOptions,
  featuredFormats,
  fitsTune,
  memoryMargin,
  simulateTunedRun,
  userOptions,
} from '../../../components/tools/rig-lab/tuneFormats';

function sample(preset: string, modelId = 'qwen-4-35b-a3b') {
  const options = parseLabQuery(
    new URLSearchParams({ preset, model: modelId, ctx: '8192' }),
    RIG_ARCHETYPE_PRESETS,
  );
  const model = MODEL_PRESETS.find((m) => m.id === modelId)!;
  const { rig } = options;
  const base = solveOptimalRecipes(rig, model, options).recipes[0].simulation;
  return { rig, model, base, options };
}

test('Tune previews use the same workload and placement as a manual pin', () => {
  const { rig, model, base, options } = sample('gaming-pc-rtx4090');
  const pinned = { ...options, pinnedKvPrecisionId: 'q8' as const, pinnedQuantId: 'fp8' as const };
  const choices = buildTuneChoices(rig, base, pinned);
  const selected = choices.candidates.find(
    (choice) => choice.config.quantId === pinned.pinnedQuantId,
  );
  assert.ok(selected);
  assert.deepEqual(selected, simulateTunedRun(rig, model, base, pinned));
  assert.equal(selected.config.kvPrecisionId, 'q8');
  assert.equal(selected.config.contextLength, 8192);
  assert.equal(choices.automatic.config.kvPrecisionId, 'q8');
  assert.equal(choices.automatic.config.quantId, base.config.quantId);
  assert.equal(simulateTunedRun(rig, model, base, options), base);
  assert.ok(!choices.candidates.some((choice) => choice.config.quantId === 'nvfp4'));
  assert.ok([...choices.unavailable.values()].flat().includes('NVFP4'));
});

test('Supported over-budget formats stay testable but never become suggestions', () => {
  for (const [preset, model, limit] of [
    ['budget-laptop-rtx4060', 'qwen-4-35b-a3b', 'Host RAM'],
    ['mac-studio-m4-max-128', 'llama-3.3-70b', 'Unified memory'],
  ]) {
    const { rig, base, options } = sample(preset, model);
    const choices = buildTuneChoices(rig, base, options);
    const oversized = choices.candidates.find((choice) => choice.config.quantId === 'fp16')!;
    assert.equal(oversized.status, 'oom');
    assert.ok(memoryMargin(oversized).startsWith(limit));
    assert.match(memoryMargin(oversized), /GiB short$/);
    const suggested = featuredFormats(choices.automatic, choices.candidates);
    assert.ok(suggested.size > 0 && suggested.size <= 2);
    assert.ok(!suggested.has(oversized.config.quantId));
    assert.ok(!suggested.has(base.config.quantId));
    const withPin = featuredFormats(
      choices.automatic,
      choices.candidates,
      oversized.config.quantId,
    );
    assert.ok(withPin.has(oversized.config.quantId));
    assert.ok(withPin.size <= 2);
    for (const id of suggested)
      assert.ok(fitsTune(choices.candidates.find((c) => c.config.quantId === id)!));
  }
});

test('The manual llama.cpp choices include valid formats skipped by automatic search', () => {
  const { rig, base, options } = sample('gaming-pc-rtx4090', 'llama-3.3-70b');
  const { candidates } = buildTuneChoices(rig, base, options);
  assert.ok(candidates.some((sim) => sim.config.quantId === 'iq4_xs' && fitsTune(sim)));
});

test('Workload options preserve nonstandard shared settings, maxima, and fixed files', () => {
  assert.deepEqual(contextOptions(8100, 3000), [1024, 2048, 3000, 4096, 8100]);
  assert.deepEqual(contextOptions(512, 2048), [512]);
  assert.deepEqual(userOptions(3, false), [1, 2, 3, 4, 8, 16, 32, 64]);
  assert.deepEqual(userOptions(1, true), [1]);
});
