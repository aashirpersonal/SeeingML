// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_PRESETS } from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { compareAllRuntimesForRig, rankModelsForRig, solveOptimalRecipes } from '../rigSolver';

// Compact synthetic Q8_0 directory, 32 blocks and separate input/output matrices.
const base = MODEL_PRESETS.find((m) => m.id === 'llama-3.1-8b')!;
const mib = 1024 ** 2;
function inventoryModel(blockMiB: number) {
  const blockOffsets = Array.from({ length: base.layers + 1 }, (_, i) => i * blockMiB * mib);
  const payloadBytes = blockOffsets[base.layers] + 1024 * mib;
  return {
    ...base,
    gguf: {
      revision: 'demo',
      filename: 'synthetic.gguf',
      quantId: 'q8_0',
      fileSize: payloadBytes + 1024,
      dataStart: 1024,
      payloadBytes,
      tensorCount: 292,
      inputBytes: 512 * mib,
      sharedBytes: 0,
      blockOffsets,
      blockParameters: 7e9,
      devicePadding: { blockOffsets: blockOffsets.map(() => 0), sharedBytes: 0, outputBytes: 0 },
    },
  } as const;
}
const model = inventoryModel(222);
const rig: RigSpec = {
  gpus: [{ gpuId: 'rtx-2060-6' }, { gpuId: 'rtx-2060-6' }],
  osEnv: 'windows_wddm',
  hostRamGB: 32,
  cpuFamilyId: 'ryzen_7000_9000',
  storageTier: 'nvme4',
};
const opts = { targetContext: 65_536, speculativePreference: 'off' } as const;

test('multi-GPU GGUF search and comparison retain feasible CPU prefixes for the same file', () => {
  const result = solveOptimalRecipes(rig, model, opts);
  const rank = rankModelsForRig(rig, [model], opts);
  assert.equal(rank.fitsInVram.length, 0);
  assert.equal(rank.unlockedByStreaming.length, 1);
  assert.equal(result.allCandidates.length, 3);
  const compared = compareAllRuntimesForRig(rig, model, opts, result).filter((row) => row.fits);
  assert.equal(compared.length, 1);
  for (const sim of [
    ...result.allCandidates,
    compared[0].bestSimulation!,
    rank.unlockedByStreaming[0].bestRecipe.simulation,
  ]) {
    assert.equal(sim.config.engineId, 'llamacpp');
    assert.equal(sim.config.quantId, model.gguf.quantId);
    assert.equal(sim.config.offloadMode, 'auto');
    assert.equal(sim.resolvedOffloadMode, 'layer_offload');
    assert.equal(sim.model.gguf, model.gguf);
    assert.ok(sim.offloadLayersUsed > 0 && sim.offloadLayersUsed < model.layers);
    assert.equal(sim.offloadLayersUsed, sim.devicePlan?.hostLayers);
    assert.deepEqual(sim, simulateRigRun(rig, model, sim.config));
    assert.equal(
      simulateRigRun(rig, model, { ...sim.config, offloadMode: 'vram_only' }).status,
      'oom',
    );
  }
});

test('GGUF ranking still prefers resident KV and rejects a host overflow', () => {
  const short = { ...opts, targetContext: 32_768 };
  const rank = rankModelsForRig(rig, [model], short);
  assert.equal(rank.unlockedByStreaming.length, 0);
  const resident = rank.fitsInVram[0].bestRecipe.simulation;
  assert.equal(resident.config.kvPrecisionId, 'q4');
  assert.equal(resident.offloadLayersUsed, 0);
  const higher = solveOptimalRecipes(rig, model, short).allCandidates.find(
    (sim) => sim.config.kvPrecisionId === 'fp16',
  );
  assert.equal(higher?.resolvedOffloadMode, 'layer_offload');

  const constrained = { ...rig, hostRamGB: 4 };
  const long = { ...opts, targetContext: 131_072 };
  const result = solveOptimalRecipes(constrained, model, long);
  assert.equal(result.feasibleCount, 0);
  assert.match(result.cannotFitDiagnostic!.explanation, /host RAM/);
  assert.equal(rankModelsForRig(constrained, [model], long).unrunnableCount, 1);
});

test('reaching the file limit with a CPU block cannot prune a resident Q8 cache', () => {
  const capped = { ...inventoryModel(256), maxContext: 6144 };
  const options = { ...opts, targetContext: capped.maxContext };
  const result = solveOptimalRecipes(rig, capped, options);
  const half = result.allCandidates.find((sim) => sim.config.kvPrecisionId === 'fp16');
  assert.equal(half?.maxSafeContextTokens, capped.maxContext);
  assert.equal(half.offloadLayersUsed, 1);
  const q8 = result.allCandidates.find((sim) => sim.config.kvPrecisionId === 'q8');
  assert.equal(q8?.resolvedOffloadMode, 'vram_only');
  const rank = rankModelsForRig(rig, [capped], options);
  const selected = rank.fitsInVram[0].bestRecipe.simulation;
  assert.equal(selected.runCommand, q8.runCommand);
  assert.deepEqual(selected.devicePlan, q8.devicePlan);
});

test('a mixed-vendor GGUF search retains its existing VRAM-only policy', () => {
  const mixed = { ...rig, gpus: [rig.gpus[0], { gpuId: 'rx-7900-xtx-24' }] };
  const result = solveOptimalRecipes(mixed, model, opts);
  assert.ok(result.allCandidates.length);
  for (const sim of result.allCandidates) assert.equal(sim.config.offloadMode, 'vram_only');
});
