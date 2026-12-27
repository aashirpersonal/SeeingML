// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { DEFAULT_LAB_SETUP, parseLabQuery, serializeLabQuery } from '../rigLabQuery';
import { buildRigCalculatorLink } from '../rigCalculatorLink';
import { MODEL_PRESETS } from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';

const rig: RigSpec = {
  osEnv: 'linux_headless',
  cpuFamilyId: 'modern_standard',
  hostRamGB: 64,
  storageTier: 'nvme4',
  gpus: [{ gpuId: 'arc-pro-b70-32' }],
  llamaBackend: 'vulkan',
  arcBuild: 10286,
};
const model = MODEL_PRESETS.find(m => m.id === 'qwen-3.6-27b')!;
function link(machine: RigSpec) {
  return new URLSearchParams(serializeLabQuery({
    ...DEFAULT_LAB_SETUP,
    rig: machine,
    selectedModelId: model.id,
    activePresetId: null,
    setupComplete: true,
  }));
}

test('shared Arc build survives Lab replay and a Calculator transfer explains its limits', () => {
  const restored = parseLabQuery(link(rig)).rig;
  assert.equal(restored.arcBuild, rig.arcBuild);
  assert.equal(restored.llamaBackend, rig.llamaBackend);
  const run = simulateRigRun(restored, model, {
    engineId: 'llamacpp', quantId: 'q4_k_m', kvPrecisionId: 'fp16',
    contextLength: 32768, promptTokens: 32768, batchSize: 1, speculativeMode: 'off',
  });
  const target = buildRigCalculatorLink(run, restored, model.id);
  assert.ok(target.url);
  assert.ok(target.differences.some(s => s.includes('b10286')));
  const current = link({ ...rig, arcBuild: undefined });
  assert.equal(current.has('arcBuild'), false);
  assert.equal(parseLabQuery(current).rig.arcBuild, undefined);
});

test('inapplicable or malformed build pins cannot turn into a different Lab setup', () => {
  for (const raw of ['b9123', '8000.0', '8e3', '7999', '-9000', '100000', '']) {
    const q = link(rig);
    q.set('arcBuild', raw);
    assert.throws(() => parseLabQuery(q), /Arc build/);
  }
  for (const gpus of [[{ gpuId: 'rtx-4090-24' }], [...rig.gpus, ...rig.gpus]]) {
    const q = link({ ...rig, gpus, arcBuild: undefined });
    q.set('arcBuild', '10000');
    assert.throws(() => parseLabQuery(q), /Arc build/);
    assert.throws(() => link({ ...rig, gpus }), /Arc build/);
  }
});
