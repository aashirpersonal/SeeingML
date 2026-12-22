// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
import assert from 'node:assert/strict';
import test from 'node:test';
import {
  compatibleCalculatorChoices as choices,
  resolveCalculatorChoice as update,
} from '../calculatorChoices';
import { editableArchitecture } from '../modelIdentity';
import {
  DEFAULT_CALCULATOR_STATE as base,
  MODEL_PRESETS,
  QUICK_SCENARIOS,
  calculateVramBreakdown as estimate,
  resolveModel,
  type CalculatorState,
} from '../llmVramEngine';
import { simulateRigRun, type RigSpec } from '../rigPhysicsEngine';
import { fetchHfGguf, type HfGgufChoice } from '../hfGguf';

test('model changes resolve dependent settings without discarding a supported workload', () => {
  const initial = { ...base, batchSize: 2, contextLength: 6789, kvPrecisionId: 'q8' as const };
  for (const model of MODEL_PRESETS) {
    const next = update(initial, {
      modelId: model.id,
      quantId: model.defaultQuantId ?? base.quantId,
    });
    const options = choices(next);
    assert.ok(options.runtimeIds.includes(next.runtime), model.id);
    assert.ok(options.quantIds.includes(next.quantId), model.id);
    assert.ok(options.kvIds.includes(next.kvPrecisionId), model.id);
    assert.equal(next.contextLength, Math.min(6789, model.maxContext), model.id);
    assert.equal(next.batchSize, 2);
    assert.deepEqual(update(next, {}), next, model.id);
  }
});

test('only valid combinations appear on the calculator, including over-capacity ones', () => {
  const defaults = choices(base);
  assert(!defaults.runtimeIds.includes('strata'));
  assert(!defaults.kvIds.includes('fp8'));
  assert(!defaults.quantIds.includes('fp8'));
  for (const scenario of QUICK_SCENARIOS) {
    const state = update(base, scenario.state);
    assert.equal(estimate(state).unsupportedReason, null, scenario.id);
  }
  const big = update(base, { modelId: 'llama-3.3-70b', gpuId: 'rtx-4060-8' });
  assert.equal(estimate(big).status, 'oom');
  assert.equal(estimate(big).unsupportedReason, null);
});

test('switching runtimes or device pools clears stale placement, cache and reservation settings', () => {
  const old: CalculatorState = {
    ...base,
    gpuReserveGiB: 1,
    offloadLayers: 8,
    kvPrecisionId: 'q4',
    quantId: 'q4_k_m',
  };
  const server = update(old, { runtime: 'vllm' });
  assert.equal(server.offloadLayers, 0);
  assert.equal(server.gpuReserveGiB, 1);
  assert.equal(server.kvPrecisionId, 'fp16');
  assert.notEqual(server.quantId, 'q4_k_m');
  const local = update({ ...server, batchSize: 4, prefixCacheShare: 0.3 }, { gpuId: 'cpu-ram-32' });
  assert.equal(local.runtime, 'llamacpp');
  assert.equal(local.prefixCacheShare, 0);
  assert.equal(local.gpuReserveGiB, undefined);
  assert.equal(local.batchSize, 4);
  assert.equal(estimate(local).unsupportedReason, null);
  assert.equal(old.offloadLayers, 8);
});

test('unsupported native precision cannot generate a command on either surface', () => {
  const rig: RigSpec = {
    osEnv: 'linux_headless',
    cpuFamilyId: 'ryzen_7000_9000',
    hostRamGB: 64,
    storageTier: 'nvme4',
    gpus: [{ gpuId: 'rtx-3060-12' }],
  };
  const old: CalculatorState = { ...base, gpuId: 'rtx-3060-12', runtime: 'vllm', quantId: 'nvfp4' };
  const options = choices(old);
  assert(!options.quantIds.includes('nvfp4'));
  assert(!options.kvIds.includes('fp8'));
  const lab = simulateRigRun(rig, resolveModel(base.modelId, base.customModel), {
    engineId: 'vllm',
    contextLength: 8192,
    offloadMode: 'vram_only',
    quantId: 'nvfp4',
    kvPrecisionId: 'fp16',
  });
  for (const result of [estimate(old), lab]) {
    assert.match(result.unsupportedReason ?? '', /NVFP4/);
    assert.match(result.runCommand, /^#[^\n]*$/);
  }
  assert.equal(estimate(update(old, {})).unsupportedReason, null);
});

test('editing imported geometry drops its source, revision and file-dependent claims', () => {
  const model = {
    ...base.customModel,
    sourceKind: 'hub-config' as const,
    hfRepoId: 'demo/model',
    hfRevision: 'f'.repeat(40),
    nativeWeightsBpw: 4.2,
  };
  const resolved = resolveModel('custom', model);
  assert.equal(resolved.hfRevision, model.hfRevision);
  const changed = editableArchitecture(model);
  assert.equal(changed.localOnly, true);
  assert.equal(changed.sourceKind, 'edited');
  assert.equal(changed.hfRepoId, undefined);
  assert.equal(changed.hfRevision, undefined);
  assert.equal(changed.nativeWeightsBpw, undefined);
  assert.equal(changed.layers, model.layers);
  assert.match(estimate({ ...base, modelId: 'custom', customModel: changed }).runCommand, /^#/);
});

test('multiple GGUF files offer only unique, complete paths pinned to the requested snapshot', async () => {
  const revision = '1'.repeat(40);
  const entries = [
    'model Q8_0.gguf',
    'A/Q4_K_M.gguf',
    'dup.gguf',
    'dup.gguf',
    'mmproj.gguf',
    'shard-00001-of-00002.gguf',
  ];
  const files = entries.map((rfilename) => ({ rfilename, size: 1234567 }));
  await assert.rejects(
    fetchHfGguf('demo/model', revision, files, undefined, new AbortController().signal),
    (err: Error & { choices: HfGgufChoice[] }) => {
      assert.deepEqual(
        err.choices.map((c) => c.filename),
        entries.slice(0, 2),
      );
      assert.equal(
        err.choices[0].url,
        'https://huggingface.co/demo/model/resolve/' + revision + '/model%20Q8_0.gguf',
      );
      assert.equal(err.choices[1].fileSize, 1234567);
      return true;
    },
  );
});
