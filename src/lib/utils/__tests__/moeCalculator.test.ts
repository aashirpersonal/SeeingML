// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_CALCULATOR_STATE,
  GIB,
  applyCalculatorPatch,
  buildContextCliffSeries,
  buildSpecCardViewModel,
  calculateVramBreakdown as calculate,
  calculatorShareRestriction,
  evaluateHardwareMatrix,
  readCalculatorSetup,
  round2,
  serializeStateToQuery,
  type CalculatorState,
} from '../llmVramEngine';

const mixtral: CalculatorState = {
  ...DEFAULT_CALCULATOR_STATE,
  modelId: 'mixtral-8x7b',
  gpuId: 'rtx-4080-16',
  gpuCount: 2,
  quantId: 'q4_k_m',
  kvPrecisionId: 'fp16',
  runtime: 'llamacpp',
  contextLength: 8192,
  hostRamGB: 64,
};
const qwen = { ...mixtral, modelId: 'qwen-3-30b-a3b', gpuId: 'rtx-4070-12' };

function replay(state: CalculatorState) {
  assert.equal(calculatorShareRestriction(state), null);
  const setup = readCalculatorSetup('?' + serializeStateToQuery(state));
  assert.deepEqual(setup.unavailable, []);
  const result = calculate(state);
  const restored = calculate(setup.state);
  assert.deepEqual(restored.devicePlan, result.devicePlan);
  assert.equal(restored.status, result.status);
  assert.equal(restored.runCommand, result.runCommand);
  return result;
}

test('a resident MoE template pins the output unit, cache, devices and local model', () => {
  for (const state of [mixtral, qwen]) {
    const result = replay({ ...state, gpuReservesGiB: [0.2, 0.15], hostReserveGiB: 1.5 });
    const plan = result.devicePlan;
    assert.ok(plan?.moe);
    assert.equal(plan.kind, 'layer');
    assert.equal(plan.hostLayers, 0);
    assert.equal(plan.host?.usableBytes, 62.5 * GIB);
    assert.ok(plan.hostWeightsBytes > 0);
    assert.equal(
      plan.weightsBytes + plan.hostWeightsBytes,
      plan.moe.payloadBytes + plan.moe.paddingBytes,
    );
    assert.equal(result.totalWeightsGB, round2(plan.moe.payloadBytes / GIB));
    assert.equal(result.routedExpertsGB, round2(plan.moe.storedExpertBytes / GIB));
    assert.ok(plan.moe.storedExpertBytes > plan.moe.activeExpertBytes);
    assert.equal(result.totalVramGB, round2(plan.requiredBytes / GIB));
    assert.match(result.verdict, /input embedding.*host RAM/i);
    assert.match(result.verdict, /estimate.*matching local GGUF.*peak GPU memory can differ/i);
    assert.match(result.runCommand, /llama-cli -m "path\/to\/.*-Q4_K_M\.gguf" -ngl 999/);
    assert.match(result.runCommand, /--split-mode layer --fit off/);
    assert.match(
      result.runCommand,
      state === mixtral ? /--tensor-split 17,16 / : /--tensor-split 25,24 /,
    );
    assert.match(result.runCommand, /--no-op-offload --device CUDA0,CUDA1 --kv-offload -np 1/);
    assert.match(result.runCommand, /-ctk f16 -ctv f16/);
  }
});

test('reserve order and a single byte decide local fit even with pooled headroom', () => {
  const repaired = replay({ ...mixtral, gpuReservesGiB: [1.5, 0.15], offloadTables: true });
  assert.notEqual(repaired.status, 'oom');
  assert.deepEqual(
    repaired.devicePlan?.devices.map((d) => d.layerCount),
    [16, 16],
  );
  const good = replay({ ...mixtral, gpuReservesGiB: [0.15, 1.5] });
  assert.notEqual(good.status, 'oom');
  assert.deepEqual(
    good.devicePlan?.devices.map((d) => d.layerCount),
    [17, 15],
  );
  const [reserve, secondary] = good.devicePlan!.devices.map(
    (d) => 16 - d.memory.requiredBytes / GIB,
  );
  // Leave 64 MiB spare on the other GPU, too little for one more block.
  const exact = replay({ ...mixtral, gpuReservesGiB: [reserve, secondary - 1 / 16] });
  assert.equal(exact.devicePlan?.marginBytes, 0);
  assert.equal(exact.status, 'tight');
  const over = replay({ ...mixtral, gpuReservesGiB: [reserve + 1 / GIB, secondary - 1 / 16] });
  assert.ok(over.totalVramGB < over.usableGpuCapacityGB);
  assert.equal(over.devicePlan?.marginBytes, -1);
  assert.equal(over.overflowGB, 0);
  assert.equal(over.status, 'oom');
  assert.match(over.verdict, /GPU 1 is <0.01 GiB short/);
  assert.equal(over.estimatedTokPerSec, null);
  assert.equal(over.denseComparisonTokPerSec, null);
  assert.match(over.runCommand, /^# .*exceeds its memory budget\.$/);
  assert.doesNotMatch(over.runCommand, /llama-cli/);
});

test('both context cliffs, smart fixes and hardware rankings replay the fixed split', () => {
  for (const base of [mixtral, { ...qwen, gpuReservesGiB: [1.5, 0.15] }]) {
    const fit = calculate(base);
    const boundary = fit.maxSafeContextTokens;
    assert.ok(boundary > base.contextLength && boundary < 32768);
    const recut = replay({ ...base, contextLength: boundary + 1 });
    assert.notEqual(recut.status, 'oom');
    assert.notEqual(recut.runCommand, fit.runCommand);
    const state = { ...base, contextLength: base === mixtral ? 32768 : 40960 };
    const failure = replay(state);
    assert.equal(failure.status, 'oom');
    const trim = failure.smartFixes.find((fix) => fix.patch.contextLength)!.patch.contextLength!;
    assert.equal(trim, base === mixtral ? 32000 : 39424);
    assert.ok(trim > boundary);
    assert.notEqual(replay({ ...base, contextLength: trim }).status, 'oom');
    assert.equal(replay({ ...base, contextLength: trim + 1 }).status, 'oom');
    for (const { id, patch } of failure.smartFixes) {
      const next = calculate(applyCalculatorPatch(state, patch));
      assert.equal(next.unsupportedReason, null, id);
      assert.notEqual(next.status, 'oom', id);
      if (patch.quantId || patch.kvPrecisionId || patch.contextLength || (patch.gpuCount ?? 0) > 1)
        assert.ok(next.devicePlan?.moe, id);
    }
    const series = buildContextCliffSeries(state, failure);
    assert.equal(series.activeCliffTokens, boundary);
    assert.equal(series.gqaCliffTokens, boundary);
    for (const point of series.points.filter((p) => p.contextTokens <= 32768)) {
      const sample = calculate({ ...state, contextLength: point.contextTokens });
      assert.equal(point.activeTotalGB, sample.totalVramGB);
      assert.equal(point.gqaTotalGB, sample.totalVramGB);
    }
    const row = evaluateHardwareMatrix(state).find((r) => r.gpu.id === base.gpuId)!;
    assert.equal(row.minGpusNeeded, 4);
    const selected = calculate(applyCalculatorPatch(state, { gpuCount: row.minGpusNeeded }));
    assert.notEqual(selected.status, 'oom');
    assert.equal(row.estimatedTokPerSec, selected.estimatedTokPerSec);
    assert.equal(row.requiredHostRamGB, selected.requiredHostRamGB);
  }
});

test('host exhaustion and an unknown host have different diagnostics', () => {
  const limited = { ...qwen, hostReserveGiB: 63.8 };
  const failure = replay(limited);
  assert.equal(failure.hostMemory?.status, 'oom');
  assert.equal(failure.status, 'oom');
  assert.equal(failure.estimatedTokPerSec, null);
  assert.doesNotMatch(failure.runCommand, /llama-cli/);
  assert.match(failure.verdict, /Host RAM is/);
  const trim = failure.smartFixes.find((f) => f.id === 'host-context')!;
  assert.equal(trim.patch.contextLength, failure.maxSafeContextTokens);
  assert.notEqual(replay(applyCalculatorPatch(limited, trim.patch)).status, 'oom');
  const unknown = { ...qwen, hostRamGB: 0 };
  const result = replay(unknown);
  assert.equal(result.hostMemory?.status, 'unknown');
  assert.match(result.verdict, /Only the GPU budget/);
  assert.match(buildSpecCardViewModel(unknown, result).statusText, /CHECK HOST RAM/);
  assert.ok(calculatorShareRestriction({ ...limited, hostRamGB: 8, hostReserveGiB: 7.8 }));
});

test('a rejected fixed split cannot silently revert to a pooled launch', () => {
  for (const state of [
    { ...mixtral, contextLength: 32769 },
    { ...qwen, contextLength: 40961 },
    { ...mixtral, gpuCount: 16 },
    { ...mixtral, gpuReservesGiB: [0.2] },
    { ...mixtral, gpuReservesGiB: [0, -1] },
    { ...qwen, kvStreaming: true },
  ]) {
    const result = calculate(state);
    assert.ok(result.unsupportedReason);
    assert.equal(result.devicePlan, null);
    assert.equal(result.estimatedTokPerSec, null);
    assert.doesNotMatch(result.runCommand, /llama-cli/);
  }
});

test('the fixed MoE estimate stays scoped to the two presets and supported modes', () => {
  for (const quantId of ['fp16', 'q8_0', 'q6_k', 'q4_k_m'] as const)
    for (const kvPrecisionId of ['fp16', 'q8', 'q4'] as const)
      assert.ok(calculate({ ...qwen, quantId, kvPrecisionId }).devicePlan?.moe);
  const server = calculate({ ...qwen, batchSize: 2 });
  assert.ok(server.devicePlan?.moe);
  assert.match(server.runCommand, /llama-server .* -np 2 -c 16384 /);
  const controls: Partial<CalculatorState>[] = [
    { gpuCount: 1 },
    { gpuId: 'custom' },
    { gpuId: 'rx-7900-xtx-24' },
    { batchSize: 257 },
    { modelId: 'qwen-3-omni-30b-a3b' },
    { modelId: 'llama-3.1-8b' },
    { runtime: 'ollama' },
    { runtime: 'strata' },
    { mode: 'lora' },
    { quantId: 'q3_k_m' },
    { offloadLayers: 1 },
    { moeOffloadLayers: 1 },
    { llamaMoeCache: true },
  ];
  for (const variant of controls)
    assert.equal(calculate({ ...qwen, ...variant }).devicePlan?.moe, undefined);
});

test('parallel capacity returns zero when even the first page is too large', () => {
  for (const variant of [
    { ...qwen, gpuCount: 1, gpuId: 'rtx-3060-12' },
    { ...mixtral, modelId: 'llama-3.3-70b' },
  ]) {
    const result = replay({ ...variant, batchSize: 2 });
    assert.equal(result.status, 'oom');
    assert.equal(result.maxSafeContextTokens, 0);
    assert.equal(result.estimatedTokPerSec, null);
    assert.doesNotMatch(result.runCommand, /llama-(server|cli)/);
  }
});

test('parallel single-card MoE keeps the display reserve and charges each slot', () => {
  const result = replay({
    ...qwen, gpuCount: 1, gpuId: 'rtx-4090-24', gpuReserveGiB: 0.5, batchSize: 3,
    contextLength: 8193,
  });
  assert.ok(result.devicePlan?.moe);
  assert.equal(result.devicePlan.usableBytes, 23.5 * GIB);
  assert.equal(result.devicePlan.cacheBytes, 8448 * 3 * 48 * 2 * 4 * 128 * 2);
  assert.match(result.runCommand, /llama-server .* -np 3 -c 24579 /);
  assert.match(result.runCommand, /--no-kv-unified --kv-unified-per-slot 8193/);
  assert.doesNotMatch(result.runCommand, /--tensor-split/);
});
