// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';

import type { GgufInventory } from '../../inference/ggufModel';
import { moeLayerUnits } from '../../inference/llamaMoe';
import { GIB } from '../../inference/residentMemory';
import { staticExpertSplit } from '../../inference/staticExpertSplit';

import { MODEL_PRESETS } from '../llmVramEngine';
import { simulateRigRun } from '../rigPhysicsEngine';

type Request = Parameters<typeof staticExpertSplit>[0];
const offsets = (n: number, width: number) => Array.from({ length: n + 1 }, (_, i) => i * width);

// Synthetic directory payload. Each block holds a gate and the remaining
// GPU tensors. The output follows all blocks and the input stays on host.
function fixture(n = 4, perBlock = 2, head = 2): Request & { model: { gguf: GgufInventory } } {
  const block = (perBlock + 1) * GIB;
  const payloadBytes = n * block + head * GIB + GIB;
  return {
    model: {
      isMoE: true,
      tieWordEmbeddings: false,
      layers: n,
      gguf: {
        filename: 'test.gguf',
        revision: 'local',
        quantId: 'mxfp4',
        architecture: 'qwen3moe',
        payloadBytes,
        fileSize: payloadBytes + 4096,
        dataStart: 4096,
        tensorCount: n * 10 + 3,
        inputBytes: GIB,
        sharedBytes: 0,
        blockParameters: n * block,
        blockOffsets: offsets(n, block),
        gateExpertOffsets: offsets(n, GIB),
        gateExpertBytes: n * GIB,
        routedExpertOffsets: offsets(n, 1.5 * GIB),
        routedExpertBytes: n * 1.5 * GIB,
        devicePadding: { blockOffsets: offsets(n, 0), sharedBytes: 0, outputBytes: 0 },
      },
    },
    placement: 'gate',
    devices: [{ usableVramGB: 23.8 }, { usableVramGB: 23.8 }],
    cacheGiB: 0,
    workspaceGiB: 0,
    contextLength: 4096,
    batchSize: 1,
    prefixShare: 0,
  };
}

test('36 blocks and a trailing head replace an unsafe 45,55 percentage command', () => {
  const req = fixture(36, 1.1875, 0.75);
  req.cacheGiB = 1;
  req.workspaceGiB = 1.25;
  const result = staticExpertSplit(req);
  assert.ok(result);
  // The percentage split gives the second GPU 19 blocks plus its head.
  assert.deepEqual(moeLayerUnits(36, [45, 55]), [17, 20]);
  assert.ok(19 * 1.1875 + 0.75 + 19 / 36 + 1.25 / 2 > 23.8);
  assert.deepEqual(result.ratios, [18, 19]);
  assert.deepEqual(moeLayerUnits(36, result.ratios), result.ratios);
  assert.deepEqual(result.weightsGiB, [21.375, 22.125]);
  assert.deepEqual(result.cacheGiB, [0.5, 0.5]);
  assert.deepEqual(result.workspaceGiB, [0.625, 0.625]);
  assert.equal(result.hostWeightsGiB, 37);
  assert.ok(result.marginGiB > 0.54 && result.marginGiB < 0.56);
});

test('pooled capacity can fit while every whole-layer split fails', () => {
  const req = fixture();
  req.devices = [{ usableVramGB: 5.125 }, { usableVramGB: 5.125 }];
  const result = staticExpertSplit(req);
  assert.ok(result);
  assert.equal(result.weightsGiB[0] + result.weightsGiB[1], 10);
  assert.equal(result.marginGiB, -0.875);
});

test('prefix offload uses each block size and removes only its expert padding', () => {
  const req = fixture();
  req.model.gguf = {
    ...req.model.gguf,
    payloadBytes: 6616,
    inputBytes: 200,
    sharedBytes: 16,
    blockOffsets: [0, 1000, 2300, 4000, 5800],
    routedExpertOffsets: [0, 700, 1500, 2400, 3400],
    routedExpertBytes: 3400,
    gateExpertOffsets: [0, 200, 450, 750, 1080],
    gateExpertBytes: 1080,
    routedExpertPaddingOffsets: offsets(4, 4),
    gateExpertPaddingOffsets: offsets(4, 2),
    devicePadding: { blockOffsets: offsets(4, 10), sharedBytes: 2, outputBytes: 4 },
  };
  const partial = staticExpertSplit({ ...req, placement: 2 });
  assert.ok(partial);
  assert.deepEqual(partial.ratios, [3, 2]);
  assert.deepEqual(
    partial.weightsGiB.map((x) => x * GIB),
    [2540, 2432],
  );
  assert.equal(partial.hostWeightsGiB * GIB, 1700);
  const all = staticExpertSplit({ ...req, placement: 'all' });
  assert.ok(all);
  assert.deepEqual(
    all.weightsGiB.map((x) => x * GIB),
    [1636, 1428],
  );
  const gate = staticExpertSplit(req);
  assert.ok(gate);
  assert.equal(gate.hostWeightsGiB * GIB, 1280);
  assert.equal((gate.weightsGiB[0] + gate.weightsGiB[1]) * GIB, 5800 - 1080 + 4 * 8 + 604 + 2 * 18);
});

test('GPT-OSS odd cuts assign alternating local and full cache blocks', () => {
  const req = fixture();
  req.model = {
    ...req.model,
    gguf: { ...req.model.gguf, architecture: 'gpt-oss' },
    swaWindow: 1024,
    kvLocalLayers: 2,
    kvGlobalLayers: 2,
  };
  req.cacheGiB = 10;
  req.devices = [{ usableVramGB: 13 }, { usableVramGB: 9 }];
  const result = staticExpertSplit(req);
  assert.ok(result);
  assert.deepEqual(result.ratios, [3, 2]);
  assert.deepEqual(result.cacheGiB, [6, 4]);
  assert.equal(result.marginGiB, 1);
});

test('output-only final card has no layer-local storage or KV cache', () => {
  const req = fixture(4, 2, 9);
  req.cacheGiB = 1;
  req.model.gguf = {
    ...req.model.gguf,
    sharedBytes: 128,
    payloadBytes: req.model.gguf.payloadBytes + 128,
  };
  const result = staticExpertSplit(req);
  assert.ok(result);
  assert.deepEqual(result.ratios, [4, 1]);
  assert.deepEqual(result.cacheGiB, [1, 0]);
  assert.deepEqual(result.weightsGiB, [8 + 128 / GIB, 9]);
});

test('incomplete expert data, malformed cuts and unsupported layouts fail closed', () => {
  const req = fixture();
  const { model } = req;
  for (const invalid of [
    { gateExpertOffsets: undefined },
    { gateExpertOffsets: [0, 1, 2, 3, 4 * GIB] },
    { gateExpertPaddingOffsets: [0, 1, 2, 3, 4] },
    { architecture: 'qwen35moe' },
  ])
    assert.equal(
      staticExpertSplit({ ...req, model: { ...model, gguf: { ...model.gguf, ...invalid } } }),
      null,
    );
  assert.equal(staticExpertSplit({ ...req, model: { ...model, tieWordEmbeddings: true } }), null);
  assert.equal(staticExpertSplit({ ...req, devices: [...req.devices, req.devices[0]] }), null);
  assert.equal(staticExpertSplit({ ...req, placement: 5 }), null);
  assert.equal(staticExpertSplit({ ...req, cacheGiB: Infinity }), null);
});

test('Lab prices the same two-device cut emitted for the gate override', () => {
  const baseline = MODEL_PRESETS.find((m) => m.id === 'gpt-oss-120b');
  assert.ok(baseline);
  const file = fixture(36, 1.1875, 0.75).model.gguf;
  const model = {
    ...baseline,
    tieWordEmbeddings: false,
    kvGlobalLayers: 18,
    kvLocalLayers: 18,
    gguf: {
      ...file,
      architecture: 'gpt-oss',
      blockParameters: 115e9,
      routedExpertParameters: 114e9,
    },
  };
  const run = simulateRigRun(
    {
      osEnv: 'linux_desktop',
      cpuFamilyId: 'modern_standard',
      hostRamGB: 64,
      storageTier: 'nvme4',
      cpuExpertLayers: 'gate',
      gpus: [{ gpuId: 'rtx-3090-ti-24', isDisplayPrimary: true }, { gpuId: 'rtx-3090-ti-24' }],
    },
    model,
    {
      engineId: 'llamacpp',
      quantId: 'mxfp4',
      kvPrecisionId: 'fp16',
      contextLength: 1024,
      promptTokens: 128,
      batchSize: 1,
      offloadMode: 'auto',
      speculativeMode: 'off',
    },
  );
  assert.equal(run.resolvedOffloadMode, 'moe_cpu_offload');
  assert.equal(run.tensorSplitArg, '18,19');
  assert.match(run.runCommand ?? '', /--tensor-split 18,19\b/);
  assert.ok(run.runCommand?.includes('-ot "ffn_gate_exps[.]=CPU"'));
  assert.equal(run.requiredHostRamGB, 37);
  assert.equal(run.gpuWeightsGB, 43.5);
  assert.ok(run.slotAllocations.every((s) => s.allocatedGB <= s.usableVramGB));
  const [first, second] = run.slotAllocations;
  assert.ok(Math.abs(second.allocatedGB - first.allocatedGB - 0.75) < 0.011);
});

test('a discrete SYCL or Vulkan expert split also keeps untied input weights on the CPU', () => {
  const baseline = MODEL_PRESETS.find((m) => m.id === 'qwen-3-30b-a3b')!;
  const file = fixture(4, 1, 0.75).model.gguf;
  const model = {
    ...baseline,
    layers: 4,
    tieWordEmbeddings: false,
    gguf: {
      ...file,
      quantId: 'q4_k_m' as const,
      blockParameters: 14e9,
      routedExpertParameters: 11e9,
    },
  };
  for (const llamaBackend of [undefined, 'vulkan'] as const) {
    const run = simulateRigRun(
      {
        osEnv: 'linux_desktop',
        cpuFamilyId: 'modern_standard',
        hostRamGB: 32,
        storageTier: 'nvme4',
        cpuExpertLayers: 2,
        gpus: [{ gpuId: 'arc-b580-12' }],
        llamaBackend,
      },
      model,
      {
        engineId: 'llamacpp',
        quantId: 'q4_k_m',
        kvPrecisionId: 'fp16',
        contextLength: 1024,
        promptTokens: 128,
        batchSize: 1,
        offloadMode: 'auto',
        speculativeMode: 'off',
      },
    );
    assert.equal(run.topology.backendMode, llamaBackend ?? 'sycl');
    assert.equal(run.coldExpertsGB, 3);
    assert.equal(run.requiredHostRamGB, 4);
    assert.equal(run.gpuWeightsGB, 5.75);
    assert.equal(run.gpuWeightsGB + run.requiredHostRamGB, file.payloadBytes / GIB);
  }
});
