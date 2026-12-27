// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';

import { RETAIL_HARDWARE_BUILDS, VPS_CATALOG, VPS_PROVIDERS } from '../../data/vpsCatalog';
import { platformDeviceIssue } from '../rigPlatform';
import { RIG_ARCHETYPE_PRESETS } from '../rigSolver';
import {
  CLUSTER_INTERCONNECTS,
  CPU_FAMILIES,
  DEFAULT_CALCULATOR_STATE,
  GPU_PRESETS,
  INFERENCE_ENGINE_CATALOG,
  KV_PRECISIONS,
  LAB_QUANT_FORMATS,
  LAB_STORAGE_TIERS,
  MODEL_AUDIT_OVERLAY,
  MODEL_PRESETS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  QUANT_FORMATS,
  QUICK_SCENARIOS,
  RAM_GENERATIONS,
  RUNTIME_ENGINES,
  computeEffectiveSystemRamBwGBs,
  computeInferenceWeightBuckets,
  getGpuClusterSpec,
  getLabQuantFormat,
  getQuantFormat,
  getValidGpuCounts,
} from '../llmVramEngine';

// Look up IDs directly. The interactive pickers' fallback defaults can hide stale references.
function entry<T extends { id: string }>(rows: readonly T[], id: string, owner: string): T {
  const row = rows.find((item) => item.id === id);
  assert.ok(row, `${owner} references missing ${id}`);
  return row;
}

test('catalog keys are unambiguous and audit metadata tracks the same model revisions', () => {
  for (const rows of [
    CPU_FAMILIES,
    RAM_GENERATIONS,
    PCIE_HOST_LINKS,
    CLUSTER_INTERCONNECTS,
    LAB_STORAGE_TIERS,
    OS_ENVIRONMENTS,
    INFERENCE_ENGINE_CATALOG,
    RUNTIME_ENGINES,
    KV_PRECISIONS,
    QUANT_FORMATS,
    LAB_QUANT_FORMATS,
    QUICK_SCENARIOS,
    RIG_ARCHETYPE_PRESETS,
    VPS_CATALOG,
    VPS_PROVIDERS,
    RETAIL_HARDWARE_BUILDS,
  ]) {
    const seen = new Set<string>();
    for (const { id } of rows) {
      assert.ok(id.trim() && !seen.has(id), `Empty or duplicate ID "${id}"`);
      seen.add(id);
    }
  }
  assert.deepEqual(Object.keys(MODEL_AUDIT_OVERLAY).sort(), MODEL_PRESETS.map((m) => m.id).sort());
});

test('model context, KV owners and sparse weight storage are internally consistent', () => {
  for (const m of MODEL_PRESETS) {
    for (const n of [
      m.defaultContext,
      m.maxContext,
      m.layers,
      m.numHeads,
      m.numKvHeads,
      m.headDim,
    ]) {
      assert.ok(Number.isSafeInteger(n) && n > 0, m.id);
    }
    assert.ok(m.defaultContext <= m.maxContext, m.id);
    if (m.attentionType === 'mha') assert.equal(m.numKvHeads, m.numHeads, m.id);
    if (m.attentionType === 'mqa') assert.equal(m.numKvHeads, 1, m.id);
    if (m.attentionType === 'gqa') assert.equal(m.numHeads % m.numKvHeads, 0, m.id);
    if (m.attentionType === 'mla') assert.ok((m.mlaLatentDim ?? 0) > 0, m.id);
    if (m.kvEffectiveLayers !== undefined) {
      assert.ok(m.kvEffectiveLayers > 0 && m.kvEffectiveLayers <= m.layers, m.id);
    }
    if (m.kvGlobalLayers !== undefined || m.kvLocalLayers !== undefined) {
      const { kvGlobalLayers: global, kvLocalLayers: local } = m;
      assert.ok(global !== undefined && local !== undefined, m.id);
      // Shared layers can reuse a cache owned by a different layer.
      assert.ok(Number.isInteger(global) && Number.isInteger(local), m.id);
      assert.ok(global >= 0 && local >= 0 && global + local <= m.layers, m.id);
    }
    if (m.kvLocalLayers || m.swaLocalRatio) assert.ok((m.swaWindow ?? 0) > 0, m.id);
    for (const id of [m.nativeQuantId, m.defaultQuantId]) {
      if (!id) continue;
      if (id === 'native') assert.ok((m.nativeWeightsBpw ?? 0) > 0, m.id);
      else entry(QUANT_FORMATS, id, m.id);
    }
    if (m.sparseTableParamsB !== undefined) {
      assert.ok(m.sparseTableParamsB > 0 && m.sparseTableParamsB < m.totalParamsB, m.id);
      assert.ok(m.sparseTableNativeBpw && m.offloadableTableGB, m.id);
      const gib = (m.sparseTableParamsB * 1e9 * m.sparseTableNativeBpw) / 8 / 2 ** 30;
      // Parameter counts and reported GiB are rounded independently in the catalog.
      assert.ok(Math.abs(gib - m.offloadableTableGB) <= 0.01, m.id);
      const layers = m.sparseTableLayerIds ?? [];
      assert.equal(new Set(layers).size, layers.length, m.id);
      assert.ok(
        layers.every((i) => Number.isInteger(i) && i >= 0 && i < m.layers),
        m.id,
      );
    }
  }
});

test('weight partitions conserve bytes and uniform formats store every parameter once', () => {
  for (const model of MODEL_PRESETS) {
    const formats = new Set(LAB_QUANT_FORMATS.map((q) => q.id));
    if (model.nativeQuantId) formats.add(model.nativeQuantId);
    for (const id of formats) {
      const w = computeInferenceWeightBuckets(model, id);
      const label = `${model.id} ${id}`;
      const bytes = w.totalWeightsGB * 2 ** 30;
      const byLayer = w.sparseTableGB + w.transformerLayersGB + w.nonLayerGB;
      const byExpert = w.sparseTableGB + w.routedExpertsGB + w.nonExpertWeightsGB;
      assert.ok(Math.abs(bytes - byLayer * 2 ** 30) < 1, label);
      assert.ok(Math.abs(bytes - byExpert * 2 ** 30) < 1, label);
      assert.equal(w.routedExpertsGB > 0, model.isMoE, label);
      assert.ok(w.routedExpertsGB <= w.transformerLayersGB, label);

      if (id !== 'fp16' && id !== 'fp32') continue;
      const bits = id === 'fp16' ? 16 : 32;
      const mixedNative =
        model.nativeQuantId === id &&
        [model.nativeWeightsBpw, model.sparseTableNativeBpw].some(
          (n) => n !== undefined && n !== bits,
        );
      if (mixedNative) continue;
      const expected = model.totalParamsB * 1e9 * (bits / 8);
      assert.ok(
        Math.abs(bytes - expected) < 1,
        `${label} expected ${expected} bytes, got ${bytes}`,
      );
    }
  }
});

test('default CPU memory bandwidth cannot exceed its configured channels and sockets', () => {
  for (const family of CPU_FAMILIES) {
    const ram = entry(RAM_GENERATIONS, family.defaultRamGen, family.id);
    assert.ok(family.defaultSockets > 0 && family.defaultSockets <= family.maxSockets, family.id);
    assert.ok(family.streamEfficiency > 0 && family.streamEfficiency <= 1, family.id);
    const peak = ram.perChannelPeakGBs * family.defaultChannels * family.defaultSockets;
    const bw = computeEffectiveSystemRamBwGBs({ family });
    assert.ok(bw > 0 && bw <= peak, `${family.id} effective ${bw} GB/s exceeds peak ${peak} GB/s`);
  }
});

test('Instinct MI60 has its own 32 GB Vega 20 profile and Linux platform requirement', () => {
  const card = entry(GPU_PRESETS, 'mi60-32', 'Instinct');
  assert.equal(card.vramGB, 32);
  assert.equal(card.bandwidthGBs, 1024);
  assert.equal(card.fp16Tflops, 29.5);
  assert.equal(card.computeCapability, 'gfx906');
  assert.equal(platformDeviceIssue('linux_desktop', card), null);
  assert.equal(platformDeviceIssue('linux_headless', card), null);
  assert.match(platformDeviceIssue('windows_wddm', card) ?? '', /Linux/);
});

test('capacity policies, cluster links and counts obey hardware limits', () => {
  for (const gpu of GPU_PRESETS) {
    const { id, defaultUsableRatio: usual, maxUsableRatio: max } = gpu;
    assert.ok(Number.isSafeInteger(gpu.vramGB * 2 ** 30), id);
    if (gpu.isUnified || gpu.isCpuOnly) {
      assert.ok(usual && max && usual > 0 && usual <= max && max <= 1, id);
    }
    if (gpu.defaultInterconnect) entry(CLUSTER_INTERCONNECTS, gpu.defaultInterconnect, id);
    assert.equal(Boolean(gpu.secondaryCoherentRamGB), Boolean(gpu.secondaryCoherentBwGBs), id);
    const counts = getValidGpuCounts(gpu);
    const { maxNodes } = getGpuClusterSpec(gpu);
    assert.equal(new Set(counts).size, counts.length, id);
    assert.ok(
      counts.length && counts.every((n) => Number.isInteger(n) && n > 0 && n <= maxNodes),
      id,
    );
  }
});

test('runtime vendors, operating systems, quantization and KV options have catalog definitions', () => {
  for (const runtime of RUNTIME_ENGINES) {
    assert.equal(
      entry(INFERENCE_ENGINE_CATALOG, runtime.id, runtime.id).isServing,
      runtime.isServing,
    );
  }
  for (const q of QUANT_FORMATS) {
    assert.equal(entry(LAB_QUANT_FORMATS, q.id, q.id).bpw, q.bpw, q.id);
  }
  for (const q of LAB_QUANT_FORMATS) assert.ok(Number.isFinite(q.bpw) && q.bpw > 0, q.id);
  for (const kv of KV_PRECISIONS)
    assert.ok(Number.isFinite(kv.bytesPerElement) && kv.bytesPerElement > 0, kv.id);
  for (const e of INFERENCE_ENGINE_CATALOG) {
    if (e.kind === 'wrapper') {
      assert.ok(e.wrapsEngineId && e.wrapsEngineId !== e.id, e.id);
      entry(INFERENCE_ENGINE_CATALOG, e.wrapsEngineId, e.id);
    }
    assert.ok(e.supportedOs.length && e.supportedVendors.length, e.id);
    assert.ok(e.supportedQuantFamilies.length && e.supportedKvPrecisions.length, e.id);
    for (const os of e.supportedOs) entry(OS_ENVIRONMENTS, os, e.id);
    for (const kv of e.supportedKvPrecisions) entry(KV_PRECISIONS, kv, e.id);
    for (const vendor of e.supportedVendors)
      assert.ok(
        GPU_PRESETS.some((g) => g.vendor === vendor),
        e.id,
      );
    if (e.supportsSsdTableDirectIo) assert.ok(e.supportsTablePlacement, e.id);
    for (const family of e.manualOnlyQuantFamilies ?? []) {
      assert.ok(e.supportedQuantFamilies.includes(family), e.id);
    }
    for (const family of e.supportedQuantFamilies) {
      assert.ok(
        LAB_QUANT_FORMATS.some((q) => q.quantFamily === family),
        `${e.id} ${family}`,
      );
    }
    assert.equal(e.speculative.supportsMtp, e.speculative.maxMtpDraftTokens > 0, e.id);
  }
});

test('calculator examples select supported inference formats before command generation', () => {
  for (const { id, state } of QUICK_SCENARIOS) {
    const s = { ...DEFAULT_CALCULATOR_STATE, ...state };
    const gpu = entry(GPU_PRESETS, s.gpuId, id);
    assert.ok(getValidGpuCounts(gpu).includes(s.gpuCount), id);
    assert.ok(s.contextLength <= entry(MODEL_PRESETS, s.modelId, id).maxContext, id);
    if (s.mode !== 'inference') continue;
    const engine = entry(INFERENCE_ENGINE_CATALOG, s.runtime, id);
    assert.ok(engine.supportedVendors.includes(gpu.vendor), id);
    assert.equal(getQuantFormat(s.quantId).id, s.quantId, id);
    assert.ok(engine.supportedQuantFamilies.includes(getLabQuantFormat(s.quantId).quantFamily), id);
    assert.ok(
      engine.supportedKvPrecisions.includes(s.kvPrecisionId),
      `${id} ${s.runtime} KV ${s.kvPrecisionId}`,
    );
  }
});

test('simulation and pricing presets resolve real devices, links, and host components', () => {
  for (const plan of VPS_CATALOG) {
    entry(VPS_PROVIDERS, plan.providerId, plan.id);
    assert.equal(plan.rig.hostRamGB, plan.ramGB, plan.id);
    assert.equal(plan.rig.cpuOverrides?.vcpuShareDerating, plan.vcpuShareDerating, plan.id);
  }
  for (const { id, rig } of [...RIG_ARCHETYPE_PRESETS, ...VPS_CATALOG, ...RETAIL_HARDWARE_BUILDS]) {
    const cpu = entry(CPU_FAMILIES, rig.cpuFamilyId, id);
    assert.ok((rig.cpuOverrides?.sockets ?? cpu.defaultSockets) <= cpu.maxSockets, id);
    if (rig.cpuOverrides?.ramGen) entry(RAM_GENERATIONS, rig.cpuOverrides.ramGen, id);
    entry(OS_ENVIRONMENTS, rig.osEnv, id);
    entry(LAB_STORAGE_TIERS, rig.storageTier, id);
    for (const slot of rig.gpus) {
      const gpu = entry(GPU_PRESETS, slot.gpuId, id);
      if (slot.linkType) entry(PCIE_HOST_LINKS, slot.linkType, id);
      if (gpu.isUnified && rig.gpus.length === 1) assert.equal(rig.hostRamGB, gpu.vramGB, id);
    }
  }
});
