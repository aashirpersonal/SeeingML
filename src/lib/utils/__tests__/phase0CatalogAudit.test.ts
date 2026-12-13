// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  CPU_FAMILIES,
  GB_TO_GIB,
  GIB,
  GPU_PRESETS,
  INFERENCE_ENGINE_CATALOG,
  LAB_QUANT_FORMATS,
  LAB_STORAGE_TIERS,
  MODEL_AUDIT_OVERLAY,
  MODEL_PRESETS,
  OS_ENVIRONMENTS,
  PCIE_HOST_LINKS,
  QUANT_FORMATS,
  RAM_GENERATIONS,
  RUNTIME_ENGINES,
  computeEffectiveSystemRamBwGBs,
  getCpuFamily,
  getGpuClusterSpec,
  getInferenceEngine,
  matchCpuFamilyFromQuery,
} from '../llmVramEngine';
import {
  AMAZON_ASSOCIATE_TAGS,
  VPS_AFFILIATE_URLS,
  buildAmazonSearchUrl,
  getVpsProviderUrl,
} from '../../data/affiliateConfig';
import {
  analyzeSafetensorsHeader,
  parseHuggingFaceConfigJson,
  validateHfRepoInput,
} from '../hfConfigParser';

const REPO_ROOT = path.resolve(import.meta.dirname, '../../../../');

test('Unit conversion constant GB_TO_GIB is exact decimal-to-binary ratio', () => {
  const expected = 1 / 1.073741824;
  assert.ok(Math.abs(GB_TO_GIB - expected) < 1e-12, `Expected ${expected}, got ${GB_TO_GIB}`);
  assert.equal(GIB, 1024 ** 3);
  // 1008 GB/s (RTX 4090) -> ~938.77 GiB/s
  assert.ok(Math.abs(1008 * GB_TO_GIB - 938.7731552124023) < 1e-9);
});

test('Model catalog audit: all 145+ models have complete metadata, zero duplicates, and valid physics', () => {
  assert.ok(MODEL_PRESETS.length >= 145, `Expected >= 145 models, got ${MODEL_PRESETS.length}`);

  const seenIds = new Set<string>();
  const validTiers = new Set(['frontier', 'flagship', 'strong', 'capable', 'compact']);
  const validStatuses = new Set(['stable', 'preview']);
  const validLicenses = new Set(['permissive', 'open_weight', 'gated']);

  for (const model of MODEL_PRESETS) {
    assert.ok(!seenIds.has(model.id), `Duplicate model ID: ${model.id}`);
    seenIds.add(model.id);

    // Every model must be explicitly audited in MODEL_AUDIT_OVERLAY
    assert.ok(MODEL_AUDIT_OVERLAY[model.id], `Model missing from MODEL_AUDIT_OVERLAY: ${model.id}`);

    // Basic geometric & parameter invariants
    assert.ok(model.totalParamsB > 0, `${model.id}: totalParamsB must be > 0`);
    assert.ok(model.activeParamsB > 0, `${model.id}: activeParamsB must be > 0`);
    assert.ok(
      model.activeParamsB <= model.totalParamsB + 1e-6,
      `${model.id}: activeParamsB (${model.activeParamsB}) > totalParamsB (${model.totalParamsB})`,
    );
    assert.ok(model.layers >= 4, `${model.id}: layers must be >= 4`);
    assert.ok(model.hiddenDim >= 256, `${model.id}: hiddenDim must be >= 256`);
    assert.ok(model.numHeads >= 1, `${model.id}: numHeads must be >= 1`);
    assert.ok(
      model.numKvHeads >= 1 && model.numKvHeads <= model.numHeads,
      `${model.id}: numKvHeads (${model.numKvHeads}) out of [1, ${model.numHeads}]`,
    );
    assert.ok(model.headDim >= 32, `${model.id}: headDim must be >= 32`);
    assert.ok(model.vocabSize >= 32000, `${model.id}: vocabSize must be >= 32000`);
    assert.ok(model.maxContext >= 2048, `${model.id}: maxContext must be >= 2048`);

    // Lab ranking metadata parity
    assert.ok(model.useCases.length > 0, `${model.id}: useCases must be non-empty`);
    assert.ok(validTiers.has(model.capabilityTier), `${model.id}: invalid capabilityTier`);
    assert.ok(
      model.releaseYear >= 2023 && model.releaseYear <= 2026,
      `${model.id}: releaseYear out of [2023, 2026]`,
    );
    assert.ok(validStatuses.has(model.releaseStatus), `${model.id}: invalid releaseStatus`);
    assert.ok(validLicenses.has(model.licenseTier), `${model.id}: invalid licenseTier`);
    assert.ok(
      Number.isInteger(model.mtpHeads) && model.mtpHeads >= 0,
      `${model.id}: invalid mtpHeads`,
    );
    assert.equal(typeof model.supportsDflash, 'boolean', `${model.id}: supportsDflash must be boolean`);
  }
});

test('Model catalog audit: 100% of MoE models have physically conserved expert metadata', () => {
  const moes = MODEL_PRESETS.filter((m) => m.isMoE);
  assert.ok(moes.length >= 75, `Expected >= 75 MoE models, got ${moes.length}`);

  for (const model of moes) {
    assert.ok(
      typeof model.numExperts === 'number' && model.numExperts > 1,
      `${model.id}: MoE missing numExperts > 1`,
    );
    assert.ok(
      typeof model.expertsPerTok === 'number' &&
        model.expertsPerTok >= 1 &&
        model.expertsPerTok < model.numExperts,
      `${model.id}: invalid expertsPerTok (${model.expertsPerTok}) for numExperts=${model.numExperts}`,
    );
    assert.ok(
      typeof model.routedExpertsParamsB === 'number' && model.routedExpertsParamsB > 0,
      `${model.id}: MoE missing routedExpertsParamsB > 0`,
    );
    assert.ok(
      typeof model.activeRoutedParamsB === 'number' && model.activeRoutedParamsB > 0,
      `${model.id}: MoE missing activeRoutedParamsB > 0`,
    );
    const nonTableParamsB = model.totalParamsB - (model.sparseTableParamsB ?? 0);
    assert.ok(
      model.routedExpertsParamsB < nonTableParamsB,
      `${model.id}: routedExpertsParamsB (${model.routedExpertsParamsB}) >= nonTableParamsB (${nonTableParamsB})`,
    );
    assert.ok(
      model.activeRoutedParamsB <= model.activeParamsB + 1e-6,
      `${model.id}: activeRoutedParamsB (${model.activeRoutedParamsB}) > activeParamsB (${model.activeParamsB})`,
    );
  }
});

test('Model catalog audit: specific structural fixes and MTP metadata verified', () => {
  const byId = new Map(MODEL_PRESETS.map((m) => [m.id, m]));

  // Nemotron 3.5 Bolt E4B: Gemma-4-E4B PLE architecture, NOT MoE
  const bolt = byId.get('nemotron-3.5-bolt-e4b');
  assert.ok(bolt);
  assert.equal(bolt.isMoE, false);
  assert.equal(bolt.pleParamsB, 2.82);
  assert.equal(bolt.sparseTableParamsB, 2.82);
  assert.equal(bolt.kvGlobalLayers, 4);
  assert.equal(bolt.kvLocalLayers, 20);
  assert.equal(bolt.attentionLayerRatio, undefined);

  // LongCat Flash Lite & LongCat 2.0: explicit O(1) N-gram lookup tables + MoE experts
  const lcLite = byId.get('longcat-flash-lite');
  assert.ok(lcLite);
  assert.equal(lcLite.isMoE, true);
  assert.equal(lcLite.sparseTableParamsB, 31.4);
  assert.equal(lcLite.offloadableTableGB, 58.49);
  assert.equal(lcLite.numExperts, 256);
  assert.equal(lcLite.expertsPerTok, 12);

  const lc2 = byId.get('longcat-2.0');
  assert.ok(lc2);
  assert.equal(lc2.isMoE, true);
  assert.equal(lc2.sparseTableParamsB, 135);
  assert.equal(lc2.offloadableTableGB, 125.73);

  // K2 Horizon 0.9B & 3.7B: PLE embedding table split (non-MoE)
  const k209 = byId.get('k2-horizon-0.9b');
  assert.ok(k209);
  assert.equal(k209.isMoE, false);
  assert.equal(k209.activeParamsB, 0.9);
  assert.equal(k209.pleParamsB, 0.18);

  const k237 = byId.get('k2-horizon-3.7b');
  assert.ok(k237);
  assert.equal(k237.isMoE, false);
  assert.equal(k237.activeParamsB, 3.7);
  assert.equal(k237.pleParamsB, 1.36);

  // Kimi K3.1 Pro: MXFP4 native quant (not NVFP4), 896 experts, mtpHeads=0
  const kimi31 = byId.get('kimi-k3.1-pro');
  assert.ok(kimi31);
  assert.equal(kimi31.nativeQuantId, 'mxfp4');
  assert.equal(kimi31.defaultQuantId, 'mxfp4');
  assert.equal(kimi31.numExperts, 896);
  assert.equal(kimi31.mtpHeads, 0);

  // Qwen 3.5 / 3.6 / 3.8 / 4 default vocab 248320
  const qwen35 = byId.get('qwen-3.5-9b');
  assert.ok(qwen35);
  assert.equal(qwen35.vocabSize, 248320);

  // Native MTP models verified
  const dsR1 = byId.get('deepseek-r1-671b');
  assert.ok(dsR1 && dsR1.mtpHeads === 1);
  const q4 = byId.get('qwen-4-35b-a3b');
  assert.ok(q4 && q4.mtpHeads === 1 && q4.mtpParamsB === 2.0);
  const g4e4 = byId.get('gemma-4-e4b');
  assert.ok(g4e4 && g4e4.sparseTableNativeBpw === 16);
});

test('Hardware catalog audit: complete physics metadata, corrected specs, and retail gating', () => {
  assert.ok(GPU_PRESETS.length >= 115, `Expected >= 115 hardware presets, got ${GPU_PRESETS.length}`);

  const seenIds = new Set<string>();
  for (const gpu of GPU_PRESETS) {
    assert.ok(!seenIds.has(gpu.id), `Duplicate hardware ID: ${gpu.id}`);
    seenIds.add(gpu.id);

    assert.ok(gpu.vramGB > 0, `${gpu.id}: vramGB must be > 0`);
    assert.ok(gpu.bandwidthGBs > 0, `${gpu.id}: bandwidthGBs must be > 0`);
    assert.ok(gpu.fp16Tflops > 0, `${gpu.id}: fp16Tflops must be > 0`);
    assert.ok(gpu.tdpWatts > 0, `${gpu.id}: tdpWatts must be > 0`);
    assert.ok(gpu.idleWatts > 0 && gpu.idleWatts <= gpu.tdpWatts, `${gpu.id}: invalid idleWatts`);
    assert.ok([3, 4, 5].includes(gpu.pcieGen), `${gpu.id}: invalid pcieGen`);
    assert.ok([4, 8, 16].includes(gpu.pcieMaxLanes), `${gpu.id}: invalid pcieMaxLanes`);
    assert.equal(typeof gpu.supportsBf16, 'boolean');
    assert.equal(typeof gpu.supportsFp8, 'boolean');
    assert.equal(typeof gpu.supportsNvfp4, 'boolean');
    assert.equal(typeof gpu.supportsMxfp4, 'boolean');
    assert.equal(typeof gpu.supportsNvlink, 'boolean');
    assert.equal(typeof gpu.isNewRetailAvailable, 'boolean');

    if (gpu.isNewRetailAvailable) {
      assert.ok(
        typeof gpu.retailPriceUsd === 'number' && gpu.retailPriceUsd > 0,
        `${gpu.id}: retail preset missing retailPriceUsd`,
      );
      if (gpu.amazonSearchQuery) {
        assert.ok(
          !/\/dp\/|\/gp\/product\//i.test(gpu.amazonSearchQuery),
          `${gpu.id}: amazonSearchQuery must be a search term, not an ASIN URL`,
        );
      }
    }
  }

  const byId = new Map(GPU_PRESETS.map((g) => [g.id, g]));

  // Audited fixes: Intel Arc Pro B60 lacks native FP8; DGX Station GB300 has 7100 GB/s HBM3e + 496 GB coherent Grace RAM
  assert.equal(byId.get('arc-pro-b60-24')?.supportsFp8, false);
  assert.equal(byId.get('arc-pro-b60-dual-48')?.supportsFp8, false);
  const gb300 = byId.get('dgx-station-gb300');
  assert.ok(gb300);
  assert.equal(gb300.bandwidthGBs, 7100);
  assert.equal(gb300.secondaryCoherentRamGB, 496);
  assert.equal(gb300.secondaryCoherentBwGBs, 396);

  // Legacy cards allowed in Mode 1 but filtered out of Mode 3 Buy-New
  assert.equal(byId.get('rtx-3090-24')?.isNewRetailAvailable, false);
  assert.equal(byId.get('tesla-p40-24')?.isNewRetailAvailable, false);
  assert.equal(byId.get('rtx-2080-ti-11')?.isNewRetailAvailable, false);
  assert.equal(byId.get('rtx-5090-32')?.isNewRetailAvailable, true);
  assert.equal(byId.get('rtx-5060-ti-16')?.isNewRetailAvailable, true);

  // Datacenter PCIe vs SXM cluster spec check
  const h100Pcie = byId.get('h100-80-pcie');
  const h100Sxm = byId.get('h100-80');
  assert.ok(h100Pcie && h100Sxm);
  assert.equal(getGpuClusterSpec(h100Pcie).hasNvlink, false);
  assert.equal(getGpuClusterSpec(h100Pcie).maxNodes, 8);
  assert.equal(getGpuClusterSpec(h100Sxm).hasNvlink, true);
  assert.equal(getGpuClusterSpec(h100Sxm).maxNodes, 64);

  // Supporting physics catalogs present
  assert.equal(RAM_GENERATIONS.length, 6);
  assert.ok(PCIE_HOST_LINKS.length >= 12);
  assert.equal(OS_ENVIRONMENTS.length, 4);
  assert.equal(LAB_STORAGE_TIERS.length, 5);
});

test('CPU family taxonomy & smart alias matcher (including DDR3 auto-override)', () => {
  assert.equal(CPU_FAMILIES.length, 9);
  assert.equal(getCpuFamily('modern_standard').id, 'modern_standard');

  const cases: Array<{
    query: string;
    expectedFamily: string;
    expectedRamOverride?: string;
  }> = [
    { query: 'i7-13700K', expectedFamily: 'intel_core_12_14_ultra' },
    { query: 'Core Ultra 9 285K', expectedFamily: 'intel_core_12_14_ultra' },
    { query: '5800X', expectedFamily: 'ryzen_3000_5000' },
    { query: 'Ryzen 9 7950X', expectedFamily: 'ryzen_7000_9000' },
    { query: 'EPYC 9654', expectedFamily: 'amd_epyc_server' },
    { query: 'Threadripper PRO 7985WX', expectedFamily: 'workstation_hedt' },
    { query: 'Xeon Platinum 8592+', expectedFamily: 'intel_xeon_server' },
    { query: 'Intel N150', expectedFamily: 'mini_pc_low_power' },
    // Correction #5: DDR3-era chips must auto-set DDR3 rather than DDR4
    { query: 'i7-4790K', expectedFamily: 'older_pc', expectedRamOverride: 'ddr3' },
    { query: 'Xeon E5-2690 v2', expectedFamily: 'older_pc', expectedRamOverride: 'ddr3' },
    { query: 'old DDR3 PC', expectedFamily: 'older_pc', expectedRamOverride: 'ddr3' },
  ];

  for (const tc of cases) {
    const res = matchCpuFamilyFromQuery(tc.query);
    assert.ok(res, `Expected match for "${tc.query}"`);
    assert.equal(res.family.id, tc.expectedFamily, `Query "${tc.query}" matched wrong family`);
    if (tc.expectedRamOverride) {
      assert.equal(
        res.inferredRamGenOverride,
        tc.expectedRamOverride,
        `Query "${tc.query}" should infer RAM override ${tc.expectedRamOverride}`,
      );
    }
  }

  // Dual-socket NUMA bandwidth scaling check
  const epyc = getCpuFamily('amd_epyc_server');
  const bw1s = computeEffectiveSystemRamBwGBs({ family: epyc, sockets: 1, numaMode: 'single' });
  const bw2sAware = computeEffectiveSystemRamBwGBs({ family: epyc, sockets: 2, numaMode: 'numa_aware' });
  const bw2sUnaware = computeEffectiveSystemRamBwGBs({ family: epyc, sockets: 2, numaMode: 'numa_unaware' });
  assert.ok(bw2sAware > bw1s * 1.5, `NUMA-aware 2S (${bw2sAware}) should scale strongly over 1S (${bw1s})`);
  assert.ok(
    bw2sUnaware < bw2sAware * 0.75,
    `NUMA-unaware 2S (${bw2sUnaware}) should incur cross-socket penalty vs NUMA-aware (${bw2sAware})`,
  );
});

test('Inference engine registry: 11 engines with corrected Basalt & Strata MTP specs', () => {
  assert.equal(INFERENCE_ENGINE_CATALOG.length, 11);
  assert.equal(RUNTIME_ENGINES.length, 6);
  assert.equal(QUANT_FORMATS.length, 14);
  assert.ok(LAB_QUANT_FORMATS.length >= 22);

  // Correction #1: Basalt base kernel multiplier <= 1.15x (no double-counting MTP), 3-tier MoE + elastic KV + MTP + DFlash2
  const basalt = getInferenceEngine('basalt');
  assert.equal(basalt.kind, 'engine');
  assert.equal(basalt.requiresBlackwell, true);
  assert.ok(
    basalt.baseDecodeEfficiency >= 1.05 && basalt.baseDecodeEfficiency <= 1.15,
    `Basalt baseDecodeEfficiency (${basalt.baseDecodeEfficiency}) must be 1.05-1.15 (never double-count MTP)`,
  );
  assert.equal(basalt.supportsDynamicMoeCache, true);
  assert.equal(basalt.supportsKvRamStreaming, true);
  assert.equal(basalt.speculative.supportsMtp, true);
  assert.equal(basalt.speculative.supportsDflash2, true);
  assert.ok(basalt.summary.includes('--ple-io ram'));

  // Correction #2: Strata supports native MTP (--mtp --spec 4)
  const strata = getInferenceEngine('strata');
  assert.equal(strata.kind, 'engine');
  assert.equal(strata.supportsDynamicMoeCache, true);
  assert.equal(strata.speculative.supportsMtp, true);
  assert.ok(strata.speculative.mtpCliPattern?.includes('--mtp'));

  // Ollama is classified as a wrapper around llama.cpp
  const ollama = getInferenceEngine('ollama');
  assert.equal(ollama.kind, 'wrapper');
  assert.equal(ollama.wrapsEngineId, 'llamacpp');

  // MLX requires Apple Silicon
  const mlx = getInferenceEngine('mlx');
  assert.equal(mlx.requiresAppleSilicon, true);
  assert.deepEqual(mlx.supportedVendors, ['apple']);
});

test('Affiliate config: clean non-affiliate defaults across Amazon and 5 VPS providers', () => {
  assert.deepEqual(Object.keys(AMAZON_ASSOCIATE_TAGS).sort(), ['ca', 'de', 'uk', 'us']);
  for (const tag of Object.values(AMAZON_ASSOCIATE_TAGS)) {
    assert.equal(tag, '');
  }
  assert.deepEqual(Object.keys(VPS_AFFILIATE_URLS).sort(), [
    'alphavps',
    'cherryservers',
    'contabo',
    'databasemart',
    'hostinger',
  ]);
  for (const url of Object.values(VPS_AFFILIATE_URLS)) {
    assert.ok(url.startsWith('https://'), `VPS URL must be clean HTTPS: ${url}`);
    assert.ok(!/[?&](ref|aff|utm_|click|partner|via)=/i.test(url), `Default VPS URL must be non-affiliate: ${url}`);
  }

  const amzUrl = buildAmazonSearchUrl('NVIDIA RTX 5090 32GB', 'us');
  assert.equal(amzUrl, 'https://www.amazon.com/s?k=NVIDIA+RTX+5090+32GB');
  assert.ok(!amzUrl.includes('tag='));

  const vpsUrl = getVpsProviderUrl('contabo');
  assert.equal(vpsUrl, 'https://contabo.com/en/vps/');
});

test('hfConfigParser: MTP detection, MLX quantization, EXL3, and vision/audio flags', () => {
  // 1. Config MTP + Vision
  const mtpVision = parseHuggingFaceConfigJson(
    {
      architectures: ['Qwen4ForConditionalGeneration'],
      vision_config: { num_hidden_layers: 24, hidden_size: 1152 },
      text_config: {
        num_hidden_layers: 40,
        hidden_size: 2048,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        vocab_size: 248320,
        num_experts: 256,
        num_experts_per_tok: 8,
        moe_intermediate_size: 512,
        mtp_num_hidden_layers: 1,
        max_position_embeddings: 262144,
      },
    },
    'Qwen/Qwen4-35B-A3B',
  );
  assert.equal(mtpVision.spec.mtpHeads, 1);
  assert.ok((mtpVision.spec.mtpParamsB ?? 0) > 0);
  assert.equal(mtpVision.spec.isVision, true);
  assert.ok(mtpVision.detectedNotes.some((n) => n.includes('Native MTP')));

  // 2. num_mtp_layers key + safetensors header MTP layer detection
  const header = analyzeSafetensorsHeader({
    'model.embed_tokens.weight': { dtype: 'BF16', shape: [129280, 4096] },
    'model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', shape: [4096, 4096] },
    'model.mtp.layers.0.eh_proj.weight': { dtype: 'BF16', shape: [4096, 8192] },
    'model.mtp.layers.1.eh_proj.weight': { dtype: 'BF16', shape: [4096, 8192] },
  });
  assert.equal(header.mtp?.detectedHeads, 2);

  const mtpConfig2 = parseHuggingFaceConfigJson({
    num_hidden_layers: 32,
    hidden_size: 4096,
    num_attention_heads: 32,
    num_key_value_heads: 8,
    num_mtp_layers: 2,
  });
  assert.equal(mtpConfig2.spec.mtpHeads, 2);

  // 3. MLX 4-bit config.json quantization detection
  const mlxRes = parseHuggingFaceConfigJson(
    {
      num_hidden_layers: 32,
      hidden_size: 4096,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      quantization: { bits: 4, group_size: 64 },
    },
    'mlx-community/Llama-3.1-8B-Instruct-4bit',
  );
  assert.equal(mlxRes.detectedQuantId, 'native');
  assert.equal(mlxRes.detectedLabQuantId, 'mlx_4bit');
  assert.equal(mlxRes.spec.nativeQuantLabel, 'MLX 4-bit');
  assert.equal(mlxRes.spec.nativeWeightsBpw, 4.5);

  // 4. EXL3 config.json quantization detection
  const exl3Res = parseHuggingFaceConfigJson(
    {
      num_hidden_layers: 32,
      hidden_size: 4096,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      quantization_config: { quant_method: 'exl3', bpw: 4.0 },
    },
    'turboderp/Llama-3.1-8B-exl3-4bpw',
  );
  assert.equal(exl3Res.detectedQuantId, 'native');
  assert.equal(exl3Res.detectedLabQuantId, 'exl3_4bpw');
  assert.equal(exl3Res.spec.nativeQuantLabel, 'EXL3 4bpw');

  // 5. Validation messages contain zero em dashes
  const bad = validateHfRepoInput('not-a-valid-repo');
  assert.equal(bad.ok, false);
  if (!bad.ok) {
    assert.ok(!bad.error.includes('\u2014'), 'Error message must not contain em dash');
  }
});

test('Zero em dashes across all Phase 0 catalog, engine, and parser source files', () => {
  const files = [
    'src/lib/data/affiliateConfig.ts',
    'src/lib/data/hardwareCatalog.ts',
    'src/lib/data/inferenceEngines.ts',
    'src/lib/data/llmModelAuditMeta.ts',
    'src/lib/data/llmModels.ts',
    'src/lib/utils/llmVramEngine.ts',
    'src/lib/utils/hfConfigParser.ts',
    'src/components/tools/SearchablePickers.tsx',
  ];
  for (const rel of files) {
    const abs = path.join(REPO_ROOT, rel);
    const content = fs.readFileSync(abs, 'utf8');
    assert.ok(!content.includes('\u2014'), `Found forbidden em dash in ${rel}`);
  }
});
