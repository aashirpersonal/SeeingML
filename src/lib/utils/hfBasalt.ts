// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { MODEL_PRESETS } from '../data/llmModels';
import type { CustomModelSpec } from './llmVramEngine';

export const BASALT_REPO = 'jesdga/Qwen4-35B-A3B-Basalt';
export const unsupportedBasalt =
  'This Basalt pack is unsupported. Simulation Lab can import verified NVFP4 and MXFP8 files from ' +
  BASALT_REPO +
  '.';
const auditedRevision = 'e986e975935d96b01f491dd9f9bf4ca9dce112d5';
const GiB = 2 ** 30;

export interface BasaltInventory {
  readonly quantId: 'nvfp4' | 'mxfp8';
  readonly filename: string;
  readonly fileSize: number;
  readonly sha256: string;
  /** Alternative draft models. Neither is part of the target's text weights. */
  readonly dflashBytes: number;
  readonly mtpBytes: number;
}

// BASALTMF v2 directory, meta.gguf_kv, meta.tensors and dense.index at the
// revision above. These inventories apply only to matching LFS objects.
// https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/e986e975935d96b01f491dd9f9bf4ca9dce112d5
// https://github.com/jesdga95/basalt/blob/main/docs/model-file.md
const packs = {
  nvfp4: {
    filename: 'Qwen4-35B-A3B-NVFP4.basalt',
    fileSize: 34_384_266_513,
    sha256: '09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0',
    experts: 18_119_557_120,
    table: 11_520_258_048, // IQ4_NL
    projections: 1_420_887_040, // dense_i8
    hcPair: 4_211_200, // hc_fp8 down + up, including scales
    hcInject: 65_536, // BF16
  },
  mxfp8: {
    filename: 'Qwen4-35B-A3B-MXFP8.basalt',
    fileSize: 61_871_688_510,
    sha256: '70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6',
    experts: 33_218_887_680,
    table: 21_760_487_424, // Q8_0
    projections: 1_492_910_080, // blk.* projections in gguf
    hcPair: 4_456_448, // hc8 down + up, including scales
    hcInject: 34_816, // hc8
  },
};

/** Text decode estimate. Use one working copy of each tensor, excluding the
 * vision encoder, tokenizer, alignment and duplicate BF16/prefill copies.
 * DFlash2 and MTP are charged separately when selected. */
export function basaltSpec(
  quantId: BasaltInventory['quantId'],
  revision = auditedRevision,
): CustomModelSpec & { basalt: BasaltInventory } {
  const base = MODEL_PRESETS.find((model) => model.id === 'qwen-4-35b-a3b')!;
  const pack = packs[quantId];
  const { filename, fileSize, sha256, experts, table, projections, hcPair, hcInject } = pack;
  const label = quantId.toUpperCase();
  // Both dense indexes share 130,175,488 bytes after removing the optional
  // BF16 down/up copies. Reassign the output norm and replace BF16 injects.
  const outputNorm = 32_768;
  const injectDelta = hcInject - 65_536;
  const dense = 130_175_488 - outputNorm + projections + 80 * (hcPair + injectDelta);
  const input = 540_344_320; // token_embd, Q8_0
  const output = 509_552_640 + outputNorm + hcPair; // head_i8 and output HC
  const textBytes = table + experts + dense + input + output;
  const routedShare = base.expertsPerTok! / base.numExperts!;
  // Approximate per-token reads with all dense blocks, the output head and
  // 8 of 256 experts per layer. Embedding/lookup tables are row accesses.
  const activeBytes = dense + output + experts * routedShare;
  const sparseTableParamsB = 20.480458752;
  const routedExpertsParamsB = 32.21225472;
  const transformerLayersParamsB = routedExpertsParamsB + 1.804031104;
  return {
    name: `Qwen4 35B-A3B Basalt ${label}`,
    hfRepoId: BASALT_REPO,
    hfRevision: revision,
    sourceKind: 'basalt',
    localOnly: true,
    basalt: {
      quantId,
      filename,
      fileSize,
      sha256,
      dflashBytes: 549_472_768,
      // Draft experts + draft vocabulary + dense weights + 3 HC pairs.
      mtpBytes: 226_492_416 + 424_224 + 43_940_864 + 3 * hcPair + 2 * injectDelta,
    },
    totalParamsB: base.totalParamsB,
    activeParamsB: base.activeParamsB,
    isMoE: true,
    isVision: true,
    layers: base.layers,
    hiddenDim: base.hiddenDim,
    numHeads: base.numHeads,
    numKvHeads: base.numKvHeads,
    headDim: base.headDim,
    vocabSize: base.vocabSize,
    intermediateSize: base.intermediateSize,
    tieWordEmbeddings: base.tieWordEmbeddings,
    maxContext: base.maxContext,
    attentionType: base.attentionType,
    attentionLayerRatio: base.attentionLayerRatio,
    sparseAttnTopK: base.sparseAttnTopK,
    sparseAttnIndexerPool: base.sparseAttnIndexerPool,
    sparseAttnIndexerDim: base.sparseAttnIndexerDim,
    sparseAttnIndexerHeads: base.sparseAttnIndexerHeads,
    numExperts: base.numExperts,
    expertsPerTok: base.expertsPerTok,
    mtpHeads: 1,
    nativeQuantId: 'native',
    nativeQuantLabel: label,
    nativeWeightsBpw: (8 * textBytes) / (base.totalParamsB * 1e9),
    nativeActiveBpw: (8 * activeBytes) / (base.activeParamsB * 1e9),
    sparseTableParamsB,
    sparseTableNativeBpw: (8 * table) / (sparseTableParamsB * 1e9),
    sparseTableLayerIds: base.sparseTableLayerIds,
    offloadableTableGB: table / GiB,
    offloadableTableLabel:
      'N-gram lookup table (' + (quantId === 'nvfp4' ? 'IQ4_NL' : 'Q8_0') + ')',
    transformerLayersParamsB,
    transformerLayersNativeGB: (experts + dense) / GiB,
    nonLayerParamsB: base.totalParamsB - sparseTableParamsB - transformerLayersParamsB,
    routedExpertsParamsB,
    routedExpertsNativeGB: experts / GiB,
    activeRoutedParamsB: routedExpertsParamsB * routedShare,
  };
}

export function basaltFilename(quantId: BasaltInventory['quantId']) {
  return packs[quantId].filename;
}

export function isBasaltRepo(repoId: string): boolean {
  return repoId.toLowerCase() === BASALT_REPO.toLowerCase();
}

export function verifiedBasaltPacks(siblings: readonly Record<string, unknown>[]) {
  return (['nvfp4', 'mxfp8'] as const).filter((quantId) => {
    const pack = packs[quantId];
    const matches = siblings.filter((file) => file.rfilename === pack.filename);
    if (matches.length !== 1 || matches[0].size !== pack.fileSize) return false;
    const { lfs } = matches[0];
    return (
      lfs &&
      typeof lfs === 'object' &&
      'size' in lfs &&
      lfs.size === pack.fileSize &&
      'sha256' in lfs &&
      lfs.sha256 === pack.sha256
    );
  });
}
