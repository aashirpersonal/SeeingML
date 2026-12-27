// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

import { GIB } from './residentMemory';
import type { GgufInventory } from './ggufModel';

/** Recheck the compact cumulative lengths before using a restored inventory
 * for placement. This cannot verify tensor identities or replace the importer. */
export function validGgufLayerTotals(file: GgufInventory, layers: number) {
  const { blockOffsets, devicePadding, inputBytes, sharedBytes, payloadBytes } = file;
  if (!devicePadding || !Array.isArray(blockOffsets) || !Array.isArray(devicePadding.blockOffsets))
    return false;
  const padding = devicePadding.blockOffsets;
  if (
    blockOffsets.length !== layers + 1 ||
    padding.length !== layers + 1 ||
    blockOffsets[0] !== 0 ||
    padding[0] !== 0 ||
    ![
      inputBytes,
      sharedBytes,
      payloadBytes,
      file.routedExpertBytes ?? 0,
      file.skippedDraftBytes ?? 0,
      file.routedExpertParameters ?? 0,
      devicePadding.sharedBytes,
      devicePadding.outputBytes,
    ].every((n) => Number.isSafeInteger(n) && n >= 0) ||
    inputBytes === 0
  )
    return false;
  for (let i = 1; i <= layers; i++) {
    if (
      !Number.isSafeInteger(blockOffsets[i]) ||
      blockOffsets[i] <= blockOffsets[i - 1] ||
      !Number.isSafeInteger(padding[i]) ||
      padding[i] < padding[i - 1]
    )
      return false;
  }
  return (
    (file.routedExpertBytes ?? 0) < blockOffsets[layers] &&
    (file.routedExpertParameters ?? 0) < file.blockParameters &&
    blockOffsets[layers] + inputBytes + sharedBytes <
      payloadBytes - (file.skippedDraftBytes ?? 0) &&
    Number.isSafeInteger(
      payloadBytes + padding[layers] + devicePadding.sharedBytes + devicePadding.outputBytes,
    )
  );
}

/** Parameter counts are billions of elements. Native inventory sizes are GiB.
 * A nominal format describes an estimate, not a measured checkpoint. */
interface WeightProfile {
  readonly gguf?: GgufInventory;
  readonly totalParamsB: number;
  readonly activeParamsB: number;
  readonly isMoE: boolean;
  readonly layers: number;
  readonly vocabSize: number;
  readonly hiddenDim: number;
  readonly tieWordEmbeddings: boolean;
  readonly numExperts?: number;
  readonly expertsPerTok?: number;
  readonly sparseTableParamsB?: number;
  readonly pleParamsB?: number;
  readonly transformerLayersParamsB?: number;
  readonly nonLayerParamsB?: number;
  readonly routedExpertsParamsB?: number;
  readonly activeRoutedParamsB?: number;
  readonly nativeWeightsBpw?: number;
  readonly nativeActiveBpw?: number;
  readonly offloadableTableGB?: number;
  readonly sparseTableNativeBpw?: number;
  readonly transformerLayersNativeGB?: number;
  readonly routedExpertsNativeGB?: number;
}

// Project activation conversion from the recipe family, never from average bpw.
const nominalCpuTypes = new Map<string, number>([
  ['fp16', 1],
  ['q8_0', 8],
  ['q2_k', 10],
  ['q3_k_m', 11],
  ['q4_k_m', 12],
  ['q5_k_m', 13],
  ['q6_k', 14],
  ['iq2_s', 22],
  ['iq3_xxs', 18],
  ['iq4_xs', 23],
]);

interface StorageFormat {
  readonly id: string;
  readonly shortLabel: string;
  readonly bpw: number;
  readonly quantFamily: string;
}

export interface WeightBuckets {
  /** Assumed quantized norm consumers for a nominal dense GGUF recipe only. */
  readonly nominalNormScratch?: boolean;
  /** Representative GGML projection type. An imported directory takes precedence. */
  readonly nominalCpuType?: number;
  readonly gguf?: GgufInventory;
  readonly totalWeightsGB: number;
  /** One token matrix only. Excludes any separate output head and auxiliary tensors. */
  readonly inputEmbeddingGB: number;
  /** Average storage density of repeating blocks for dense projection sizing. */
  readonly blockBpw: number;
  readonly sparseTableGB: number;
  readonly transformerLayersGB: number;
  readonly nonLayerGB: number;
  readonly routedExpertsGB: number;
  readonly nonExpertWeightsGB: number;
  readonly routedExpertPerLayerGB: number;
  readonly activeRoutedShare: number;
  readonly weightPerLayerGB: number;
  readonly effectiveBpw: number;
  readonly activeBpw: number;
  readonly nonExpertActiveBpw: number;
  readonly label: string;
}

// Infer a split only where the checkpoint lacks a tensor inventory. Stored
// routed experts are separate from the fraction touched during decoding.
function partitionWeights(model: WeightProfile) {
  const sparseParamsB = Math.min(
    model.totalParamsB * 0.65,
    Math.max(0, model.sparseTableParamsB ?? model.pleParamsB ?? 0),
  );
  const nonTableParamsB = model.totalParamsB - sparseParamsB;
  const estEmbedParamsB =
    (model.vocabSize * model.hiddenDim * (model.tieWordEmbeddings ? 1 : 2)) / 1e9;

  let layerParamsB: number;
  let nonLayerParamsB: number;
  if (model.transformerLayersParamsB && model.transformerLayersParamsB > 0) {
    layerParamsB = Math.min(nonTableParamsB, model.transformerLayersParamsB);
    nonLayerParamsB = Math.max(0, nonTableParamsB - layerParamsB);
  } else if (model.nonLayerParamsB !== undefined && model.nonLayerParamsB >= 0) {
    nonLayerParamsB = Math.min(nonTableParamsB * 0.45, model.nonLayerParamsB);
    layerParamsB = Math.max(0, nonTableParamsB - nonLayerParamsB);
  } else {
    nonLayerParamsB = Math.min(nonTableParamsB * 0.45, estEmbedParamsB);
    layerParamsB = Math.max(0, nonTableParamsB - nonLayerParamsB);
  }

  let routedParamsB = 0;
  let activeRoutedShare = 0;
  if (model.isMoE && layerParamsB > 0) {
    const E = Math.max(4, model.numExperts ?? 64);
    const k = Math.max(
      1,
      Math.min(
        E - 1,
        model.expertsPerTok ??
          Math.max(1, Math.round(E * Math.min(0.35, model.activeParamsB / nonTableParamsB))),
      ),
    );
    const maxAnalyticalRoutedShare = E >= 128 ? 0.985 : 0.965;

    if (model.routedExpertsParamsB && model.routedExpertsParamsB > 0) {
      routedParamsB = Math.min(layerParamsB * 0.985, model.routedExpertsParamsB);
    } else {
      const inactiveParamsB = Math.max(0, nonTableParamsB - model.activeParamsB);
      routedParamsB = Math.min(
        layerParamsB * maxAnalyticalRoutedShare,
        Math.max(layerParamsB * 0.15, inactiveParamsB * (E / Math.max(1, E - k))),
      );
    }

    if (model.activeRoutedParamsB && model.activeRoutedParamsB > 0) {
      activeRoutedShare = Math.min(
        0.95,
        Math.max(0.05, model.activeRoutedParamsB / Math.max(0.1, model.activeParamsB)),
      );
    } else {
      const estActiveRoutedB = routedParamsB * (k / E);
      activeRoutedShare = Math.min(
        0.92,
        Math.max(0.15, estActiveRoutedB / Math.max(0.1, model.activeParamsB)),
      );
    }
  }
  const nonExpertLayerParamsB = Math.max(0, layerParamsB - routedParamsB);

  return {
    sparseParamsB,
    nonTableParamsB,
    estEmbedParamsB,
    layerParamsB,
    nonLayerParamsB,
    routedParamsB,
    nonExpertLayerParamsB,
    activeRoutedShare,
  };
}

export function estimateWeights(
  model: WeightProfile,
  quant: StorageFormat,
  isAtNativeQuant: boolean,
  gpuOnly: boolean,
  nativeBpw: number,
): WeightBuckets {
  // Keep raw tensor storage separate from file alignment and allocator overhead.
  // Never recover observed bytes by multiplying rounded parameters by a bpw.
  const file = model.gguf;
  if (file && (file.quantId === quant.id || (file.quantId === 'native' && isAtNativeQuant))) {
    const repeating = file.blockOffsets[model.layers];
    const loadedBytes = file.payloadBytes - (file.skippedDraftBytes ?? 0);
    const totalWeightsGB = loadedBytes / GIB;
    const bpw = (8 * loadedBytes) / (model.totalParamsB * 1e9);
    const routedBytes = file.routedExpertBytes ?? 0;
    const routedParams = file.routedExpertParameters ?? 0;
    const activeFraction = model.numExperts ? (model.expertsPerTok ?? 0) / model.numExperts : 0;
    const activeRoutedParams = routedParams * activeFraction;
    const activeParams = model.activeParamsB * 1e9;
    const activeBackboneBytes =
      loadedBytes - routedBytes - (routedBytes && !model.tieWordEmbeddings ? file.inputBytes : 0);
    return {
      gguf: file,
      totalWeightsGB,
      inputEmbeddingGB: file.inputBytes / GIB,
      blockBpw: (8 * repeating) / file.blockParameters,
      sparseTableGB: 0,
      transformerLayersGB: repeating / GIB,
      nonLayerGB: (loadedBytes - repeating) / GIB,
      routedExpertsGB: routedBytes / GIB,
      nonExpertWeightsGB: (loadedBytes - routedBytes) / GIB,
      routedExpertPerLayerGB: routedBytes / model.layers / GIB,
      activeRoutedShare: activeRoutedParams / activeParams,
      weightPerLayerGB: repeating / model.layers / GIB,
      effectiveBpw: bpw,
      activeBpw: (8 * (activeBackboneBytes + routedBytes * activeFraction)) / activeParams,
      nonExpertActiveBpw: (8 * activeBackboneBytes) / (activeParams - activeRoutedParams),
      label: 'GGUF ' + (file.quantLabel ?? file.quantId.toUpperCase()),
    };
  }
  const {
    sparseParamsB,
    nonTableParamsB,
    estEmbedParamsB,
    layerParamsB,
    nonLayerParamsB,
    routedParamsB,
    nonExpertLayerParamsB,
    activeRoutedShare,
  } = partitionWeights(model);

  // Native mixed precision. Preserve the declared total and partition within it.
  if (isAtNativeQuant && model.nativeWeightsBpw) {
    const totalWeightsGB = (model.totalParamsB * 1e9 * (model.nativeWeightsBpw / 8)) / GIB;
    const activeBpw = model.nativeActiveBpw ?? model.nativeWeightsBpw;
    let rawTableGB = 0;
    if (model.offloadableTableGB && model.offloadableTableGB > 0) {
      rawTableGB = model.offloadableTableGB;
    } else if (sparseParamsB > 0) {
      const tBpw = model.sparseTableNativeBpw ?? model.nativeWeightsBpw;
      rawTableGB = (sparseParamsB * 1e9 * (tBpw / 8)) / GIB;
    }
    const sparseTableGB = rawTableGB > 0 ? Math.min(rawTableGB, totalWeightsGB * 0.65) : 0;
    const nonTableWeightsGB = Math.max(0, totalWeightsGB - sparseTableGB);

    let transformerLayersGB = 0;
    let nonLayerGB = 0;
    if (model.transformerLayersNativeGB && model.transformerLayersNativeGB > 0) {
      transformerLayersGB = Math.min(nonTableWeightsGB, model.transformerLayersNativeGB);
      nonLayerGB = Math.max(0, nonTableWeightsGB - transformerLayersGB);
    } else if (gpuOnly && model.nativeWeightsBpw < 10 && nonLayerParamsB > 0) {
      nonLayerGB = Math.min(nonTableWeightsGB * 0.45, (nonLayerParamsB * 1e9 * 2) / GIB);
      transformerLayersGB = Math.max(0, nonTableWeightsGB - nonLayerGB);
    } else {
      const layerShare = Math.min(0.998, Math.max(0.2, layerParamsB / nonTableParamsB));
      transformerLayersGB = nonTableWeightsGB * layerShare;
      nonLayerGB = Math.max(0, nonTableWeightsGB - transformerLayersGB);
    }

    let routedExpertsGB = 0;
    if (model.isMoE && transformerLayersGB > 0) {
      if (model.routedExpertsNativeGB && model.routedExpertsNativeGB > 0) {
        routedExpertsGB = Math.min(transformerLayersGB * 0.99, model.routedExpertsNativeGB);
      } else {
        const routedShare = Math.min(
          0.985,
          Math.max(0.1, routedParamsB / Math.max(0.05, layerParamsB)),
        );
        routedExpertsGB = transformerLayersGB * routedShare;
      }
    }
    const nonExpertWeightsGB = Math.max(0, totalWeightsGB - sparseTableGB - routedExpertsGB);
    return {
      totalWeightsGB,
      inputEmbeddingGB:
        nonLayerParamsB > 0
          ? (nonLayerGB * Math.min(1, estEmbedParamsB / nonLayerParamsB)) /
            (model.tieWordEmbeddings ? 1 : 2)
          : 0,
      blockBpw: layerParamsB > 0 ? (transformerLayersGB * GIB * 8) / (layerParamsB * 1e9) : 0,
      sparseTableGB,
      transformerLayersGB,
      nonLayerGB,
      routedExpertsGB,
      nonExpertWeightsGB,
      routedExpertPerLayerGB: routedExpertsGB / Math.max(1, model.layers),
      activeRoutedShare,
      weightPerLayerGB: transformerLayersGB / Math.max(1, model.layers),
      effectiveBpw: model.nativeWeightsBpw,
      activeBpw: activeBpw,
      nonExpertActiveBpw: activeBpw,
      label: quant.shortLabel,
    };
  }

  // Branch B: Independent bottom-up per-bucket sizing (never subtracts a higher-bpw sparse table from a flat total!)
  const isGpu4Bit =
    quant.id === 'nvfp4' || quant.id === 'mxfp4' || quant.id === 'awq' || quant.id === 'gptq';
  const isGguf = quant.quantFamily === 'gguf' || quant.quantFamily === 'iqk';
  const isLowBitGguf =
    quant.quantFamily === 'iqk' ||
    quant.id === 'q4_k_m' ||
    quant.id === 'q3_k_m' ||
    quant.id === 'q2_k' ||
    quant.id === 'iq2_s';

  // 1. Sparse Lookup Table bucket (N-gram / Engram / PLE)
  let sparseTableGB = 0;
  // Nominal formats use parameter counts, not rounded display sizes.
  if (sparseParamsB > 0) {
    let tableBpw: number;
    if (isAtNativeQuant && model.sparseTableNativeBpw) {
      tableBpw = model.sparseTableNativeBpw;
    } else if (quant.id === 'fp32') {
      tableBpw = 32;
    } else if (quant.id === 'fp16') {
      tableBpw = 16;
    } else if (quant.id === 'fp8') {
      tableBpw = 8;
    } else if (isGpu4Bit) {
      // Sparse nn.Embedding lookup tables in 4-bit GPU formats (NVFP4/MXFP4/AWQ/GPTQ) stay in FP8/Q8 (~8 bpw), not 4-bit GEMM
      tableBpw = model.sparseTableNativeBpw ? Math.min(model.sparseTableNativeBpw, 8) : 8;
    } else {
      // Small PLE tables (<= 5B, e.g. Gemma 4 E2B/E4B) follow llama.cpp Q6_K embedding retention in low-bit GGUFs
      tableBpw =
        isGguf && model.pleParamsB && sparseParamsB <= 5 ? Math.max(quant.bpw, 6.6) : quant.bpw;
    }
    sparseTableGB = (sparseParamsB * 1e9 * (tableBpw / 8)) / GIB;
  } else if (model.offloadableTableGB && model.offloadableTableGB > 0) {
    sparseTableGB = model.offloadableTableGB * (quant.bpw / Math.max(1, nativeBpw));
  }

  // 2. Routed MoE Experts bucket
  const expertBpw = quant.bpw;
  const routedExpertsGB = (routedParamsB * 1e9 * (expertBpw / 8)) / GIB;

  // 3. Always-active Non-Expert Transformer Layers bucket (attention, SSM/DeltaNet, shared experts, routers)
  // Sub-4-bit GGUF K/IQ quants (Q3_K_M, Q2_K, IQ2_S) keep always-active MoE backbone at ~4.8 bpw
  const isSub4GgufMoE = model.isMoE && !isAtNativeQuant && isGguf && quant.bpw < 4.5;
  const nonExpertLayerBpw = isSub4GgufMoE ? 4.8 : quant.bpw;
  const nonExpertLayerGB = (nonExpertLayerParamsB * 1e9 * (nonExpertLayerBpw / 8)) / GIB;

  // 4. Non-Layer Weights bucket (embed_tokens, lm_head, vision/audio encoders, MTP heads)
  const embedParamsInNonLayer = Math.min(nonLayerParamsB, estEmbedParamsB);
  const otherNonLayerParams = Math.max(0, nonLayerParamsB - embedParamsInNonLayer);
  const embedFractionOfTotal = estEmbedParamsB / Math.max(0.05, model.totalParamsB);

  let embedBpw = quant.bpw;
  let otherNonLayerBpw = quant.bpw;

  if (isAtNativeQuant && gpuOnly && quant.bpw < 10) {
    // Native FP8/MXFP4/NVFP4 checkpoints keep embed_tokens & lm_head in BF16 (16 bpw)
    embedBpw = 16;
    otherNonLayerBpw = quant.bpw;
  } else if (isGpu4Bit) {
    // 4-bit GPU checkpoints (NVFP4/MXFP4/AWQ/GPTQ) keep embed_tokens & lm_head at ~8 bpw (FP8/Q8)
    embedBpw = 8;
    otherNonLayerBpw = quant.bpw;
  } else if (quant.quantFamily === 'exl3') {
    embedBpw = Math.max(quant.bpw, 6);
  } else if (isLowBitGguf) {
    if (embedFractionOfTotal > 0.14) {
      // Small, huge-vocab models (e.g. Gemma 256K 1B-4B) keep token_embd/lm_head in Q6_K (~6.6 bpw)
      embedBpw = 6.6;
    } else if (isSub4GgufMoE) {
      embedBpw = 4.8;
    }
    otherNonLayerBpw = isSub4GgufMoE ? 4.8 : quant.bpw;
  }

  const nonLayerGB =
    (embedParamsInNonLayer * 1e9 * (embedBpw / 8) +
      otherNonLayerParams * 1e9 * (otherNonLayerBpw / 8)) /
    GIB;

  // Bottom-up totals (strictly conserving mass across all buckets!)
  const transformerLayersGB = routedExpertsGB + nonExpertLayerGB;
  const nonExpertWeightsGB = nonExpertLayerGB + nonLayerGB;
  const totalWeightsGB = nonExpertWeightsGB + routedExpertsGB + sparseTableGB;
  const effectiveBpw = Number(
    ((totalWeightsGB * GIB * 8) / Math.max(1, model.totalParamsB * 1e9)).toFixed(2),
  );
  const nonExpertActiveBpw = isSub4GgufMoE ? 4.8 : quant.bpw;

  return {
    nominalCpuType: nominalCpuTypes.get(quant.id),
    nominalNormScratch: isGguf ? true : quant.id === 'fp16' ? false : undefined,
    totalWeightsGB,
    inputEmbeddingGB:
      (embedParamsInNonLayer * 1e9 * (embedBpw / 8)) / GIB / (model.tieWordEmbeddings ? 1 : 2),
    blockBpw: nonExpertLayerBpw,
    sparseTableGB,
    transformerLayersGB,
    nonLayerGB,
    routedExpertsGB,
    nonExpertWeightsGB,
    routedExpertPerLayerGB: routedExpertsGB / Math.max(1, model.layers),
    activeRoutedShare,
    weightPerLayerGB: transformerLayersGB / Math.max(1, model.layers),
    effectiveBpw,
    activeBpw: quant.bpw,
    nonExpertActiveBpw,
    label: quant.shortLabel,
  };
}
