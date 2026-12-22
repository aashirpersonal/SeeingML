// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { ModelPreset } from '../utils/llmVramEngine';
import { tensorPaddingBytes } from './llamaAllocation';
import type { KvPrecisionId } from './cache';

// Nominal untied text decoders, with separate gate, up and down banks.
// Model configs: mistralai/Mixtral-8x7B-Instruct-v0.1 and Qwen/Qwen3-30B-A3B.
// Qwen's moe_intermediate_size differs from the general feed-forward width.
const profiles = {
  'mixtral-8x7b': {
    layers: 32,
    hidden: 4096,
    kv: 8,
    vocab: 32000,
    experts: 8,
    active: 2,
    expertWidth: 14336,
    ceiling: 32768,
    qkNorm: false,
  },
  'qwen-3-30b-a3b': {
    layers: 48,
    hidden: 2048,
    kv: 4,
    vocab: 151936,
    experts: 128,
    active: 8,
    expertWidth: 768,
    ceiling: 40960,
    qkNorm: true,
  },
} as const;

// GGML storage bytes per element including scales. All matrix row widths in
// these profiles are multiples of 256. Routers and norms stay F32.
const density = { fp16: 2, q8_0: 34 / 32, q6_k: 210 / 256, q4_k_m: 144 / 256 } as const;
type Recipe = keyof typeof density;

export function residentMoeProfile(model: ModelPreset, quantId: string, precision: KvPrecisionId) {
  if (
    !Object.hasOwn(profiles, model.id) ||
    !Object.hasOwn(density, quantId) ||
    !['fp16', 'q8', 'q4'].includes(precision)
  )
    return null;
  const p = profiles[model.id as keyof typeof profiles];
  if (
    !model.isMoE ||
    model.gguf ||
    model.tieWordEmbeddings ||
    model.attentionType !== 'gqa' ||
    model.hiddenDim !== p.hidden ||
    model.numHeads !== 32 ||
    model.headDim !== 128 ||
    model.numKvHeads !== p.kv ||
    model.vocabSize !== p.vocab ||
    model.layers !== p.layers ||
    model.numExperts !== p.experts ||
    model.expertsPerTok !== p.active ||
    model.swaWindow ||
    model.kvEffectiveLayers ||
    model.kvLocalLayers !== undefined ||
    model.kvGlobalLayers !== undefined ||
    model.sparseAttnTopK ||
    (model.attentionLayerRatio !== undefined && model.attentionLayerRatio !== 1) ||
    model.sparseTableParamsB ||
    model.pleParamsB ||
    model.offloadableTableGB ||
    !Number.isSafeInteger(model.maxContext) ||
    model.maxContext < 256
  )
    return null;
  return { ...p, ceiling: Math.min(p.ceiling, model.maxContext), recipe: quantId as Recipe };
}
type Profile = NonNullable<ReturnType<typeof residentMoeProfile>>;

/** llama.cpp 7b923e60, llama-quant.cpp default type assignment. This is a
 * specific assumed recipe. Importance matrices, per-tensor overrides and
 * files from different converters can have different block totals. */
export function moeWeightLayout(p: Profile) {
  const { hidden: h, layers, experts, active, expertWidth: f, vocab, recipe, qkNorm } = p;
  const base = density[recipe];
  const inputBytes = h * vocab * base;
  const outputBytes = h * vocab * (recipe === 'q4_k_m' ? density.q6_k : base) + 4 * h;
  const query = 32 * 128,
    kv = p.kv * 128;
  const routerBytes = 4 * h * experts;
  const norms = 4 * (2 * h + (qkNorm ? 256 : 0));
  const mixtralQuant = experts === 8 && recipe !== 'fp16';
  const blocks = Array.from({ length: layers }, (_, i) => {
    const raised =
      recipe === 'q4_k_m' &&
      (i < layers / 8 || i >= (7 * layers) / 8 || (i - layers / 8) % 3 === 2);
    const down = raised ? density.q6_k : base;
    const k = mixtralQuant ? density.q8_0 : base;
    const v = mixtralQuant ? density.q8_0 : down;
    const o = mixtralQuant && recipe === 'q4_k_m' ? 176 / 256 : base;
    const attention = h * (query * (base + o) + kv * (k + v));
    const oneExpert = h * f * (2 * base + down);
    const expertBytes = oneExpert * experts;
    // One quantized tail for the entire 3-D down tensor. All other
    // projected widths are aligned and all scalars fill whole alignments.
    const padding = recipe === 'fp16' ? 0 : tensorPaddingBytes(h * f * experts * down, f, down);
    return {
      bytes: attention + routerBytes + norms + expertBytes,
      padding,
      expertBytes,
      activeBytes: oneExpert * active,
    };
  });
  return {
    inputBytes,
    outputBytes,
    blocks,
    routerBytesPerBlock: routerBytes,
    expertWidth: f,
    payloadBytes: inputBytes + outputBytes + blocks.reduce((s, b) => s + b.bytes, 0),
    paddingBytes: blocks.reduce((s, b) => s + b.padding, 0),
    storedExpertBytes: blocks.reduce((s, b) => s + b.expertBytes, 0),
    activeExpertBytes: blocks.reduce((s, b) => s + b.activeBytes, 0),
  };
}
