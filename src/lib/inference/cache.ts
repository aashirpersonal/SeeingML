// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { GIB } from './residentMemory';

export type AttentionType = 'mha' | 'gqa' | 'mqa' | 'mla';
export type KvPrecisionId = 'fp16' | 'fp8' | 'q8' | 'q4';

interface CacheProfile {
  readonly layers: number;
  readonly attentionType: AttentionType;
  readonly numHeads: number;
  readonly numKvHeads: number;
  readonly headDim: number;
  readonly mlaLatentDim?: number;
  readonly attentionLayerRatio?: number;
  readonly kvGlobalLayers?: number;
  readonly kvLocalLayers?: number;
  readonly globalHeadDim?: number;
  readonly globalKvHeads?: number;
  readonly recurrentLayers?: number;
  readonly kvEffectiveLayers?: number;
  readonly kvNativeBytesPerElem?: number;
  readonly swaWindow?: number;
  readonly swaLocalRatio?: number;
  readonly sparseAttnTopK?: number;
  readonly sparseAttnIndexerPool?: number;
  readonly sparseAttnIndexerDim?: number;
}

export type DenseArchitecture = CacheProfile & {
  readonly llamaGraph?: 'llama' | 'qwen2' | 'qwen3';
  readonly hiddenDim: number;
  readonly vocabSize: number;
  readonly intermediateSize: number;
  readonly isMoE: boolean;
  readonly tieWordEmbeddings: boolean;
};

export function uniformAttention(model: DenseArchitecture) {
  return (
    [model.layers, model.headDim, model.hiddenDim, model.numHeads, model.numKvHeads].every(
      (size) => Number.isSafeInteger(size) && size > 0,
    ) &&
    !model.isMoE &&
    model.attentionType !== 'mla' &&
    !model.kvEffectiveLayers &&
    model.kvGlobalLayers === undefined &&
    model.kvLocalLayers === undefined &&
    !model.swaWindow &&
    !model.sparseAttnTopK &&
    (model.attentionLayerRatio === undefined || model.attentionLayerRatio === 1)
  );
}

// Q8_0 and Q4_0 include one two-byte scale per 32 values. Other runtime
// formats using the generic Q4/Q8 choices are approximations of this layout.
export const ELEMENT_BYTES = { fp16: 2, fp8: 1, q8: 34 / 32, q4: 18 / 32 } as const;

export function kvElementsPerTokenPerLayer(model: CacheProfile, override?: AttentionType): number {
  switch (override ?? model.attentionType) {
    case 'mla':
      return model.mlaLatentDim ?? 576;
    case 'mha':
      return 2 * model.numHeads * model.headDim;
    case 'mqa':
      return 2 * model.headDim;
    case 'gqa': {
      const heads =
        model.attentionType === 'gqa'
          ? model.numKvHeads
          : Math.max(2, Math.min(8, Math.round(model.numHeads / 8)));
      return 2 * heads * model.headDim;
    }
  }
}

function attentionLayers(model: CacheProfile) {
  const ratio = model.attentionLayerRatio ?? 1;
  return ratio > 0 && ratio < 1 ? Math.max(1, Math.round(model.layers * ratio)) : model.layers;
}

/** Mutable recurrent state is private to each live sequence. The inherited
 * 0.002 GiB per layer is an estimate, independent of KV precision and paging. */
export function recurrentStateBytes(model: CacheProfile, batch: number): number {
  // In mixed Mistral stacks, dense FFN and expert blocks carry no recurrent state.
  if (model.recurrentLayers !== undefined) return model.recurrentLayers * 0.002 * batch * GIB;
  if (
    model.kvEffectiveLayers ||
    (model.kvGlobalLayers !== undefined && model.kvLocalLayers !== undefined)
  )
    return 0;
  return (model.layers - attentionLayers(model)) * 0.002 * batch * GIB;
}

// Keep decimal percentages exact at whole-token boundaries. In binary
// floating point, for example, 3200 * 0.29 is just below 928.
function sharedPrefixTokens(length: number, share: number) {
  const basisPoints = Math.round(share * 10_000);
  if (basisPoints / 10_000 === share || basisPoints / 100 / 100 === share) {
    return Math.floor((length * basisPoints) / 10_000);
  }
  return Math.floor(length * share);
}

// Equal-length sequences with an explicitly supplied common prefix. Once a
// private suffix fills the local window, no shared positions remain there.
export function cachePositions(length: number, batch: number, share: number, window?: number) {
  const shared = batch > 1 ? sharedPrefixTokens(length, Math.min(0.85, Math.max(0, share))) : 0;
  const privateTokens = length - shared;
  const local = Math.min(length, window ?? length);
  return {
    global: length + (batch - 1) * privateTokens,
    local: local + (batch - 1) * Math.min(local, privateTokens),
  };
}

export interface CacheRequest {
  readonly length: number;
  readonly batch: number;
  readonly precision: KvPrecisionId;
  readonly prefixShare: number;
  readonly overrideAttention?: AttentionType;
  readonly ignoreWindow?: boolean;
  readonly ignoreHybrid?: boolean;
  readonly multiplier?: number;
}

/** Unrounded estimates. Only growing cache storage receives the runtime's
 * paging/replication allowance. Round once at the resident memory boundary. */
export function estimateCacheBytes(model: CacheProfile, request: CacheRequest) {
  const { length, batch, precision, prefixShare, overrideAttention, ignoreHybrid } = request;
  const pos = cachePositions(
    length,
    batch,
    prefixShare,
    request.ignoreWindow ? undefined : model.swaWindow,
  );
  const elems = kvElementsPerTokenPerLayer(model, overrideAttention);
  const width = ELEMENT_BYTES[precision];
  let globalBytes = 0;
  let localBytes = 0;
  let indexBytes = 0;

  if (!ignoreHybrid && model.kvGlobalLayers !== undefined && model.kvLocalLayers !== undefined) {
    // Shared layers do not create another cache. Local and global owners may
    // have different head dimensions and head counts.
    const globalElems = overrideAttention
      ? elems
      : 2 * (model.globalKvHeads ?? model.numKvHeads) * (model.globalHeadDim ?? model.headDim);
    globalBytes = model.kvGlobalLayers * pos.global * globalElems * width;
    localBytes = model.kvLocalLayers * pos.local * elems * width;
  } else if (!ignoreHybrid && model.kvEffectiveLayers) {
    const native = model.kvNativeBytesPerElem;
    const bytes = native ? (precision === 'fp16' ? native : Math.min(native, width)) : width;
    const sources = model.attentionLayerRatio
      ? attentionLayers(model)
      : Math.ceil(model.kvEffectiveLayers);
    globalBytes = model.kvEffectiveLayers * pos.global * elems * bytes;
    if (
      model.recurrentLayers !== undefined &&
      model.sparseAttnTopK &&
      model.sparseAttnIndexerPool
    ) {
      indexBytes =
        sources * (pos.global / model.sparseAttnIndexerPool) * (model.sparseAttnIndexerDim ?? 128);
    }
    if (model.swaWindow)
      localBytes = Math.max(0, model.layers - sources) * pos.local * elems * bytes;
  } else {
    const layers = ignoreHybrid ? model.layers : attentionLayers(model);
    const local = model.swaWindow ? Math.round(layers * (model.swaLocalRatio ?? 0)) : 0;
    globalBytes = (layers - local) * pos.global * elems * width;
    localBytes = local * pos.local * elems * width;
    // The sparse index is stored even when only top-K positions are attended.
    if (!ignoreHybrid && model.sparseAttnTopK && model.sparseAttnIndexerPool) {
      indexBytes =
        layers * (pos.global / model.sparseAttnIndexerPool) * (model.sparseAttnIndexerDim ?? 128);
    }
  }
  const recurrentBytes = ignoreHybrid ? 0 : recurrentStateBytes(model, batch);
  const payloadBytes = globalBytes + localBytes + indexBytes;
  const allocatedBytes = payloadBytes * (request.multiplier ?? 1) + recurrentBytes;
  return { globalBytes, localBytes, indexBytes, recurrentBytes, allocatedBytes };
}
