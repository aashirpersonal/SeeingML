// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { LLAMA_MAX_SLOTS } from './llamaContext';
import { resolveLlamaFlash, type LlamaFlashSettings } from './llamaFlashResolution';
import { llamaOperationMatrix, type Placement } from './llamaOperationGraph';

export interface LlamaOperationProbe extends Pick<LlamaFlashSettings, 'flash' | 'key' | 'value'> {
  readonly slots: number;
  readonly unified: boolean;
  /** CUDA supports the corresponding full-cache probe with this pair,
   * shape and build. CPU support is a prerequisite for this profile. */
  readonly denseSupported?: boolean;
  readonly indexedSupported?: boolean;
}

// llama-context.cpp:712–772. Each split-only probe has one token per
// slot. SET_ROWS fixes the preceding backend. Expansion from the next
// weight can pull attention back onto CUDA across a host-owned cache.
// An unsupported CUDA kernel can instead send GPU-owned layers to CPU.
export function probeLlamaOperations(plan: Placement, request: LlamaOperationProbe) {
  const { model, hostLayers, rotation, threshold, rowsDisabled } = plan;
  const { slots, unified, flash, key, value, denseSupported, indexedSupported } = request;
  if (!Number.isInteger(slots) || slots < 1 || slots > LLAMA_MAX_SLOTS)
    throw new RangeError('Invalid probe slot count');
  const inverse = rotation && value !== 'fp16';
  const columns = inverse ? slots * (model.hiddenDim / 64) : slots;
  function assignment(supported: boolean | undefined) {
    if (typeof supported !== 'boolean') return undefined;
    let deviceLayers = 0,
      mismatches = 0;
    for (let i = 0; i < model.layers; i++) {
      const local = i >= hostLayers;
      const successor = inverse
        ? local || columns >= threshold
        : llamaOperationMatrix(plan, i, 'attn_output', slots).device;
      const device = supported && successor;
      if (device) deviceLayers++;
      if (device !== local) mismatches++;
    }
    return {
      deviceLayers,
      mismatches,
      successorColumns: columns,
      result: mismatches ? ('mismatch' as const) : ('match' as const),
    };
  }
  const dense = assignment(denseSupported);
  const indexed = assignment(indexedSupported);
  const resolution = resolveLlamaFlash(
    { flash, key, value, flashProbe: dense?.result, rowsProbe: indexed?.result },
    unified,
    rowsDisabled ? { LLAMA_KV_ROWS_DISABLE: '' } : {},
    model.headDim,
    model.headDim,
  );
  return {
    resolution,
    dense: resolution.faChecked ? dense : undefined,
    rows: resolution.rowChecked ? indexed : undefined,
  };
}
