// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { uniformAttention, type DenseArchitecture } from './cache';
import { llamaContext, type LlamaContextRequest } from './llamaContext';
import { llamaReserveKvInputs } from './llamaKvRows';
import { llamaCacheLayout, llamaPlanIssue } from './llamaLayers';
import { llamaOutputBuffers } from './llamaOutput';

export interface LlamaSlotPlacement {
  readonly cpuLayers: number;
  readonly precision: 'fp16' | 'q8' | 'q4';
  readonly rotations?: boolean;
  /** Resolved Flash Attention row-indexing decision on this backend. */
  readonly indexed: boolean;
}

/** Conditional component sizes for dense Flash Attention with equal K/V
 * widths and a CPU prefix, optionally followed by one CUDA device. Assumes
 * KV on the layer device. Excludes graph arenas, metadata, weights and
 * execution scratch. The two graph shapes are alternatives, never additive. */
export function llamaSlotMemory(
  model: DenseArchitecture,
  request: LlamaContextRequest,
  placement: LlamaSlotPlacement,
) {
  const { cpuLayers, precision, rotations = true, indexed } = placement;
  const context = llamaContext(request);
  if (
    !context ||
    !uniformAttention(model) ||
    llamaPlanIssue(model, precision) ||
    !['fp16', 'q8', 'q4'].includes(precision) ||
    typeof rotations !== 'boolean' ||
    !Number.isInteger(cpuLayers) ||
    cpuLayers < 0 ||
    cpuLayers > model.layers ||
    model.numHeads % model.numKvHeads !== 0 ||
    (model.attentionType === 'mha' && model.numHeads !== model.numKvHeads) ||
    (model.attentionType === 'mqa' && model.numKvHeads !== 1)
  )
    return null;

  const mode = { ...context, indexed, flash: true, valueWidth: model.numKvHeads * model.headDim };
  const prefill = llamaReserveKvInputs(mode, context.prefill);
  const decode = llamaReserveKvInputs(mode, context.decode);
  const output = llamaOutputBuffers(model.vocabSize, context);
  if (!prefill || !decode || !output) return null;

  // llama-kv-cache.cpp:194–245,311–422. Stream views alias the K and V
  // bases. CUDA tail padding applies once per base. Rotations are per layer
  // and precomputed tables belong to the whole cache.
  const layout = llamaCacheLayout(model, precision);
  const rotation = rotations ? layout.rotationPerLayer : 0;
  const group = (layers: number, cuda: boolean) => ({
    kvBytes: layers * (layout.perLayerAt(context.totalCells, cuda) - layout.rotationPerLayer),
    rotationBytes: layers * rotation,
  });
  const host = group(cpuLayers, false);
  const device = group(model.layers - cpuLayers, true);
  const hostTableBytes = rotations ? layout.hostTables : 0;
  if (
    !Number.isSafeInteger(
      host.kvBytes +
        device.kvBytes +
        host.rotationBytes +
        device.rotationBytes +
        hostTableBytes +
        output.hostOutputBytes +
        output.hostIdBytes,
    )
  )
    return null;
  return { context, output, host, device, hostTableBytes, prefill, decode };
}
