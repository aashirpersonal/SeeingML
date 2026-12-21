// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { LlamaKvInputs } from './llamaKvRows';

// llama-model.cpp:1954–1979. The resolved NGL count includes the
// output. Embedding lookup always stays on the CPU for this profile.
export function llamaLayerSplit(layers: number, gpuLayers: number) {
  if (
    !Number.isSafeInteger(layers) ||
    layers < 1 ||
    layers > 0x7fff_fffe ||
    !Number.isInteger(gpuLayers) ||
    gpuLayers < 0 ||
    gpuLayers > layers + 1
  )
    throw new RangeError('Invalid resolved layer placement');
  const gpuBlocks = Math.max(0, gpuLayers - 1);
  return { hostLayers: layers - gpuBlocks, gpuBlocks, gpuHead: gpuLayers > 0 };
}

type Shape = Pick<LlamaKvInputs, 'tokens' | 'outputs' | 'maskBytes' | 'indexBytes'>;

// ggml-backend.cpp:1805–1910, 2010–2073, 2400–2418. One scheduler
// copy, ordinary text, no op offload. Payload is distinct from arena
// capacity. Both sides can reuse their allocations between calls.
export function llamaSplitCopies(
  model: { readonly layers: number; readonly hiddenDim: number; readonly vocabSize: number },
  gpuLayers: number,
  shape: Shape,
  reserve: boolean,
) {
  const { hostLayers, gpuBlocks, gpuHead } = llamaLayerSplit(model.layers, gpuLayers);
  const { tokens, outputs, maskBytes, indexBytes } = shape;
  if (
    !gpuHead ||
    ![tokens, outputs, maskBytes, indexBytes, model.hiddenDim, model.vocabSize].every(
      (v) => Number.isSafeInteger(v) && v >= 0,
    ) ||
    !tokens ||
    !maskBytes ||
    maskBytes % (512 * tokens) !== 0 ||
    indexBytes % 1024 !== 0 ||
    !model.hiddenDim ||
    !model.vocabSize ||
    outputs > tokens ||
    typeof reserve !== 'boolean'
  )
    throw new RangeError('Invalid CUDA split shape');
  const hidden = 4 * model.hiddenDim * (gpuBlocks ? tokens : outputs);
  const entries: { role: string; bytes: number; active: boolean }[] = [];
  const add = (role: string, bytes: number, used = true) =>
    entries.push({ role, bytes, active: used && !reserve });
  if (hostLayers) {
    // The boundary ADD runs with the next norm on CUDA. The CPU
    // produces both of its inputs, gathered before the last FFN.
    add('down', hidden);
    add('residual', hidden);
  } else {
    add('mixed', hidden, false);
    add('alternate', hidden, false);
    add('locations', 8 * tokens, false);
    add('text', hidden);
  }
  if (gpuBlocks) {
    add('positions', 4 * tokens);
    add('keys', 8 * tokens);
    add('values', 8 * tokens);
    add('mask', maskBytes);
    if (indexBytes) add('rows', indexBytes);
    add('selector', 4 * outputs);
  }
  const inputBytes = entries.reduce((s, e) => s + e.bytes, 0);
  const transferBytes = entries.reduce((s, e) => s + (e.active ? e.bytes : 0), 0);
  // llama-context.cpp:2665–2675. Logit readback goes to the host
  // output buffer after the split, outside the scheduler input list.
  const logitReadBytes = reserve ? 0 : 4 * model.vocabSize * outputs;
  if (!Number.isSafeInteger(inputBytes + logitReadBytes))
    throw new RangeError('Inexact split size');
  return { entries, inputBytes, transferBytes, logitReadBytes };
}
