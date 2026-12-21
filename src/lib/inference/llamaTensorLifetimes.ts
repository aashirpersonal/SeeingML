// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { uniformAttention, type DenseArchitecture } from './cache';
import { ggmlArena } from './ggmlArena';
import { cudaProjectionTarget } from './llamaCudaMatrix';
import { llamaSplitCopies } from './llamaCudaSplit';
import { cudaKvAttention, type CudaKvBuild } from './llamaCudaKv';
import { supportsLlamaPrompt } from './llamaGraph';
import { traceLlamaGraphBuffers } from './llamaGraphSequence';
import type { LlamaKvInputs } from './llamaKvRows';

export interface LlamaGraphProfile {
  readonly model: DenseArchitecture;
  readonly precision: 'fp16' | 'q4' | 'q8';
  readonly cellsPerStream: number;
  /** With CUDA, the first hostLayers blocks run on CPU. Zero is full
   * device execution. A CPU-only profile leaves this field unset. */
  readonly hostLayers?: number;
  /** Language head and remaining decoder layers on this device, or CPU only.
   * Set retention from the actual gate/up weights and fusion configuration. */
  readonly cuda: (CudaKvBuild & { readonly retainGateInput: boolean }) | null;
}

type Shape = Pick<LlamaKvInputs, 'tokens' | 'outputs' | 'maskShape' | 'maskType' | 'span' | 'rows'>;
type Arena = ReturnType<typeof ggmlArena>;

// Three input branches coexist even when text lookup wins the selection.
// All graph inputs are allocated before the first GET_ROWS or DUP.
function graphInputs(
  arena: Arena,
  n: number,
  h: number,
  maskBytes: number,
  indexBytes: number,
  outputs: number,
  placement: 'cpu' | 'host' | 'device',
) {
  const { allocate, release } = arena;
  const hidden = 4 * h * n;
  const device = placement === 'device';
  const first = allocate(device ? hidden : 4 * n);
  const second = allocate(device ? hidden : 4 * n);
  if (!device) allocate(hidden); // raw embedding
  const locations = allocate(8 * n);
  const source = allocate(hidden); // text residual on device, mixed input on host
  const positions = allocate(4 * n);
  const keys = allocate(8 * n);
  const values = allocate(8 * n);
  const mask = allocate(maskBytes);
  const list = indexBytes ? allocate(indexBytes) : null;
  const selector = allocate(4 * outputs);
  if (device) {
    // Mixed, alternate and location copies precede the text residual.
    allocate(hidden); // DUP, retained by the SET_ROWS view
    release(first);
    release(second);
    release(locations);
    return { residual: source, positions, keys, values, mask, list, selector };
  }
  const residual = allocate(hidden);
  release(first);
  const alternate = allocate(hidden);
  release(second);
  // On a split graph the DUP belongs only to the device.
  if (placement === 'cpu') allocate(hidden);
  release(source);
  release(alternate);
  release(locations);
  return { residual, positions, keys, values, mask, list, selector };
}

function decoder(
  arena: Arena,
  inputs: ReturnType<typeof graphInputs>,
  profile: LlamaGraphProfile,
  n: number,
  outputs: number,
  attentionBytes: number,
  first = 0,
  end = profile.model.layers,
  prefix = false,
) {
  const { model, precision, cuda } = profile;
  const { hiddenDim: h, headDim, numKvHeads, intermediateSize, layers, vocabSize } = model;
  const { allocate, release } = arena;
  const hidden = 4 * h * n;
  const kv = 4 * headDim * numKvHeads * n;
  const { positions, keys, values, mask, list, selector } = inputs;
  let { residual } = inputs;

  // CUDA fusion.cu adds a graph scratch dependency from each RMS norm
  // to its last downstream reader. FFN scratch survives into the next Q.
  const normScratch = () => (cuda ? allocate(9 * 512 * Math.ceil(h / 512)) : null);
  let previous: ReturnType<typeof normScratch> = null;
  function rotate(input: typeof residual, size: number) {
    if (precision === 'fp16') return input;
    // The Hadamard weight is resident. Only its product needs an arena slot.
    const product = allocate(size);
    release(input);
    return product;
  }
  for (let layer = first; layer < end; layer++) {
    const last = layer === layers - 1;
    const scratch = normScratch();
    const norm = allocate(hidden);
    const projected = allocate(hidden);
    if (previous) release(previous);
    // RoPE and optional Qwen2 projection biases reuse their inputs.
    const q = rotate(projected, hidden);
    const v = rotate(allocate(kv), kv);
    const k = allocate(kv);
    release(norm);
    if (last) release(positions);
    const rotatedKey = rotate(k, kv);
    // Both SET_ROWS destinations are views into resident KV.
    // Coalesce last uses across the write nodes. There is no new
    // destination between the last K reader and attention, even when
    // the eight-node fusion window ends before the second store.
    release(rotatedKey);
    if (last) release(keys);
    release(v);
    if (last) release(values);
    if (scratch) release(scratch);

    const attention = allocate(attentionBytes);
    release(q);
    if (last) {
      release(mask);
      if (list) release(list);
    }
    const result = rotate(attention, hidden);
    let sum = allocate(hidden);
    release(result);
    if (last) {
      // The two gathers are present even for zero or all selected rows.
      const selected = allocate(4 * h * outputs);
      release(sum);
      sum = selected;
      const branch = allocate(4 * h * outputs);
      release(residual);
      release(selector);
      residual = branch;
    }
    release(residual); // ADD aliases the attention branch
    const rows = last ? outputs : n;
    const wide = 4 * intermediateSize * rows;
    previous = normScratch();
    const normalized = allocate(4 * h * rows);
    const gate = allocate(wide);
    const up = allocate(wide);
    if (!cuda?.retainGateInput) release(normalized);
    const glu = allocate(wide);
    release(gate);
    if (cuda?.retainGateInput) release(normalized);
    release(up);
    residual = allocate(4 * h * rows);
    release(glu);
    release(sum);
  }
  // At a host boundary the down output and the residual are both
  // copied, then added by the receiving device. No host logits.
  if (prefix) return null;
  // Final RMS and MUL reuse the residual. Both the embedding and logits
  // are graph outputs. The last two scratch lifetimes include the head.
  normScratch();
  return allocate(4 * vocabSize * outputs).offset;
}

// The scheduler inserts all incoming copies before executing the
// receiving split. ADD aliases its first input, releasing the second.
function deviceSuffix(
  arena: Arena,
  profile: LlamaGraphProfile,
  shape: Shape,
  attentionBytes: number,
) {
  const { model, hostLayers = 0 } = profile;
  const {
    tokens,
    outputs,
    maskShape: [width, , , groups],
    rows,
  } = shape;
  const { entries } = llamaSplitCopies(
    model,
    model.layers - hostLayers + 1,
    { tokens, outputs, maskBytes: 2 * width * tokens, indexBytes: 4 * rows * groups },
    true,
  );
  const [residual, branch, positions, keys, values, mask, ...selection] = entries.map((e) =>
    arena.allocate(e.bytes),
  );
  arena.release(branch);
  if (hostLayers === model.layers) {
    // Head only. One conversion scratch allocation, even with no outputs.
    arena.allocate(9 * 512 * Math.ceil(model.hiddenDim / 512));
    return arena.allocate(4 * model.vocabSize * outputs).offset;
  }
  const list = rows ? selection[0] : null;
  const selector = selection[rows ? 1 : 0];
  return decoder(
    arena,
    { residual, positions, keys, values, mask, list, selector },
    profile,
    tokens,
    outputs,
    attentionBytes,
    hostLayers,
  );
}

/** Conditional isolated GGML reservation at 7b923e60. Three-branch text
 * input with CPU lookup, separate Q/V/K, dense SwiGLU, standard RoPE,
 * FA, one scheduler copy and one chunk per backend. For CUDA require
 * eligible quantized projections and head with RMS conversion enabled.
 * Quantized caches use both default rotations. Excludes resident tensors,
 * output staging and execution pools. No inference of backend support. */
export function llamaGraphReservation(profile: LlamaGraphProfile, shape: Shape) {
  const { model, precision, cellsPerStream, cuda, hostLayers = 0 } = profile;
  const {
    tokens: n,
    outputs,
    rows,
    maskShape: [width, queries, channels, groups],
    span,
  } = shape;
  const maskBytes = 2 * n * width;
  const indexBytes = 4 * rows * groups;
  if (
    !Number.isInteger(hostLayers) ||
    hostLayers < 0 ||
    hostLayers > model.layers ||
    (hostLayers > 0 &&
      (!cuda ||
        model.llamaGraph !== 'llama' ||
        !cudaProjectionTarget(cuda.cc) ||
        cuda.compiled !== cuda.cc ||
        cuda.cc < 80)) ||
    !uniformAttention(model) ||
    (model.llamaGraph !== 'llama' && model.llamaGraph !== 'qwen2') ||
    !supportsLlamaPrompt(model, {}, precision) ||
    model.layers > 128 ||
    ![
      model.vocabSize,
      model.intermediateSize,
      n,
      queries,
      groups,
      width,
      span,
      cellsPerStream,
    ].every((v) => Number.isInteger(v) && v > 0 && v <= 0x7fff_ffff) ||
    !Number.isInteger(outputs) ||
    outputs < 0 ||
    outputs > n ||
    n !== queries * groups ||
    groups > 256 ||
    channels !== 1 ||
    shape.maskType !== 'f16' ||
    width % 256 ||
    span % 256 ||
    cellsPerStream % 256 ||
    width > span ||
    span > cellsPerStream ||
    (rows === 0 ? width !== span : width !== rows) ||
    cellsPerStream * (rows ? 1 : groups) > 0x7fff_ffff ||
    !Number.isSafeInteger(maskBytes + indexBytes) ||
    (cuda !== null && (cuda?.compiled < 75 || typeof cuda?.retainGateInput !== 'boolean'))
  )
    return null;
  const hasDeviceAttention = cuda && hostLayers < model.layers;
  const attention = hasDeviceAttention
    ? cudaKvAttention(model, precision, cuda, cellsPerStream, shape)
    : null;
  if (hasDeviceAttention && !attention) return null;
  const attentionBytes = attention?.allocationBytes ?? 4 * n * model.hiddenDim;
  // Check actual arena offsets as they are assigned. Even individually
  // exact byte counts can overflow when a large mask and logits coexist.
  try {
    const host = ggmlArena(32);
    const device = cuda ? ggmlArena(128) : null;
    const input = (a: Arena) =>
      graphInputs(
        a,
        n,
        model.hiddenDim,
        maskBytes,
        indexBytes,
        outputs,
        a === device ? 'device' : device && !hostLayers ? 'host' : 'cpu',
      );
    const hostInputs = input(host);
    if (hostLayers)
      decoder(
        host,
        hostInputs,
        { ...profile, cuda: null },
        n,
        outputs,
        4 * n * model.hiddenDim,
        0,
        hostLayers,
        true,
      );
    // ggml-cuda.cu limits the CUDA_Host chunk to 4 GiB.
    if (device && host.peakBytes > 2 ** 32) return null;
    const isolatedLogitOffset =
      device && hostLayers
        ? deviceSuffix(device, profile, shape, attentionBytes)
        : decoder(
            device ?? host,
            device ? input(device) : hostInputs,
            profile,
            n,
            outputs,
            attentionBytes,
          );
    if (isolatedLogitOffset === null) return null;
    const isolatedBytes = device ? [device.peakBytes, host.peakBytes] : [host.peakBytes];
    const inputs = {
      tokens: n,
      outputs,
      maskType: shape.maskType,
      maskBytes,
      indexBytes,
      attentionBytes,
    };
    return { inputs, isolatedBytes, isolatedLogitOffset, attention };
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}

/** Reconstruct the CUDA pointers of the last allocation plan. At fixed
 * topology and backing, an allocation's size can change without moving
 * any binding. Conversely even identical logit offsets can hide a changed
 * intermediate or conversion scratch address. Only needed on replans. */
export function llamaCudaBindings(
  profile: LlamaGraphProfile,
  layout: NonNullable<ReturnType<typeof llamaGraphReservation>>['inputs'],
) {
  if (!profile.cuda || profile.hostLayers) throw new RangeError('Expected full CUDA layout');
  const { tokens, maskBytes, indexBytes, outputs, attentionBytes } = layout;
  const offsets: number[] = [];
  const arena = ggmlArena(128);
  const allocate = arena.allocate;
  arena.allocate = (bytes) => {
    const block = allocate(bytes);
    offsets.push(block.offset);
    return block;
  };
  const inputs = graphInputs(
    arena,
    tokens,
    profile.model.hiddenDim,
    maskBytes,
    indexBytes,
    outputs,
    'device',
  );
  decoder(arena, inputs, profile, tokens, outputs, attentionBytes);
  return offsets.join(',');
}

/** Fixed context and placement. A reused layout keeps the last planned
 * logit offset, even when a fresh graph would require a larger arena. */
export function traceLlamaReservations(
  profile: LlamaGraphProfile,
  phases: readonly { kind: 'reserve' | 'live'; shape: Shape }[],
  budgets?: readonly number[],
) {
  const graphs: (NonNullable<ReturnType<typeof llamaGraphReservation>> & {
    kind: 'reserve' | 'live';
  })[] = [];
  for (const { kind, shape } of phases) {
    // Reservation can pad a batch past the requested context. Live
    // queries need real cells in each stream or in the unified span.
    const [width, queries] = shape.maskShape;
    if (kind === 'live' && (queries > width || (shape.rows > 0 && shape.tokens > shape.span)))
      return null;
    const graph = llamaGraphReservation(profile, shape);
    if (!graph) return null;
    graphs.push({ kind, ...graph });
  }
  const trace = traceLlamaGraphBuffers(graphs, budgets);
  if (!trace) return null;
  let logitOffset = 0;
  const steps = trace.steps.map((step, i) => {
    if (step.replanned) logitOffset = graphs[i].isolatedLogitOffset;
    const failed = trace.failedBuffer !== null && i === trace.steps.length - 1;
    return { ...step, logitOffset: failed ? null : logitOffset };
  });
  return { steps, failedBuffer: trace.failedBuffer, graphs: graphs.slice(0, steps.length) };
}
