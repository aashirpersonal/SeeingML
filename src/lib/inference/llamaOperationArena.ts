// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { ggmlLifetimes, type ArenaStep, type ArenaEvent, type ArenaValue } from './ggmlLifetimes';
import {
  llamaOperationNodes,
  type LlamaOperationShape,
  type Placement,
} from './llamaOperationGraph';
import { scheduleLlamaOperations, type OperationTensor } from './llamaOperationCopies';
import { cudaKvAttention, type CudaKvBuild } from './llamaCudaKv';

interface Tensor extends ArenaValue {
  readonly role: string;
  readonly layer: number;
}
export type LlamaArenaEvent = ArenaEvent<Tensor>;

// ggml-backend.cpp:1970–2118, fusion.cu:2776–2837. One uninterrupted
// CUDA suffix with supported gate/up pairs and conversion scratch.
// Foreign weights start new splits. A migrating norm therefore cannot
// share the RMS/MUL/projection chain required for a scratch link.
function optimizationWindows(
  plan: Placement,
  shape: LlamaOperationShape,
  streams: number,
  nodes: readonly OperationTensor[],
) {
  const start = new Map<number, Tensor>(),
    end = new Map<number, Tensor[]>();
  const { model, hostLayers } = plan;
  // MMVQ_MAX_BATCH_SIZE rows of Q8_1, 36 bytes per 32 values.
  // The typed profile already requires a multiple of 512 columns.
  const bytes = 8 * 36 * (model.hiddenDim / 32);
  const window = (layer: number, role: string, first: number, last: number) => {
    const scratch = { role: 'scratch.' + role, layer, bytes, device: true };
    start.set(first, scratch);
    const refs = end.get(last) ?? [];
    refs.push(scratch);
    end.set(last, refs);
  };
  // The eight-node horizon counts original views. The V reader
  // reaches its store only with F16 and no destination reshape.
  const throughV = shape.precision === 'fp16' && streams === 1;
  // Both final scratch slots expire on the same logits dependency.
  // Their release order is immaterial to offsets and retained bytes.
  const positions = new Map(nodes.map((t, i) => [t.layer + '.' + t.role, i]));
  function at(layer: number, role: string) {
    const i = positions.get(layer + '.' + role);
    if (i === undefined) throw new RangeError('Missing scratch endpoint');
    return i;
  }
  const head = at(model.layers, 'head');
  window(model.layers, 'outNormMul', at(model.layers, 'outNormRms'), head);
  for (let i = hostLayers; i < model.layers; i++) {
    window(i, 'attnNormMul', at(i, 'attnNormRms'), at(i, throughV ? 'storeV' : 'storeK'));
    window(
      i,
      'ffnNormMul',
      at(i, 'ffnNormRms'),
      i + 1 === model.layers ? head : at(i + 1, 'ropeQ'),
    );
  }
  return { start, end };
}

export function operationArena(
  plan: Placement,
  shape: LlamaOperationShape,
  build: CudaKvBuild,
  streams: number,
  observer?: (e: LlamaArenaEvent) => void,
) {
  const { nodes, leaves } = llamaOperationNodes(plan, shape);
  const sources: OperationTensor[] = [];
  const { operations, copies } = scheduleLlamaOperations(nodes, shape.reserve, (t) =>
    sources.push(t),
  );
  const { tokens, outputs, span, groups, precision, capacity, rows } = shape;
  const hasCuda = operations.some((t) => t.role === 'fa' && t.device);
  const attention = hasCuda
    ? cudaKvAttention(plan.model, precision, build, capacity, {
        tokens,
        span,
        rows,
        maskShape: [rows || span, tokens / groups, 1, groups],
        maskType: 'f16',
      })
    : null;
  if (hasCuda && !attention) throw new RangeError('Unsupported CUDA attention allocation');
  const scratch = optimizationWindows(plan, shape, streams, nodes);
  const program: ArenaStep<Tensor>[] = [];
  const local = new Map<OperationTensor, Tensor>();
  const imported = new Map<OperationTensor, Tensor>();
  for (const input of leaves) {
    const result = { ...input, device: false };
    program.push({ result, reads: [] });
    local.set(input, result);
  }
  const original = (t: OperationTensor) => local.get(t.owner ?? t);
  const one = (t: Tensor | undefined) => (t ? [t] : []);
  let cursor = 0,
    logits: Tensor | undefined,
    kvExtent = 0;
  let gateSource: Tensor | undefined;
  for (const [index, node] of nodes.entries()) {
    const { device, role, layer, split } = operations[index];
    // Views precede a split boundary at their consumer. A source can
    // have already been copied at entry to the same split. Its view
    // construction is still a later reader of the underlying tensor.
    for (const input of node.inputs)
      if (input.owner) {
        program.push({ reads: one(original(input)) });
      }
    // At split entry each source dependency precedes its destination.
    // Existing resident tensors need no local allocation.
    while (copies[cursor]?.split === split) {
      const src = sources[cursor],
        copy = copies[cursor++];
      const result = {
        device,
        role: 'copy.' + copy.role,
        layer: copy.layer,
        bytes: copy.storageBytes,
      };
      if (copy.role === 'kCache') kvExtent = copy.bytes;
      program.push({ reads: one(original(src)) }, { result, reads: [] });
      imported.set(src, result);
    }
    const before = scratch.start.get(index);
    if (before) program.push({ result: before, reads: [] });
    const reads: Tensor[] = [];
    for (const src of node.inputs) {
      const own = original(src);
      const t = own?.device === device ? own : imported.get(src);
      if (t) reads.push(t);
    }
    // SET_ROWS writes resident KV or the otherwise unused DUP view.
    if (role === 'storeV' || role === 'storeK' || role === 'mix') {
      program.push({ reads });
    } else {
      const bytes = role === 'fa' && device ? attention!.allocationBytes : node.bytes;
      const result = {
        device,
        role,
        layer,
        bytes,
        output: role === 'outNormMul' || role === 'head' || role === 'duplicate',
      };
      const inplace =
        role.endsWith('Rms') ||
        role.endsWith('NormMul') ||
        role === 'ropeQ' ||
        role === 'ropeK' ||
        role === 'residual' ||
        role === 'out';
      local.set(node, result);
      if (role === 'head') logits = result;
      // The fused CUDA dependency lists gate, shared activation and
      // up in that order. The activation survives through GLU.
      if (role === 'gate' && layer >= plan.hostLayers) gateSource = reads.at(-1);
      if (role === 'glu' && gateSource) {
        reads.splice(1, 0, gateSource);
        gateSource = undefined;
      }
      program.push({ result, reads, reuse: inplace ? reads[0] : undefined });
    }
    const after = scratch.end.get(index);
    if (after) program.push({ reads: after });
  }
  const result = ggmlLifetimes(program, observer);
  const isolatedLogitOffset = logits && result.live.get(logits)?.offset;
  if (isolatedLogitOffset === undefined || result.host > 2 ** 32)
    throw new RangeError('Outside single-chunk graph profile');
  const isolatedBytes = [result.device, result.host] as const;
  const layout = {
    owners: operations.map((t) => Number(t.device)).join(''),
    tokens,
    outputs,
    maskBytes: 2 * tokens * (rows || span),
    indexBytes: 4 * rows * groups,
    kvExtent,
    attentionBytes: attention?.allocationBytes ?? 0,
  };
  return { isolatedBytes, isolatedLogitOffset, attention, layout };
}
