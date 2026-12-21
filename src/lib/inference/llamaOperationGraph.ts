// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  scheduleLlamaOperations,
  type OperationNode,
  type OperationTensor,
} from './llamaOperationCopies';
import { LLAMA_MAX_SLOTS } from './llamaContext';
import type { LlamaCachePrecision } from './llamaFlashResolution';
import type { CudaSequenceModel } from './llamaCudaSequence';
import { tensorPaddingBytes } from './llamaAllocation';
import type { planLlamaWeightStorage } from './llamaWeightStorage';

export interface LlamaOperationShape {
  readonly tokens: number;
  readonly outputs: number;
  /** Active cells and total capacity per stream. */
  readonly span: number;
  readonly capacity: number;
  readonly streams: number;
  /** Number of indexed rows per group. Zero selects dense attention. */
  readonly rows: number;
  readonly groups: number;
  readonly precision: LlamaCachePrecision;
  readonly reserve: boolean;
}

type Payload = ReturnType<typeof planLlamaWeightStorage>['tensors'][number];
export interface Placement {
  readonly model: CudaSequenceModel;
  readonly hostLayers: number;
  readonly weights: ReadonlyMap<string, Payload>;
  readonly threshold: number;
  readonly rotation: boolean;
  readonly rowsDisabled: boolean;
}

/** The weight predicate runs after buffer selection. A repacked
 * matrix is not host-accessible to CUDA's offload heuristic. */
export function llamaOperationMatrix(plan: Placement, layer: number, name: string, batch: number) {
  const w = plan.weights.get('blk.' + layer + '.' + name + '.weight');
  if (!w) throw new RangeError('Missing projection');
  return {
    bytes: w.payloadBytes,
    device: w.buffer === 'CUDA0' || (w.buffer !== 'CPU_REPACK' && batch >= plan.threshold),
  };
}

// ggml_nbytes on a permuted [head,span,heads,streams] view includes
// the gaps between streams. A CUDA duplicate pads just its final row.
export function llamaCacheCopy(shape: LlamaOperationShape, head: number, kv: number) {
  const { precision, tokens, outputs, span, capacity, streams, groups, rows, reserve } = shape;
  if (
    ![tokens, outputs, span, capacity, streams, groups, rows, head, kv].every(
      (n) => Number.isInteger(n) && n >= 0 && n <= 0x7fff_ffff,
    ) ||
    !head ||
    head % 32 ||
    !kv ||
    kv % head ||
    !tokens ||
    !groups ||
    !streams ||
    streams > LLAMA_MAX_SLOTS ||
    groups > LLAMA_MAX_SLOTS ||
    outputs > tokens ||
    tokens % groups ||
    !span ||
    span % 256 ||
    capacity % 256 ||
    capacity * streams > 0x7fff_ffff ||
    span > capacity ||
    tokens > span * streams ||
    rows % 256 ||
    rows > span ||
    (rows ? streams !== 1 || tokens / groups > rows : groups !== streams) ||
    typeof reserve !== 'boolean' ||
    !['fp16', 'q4', 'q8'].includes(precision)
  )
    throw new RangeError('Invalid attention copy geometry');
  const quant = precision === 'fp16' ? 0 : precision === 'q4' ? 18 / 32 : 34 / 32;
  const stride = kv * (quant || 2);
  const bytes = stride * ((streams - 1) * capacity + span);
  const tail = tensorPaddingBytes(bytes, head, quant);
  if (!Number.isSafeInteger(bytes + tail + 2 * tokens * span + 4 * rows * groups))
    throw new RangeError('Inexact attention copy');
  return { bytes, tail };
}

// Dense Llama text graph at 7b923e60. Preserve view identities and
// operation order, omitting non-crossing edges into resident storage.
export function traceLlamaOperations(plan: Placement, shape: LlamaOperationShape) {
  return scheduleLlamaOperations(llamaOperationNodes(plan, shape).nodes, shape.reserve);
}

export function llamaOperationNodes(plan: Placement, shape: LlamaOperationShape) {
  const { model, hostLayers, threshold, rotation } = plan;
  const { layers, hiddenDim: h, intermediateSize: f, headDim: d, numKvHeads } = model;
  const kv = d * numKvHeads;
  const cache = llamaCacheCopy(shape, d, kv);
  const { tokens: n, outputs, span, groups, rows, precision } = shape;
  if (rows && plan.rowsDisabled) throw new RangeError('Indexed attention disabled');
  const rotated = precision !== 'fp16';
  if (rotated && !rotation) throw new RangeError('Unsupported unrotated quantized cache');
  const nodes: OperationNode[] = [];
  let layer = -1;
  const input = (role: string, bytes: number) => ({ role, bytes, device: false, layer: -1 });
  function op(
    role: string,
    bytes: number,
    inputs: OperationTensor[],
    device?: boolean,
    compute = true,
  ): OperationTensor {
    const node = { role, layer, bytes, inputs, device, compute };
    nodes.push(node);
    return node;
  }
  const view = (role: string, source: OperationTensor) => ({
    role,
    layer,
    bytes: source.bytes,
    owner: source.owner ?? source,
  });
  const hidden = 4 * h * n;
  // Text lookup remains on CPU for a positive threshold. The inactive
  // branch can acquire GPU layout slots through backward expansion.
  const token = input('token', 4 * n),
    ids = input('ids', 4 * n);
  const raw = input('raw', hidden),
    location = input('location', 8 * n),
    mixed = input('mixed', hidden);
  let x = op('embedding', hidden, [token], false);
  const alt = op('alternate', hidden, [ids], false, false);
  const duplicate = op('duplicate', hidden, [mixed], undefined, false);
  op('mix', hidden, [alt, location, duplicate], undefined, false);
  const pos = input('pos', 4 * n),
    ki = input('ki', 8 * n),
    vi = input('vi', 8 * n);
  const selector = input('sel', 4 * outputs);
  const mask = input('mask', 2 * n * (rows || span));
  const indices = rows ? [input('index', 4 * rows * groups)] : [];
  for (layer = 0; layer < layers; layer++) {
    const device = layer >= hostLayers;
    const last = layer === layers - 1;
    function weight(role: string, bytes: number) {
      return { role, layer, bytes, device, weight: true };
    }
    function matrix(role: string, key: string, arg: OperationTensor, width: number, batch: number) {
      const projection = llamaOperationMatrix(plan, layer, key, batch);
      return op(
        role,
        4 * batch * width,
        [weight(role + 'Weight', projection.bytes), arg],
        projection.device,
      );
    }
    function norm(role: string, arg: OperationTensor, batch: number) {
      // llama-context.cpp:3513–3528. The callback uses original
      // microbatch size even after the last pair of gathers.
      const pinned = n < 32 || !hostLayers ? device : undefined;
      const rms = op(role + 'Rms', arg.bytes, [arg], pinned);
      return op(
        role + 'Mul',
        arg.bytes,
        [rms, weight(role + 'Weight', 4 * h)],
        device || batch >= threshold,
      );
    }
    function rotate(role: string, source: OperationTensor, key: boolean) {
      if (!rotated) return source;
      const width = key ? d : 64;
      const columns = source.bytes / (4 * width);
      const tensor = weight(key ? 'rotKWeight' : 'rotVWeight', 4 * width * width);
      return view(
        role + 'View',
        op(
          role,
          source.bytes,
          [tensor, view(role + 'Input', source)],
          device || columns >= threshold,
        ),
      );
    }
    const normed = norm('attnNorm', x, n);
    function rope(role: string, kind: string, width: number) {
      const z = matrix(role, 'attn_' + role, normed, width, n);
      // RoPE is exempt from weight anchoring, even with frequency factors.
      return op(kind, z.bytes, [view(role + 'Reshape', z), pos, weight('ropeWeight', 2 * d)]);
    }
    const q = rotate('rotQ', rope('q', 'ropeQ', h), true);
    const v = rotate('rotV', matrix('v', 'attn_v', normed, kv, n), false);
    const k = rotate('rotK', rope('k', 'ropeK', kv), true);
    op('storeK', 0, [view('storeKView', k), ki], device);
    op('storeV', 0, [view('storeVView', v), vi], device);
    const resident = (role: string) => ({ role, layer, device, ...cache });
    const attention = op('fa', hidden, [
      view('qView', q),
      resident('kCache'),
      resident('vCache'),
      mask,
      ...indices,
    ]);
    let result = matrix('o', 'attn_output', rotate('invV', attention, false), h, n);
    const batch = last ? outputs : n;
    const size = 4 * h * batch;
    if (last) {
      result = op('gather', size, [result, selector]);
      x = op('skipGather', size, [x, selector]);
    }
    const sum = op('residual', size, [result, x]);
    const z = norm('ffnNorm', sum, batch);
    const gate = matrix('gate', 'ffn_gate', z, f, batch);
    const up = matrix('up', 'ffn_up', z, f, batch);
    const glu = op('glu', gate.bytes, [gate, up]);
    const down = matrix('down', 'ffn_down', glu, h, batch);
    x = op('out', size, [down, sum]);
  }
  const rms = op('outNormRms', x.bytes, [x]);
  op('head', 4 * model.vocabSize * outputs, [op('outNormMul', x.bytes, [rms], true)], true);
  // Leaf order follows graph traversal. The location list precedes
  // the DUP source, even though DUP executes before SET_ROWS.
  return {
    nodes,
    leaves: [token, ids, raw, location, mixed, pos, ki, vi, mask, ...indices, selector],
  };
}
