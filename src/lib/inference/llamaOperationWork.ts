// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  cpuActivationBytes,
  cpuAttentionPerThread,
  cpuProjectionWorkspace,
  type CpuDispatch,
} from './llamaCpu';
import { repacksCpuMatrix, usesCpuTiles } from './llamaCpuKernel';
import type { Placement, LlamaOperationShape, traceLlamaOperations } from './llamaOperationGraph';

type Owner = ReturnType<typeof traceLlamaOperations>['operations'][number];
export type OperationWork = Owner & {
  rows: number;
  matrix?: { ggmlType: number; inputWidth: number; outputWidth: number };
};

export function isRotation(role: string) {
  return ['rotQ', 'rotV', 'rotK', 'invV'].includes(role);
}
const roles = ['q', 'k', 'v', 'o', 'gate', 'up', 'down'];

/** Keep directory order for type lookup and scheduler order for execution.
 * Only the last FFN and the vocabulary projection use gathered rows. */
export function operationWork(
  { model }: Placement,
  shape: LlamaOperationShape,
  operations: Owner[],
): OperationWork[] {
  const { hiddenDim: h, intermediateSize: f, headDim, numKvHeads, layers } = model;
  const kv = headDim * numKvHeads;
  const widths = [h, kv, kv, h, f, f, h];
  const types = model.gguf?.cpuMatrices;
  if (!types) throw new RangeError('Missing projection types');
  return operations.map((op) => {
    const { role, layer } = op;
    if (role === 'head')
      return {
        ...op,
        rows: shape.outputs,
        matrix: { ggmlType: types.output, inputWidth: h, outputWidth: model.vocabSize },
      };
    const i = roles.indexOf(role);
    if (i === -1) return { ...op, rows: shape.tokens };
    const rows = layer === layers - 1 && i >= 4 ? shape.outputs : shape.tokens;
    const matrix = {
      ggmlType: types.blocks[layer][i],
      inputWidth: i === 6 ? f : h,
      outputWidth: widths[i],
    };
    return { ...op, rows, matrix };
  });
}

// ggml-cpu.c:3008–3255. Thread count follows the original microbatch.
// Split plans take a maximum, and only a positive plan needs padding.
// One worker allocation persists across all splits and live stages.
export function operationCpuWork(
  { model }: Placement,
  shape: LlamaOperationShape,
  work: OperationWork[],
  cpu: CpuDispatch,
  retained: number,
) {
  const threads = shape.tokens > 1 ? cpu.batchThreads : cpu.decodeThreads;
  const padded = (bytes: number) => (bytes ? bytes + 64 * threads : 0);
  let attentionBytes = 0,
    matrixBytes = 0,
    ropeBytes = 0;
  const tiled = usesCpuTiles(cpu.kernel) && cpu.tiled !== false;
  const splits = [];
  let retainedBytes = retained;
  for (let i = 0; i < work.length; ) {
    const { split, device } = work[i];
    let attention = 0,
      matrices = 0,
      rope = 0,
      rotation = 0,
      plannedBytes = 0;
    while (work[i]?.split === split) {
      const { role, rows, matrix } = work[i++];
      if (device) continue;
      if (isRotation(role)) rotation++;
      if (role === 'fa') {
        attention++;
        attentionBytes = padded(cpuAttentionPerThread(model.headDim, model.numHeads) * threads);
        plannedBytes = Math.max(plannedBytes, attentionBytes);
      }
      if (role === 'ropeQ' || role === 'ropeK') {
        rope++;
        ropeBytes = padded(4 * model.headDim * threads);
        plannedBytes = Math.max(plannedBytes, ropeBytes);
      }
      if (!matrix) continue;
      matrices++;
      const { ggmlType, inputWidth, outputWidth } = matrix;
      const bytes = cpuActivationBytes(ggmlType, inputWidth);
      if (bytes === null) throw new RangeError('Unsupported activation conversion');
      const packed = repacksCpuMatrix(ggmlType, outputWidth, cpu.kernel);
      const cost = padded(cpuProjectionWorkspace(ggmlType, bytes, rows, threads, packed, tiled));
      matrixBytes = Math.max(matrixBytes, cost);
      plannedBytes = Math.max(plannedBytes, cost);
    }
    if (device) continue;
    const before = retainedBytes;
    if (!shape.reserve) retainedBytes = Math.max(retainedBytes, plannedBytes);
    splits.push({
      split,
      attention,
      matrices,
      rope,
      rotation,
      plannedBytes,
      before,
      after: retainedBytes,
    });
  }
  const plannedBytes = Math.max(attentionBytes, matrixBytes, ropeBytes);
  const workerBytes = shape.reserve ? 0 : plannedBytes;
  return {
    threads,
    attentionBytes,
    matrixBytes,
    ropeBytes,
    plannedBytes,
    workerBytes,
    retainedBytes,
    splits,
  };
}
