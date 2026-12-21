// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { reserveGraphBuffers, replanGraphBuffers } from './ggmlGraphBuffers';
import type { CudaKvBuild } from './llamaCudaKv';
import { cudaDispatchOptions, type CudaEnvironment } from './llamaCudaRuntime';
import { cudaProjectionTarget } from './llamaCudaMatrix';
import { operationArena, type LlamaArenaEvent } from './llamaOperationArena';
import type { Placement, LlamaOperationShape } from './llamaOperationGraph';

type Layout = ReturnType<typeof operationArena>['layout'];

// ggml-backend.cpp:2191–2249 and ggml-alloc.c:1073–1148. Within
// a fixed family, placements fix the copies and buffer order. Each
// variable allocation is governed by one of these unaligned sizes.
function fits(plan: Layout, next: Layout) {
  return (
    next.owners === plan.owners &&
    next.tokens <= plan.tokens &&
    next.outputs <= plan.outputs &&
    next.maskBytes <= plan.maskBytes &&
    next.indexBytes <= plan.indexBytes &&
    next.attentionBytes <= plan.attentionBytes &&
    next.kvExtent <= plan.kvExtent
  );
}

/** Already submitted graphs on one private scheduler. Explicit reserves
 * replace the plan even if both backing buffers stay large enough. A
 * reused plan keeps its own limits and logit offset. The optional
 * observer reports isolated planning, including scans of reused shapes.
 * First reserve describes all active streams and groups. Budgets
 * apply only to these two buffers, device then host. Default CUDA
 * MMQ build with matching FA kernels, fusion and scratch enabled. */
export function replayOperationArenas(
  plan: Placement,
  env: CudaEnvironment,
  shapes: readonly LlamaOperationShape[],
  build: CudaKvBuild,
  budgets?: readonly number[],
  observer?: (index: number, event: LlamaArenaEvent) => void,
  // Internal consumer can commit or discard this stage's isolated offsets
  // immediately. Avoid retaining a map of every tensor for every stage.
  placed?: (shape: LlamaOperationShape, replanned: boolean, deviceBytes: number) => void,
) {
  if (
    !Array.isArray(shapes) ||
    (budgets !== undefined && !Array.isArray(budgets)) ||
    (observer !== undefined && typeof observer !== 'function')
  )
    return null;
  // Snapshot the caller's effective settings before any event callback.
  const phases = Array.from(shapes, (s: LlamaOperationShape) => ({ ...s }));
  const first = phases[0];
  const cuda = { ...build };
  const limits = budgets === undefined ? undefined : [...budgets];
  if (
    !first?.reserve ||
    (limits && (limits.length !== 2 || limits.some((n) => !Number.isSafeInteger(n) || n < 0))) ||
    !cudaProjectionTarget(cuda.cc) ||
    cuda.cc < 80 ||
    cuda.cc !== cuda.compiled ||
    cuda.flash !== true ||
    typeof cuda.quantPair !== 'boolean' ||
    (!cuda.quantPair && first.precision !== 'fp16') ||
    plan.model.hiddenDim > 16384 ||
    plan.model.intermediateSize % 128
  )
    return null;
  let retained = [0, 0];
  let prior: Layout | undefined,
    offset = 0;
  const steps = [];
  // Only planner range failures represent unsupported graphs.
  let observing = false;
  try {
    if (!cudaDispatchOptions(env, false, false).eligible) return null;
    for (const [i, shape] of phases.entries()) {
      if (
        shape.capacity !== first.capacity ||
        shape.precision !== first.precision ||
        Boolean(shape.rows) !== Boolean(first.rows) ||
        shape.streams > first.streams ||
        shape.groups > first.groups ||
        (shape.reserve && !shape.outputs) ||
        shape.tokens > 512
      )
        return null;
      const { layout, ...graph } = operationArena(
        plan,
        shape,
        cuda,
        first.streams,
        observer
          ? (e) => {
              observing = true;
              observer(i, e);
              observing = false;
            }
          : undefined,
      );
      if (!shape.reserve && prior && fits(prior, layout)) {
        steps.push({
          ...graph,
          replanned: false,
          retainedBytes: [...retained],
          logitOffset: offset,
          events: [],
        });
        placed?.(shape, false, retained[0]);
        continue;
      }
      const requests = graph.isolatedBytes.map((bytes, k) => ({
        retained: retained[k] ? [retained[k]] : [],
        required: [bytes],
        budgetBytes: limits?.[k],
      }));
      const result = shape.reserve
        ? reserveGraphBuffers(requests, false)
        : replanGraphBuffers(requests, false);
      if (!result) return null;
      retained = result.after.map((b) => b[0] ?? 0);
      prior = layout;
      offset = graph.isolatedLogitOffset;
      const { events, failedBuffer } = result;
      steps.push({
        ...graph,
        replanned: true,
        retainedBytes: [...retained],
        logitOffset: failedBuffer === null ? offset : null,
        events,
      });
      if (failedBuffer !== null) return { steps, failedBuffer };
      placed?.(shape, true, retained[0]);
    }
    return { steps, failedBuffer: null };
  } catch (error) {
    if (!observing && error instanceof RangeError) return null;
    throw error;
  }
}
