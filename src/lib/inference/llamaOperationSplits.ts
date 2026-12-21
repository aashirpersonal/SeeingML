// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { LlamaOperationShape, traceLlamaOperations } from './llamaOperationGraph';

type Operations = ReturnType<typeof traceLlamaOperations>['operations'];

// The scheduler invokes the backend even for a split containing no
// modeled temporary allocations. Keep all of them in backend order.
export function cudaOperationSplits(operations: Operations) {
  return operations.filter((op, i) => op.device && operations[i - 1]?.split !== op.split);
}

// Single-slot dense text graph, unchanged batch mode, output selection
// family, KV stream and model settings. Only the active result can be
// reused. This decision is independent of retained scheduler backing.
export function operationSplitSchedule(frameworkReuse: boolean) {
  let prior: LlamaOperationShape | undefined;
  let serial = 0;
  return (shape: LlamaOperationShape, splits: Operations) => {
    const reused =
      frameworkReuse &&
      !shape.reserve &&
      !!prior &&
      prior.tokens === shape.tokens &&
      prior.outputs === shape.outputs &&
      prior.span === shape.span;
    prior = shape.reserve ? undefined : shape;
    // Local ordinals identify distinct CUDA compute UIDs. The native
    // global counter also advances on CPU splits and reservations.
    if (!shape.reserve && !reused) serial += splits.length;
    return {
      reused,
      splits: splits.map(({ split, layer, role }, i) => ({
        split,
        layer,
        role,
        uid: shape.reserve ? 0 : serial - splits.length + i + 1,
      })),
    };
  };
}
