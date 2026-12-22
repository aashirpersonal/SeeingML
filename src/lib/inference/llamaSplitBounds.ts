// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DenseArchitecture, KvPrecisionId } from './cache';
import { llamaCacheLayout, llamaWeightLayout } from './llamaLayers';
import { llamaWorkspaceAllowance } from './llamaWorkspace';
import type { DeviceBudget } from './residentMemory';
import type { WeightBuckets } from './weights';

/** Necessary conditions only. A pooled balance cannot establish a fit.
 * All cards participate, so at least one owns blocks and the last owns
 * the output. The input stays on the host even for a tied projection. */
export function llamaPrefixBounds(
  req: {
    readonly model: DenseArchitecture;
    readonly weights: WeightBuckets;
    readonly precision: KvPrecisionId;
    readonly engine: { readonly vramRuntimeOverheadGB: number };
  },
  budgets: readonly DeviceBudget[],
  hostBytes: number,
) {
  const { model, weights, precision, engine } = req;
  const { total, repeating, input, shared, output, prefix } = llamaWeightLayout(
    weights,
    model.tieWordEmbeddings,
  );
  if (
    !Number.isSafeInteger(total) ||
    !Number.isSafeInteger(repeating) ||
    repeating <= 0 ||
    repeating > total ||
    weights.sparseTableGB
  )
    return null;
  const cache = llamaCacheLayout(model, precision);
  // Keep the operation order of the one-card planner at half-byte ties.
  const prefixBytes = (k: number) =>
    budgets.length === 1 && !weights.gguf
      ? Math.round((repeating * k) / model.layers)
      : prefix(model.layers, k);
  const available = budgets.reduce((sum, b) => sum + b.usableBytes, 0);
  return (length: number) => {
    const perBlock = cache.perLayerAt(length);
    // Cumulative workspace shares telescope to this allowance. Omit extra
    // graph payloads, per-device copies of shared weights and GGUF padding.
    const allowance = llamaWorkspaceAllowance(
      model,
      length,
      budgets.length,
      engine.vramRuntimeOverheadGB,
    );
    return {
      // Host workspace can decrease when the first CPU block disables
      // pipelining. Only these monotone terms can end the prefix scan.
      hostOverflow: (k: number) =>
        input + prefixBytes(k) + (k ? shared : 0) + cache.hostTables + k * perBlock > hostBytes,
      gpuOverflow: (k: number, usableBytes = available) =>
        repeating -
          prefixBytes(k) +
          output +
          shared +
          allowance +
          (model.layers - k) * (perBlock + cache.paddingPerLayer) >
        usableBytes,
    };
  };
}
