// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import {
  applyCalculatorPatch,
  calculateVramBreakdown,
  HOST_RAM_OPTIONS,
  round2,
  type CalculatorState,
  type VramBreakdown,
} from './llmVramEngine';

/** Memory outside the primary device pool. CPU and unified RAM are already in that pool. */
export function calculatorMemorySplit(state: CalculatorState, estimate: VramBreakdown) {
  const separateHost = !estimate.isCpuOnlySystem && !estimate.isUnifiedSystem;
  // The full expert pool backs the GPU cache. requiredHostRamGB also includes
  // streamed KV and the resident part of any lookup table.
  const hostPoolGiB = separateHost ? estimate.requiredHostRamGB : 0;
  const spillGiB = estimate.nvmeExpertSpillGB;
  const tableGiB = estimate.nvmeTableGB;
  const unknownRam =
    hostPoolGiB > 0 && (state.hostRamGB === 0 || estimate.hostMemory?.status === 'unknown');

  return {
    ramGiB: round2(Math.max(0, hostPoolGiB - spillGiB)),
    ssdGiB: round2(spillGiB + tableGiB),
    spillGiB,
    tableGiB,
    unknownRam,
    hostPoolGiB,
  };
}

export function calculatorPlacement(state: CalculatorState, estimate: VramBreakdown) {
  const split = calculatorMemorySplit(state, estimate);
  const { spillGiB, hostPoolGiB, unknownRam } = split;
  let recommendedRamGiB: number | null = null;
  if (
    spillGiB > 0 &&
    hostPoolGiB > 0 &&
    !unknownRam &&
    !estimate.unsupportedReason &&
    estimate.status !== 'oom'
  ) {
    // Replay the RAM control so the engine applies its capacity-dependent reserve.
    // Lookup tables can remain mapped to SSD after expert spill is resolved.
    for (const hostRamGB of HOST_RAM_OPTIONS) {
      if (hostRamGB <= state.hostRamGB || hostRamGB < hostPoolGiB) continue;
      const next = calculateVramBreakdown(applyCalculatorPatch(state, { hostRamGB }));
      if (!next.unsupportedReason && next.status !== 'oom' && next.nvmeExpertSpillGB === 0) {
        recommendedRamGiB = hostRamGB;
        break;
      }
    }
  }

  return { ...split, recommendedRamGiB };
}
