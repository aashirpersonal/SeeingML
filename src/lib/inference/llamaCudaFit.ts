// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { assertLlamaCudaPlacement, type planLlamaCudaLoad } from './llamaCudaLoad';
import type { SingleLlamaPlan } from './llamaLayers';
import { CUDA_PROMPT_ROWS } from './llamaCudaGraph';

function subtotal(modelBytes: number, contextBytes: number, computeBytes: number) {
  const totalBytes = modelBytes + contextBytes + computeBytes;
  if (
    ![modelBytes, contextBytes, computeBytes, totalBytes].every(
      (n) => Number.isSafeInteger(n) && n >= 0,
    )
  )
    throw new RangeError('Invalid projection size');
  return { modelBytes, contextBytes, computeBytes, totalBytes };
}

/** llama.cpp 7b923e60, common/fit.cpp and llama_context::memory_breakdown.
 * One discrete GPU, standard host buffers and FP16 KV. Assumes the first
 * 512-row prompt reservation dominates, without optional offload or retry.
 * Dry fit skips mmap and counts model, KV and compute only. The live
 * context also owns output rows and IDs. Neither subtotal predicts RSS,
 * CUDA process peaks or suitability for automatic context search. */
export function projectLlamaCudaFit(
  plan: SingleLlamaPlan,
  load: ReturnType<typeof planLlamaCudaLoad>,
) {
  assertLlamaCudaPlacement(plan, load);
  const { host, memory, workspace } = plan;
  const cpu = workspace.host.graphReservationBytes;
  const gpu = workspace.devices[0].graphReservationBytes;
  const layer = load.fp16KvBytesPerLayerToken * plan.allocatedTokens;
  if (
    cpu === null ||
    gpu === null ||
    workspace.microbatchTokens !== CUDA_PROMPT_ROWS ||
    plan.gpuLayers < 1 ||
    memory.allocations.cacheBytes !== layer * plan.gpuLayers ||
    host.cacheBytes !== layer * plan.hostLayers
  )
    throw new RangeError('Unsupported CUDA fit profile');
  const dryWeights = load.cpu.reduce((sum, t) => sum + Math.ceil(t.payloadBytes / 32) * 32, 0);
  return {
    evidence: 'conditional',
    host: subtotal(dryWeights, host.cacheBytes, cpu),
    device: subtotal(load.deviceWeightBytes, memory.allocations.cacheBytes, gpu),
    excludedHostOutputBytes: workspace.hostOutputBytes + workspace.hostIdBytes,
  } as const;
}

interface Projection {
  readonly contextLength: number;
  readonly deviceBytes: number;
}

interface ContextTrial {
  readonly freeBytes: number;
  readonly targetBytes?: number;
  readonly layers: 'fixed' | 'auto';
  /** Explicit context, or training length for an automatic request. */
  readonly full: Projection;
  /** Supply the second projection only for automatic context adjustment. */
  readonly minimum?: Projection;
}

/** common/fit.cpp:397–551, one GPU and one stream. A successful trial
 * may be an unverified interpolation. Failure here can lead to a separate
 * layer search or a best-effort load with the remaining parameters. */
export function trialLlamaCudaContext({
  freeBytes,
  targetBytes = 2 ** 30,
  layers,
  full,
  minimum,
}: ContextTrial) {
  const valid = (p: Projection) =>
    Number.isInteger(p.contextLength) &&
    p.contextLength > 0 &&
    p.contextLength <= 0xffff_ffff &&
    Number.isSafeInteger(p.deviceBytes) &&
    p.deviceBytes > 0;
  if (
    !valid(full) ||
    (layers !== 'auto' && layers !== 'fixed') ||
    !Number.isSafeInteger(freeBytes) ||
    freeBytes < 0 ||
    !Number.isSafeInteger(targetBytes) ||
    targetBytes < 0 ||
    (minimum &&
      (!valid(minimum) ||
        minimum.contextLength >= full.contextLength ||
        minimum.deviceBytes > full.deviceBytes))
  )
    throw new RangeError('Invalid CUDA context trial');
  const available = freeBytes - targetBytes;
  if (available >= full.deviceBytes)
    return { accepted: true, selectedContext: full.contextLength, canAdjustLayers: false };
  // Strict comparison in upstream. At equality the smaller context has
  // already been set, but interpolation is skipped.
  if (minimum && available > minimum.deviceBytes) {
    const span = BigInt(full.contextLength - minimum.contextLength);
    const numerator = span * BigInt(available - minimum.deviceBytes);
    if (numerator > 0x7fff_ffff_ffff_ffffn) throw new RangeError('CUDA interpolation overflow');
    const extra = numerator / BigInt(full.deviceBytes - minimum.deviceBytes);
    const aligned = Math.floor((minimum.contextLength + Number(extra)) / 256) * 256;
    return {
      accepted: true,
      selectedContext: Math.max(minimum.contextLength, aligned),
      canAdjustLayers: false,
    };
  }
  return {
    accepted: false,
    selectedContext: minimum?.contextLength ?? full.contextLength,
    canAdjustLayers: layers === 'auto',
  };
}
