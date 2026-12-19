// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import type { DevicePlan } from './devicePlan';
import type { SingleLlamaPlan } from './llamaLayers';
import {
  replayCudaPool,
  type CudaPoolEvent,
  type CudaPoolPolicy,
  type CudaStream,
} from './llamaCudaPool';
import { evaluateResidentMemory } from './residentMemory';

interface Launch {
  readonly buffers: readonly number[];
  readonly handle?: { readonly after: number; readonly workspaceBytes: number };
}

/** Expand one synchronous allocation scope. IDs may be reused after release.
 * Use distinct IDs in explicit traces for nested scopes on the same stream. */
export function cudaLaunchEvents(launch: Launch, stream: CudaStream): CudaPoolEvent[] {
  const { buffers, handle } = launch;
  if (
    handle &&
    (!Number.isInteger(handle.after) || handle.after < 0 || handle.after > buffers.length)
  )
    throw new RangeError('Invalid cuBLAS handle position');
  const requests = buffers.map((bytes, i) => ({
    ...stream,
    op: 'alloc' as const,
    id: String(i),
    bytes,
  }));
  const events: CudaPoolEvent[] = [...requests];
  if (handle)
    events.splice(handle.after, 0, {
      ...stream,
      op: 'cublas',
      workspaceBytes: handle.workspaceBytes,
    });
  for (const { id } of requests.reverse()) events.push({ ...stream, op: 'free', id });
  return events;
}

export interface CudaDeviceTrace {
  /** Slot label in this plan. Single-card plans always use zero,
   * including a single card chosen from a larger rig. */
  readonly slotIndex: number;
  readonly policy: CudaPoolPolicy;
  /** Ordered cold-start trace. Supply all streams sharing this device. */
  readonly events: readonly CudaPoolEvent[];
  /** Other concurrently resident runtime bytes, net of OS reserve, weights,
   * cache, graph, pooled requests and explicit handle workspaces. */
  readonly otherFixedBytes?: number;
}

/** Conditional on the supplied trace, on a fixed one- or two-GPU placement.
 * No inference about driver usage, dispatch, or peak over untraced launches.
 * Do not binary search this predicate. Both stream-local cache eviction and
 * kernel selection can make a larger budget or shorter prompt fail. */
export function evaluateLlamaCudaRun(
  plan: SingleLlamaPlan | DevicePlan,
  traces: readonly CudaDeviceTrace[],
) {
  const slots = 'memory' in plan ? [{ slotIndex: 0, memory: plan.memory }] : plan.devices;
  const work = plan.workspace?.devices;
  if (
    ('kind' in plan && plan.kind !== 'layer') ||
    !work ||
    work.length !== slots.length ||
    !slots.length ||
    slots.length > 2 ||
    slots.some((s) => !Number.isSafeInteger(s.slotIndex) || s.slotIndex < 0) ||
    new Set(slots.map((s) => s.slotIndex)).size !== slots.length ||
    traces.length !== slots.length
  )
    throw new RangeError('Expected one CUDA trace per physical layer-plan device');

  const devices = slots.map(({ slotIndex, memory: base }, i) => {
    const trace = traces.find((t) => t.slotIndex === slotIndex);
    const shard = work[i];
    if (
      !trace ||
      !shard.cuda ||
      shard.graphReservationBytes === null ||
      base.budget.pool !== 'discrete' ||
      base.budget.limit !== 'available' ||
      base.allocations.workspaceBytes !== shard.totalBytes
    )
      throw new RangeError('Missing CUDA placement, reservation or trace');
    const other = trace.otherFixedBytes ?? null;
    if (other !== null && (!Number.isSafeInteger(other) || other < 0))
      throw new RangeError('Invalid fixed runtime residency');
    const { weightsBytes, cacheBytes } = base.allocations;
    const runtime = Math.max(shard.runtimeReserveBytes, other ?? 0);
    const graph = Math.max(shard.graphFloorBytes, shard.graphReservationBytes);
    const capacityBytes = Math.max(
      0,
      base.budget.usableBytes - weightsBytes - cacheBytes - runtime - graph,
    );
    const replay = replayCudaPool(trace.policy, trace.events, capacityBytes);
    if (replay.status === 'ok' && replay.openAllocations)
      throw new RangeError('Incomplete CUDA allocation lifetime');

    // A failed request never enters the successful high-water mark.
    // Price its deficit at this event only. A rerun can take another path.
    const executionBytes =
      replay.status === 'ok'
        ? replay.peakBytes
        : replay.missingBytes === null
          ? null
          : capacityBytes + replay.missingBytes;
    const memory =
      executionBytes === null
        ? null
        : evaluateResidentMemory(
            base.budget,
            {
              weightsBytes,
              cacheBytes,
              // The allowance may already cover some or all of this temporary.
              workspaceBytes: runtime + Math.max(shard.graphEstimateBytes, graph + executionBytes),
            },
            base.hostOffloadBytes,
          );
    return { slotIndex, capacityBytes, otherFixedBytes: other, replay, memory };
  });
  const host = plan.host;
  const status =
    host?.status === 'oom' || devices.some((d) => d.memory?.status === 'oom')
      ? 'oom'
      : devices.some((d) => !d.memory)
        ? 'failed'
        : !host || host.status === 'unknown'
          ? 'unknown'
          : host.status === 'tight' || devices.some((d) => d.memory?.status === 'tight')
            ? 'tight'
            : 'fit';
  return { status, devices, host, evidence: 'conditional' as const };
}
