// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { GIB, largestFittingContext } from './residentMemory';

/** Fixed, separate host allocations. Mapped experts and startup staging are
 * different policies. An unspecified host cannot establish a successful fit. */
export function evaluateHostMemory(
  usableGiB: number | null,
  weightsGiB: number,
  cacheGiB: number,
  workspaceGiB = 0,
) {
  const usableBytes = usableGiB === null ? null : Math.floor(usableGiB * GIB);
  const weightsBytes = Math.round(weightsGiB * GIB);
  const cacheBytes = Math.round(cacheGiB * GIB);
  const workspaceBytes = Math.round(workspaceGiB * GIB);
  const requiredBytes = weightsBytes + cacheBytes + workspaceBytes;
  const marginBytes = usableBytes === null ? null : usableBytes - requiredBytes;
  const status =
    marginBytes === null
      ? 'unknown'
      : marginBytes < 0
        ? 'oom'
        : requiredBytes >= 0.86 * usableBytes!
          ? 'tight'
          : 'fit';
  return {
    usableBytes,
    weightsBytes,
    cacheBytes,
    workspaceBytes,
    requiredBytes,
    marginBytes,
    status,
    stagingBytes: null,
  } as const;
}

export type HostMemory = ReturnType<typeof evaluateHostMemory>;

/** Search a fixed placement on both devices. Cache above the resident prefix
 * consumes host memory. A missing host capacity gives only a GPU upper bound. */
export function splitContextLimit(input: {
  readonly ceiling: number;
  readonly deviceBytes: number;
  readonly deviceWeightsGiB: number;
  readonly host: HostMemory;
  readonly residentTokens: number;
  readonly cacheGiBAt: (tokens: number) => number;
  readonly workspaceGiBAt: (tokens: number) => number;
}): number {
  const { host, residentTokens, cacheGiBAt, workspaceGiBAt } = input;
  const available = input.deviceBytes - Math.round(input.deviceWeightsGiB * GIB);
  const hotLimit = Math.round(cacheGiBAt(residentTokens) * GIB);
  return largestFittingContext(input.ceiling, (tokens) => {
    const total = Math.round(cacheGiBAt(tokens) * GIB);
    const hot = Math.min(total, hotLimit);
    return (
      hot + Math.round(workspaceGiBAt(tokens) * GIB) <= available &&
      (host.usableBytes === null || host.weightsBytes + total - hot <= host.usableBytes)
    );
  });
}
