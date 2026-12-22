// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { GIB, type DeviceBudget } from './residentMemory';

/** One observation before the workload starts. A caller binds the current
 * physical device and session independently of the catalog model name. */
export interface PreloadReading {
  readonly source: 'cudaMemGetInfo';
  readonly phase: 'before-load';
  readonly gpuId: string;
  readonly deviceKey: string;
  readonly capturedAtMs: number;
  readonly totalBytes: number;
  readonly freeBytes: number;
  /** Available host RAM at the same time, after background use. */
  readonly hostAvailableBytes?: number;
}

/** Per-run inputs only. The caller chooses the freshness policy. Additional
 * reserves cover future use, never the OS usage already reflected in free bytes. */
export interface PreloadRequest {
  readonly reading: PreloadReading;
  readonly deviceKey: string;
  readonly nowMs: number;
  readonly maxAgeMs: number;
  readonly extraDeviceReserveBytes?: number;
  readonly extraHostReserveBytes?: number;
  readonly deviceLimitBytes?: number;
}

interface PreloadTarget {
  readonly gpuId: string;
  readonly vramGiB: number;
  readonly hostGiB: number;
  readonly usableHostGiB: number | null;
}

const whole = (value: number) => Number.isSafeInteger(value) && value >= 0;
const rejected = <T extends string>(reason: T) => ({ status: 'unavailable', reason }) as const;

/** A missing or unusable reading must never silently become a nominal fit. */
export function resolvePreloadMemory(target: PreloadTarget, request: PreloadRequest) {
  if (!request?.reading) return rejected('missing-reading');
  const {
    deviceKey,
    nowMs,
    maxAgeMs,
    extraDeviceReserveBytes = 0,
    extraHostReserveBytes = 0,
    deviceLimitBytes,
  } = request;
  const {
    source,
    phase,
    gpuId,
    deviceKey: observedKey,
    capturedAtMs,
    totalBytes,
    freeBytes,
    hostAvailableBytes,
  } = request.reading;
  if (source !== 'cudaMemGetInfo' || phase !== 'before-load') return rejected('invalid-source');
  if (
    typeof deviceKey !== 'string' ||
    !deviceKey.trim() ||
    deviceKey !== observedKey ||
    gpuId !== target.gpuId
  )
    return rejected('device-mismatch');
  if (![capturedAtMs, nowMs, maxAgeMs].every(whole) || capturedAtMs > nowMs)
    return rejected('invalid-time');
  const ageMs = nowMs - capturedAtMs;
  if (ageMs > maxAgeMs) return rejected('stale-reading');

  if (!Number.isFinite(target.vramGiB) || !Number.isFinite(target.hostGiB) || target.hostGiB < 0)
    return rejected('invalid-capacity');
  const nominalBytes = Math.round(target.vramGiB * GIB);
  const hostBytes = Math.round(target.hostGiB * GIB);
  if (
    ![nominalBytes, hostBytes, totalBytes, freeBytes].every(whole) ||
    !totalBytes ||
    totalBytes > nominalBytes ||
    freeBytes > totalBytes
  )
    return rejected('invalid-capacity');
  if (
    !whole(extraDeviceReserveBytes) ||
    !whole(extraHostReserveBytes) ||
    (deviceLimitBytes !== undefined && !whole(deviceLimitBytes))
  )
    return rejected('invalid-policy');

  // Calculator host size zero means unknown. A reported zero available is exact.
  let available = hostAvailableBytes;
  if (available === undefined) {
    if (!hostBytes || target.usableHostGiB === null) return rejected('missing-host');
    if (!Number.isFinite(target.usableHostGiB)) return rejected('invalid-host');
    available = Math.floor(target.usableHostGiB * GIB);
  }
  if (!whole(available) || (hostBytes > 0 && available > hostBytes))
    return rejected('invalid-host');

  const usableBytes = Math.min(
    deviceLimitBytes ?? totalBytes,
    Math.max(0, freeBytes - extraDeviceReserveBytes),
  );
  const budget: DeviceBudget = {
    pool: 'discrete',
    limit: 'available',
    physicalBytes: totalBytes,
    reservedBytes: totalBytes - usableBytes,
    fraction: 1,
    usableBytes,
  };
  return {
    status: 'resolved',
    budget,
    usableHostBytes: Math.max(0, available - extraHostReserveBytes),
    evidence: {
      source,
      phase,
      gpuId,
      deviceKey,
      capturedAtMs,
      ageMs,
      maxAgeMs,
      nominalBytes,
      totalBytes,
      freeBytes,
      extraDeviceReserveBytes,
      deviceLimitBytes: deviceLimitBytes ?? null,
      hostSource: hostAvailableBytes === undefined ? 'configured' : 'observed',
      hostAvailableBytes: available,
      extraHostReserveBytes,
    },
  } as const;
}
