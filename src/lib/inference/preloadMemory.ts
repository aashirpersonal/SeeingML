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

interface PreloadDevice {
  readonly gpuId: string;
  readonly vramGiB: number;
}

interface PreloadHost {
  readonly hostGiB: number;
  readonly usableHostGiB: number | null;
}

type PreloadTarget = PreloadDevice & PreloadHost;

interface PreloadGroupTarget extends PreloadHost {
  readonly devices: readonly PreloadDevice[];
}

/** Slot order is execution order. Each independent physical key must match its
 * own sample, even for identical cards. RAM is observed once for the machine. */
export interface PreloadGroupRequest {
  readonly devices: readonly {
    readonly deviceKey: string;
    readonly reading: Omit<PreloadReading, 'hostAvailableBytes'>;
    readonly extraDeviceReserveBytes?: number;
    readonly deviceLimitBytes?: number;
  }[];
  readonly nowMs: number;
  readonly maxAgeMs: number;
  readonly maxSkewMs: number;
  readonly host?: { readonly capturedAtMs: number; readonly availableBytes: number };
  readonly extraHostReserveBytes?: number;
}

const whole = (value: number) => Number.isSafeInteger(value) && value >= 0;
const rejected = <T extends string>(reason: T) => ({ status: 'unavailable', reason }) as const;

function nominalHostBytes(target: PreloadHost) {
  return Number.isFinite(target.hostGiB) && target.hostGiB >= 0
    ? Math.round(target.hostGiB * GIB)
    : NaN;
}

function timeIssue(capturedAtMs: number, nowMs: number, maxAgeMs: number) {
  if (![capturedAtMs, nowMs, maxAgeMs].every(whole) || capturedAtMs > nowMs)
    return rejected('invalid-time');
  return nowMs - capturedAtMs > maxAgeMs ? rejected('stale-reading') : null;
}

function resolveDevice(
  target: PreloadDevice,
  device: PreloadGroupRequest['devices'][number],
  nowMs: number,
  maxAgeMs: number,
  hostBytes: number,
) {
  const { deviceKey, extraDeviceReserveBytes = 0, deviceLimitBytes } = device;
  const {
    source,
    phase,
    gpuId,
    deviceKey: observedKey,
    capturedAtMs,
    totalBytes,
    freeBytes,
  } = device.reading;
  if (source !== 'cudaMemGetInfo' || phase !== 'before-load') return rejected('invalid-source');
  if (
    typeof deviceKey !== 'string' ||
    !deviceKey.trim() ||
    deviceKey !== observedKey ||
    gpuId !== target.gpuId
  )
    return rejected('device-mismatch');
  const issue = timeIssue(capturedAtMs, nowMs, maxAgeMs);
  if (issue) return issue;

  if (!Number.isFinite(target.vramGiB)) return rejected('invalid-capacity');
  const nominalBytes = Math.round(target.vramGiB * GIB);
  // Check physical capacities before applying any reserve or limit.
  if (
    ![nominalBytes, hostBytes, totalBytes, freeBytes].every(whole) ||
    !totalBytes ||
    totalBytes > nominalBytes ||
    freeBytes > totalBytes
  )
    return rejected('invalid-capacity');
  if (
    !whole(extraDeviceReserveBytes) ||
    (deviceLimitBytes !== undefined && !whole(deviceLimitBytes))
  )
    return rejected('invalid-policy');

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
    evidence: {
      source,
      phase,
      gpuId,
      deviceKey,
      capturedAtMs,
      ageMs: nowMs - capturedAtMs,
      maxAgeMs,
      nominalBytes,
      totalBytes,
      freeBytes,
      extraDeviceReserveBytes,
      deviceLimitBytes: deviceLimitBytes ?? null,
    },
  } as const;
}

function resolveHost(
  hostBytes: number,
  usableHostGiB: number | null,
  hostAvailableBytes: number | undefined,
  extraHostReserveBytes = 0,
) {
  if (!whole(extraHostReserveBytes)) return rejected('invalid-policy');

  // Calculator host size zero means unknown. A reported zero available is exact.
  let available = hostAvailableBytes;
  if (available === undefined) {
    if (!hostBytes || usableHostGiB === null) return rejected('missing-host');
    if (!Number.isFinite(usableHostGiB)) return rejected('invalid-host');
    available = Math.floor(usableHostGiB * GIB);
  }
  if (!whole(available) || (hostBytes > 0 && available > hostBytes))
    return rejected('invalid-host');

  return {
    status: 'resolved',
    usableHostBytes: Math.max(0, available - extraHostReserveBytes),
    evidence: {
      hostSource: hostAvailableBytes === undefined ? 'configured' : 'observed',
      hostAvailableBytes: available,
      extraHostReserveBytes,
    },
  } as const;
}

/** A missing or unusable reading must never silently become a nominal fit. */
export function resolvePreloadMemory(target: PreloadTarget, request: PreloadRequest) {
  if (!request?.reading) return rejected('missing-reading');
  const hostBytes = nominalHostBytes(target);
  const card = resolveDevice(target, request, request.nowMs, request.maxAgeMs, hostBytes);
  if (card.status !== 'resolved') return card;
  const host = resolveHost(
    hostBytes,
    target.usableHostGiB,
    request.reading.hostAvailableBytes,
    request.extraHostReserveBytes,
  );
  if (host.status !== 'resolved') return host;
  return {
    status: 'resolved',
    budget: card.budget,
    usableHostBytes: host.usableHostBytes,
    evidence: { ...card.evidence, ...host.evidence },
  } as const;
}

/** Resolve every slot before exposing any capacity. A fresh device sample can
 * still be too far from its peers to describe a single pre-load snapshot. */
export function resolvePreloadGroup(target: PreloadGroupTarget, request: PreloadGroupRequest) {
  if (
    !Array.isArray(target?.devices) ||
    target.devices.length < 2 ||
    target.devices.length > 15 ||
    !Array.isArray(request?.devices) ||
    request.devices.length !== target.devices.length
  )
    return rejected('device-count');
  const { nowMs, maxAgeMs, maxSkewMs, host: reading } = request;
  if (!whole(maxSkewMs)) return rejected('invalid-time');
  const hostBytes = nominalHostBytes(target);
  const keys = new Set<string>();
  const budgets: DeviceBudget[] = [];
  const devices = [];
  const times: number[] = [];
  for (let i = 0; i < target.devices.length; i++) {
    const slot = target.devices[i];
    const input: PreloadGroupRequest['devices'][number] = request.devices[i];
    if (!input?.reading) return rejected('missing-reading');
    if (typeof slot?.gpuId !== 'string' || !slot.gpuId.trim()) return rejected('device-mismatch');
    if (
      (input.reading as PreloadReading).hostAvailableBytes !== undefined ||
      'hostAvailableBytes' in input ||
      'host' in input ||
      'extraHostReserveBytes' in input
    )
      return rejected('invalid-host');
    const card = resolveDevice(slot, input, nowMs, maxAgeMs, hostBytes);
    if (card.status !== 'resolved') return card;
    const { deviceKey, capturedAtMs } = card.evidence;
    if (keys.has(deviceKey.trim())) return rejected('duplicate-device');
    keys.add(deviceKey.trim());
    times.push(capturedAtMs);
    budgets.push(card.budget);
    devices.push({ slotIndex: i, ...card.evidence });
  }
  if (reading !== undefined) {
    if (!reading || !whole(reading.availableBytes)) return rejected('invalid-host');
    const issue = timeIssue(reading.capturedAtMs, nowMs, maxAgeMs);
    if (issue) return issue;
    times.push(reading.capturedAtMs);
  }
  const skewMs = Math.max(...times) - Math.min(...times);
  if (skewMs > maxSkewMs) return rejected('skew-exceeded');
  const host = resolveHost(
    hostBytes,
    target.usableHostGiB,
    reading?.availableBytes,
    request.extraHostReserveBytes,
  );
  if (host.status !== 'resolved') return host;
  return {
    status: 'resolved',
    budgets,
    usableHostBytes: host.usableHostBytes,
    evidence: {
      devices,
      ...host.evidence,
      hostCapturedAtMs: reading?.capturedAtMs ?? null,
      skewMs,
      maxSkewMs,
    },
  } as const;
}
