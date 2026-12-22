// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import assert from 'node:assert/strict';
import test from 'node:test';
import { resolvePreloadGroup, type PreloadGroupRequest } from '../../inference/preloadMemory';
import { GIB } from '../../inference/residentMemory';

const card = { gpuId: 'rtx-4090-24', vramGiB: 24 };
const target = { devices: [card, card], hostGiB: 64, usableHostGiB: 62.5 };
function sample(deviceKey: string, freeBytes: number, capturedAtMs = 1000) {
  return {
    deviceKey,
    reading: {
      deviceKey,
      freeBytes,
      capturedAtMs,
      gpuId: card.gpuId,
      phase: 'before-load' as const,
      source: 'cudaMemGetInfo' as const,
      totalBytes: 24 * GIB - 1,
    },
  };
}
const a = sample('one', 2 * GIB + 5);
const b = sample('two', 8 * GIB, 1020);
const group: PreloadGroupRequest = {
  devices: [a, b],
  host: { capturedAtMs: 1010, availableBytes: 60 * GIB },
  extraHostReserveBytes: 100,
  nowMs: 1050,
  maxAgeMs: 50,
  maxSkewMs: 20,
};
function reject(patch: Partial<PreloadGroupRequest>, reason: string) {
  assert.deepEqual(resolvePreloadGroup(target, { ...group, ...patch }), {
    status: 'unavailable',
    reason,
  });
}

test('identical boards keep their own free bytes and policy while host RAM is charged once', () => {
  const samples = [
    { ...a, extraDeviceReserveBytes: 6 },
    { ...b, deviceLimitBytes: 3 * GIB },
  ];
  const result = resolvePreloadGroup(target, { ...group, devices: samples });
  assert.equal(result.status, 'resolved');
  assert.equal(result.usableHostBytes, 60 * GIB - 100);
  assert.equal(result.evidence.hostSource, 'observed');
  assert.equal(result.evidence.hostCapturedAtMs, 1010);
  assert.equal(result.evidence.skewMs, 20);
  assert.deepEqual(
    result.budgets.map((d) => d.usableBytes),
    [2 * GIB - 1, 3 * GIB],
  );
  assert.deepEqual(
    result.evidence.devices.map((d) => [d.slotIndex, d.deviceKey, d.freeBytes, d.ageMs]),
    [
      [0, 'one', 2 * GIB + 5, 50],
      [1, 'two', 8 * GIB, 30],
    ],
  );
  const reverse = resolvePreloadGroup(target, { ...group, devices: samples.toReversed() });
  assert.equal(reverse.status, 'resolved');
  assert.deepEqual(reverse.budgets, result.budgets.toReversed());
  assert.equal(reverse.usableHostBytes, result.usableHostBytes);
});

test('unmatched, incomplete or duplicate readings return no partial capacity', () => {
  reject({ devices: [a] }, 'device-count');
  reject({ devices: [a, b, sample('three', 1)] }, 'device-count');
  reject({ devices: [a, a] }, 'duplicate-device');
  reject({ devices: [a, sample(' one ', 1)] }, 'duplicate-device');
  reject({ devices: [a, sample(' ', 1)] }, 'device-mismatch');
  reject({ devices: [a, { ...b, reading: a.reading }] }, 'device-mismatch');
  reject(
    { devices: [a, { ...b, reading: { ...b.reading, gpuId: 'rtx-3060-12' } }] },
    'device-mismatch',
  );
  reject({ devices: [a, ...Array(1)] }, 'missing-reading');
  reject({ devices: [a, sample('two', 24 * GIB)] }, 'invalid-capacity');
  reject({ devices: [a, { ...b, deviceLimitBytes: -1 }] }, 'invalid-policy');
  const stalePhase = { ...b, reading: { ...b.reading, phase: 'decode' } };
  reject({ devices: [a, stalePhase as typeof b] }, 'invalid-source');
  const nested = { ...b, reading: { ...b.reading, hostAvailableBytes: 60 * GIB } };
  reject({ devices: [a, nested] }, 'invalid-host');
  const conflicting = { ...b, extraHostReserveBytes: 1 };
  reject({ devices: [a, conflicting] }, 'invalid-host');
});

test('freshness is inclusive and the shared sample window includes the host', () => {
  reject({ maxSkewMs: 19 }, 'skew-exceeded');
  reject({ host: { availableBytes: 0, capturedAtMs: 1021 } }, 'skew-exceeded');
  reject({ host: { availableBytes: 0, capturedAtMs: 1051 } }, 'invalid-time');
  reject({ host: { availableBytes: 0, capturedAtMs: 999 } }, 'stale-reading');
  reject({ maxAgeMs: 49 }, 'stale-reading');
  reject({ devices: [a, sample('two', 0, 1051)] }, 'invalid-time');
  for (const invalid of [-1, 0.1, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1]) {
    reject({ maxSkewMs: invalid }, 'invalid-time');
    reject({ maxAgeMs: invalid }, 'invalid-time');
    reject({ host: { capturedAtMs: 1010, availableBytes: invalid } }, 'invalid-host');
  }
});

test('host absence and zero free readings stay distinct, even with fifteen cards', () => {
  const configured = resolvePreloadGroup(target, { ...group, host: undefined });
  assert.equal(configured.status, 'resolved');
  assert.equal(configured.usableHostBytes, 62.5 * GIB - 100);
  assert.equal(configured.evidence.hostSource, 'configured');
  assert.equal(configured.evidence.hostCapturedAtMs, null);
  const unknown = { ...target, hostGiB: 0, usableHostGiB: null };
  assert.deepEqual(resolvePreloadGroup(unknown, { ...group, host: undefined }), {
    status: 'unavailable',
    reason: 'missing-host',
  });
  reject({ host: { capturedAtMs: 1010, availableBytes: 64 * GIB + 1 } }, 'invalid-host');
  for (const count of [1, 15, 16]) {
    const result = resolvePreloadGroup(
      { ...unknown, devices: Array(count).fill(card) },
      {
        ...group,
        devices: Array.from({ length: count }, (_, i) => sample(String(i), i)),
        host: { capturedAtMs: 1000, availableBytes: 0 },
        maxSkewMs: 0,
      },
    );
    if (count === 15) {
      assert.equal(result.status, 'resolved');
      assert.equal(result.usableHostBytes, 0);
      assert.deepEqual(
        result.budgets.map((d) => d.usableBytes),
        Array.from({ length: count }, (_, i) => i),
      );
    } else assert.deepEqual(result, { status: 'unavailable', reason: 'device-count' });
  }
});
