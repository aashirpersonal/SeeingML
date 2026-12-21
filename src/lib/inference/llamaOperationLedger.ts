// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

type Component =
  | 'weights'
  | 'staging'
  | 'output-ids'
  | 'logits'
  | 'kv'
  | 'graph'
  | 'vocabulary'
  | 'worker'
  | 'pool';

interface Failure {
  readonly side: 'host' | 'device';
  readonly component: Component;
  /** Null for aggregate load and context checks before the first graph. */
  readonly stage: number | null;
  /** Null for virtual address failures. */
  readonly missingBytes: number | null;
}

/** Independent limits for modeled allocated buffers. Free before growing
 * private graph chunks or a CPU work buffer. Only pool requests can flush
 * the legacy cache. Peaks describe successful simultaneous charges. */
export function operationLedger(
  hostLimit = Number.MAX_SAFE_INTEGER,
  deviceLimit = Number.MAX_SAFE_INTEGER,
) {
  if (![hostLimit, deviceLimit].every((n) => Number.isSafeInteger(n) && n >= 0))
    throw new RangeError('Invalid operation memory budget');
  let failure: Failure | null = null;
  const state = {
    hostBytes: 0,
    deviceBytes: 0,
    hostPeakBytes: 0,
    devicePeakBytes: 0,
    hostGraphBytes: 0,
    deviceGraphBytes: 0,
    workerBytes: 0,
    poolBytes: 0,
  };

  function charge(
    side: Failure['side'],
    component: Component,
    bytes: number,
    stage: number | null = null,
  ) {
    const device = side === 'device';
    const key = device ? 'deviceBytes' : 'hostBytes';
    const total = state[key] + bytes;
    if (!Number.isSafeInteger(total) || total < 0) throw new RangeError('Invalid resident size');
    const limit = device ? deviceLimit : hostLimit;
    if (total > limit) {
      failure = { side, component, stage, missingBytes: total - limit };
      return false;
    }
    state[key] = total;
    const peak = device ? 'devicePeakBytes' : 'hostPeakBytes';
    state[peak] = Math.max(state[peak], total);
    return true;
  }

  function replace(
    key: 'hostGraphBytes' | 'deviceGraphBytes' | 'workerBytes',
    bytes: number,
    stage: number,
  ) {
    const side = key === 'deviceGraphBytes' ? 'device' : 'host';
    const component = key === 'workerBytes' ? 'worker' : 'graph';
    charge(side, component, -state[key], stage);
    state[key] = 0;
    if (!charge(side, component, bytes, stage)) return false;
    state[key] = bytes;
    return true;
  }

  return {
    charge,
    replace,
    poolCapacity: () => deviceLimit - (state.deviceBytes - state.poolBytes),
    observePool(bytes: number) {
      if (!charge('device', 'pool', bytes - state.poolBytes))
        throw new RangeError('Pool exceeds budget');
      state.poolBytes = bytes;
    },
    poolFailure(stage: number, missingBytes: number | null) {
      failure = { side: 'device', component: 'pool', stage, missingBytes };
    },
    snapshot: () => ({ ...state }),
    failure: () => failure,
  };
}
