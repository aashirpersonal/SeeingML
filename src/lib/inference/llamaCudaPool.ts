// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

// ggml-org/llama.cpp 7b923e60, ggml-cuda.cu:553–889 and common-context.cuh:185–300.
// A replay covers one physical GPU. Owner identifies a (backend context,
// logical device) pair on it. Each owner has up to eight independent streams.
export type CudaPoolPolicy =
  | { readonly mode: 'legacy' | 'debug' }
  | {
      readonly mode: 'vmm';
      readonly granularityBytes: number;
      readonly virtualLimitBytes?: number;
    };

export interface CudaStream {
  readonly owner?: number;
  readonly stream: number;
}
export type CudaPoolEvent = CudaStream &
  (
    | { readonly op: 'alloc'; readonly id: string; readonly bytes: number }
    | { readonly op: 'free'; readonly id: string }
    // A cuBLAS handle can lazily acquire a direct allocation outside the pool.
    | { readonly op: 'cublas'; readonly workspaceBytes: number }
  );

interface Pool {
  readonly live: Map<string, number>;
  readonly cached: number[];
  readonly stack: string[];
  liveBytes: number;
  retainedBytes: number;
  addressBytes: number;
  handleBytes?: number;
}

export interface CudaPoolStep {
  readonly index: number;
  readonly actualBytes: number;
  readonly liveBytes: number;
  readonly retainedBytes: number;
  readonly cachedBlocks: number;
  readonly addressBytes: number;
  readonly deviceBytes: number;
  readonly devicePeakBytes: number;
  readonly flushed: boolean;
  readonly invalidated: boolean;
}

const addressLimit = 2 ** 35;
const maxCached = 256;

function checked(n: number) {
  if (!Number.isSafeInteger(n) || n < 0) throw new RangeError('Invalid CUDA byte count or index');
  return n;
}
function align(n: number, unit: number) {
  return checked(Math.ceil(n / unit) * unit);
}

// The legacy allocator tests the original request, before adding slack.
// A larger cached block remains live at its original allocation size.
function takeCached(pool: Pool, request: number) {
  let best = -1;
  let gap = 2 ** 36;
  for (let i = 0; i < pool.cached.length; i++) {
    const diff = pool.cached[i] - request;
    if (diff >= 0 && diff < gap) {
      best = i;
      gap = diff;
      if (!gap) break;
    }
  }
  return best < 0 ? undefined : pool.cached.splice(best, 1)[0];
}

type Failure = 'oom' | 'virtual-oom' | 'virtual-cap' | 'order';

/** Replay in launch order, from cold pools. Capacity is already net of
 * weights, KV, graph and other fixed residency. Only mapped/allocated
 * bytes count against capacity. A dynamic limit is sampled once per event
 * after a caller has checked changes in external allocations against
 * current pool residency. An omitted capacity models no pressure. */
export function replayCudaPool(
  policy: CudaPoolPolicy,
  events: Iterable<CudaPoolEvent>,
  capacityBytes: number | (() => number) = Number.MAX_SAFE_INTEGER,
  observe?: (step: CudaPoolStep) => void,
) {
  if (typeof capacityBytes !== 'function') checked(capacityBytes);
  if (policy.mode === 'vmm') {
    if (!checked(policy.granularityBytes)) throw new RangeError('Missing VMM granularity');
    if (policy.virtualLimitBytes !== undefined) checked(policy.virtualLimitBytes);
  } else if (policy.mode !== 'legacy' && policy.mode !== 'debug') {
    throw new RangeError('Unsupported CUDA allocator');
  }
  const pools = new Map<string, Pool>();
  let poolBytes = 0,
    directBytes = 0,
    peakBytes = 0,
    addressBytes = 0;
  let flushes = 0,
    invalidations = 0,
    openAllocations = 0;
  const summary = () => ({
    poolBytes,
    directBytes,
    retainedBytes: poolBytes + directBytes,
    peakBytes,
    addressBytes,
    flushes,
    invalidations,
    openAllocations,
  });
  // A graph replay can suppress later requests. Consume lazily so a
  // cache flush is observable before the next graph is selected.
  let nextIndex = 0;
  for (const event of events) {
    const index = nextIndex++;
    if (checked(event.stream) >= 8) throw new RangeError('Invalid CUDA stream');
    const owner = checked(event.owner ?? 0);
    const key = owner + '/' + event.stream;
    let pool = pools.get(key);
    if (!pool) {
      pool = {
        live: new Map(),
        cached: [],
        stack: [],
        liveBytes: 0,
        retainedBytes: 0,
        addressBytes: 0,
      };
      pools.set(key, pool);
    }
    let actualBytes = 0,
      flushed = false,
      invalidated = false;
    const limit = typeof capacityBytes === 'function' ? checked(capacityBytes()) : capacityBytes;
    if (limit < poolBytes + directBytes)
      throw new RangeError('CUDA budget below current residency');
    const available = () => limit - poolBytes - directBytes;
    const fail = (status: Failure, missingBytes: number | null = null) => ({
      ...summary(),
      status,
      index,
      missingBytes,
    });
    if (event.op === 'cublas') {
      const size = checked(event.workspaceBytes);
      if (pool.handleBytes === undefined) {
        if (size > available()) return fail('oom', size - available());
        directBytes += size;
        pool.handleBytes = size;
        actualBytes = size;
      } else if (size !== pool.handleBytes) {
        throw new RangeError('Inconsistent cuBLAS workspace on one handle');
      }
    } else if (event.op === 'free') {
      const bytes = pool.live.get(event.id);
      if (bytes === undefined) throw new RangeError('Unmatched CUDA release');
      if (policy.mode === 'vmm' && pool.stack.pop() !== event.id) return fail('order');
      actualBytes = bytes;
      pool.live.delete(event.id);
      pool.liveBytes -= bytes;
      openAllocations--;
      if (policy.mode === 'legacy' && pool.cached.length < maxCached) {
        pool.cached.push(bytes);
      } else if (policy.mode !== 'vmm') {
        pool.retainedBytes -= bytes;
        poolBytes -= bytes;
        if (policy.mode === 'legacy') {
          invalidated = true;
          invalidations++;
        }
      }
    } else if (event.op === 'alloc') {
      const size = checked(event.bytes);
      if (!size || !event.id || pool.live.has(event.id))
        throw new RangeError('Invalid CUDA request');
      let growth = 0;
      if (policy.mode === 'vmm') {
        actualBytes = align(size, 128);
        const shortage = actualBytes - (pool.retainedBytes - pool.liveBytes);
        if (shortage > 0) {
          growth = align(shortage, policy.granularityBytes);
          if (!pool.addressBytes) {
            let span = addressLimit;
            const limit = policy.virtualLimitBytes ?? span;
            while (span > limit && span / 2 >= growth) span /= 2;
            if (span > limit) return fail('virtual-oom');
            pool.addressBytes = span;
            addressBytes = checked(addressBytes + span);
          }
          if (pool.retainedBytes + growth > pool.addressBytes) return fail('virtual-cap');
        }
      } else if (policy.mode === 'legacy') {
        const hit = takeCached(pool, size);
        if (hit !== undefined) actualBytes = hit;
        else {
          actualBytes = growth = align(Math.floor(1.05 * size), 256);
          if (growth > available()) {
            // Exactly one retry after synchronizing and flushing this pool.
            // Other streams and all in-use allocations stay resident.
            poolBytes -= pool.retainedBytes - pool.liveBytes;
            pool.retainedBytes = pool.liveBytes;
            pool.cached.length = 0;
            invalidated = flushed = true;
            flushes++;
            invalidations++;
          }
        }
      } else actualBytes = growth = size;
      if (growth > available()) return fail('oom', growth - available());
      poolBytes += growth;
      pool.retainedBytes += growth;
      if (policy.mode === 'vmm') pool.stack.push(event.id);
      pool.live.set(event.id, actualBytes);
      pool.liveBytes += actualBytes;
      openAllocations++;
    } else throw new RangeError('Unknown CUDA pool event');
    peakBytes = Math.max(peakBytes, poolBytes + directBytes);
    observe?.({
      index,
      actualBytes,
      liveBytes: pool.liveBytes,
      retainedBytes: pool.retainedBytes,
      cachedBlocks: pool.cached.length,
      addressBytes: pool.addressBytes,
      deviceBytes: poolBytes + directBytes,
      devicePeakBytes: peakBytes,
      flushed,
      invalidated,
    });
  }
  return { ...summary(), status: 'ok' as const, index: null, missingBytes: null };
}
