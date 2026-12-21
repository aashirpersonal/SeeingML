// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

import { ggmlArena } from './ggmlArena';

// Ordered projection of ggml-alloc.c:684–883 (7b923e60). Each value
// represents one storage owner. The graph builder supplies the extra
// uses for views, dependencies and optimization windows. A destination
// is allocated before any of that operation's inputs are released.
export interface ArenaValue {
  readonly device: boolean;
  readonly bytes: number;
  readonly output?: boolean;
}

export interface ArenaStep<T extends ArenaValue> {
  readonly result?: T;
  readonly reads: readonly T[];
  /** Same-layout input eligible for in-place execution. */
  readonly reuse?: T;
}

export interface ArenaEvent<T extends ArenaValue> {
  readonly kind: 'alloc' | 'free' | 'alias';
  readonly value: T;
  readonly from?: T;
  readonly offset: number;
  readonly bytes: number;
}

export function ggmlLifetimes<T extends ArenaValue>(
  steps: readonly ArenaStep<T>[],
  observer?: (event: ArenaEvent<T>) => void,
) {
  const device = ggmlArena(128),
    host = ggmlArena(32);
  const uses = new Map<T, number>();
  const live = new Map<T, ReturnType<typeof device.allocate>>();
  for (const { reads } of steps) for (const t of reads) uses.set(t, (uses.get(t) ?? 0) + 1);
  for (const { reads, result, reuse } of steps) {
    for (const input of reads) if (!live.has(input)) throw new RangeError('Missing live tensor');
    if (result && live.has(result)) throw new RangeError('Duplicate live tensor');
    if (result) {
      const arena = result.device ? device : host;
      if (
        reuse &&
        !reuse.output &&
        uses.get(reuse) === 1 &&
        reads.includes(reuse) &&
        reuse.device === result.device &&
        reuse.bytes === result.bytes
      ) {
        const region = live.get(reuse);
        if (!region) throw new RangeError('Invalid in-place source');
        live.delete(reuse);
        live.set(result, region);
        observer?.({ kind: 'alias', value: { ...result }, from: { ...reuse }, ...region });
      } else {
        const region = arena.allocate(result.bytes);
        live.set(result, region);
        observer?.({ kind: 'alloc', value: { ...result }, ...region });
      }
    }
    for (const t of reads) {
      const count = uses.get(t)! - 1;
      uses.set(t, count);
      if (count || t.output) continue;
      const region = live.get(t);
      if (!region) {
        if (t === reuse && result) continue;
        throw new RangeError('Missing live tensor');
      }
      (t.device ? device : host).release(region);
      observer?.({ kind: 'free', value: { ...t }, ...region });
      live.delete(t);
    }
  }
  return { device: device.peakBytes, host: host.peakBytes, live };
}
