// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

interface Region {
  offset: number;
  bytes: number;
}

/** GGML 7b923e60, ggml-alloc.c:200–355. One fresh chunk, no backend
 * size limit. Allocation handles represent owned storage, views and
 * in-place operations carry the original handle until its last use. */
export function ggmlArena(alignment: 32 | 128) {
  if (alignment !== 32 && alignment !== 128) throw new RangeError('Unsupported GGML alignment');
  const free: Region[] = [{ offset: 0, bytes: Infinity }];
  const live = new Set<Readonly<Region>>();
  let peak = 0;

  function allocate(request: number) {
    const bytes = alignment * Math.ceil(request / alignment);
    if (!Number.isSafeInteger(request) || request < 0)
      throw new RangeError('Invalid GGML allocation');
    // Use the last entry only as fallback. A released zero-byte point
    // can follow the unbounded gap. Later equal fits win within the prefix.
    let best = -1;
    for (let i = 0; i < free.length - 1; i++) {
      if (free[i].bytes >= bytes && (best < 0 || free[i].bytes <= free[best].bytes)) best = i;
    }
    if (best < 0) best = free.length - 1;
    const gap = free[best];
    const end = gap.offset + bytes;
    if (!Number.isSafeInteger(end)) throw new RangeError('GGML arena exceeds exact byte range');
    const block = Object.freeze({ offset: gap.offset, bytes });
    gap.offset = end;
    gap.bytes -= bytes;
    if (!gap.bytes) free.splice(best, 1);
    peak = Math.max(peak, end);
    live.add(block);
    return block;
  }

  function release(block: Readonly<Region>) {
    if (!live.has(block)) throw new RangeError('Unowned GGML allocation');
    const { offset, bytes } = block;
    // A zero-byte allocation may share its offset with a later tensor.
    // Preserve even empty holes until they are reused or merged.
    const end = offset + bytes;
    for (let i = 0; i < free.length; i++) {
      const gap = free[i];
      if (gap.offset + gap.bytes === offset) {
        gap.bytes += bytes;
        const next = free[i + 1];
        if (next && end === next.offset) {
          gap.bytes += next.bytes;
          free.splice(i + 1, 1);
        }
      } else if (end === gap.offset) {
        gap.offset = offset;
        gap.bytes += bytes;
        const prior = free[i - 1];
        if (prior && prior.offset + prior.bytes === offset) {
          prior.bytes += gap.bytes;
          free.splice(i, 1);
        }
      } else continue;
      live.delete(block);
      return;
    }
    if (free.length >= 256) throw new RangeError('GGML free block limit');
    const i = free.findIndex((gap) => gap.offset >= offset);
    free.splice(i < 0 ? free.length : i, 0, { offset, bytes });
    live.delete(block);
  }

  return {
    allocate,
    release,
    get peakBytes() {
      return peak;
    },
  };
}
