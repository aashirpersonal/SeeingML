// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.

/** Integer --tensor-split units include the projection on the final card.
 * Zero units can disable a device or select runtime auto-splitting. */
export function decodeLlamaUnits(units: readonly number[], layers: number, cards: number) {
  if (!Array.isArray(units)) return null;
  if (!layers) return units.length === 0 ? Array<number>(cards).fill(0) : null;
  if (units.length !== cards) return null;
  const counts = Array.from(units);
  if (counts.some((n) => !Number.isSafeInteger(n) || n < 1 || n > layers + 1)) return null;
  if (counts.reduce((a, b) => a + b, 0) !== layers + 1) return null;
  counts[cards - 1]--;
  return counts;
}

/** Reachable contiguous cuts for a fixed host prefix, in execution order.
 * A cut after b means all blocks before b have already been assigned.
 * For interior cards (three or more GPUs), fixing b and advancing a can
 * only remove weights, padding and cache from [a,b). The left cumulative
 * workspace boundary increases and the graph floor cannot grow. These
 * layouts have no exact CUDA graph reservation. Thus the latest reachable
 * a suffices. The two-card case and the output owner test every final cut. */
export function findLlamaPartition(
  layers: number,
  host: number,
  count: number,
  fits: (slot: number, first: number, end: number) => boolean,
) {
  const links: Int32Array[] = [];
  for (let i = 0; i < count - 1; i++) {
    const row = new Int32Array(layers + 1).fill(-1);
    let first = -1;
    let any = false;
    // One block for each remaining nonfinal card. The head can stand alone.
    const last = layers - (count - i - 2);
    for (let end = host + i + 1; end <= last; end++) {
      if (i === 0 ? end - 1 === host : links[i - 1][end - 1] >= 0) first = end - 1;
      if (first >= 0 && fits(i, first, end)) {
        row[end] = first;
        any = true;
      }
    }
    if (!any) return null;
    links.push(row);
  }
  for (let cut = layers; cut >= host + count - 1; cut--) {
    if (links[count - 2][cut] < 0 || !fits(count - 1, cut, layers)) continue;
    const counts = [layers - cut];
    let end = cut;
    for (let i = links.length - 1; i >= 0; i--) {
      const first = links[i][end];
      counts.unshift(end - first);
      end = first;
    }
    return counts;
  }
  return null;
}
