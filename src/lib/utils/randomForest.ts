// Pure deterministic Random Forest helpers (seeded PRNG + bootstrapped CART trees)
// for Random Forests (/learn/random-forests).

export interface CustomerRow {
  readonly id: string;
  readonly tenure: number; // 0..100 (months scaled)
  readonly tickets: number; // 0..100 (support friction score)
  readonly retained: boolean;
}

// 28 training customers along a diagonal/curved retention boundary + 2 realistic noisy outliers
export const RF_TRAIN: readonly CustomerRow[] = [
  // Retained (higher tenure, lower friction)
  { id: 'c1', tenure: 74, tickets: 18, retained: true },
  { id: 'c2', tenure: 86, tickets: 24, retained: true },
  { id: 'c3', tenure: 64, tickets: 20, retained: true },
  { id: 'c4', tenure: 52, tickets: 14, retained: true },
  { id: 'c5', tenure: 80, tickets: 38, retained: true },
  { id: 'c6', tenure: 92, tickets: 46, retained: true },
  { id: 'c7', tenure: 68, tickets: 36, retained: true },
  { id: 'c8', tenure: 58, tickets: 32, retained: true },
  { id: 'c9', tenure: 46, tickets: 26, retained: true },
  { id: 'c10', tenure: 38, tickets: 16, retained: true },
  { id: 'c11', tenure: 88, tickets: 58, retained: true },
  { id: 'c12', tenure: 76, tickets: 52, retained: true },
  { id: 'c13', tenure: 42, tickets: 34, retained: true },
  { id: 'c14', tenure: 24, tickets: 72, retained: true }, // noisy outlier in churn zone
  // Churned (shorter tenure, higher friction)
  { id: 'k1', tenure: 14, tickets: 84, retained: false },
  { id: 'k2', tenure: 26, tickets: 88, retained: false },
  { id: 'k3', tenure: 18, tickets: 62, retained: false },
  { id: 'k4', tenure: 30, tickets: 66, retained: false },
  { id: 'k5', tenure: 42, tickets: 78, retained: false },
  { id: 'k6', tenure: 56, tickets: 84, retained: false },
  { id: 'k7', tenure: 36, tickets: 54, retained: false },
  { id: 'k8', tenure: 22, tickets: 46, retained: false },
  { id: 'k9', tenure: 12, tickets: 38, retained: false },
  { id: 'k10', tenure: 48, tickets: 64, retained: false },
  { id: 'k11', tenure: 62, tickets: 72, retained: false },
  { id: 'k12', tenure: 72, tickets: 86, retained: false },
  { id: 'k13', tenure: 32, tickets: 42, retained: false },
  { id: 'k14', tenure: 72, tickets: 26, retained: false }, // noisy outlier in retained zone
];

export const RF_TEST: readonly CustomerRow[] = [
  { id: 'vt1', tenure: 73, tickets: 25, retained: true }, // right next to noisy k14 (72, 26)
  { id: 'vt2', tenure: 71, tickets: 27, retained: true }, // right next to noisy k14 (72, 26)
  { id: 'vt3', tenure: 60, tickets: 24, retained: true },
  { id: 'vt4', tenure: 50, tickets: 22, retained: true },
  { id: 'vt5', tenure: 78, tickets: 46, retained: true },
  { id: 'vt6', tenure: 44, tickets: 30, retained: true },
  { id: 'vt7', tenure: 23, tickets: 73, retained: false }, // right next to noisy c14 (24, 72)
  { id: 'vt8', tenure: 25, tickets: 71, retained: false }, // right next to noisy c14 (24, 72)
  { id: 'vt9', tenure: 18, tickets: 50, retained: false },
  { id: 'vt10', tenure: 46, tickets: 70, retained: false },
  { id: 'vt11', tenure: 60, tickets: 78, retained: false },
  { id: 'vt12', tenure: 28, tickets: 48, retained: false },
];

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface RfNode {
  readonly isLeaf: boolean;
  readonly pred: boolean;
  readonly feature?: 'tenure' | 'tickets';
  readonly threshold?: number;
  readonly left?: RfNode;
  readonly right?: RfNode;
}

function giniRows(rows: readonly CustomerRow[]): number {
  if (rows.length === 0) return 0;
  const p = rows.filter((r) => r.retained).length / rows.length;
  return 2 * p * (1 - p);
}

function fitRfTree(
  rows: readonly CustomerRow[],
  rng: () => number,
  maxDepth: number,
  minLeaf = 1,
  depth = 0,
): RfNode {
  const pos = rows.filter((r) => r.retained).length;
  const pred = pos >= rows.length - pos;
  const g = giniRows(rows);
  if (depth >= maxDepth || g === 0 || rows.length <= minLeaf * 2) {
    return { isLeaf: true, pred };
  }

  // Random feature subsampling at each node for genuine tree diversity
  const allFeats: readonly ('tenure' | 'tickets')[] = ['tenure', 'tickets'];
  const feats = rng() < 0.7 ? [allFeats[rng() < 0.5 ? 0 : 1]] : allFeats;

  let bestFeat: 'tenure' | 'tickets' | null = null;
  let bestTh = 50;
  let bestGain = 0;

  for (const feat of feats) {
    const vals = [...new Set(rows.map((r) => r[feat]))].sort((a, b) => a - b);
    for (let i = 0; i < vals.length - 1; i++) {
      const th = (vals[i] + vals[i + 1]) / 2;
      const left = rows.filter((r) => r[feat] < th);
      const right = rows.filter((r) => r[feat] >= th);
      if (left.length < minLeaf || right.length < minLeaf) continue;
      const gain = g - (left.length / rows.length) * giniRows(left) - (right.length / rows.length) * giniRows(right);
      if (gain > bestGain + 1e-6) {
        bestGain = gain;
        bestFeat = feat;
        bestTh = th;
      }
    }
  }

  if (!bestFeat) {
    return { isLeaf: true, pred };
  }

  const left = rows.filter((r) => r[bestFeat!] < bestTh);
  const right = rows.filter((r) => r[bestFeat!] >= bestTh);
  return {
    isLeaf: false,
    pred,
    feature: bestFeat,
    threshold: bestTh,
    left: fitRfTree(left, rng, maxDepth, minLeaf, depth + 1),
    right: fitRfTree(right, rng, maxDepth, minLeaf, depth + 1),
  };
}

function predictRfNode(node: RfNode, tenure: number, tickets: number): boolean {
  if (node.isLeaf || !node.feature || node.threshold === undefined) return node.pred;
  const v = node.feature === 'tenure' ? tenure : tickets;
  return v < node.threshold ? predictRfNode(node.left!, tenure, tickets) : predictRfNode(node.right!, tenure, tickets);
}

// Prebuild deterministic 100-tree forest once (pure & identical on SSR and Client)
const FOREST_100: readonly RfNode[] = (() => {
  const trees: RfNode[] = [];
  for (let t = 0; t < 100; t++) {
    const rng = mulberry32(104729 + t * 7919);
    if (t === 0) {
      // Tree 0 is an unconstrained single tree (minLeaf=1) on full training data
      const deterministicRng = () => 0.99;
      trees.push(fitRfTree(RF_TRAIN, deterministicRng, 8, 1));
    } else {
      const bag: CustomerRow[] = [];
      for (let i = 0; i < RF_TRAIN.length; i++) {
        bag.push(RF_TRAIN[Math.floor(rng() * RF_TRAIN.length)]);
      }
      trees.push(fitRfTree(bag, rng, 4, 2));
    }
  }
  return trees;
})();

/** Votes in a fixed tree order, so a position always refers to the same tree. */
export function forestVotes(tenure: number, tickets: number): boolean[] {
  return FOREST_100.map((tree) => predictRfNode(tree, tenure, tickets));
}

export function predictForestProb(nTrees: number, tenure: number, tickets: number): number {
  let votes = 0;
  for (let i = 0; i < nTrees; i++) {
    if (predictRfNode(FOREST_100[i], tenure, tickets)) votes++;
  }
  return Number((votes / nTrees).toFixed(2));
}

export function drawBootstrapBag(n: number, seed: number): { counts: number[]; oobIndices: number[] } {
  const rng = mulberry32(seed * 9973 + 42);
  const counts = Array.from({ length: n }, () => 0);
  for (let i = 0; i < n; i++) {
    const pick = Math.floor(rng() * n);
    counts[pick]++;
  }
  const oobIndices = counts.map((c, i) => (c === 0 ? i : -1)).filter((i) => i >= 0);
  return { counts, oobIndices };
}
