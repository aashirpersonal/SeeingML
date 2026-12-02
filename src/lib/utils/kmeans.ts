// Pure deterministic Lloyd's algorithm, WCSS Inertia, and Silhouette helpers
// for K-Means Clustering (/learn/k-means-clustering).

export interface CityPin {
  readonly id: string;
  readonly x: number; // 0..100
  readonly y: number; // 0..100
}

export interface Centroid {
  readonly x: number;
  readonly y: number;
}

export const CLUSTER_COLORS = ['#4aaa80', '#d4904a', '#4aadbd', '#9b7be6', '#c45c5c', '#c9a227', '#5e8fd4', '#d46ea2'] as const;

// 32 unlabeled delivery addresses clustered naturally into 4 city neighborhoods
export const CITY_PINS: readonly CityPin[] = [
  // NW neighborhood (~22, 78)
  { id: 'nw1', x: 14, y: 84 },
  { id: 'nw2', x: 20, y: 88 },
  { id: 'nw3', x: 27, y: 82 },
  { id: 'nw4', x: 16, y: 74 },
  { id: 'nw5', x: 23, y: 76 },
  { id: 'nw6', x: 30, y: 72 },
  { id: 'nw7', x: 18, y: 67 },
  { id: 'nw8', x: 25, y: 89 },
  // NE neighborhood (~78, 76)
  { id: 'ne1', x: 70, y: 82 },
  { id: 'ne2', x: 76, y: 86 },
  { id: 'ne3', x: 84, y: 80 },
  { id: 'ne4', x: 73, y: 72 },
  { id: 'ne5', x: 80, y: 74 },
  { id: 'ne6', x: 88, y: 70 },
  { id: 'ne7', x: 75, y: 66 },
  { id: 'ne8', x: 82, y: 88 },
  // SW neighborhood (~24, 24)
  { id: 'sw1', x: 15, y: 30 },
  { id: 'sw2', x: 22, y: 34 },
  { id: 'sw3', x: 29, y: 27 },
  { id: 'sw4', x: 18, y: 21 },
  { id: 'sw5', x: 25, y: 22 },
  { id: 'sw6', x: 32, y: 18 },
  { id: 'sw7', x: 20, y: 14 },
  { id: 'sw8', x: 14, y: 24 },
  // SE neighborhood (~76, 24)
  { id: 'se1', x: 68, y: 30 },
  { id: 'se2', x: 75, y: 33 },
  { id: 'se3', x: 83, y: 28 },
  { id: 'se4', x: 72, y: 21 },
  { id: 'se5', x: 79, y: 22 },
  { id: 'se6', x: 87, y: 18 },
  { id: 'se7', x: 74, y: 13 },
  { id: 'se8', x: 82, y: 15 },
];

export function sqDist(a: { x: number; y: number }, b: { x: number; y: number }): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

export function assignPoints(points: readonly CityPin[], centroids: readonly Centroid[]): number[] {
  return points.map((p) => {
    let bestIdx = 0;
    let bestD = Infinity;
    for (let i = 0; i < centroids.length; i++) {
      const d = sqDist(p, centroids[i]);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }
    return bestIdx;
  });
}

export function recomputeCentroids(
  points: readonly CityPin[],
  assignments: readonly number[],
  prev: readonly Centroid[],
): Centroid[] {
  return prev.map((oldC, k) => {
    let sx = 0;
    let sy = 0;
    let count = 0;
    for (let i = 0; i < points.length; i++) {
      if (assignments[i] === k) {
        sx += points[i].x;
        sy += points[i].y;
        count++;
      }
    }
    if (count === 0) return oldC;
    return {
      x: Number((sx / count).toFixed(1)),
      y: Number((sy / count).toFixed(1)),
    };
  });
}

export function computeWcss(
  points: readonly CityPin[],
  assignments: readonly number[],
  centroids: readonly Centroid[],
): number {
  let sum = 0;
  for (let i = 0; i < points.length; i++) {
    sum += sqDist(points[i], centroids[assignments[i]]);
  }
  return Math.round(sum);
}

export function computeSilhouette(
  points: readonly CityPin[],
  assignments: readonly number[],
  k: number,
): number {
  if (k <= 1 || k >= points.length) return 0;
  let total = 0;
  for (let i = 0; i < points.length; i++) {
    const ci = assignments[i];
    let sameSum = 0;
    let sameCnt = 0;
    const otherSums = Array.from({ length: k }, () => 0);
    const otherCnts = Array.from({ length: k }, () => 0);

    for (let j = 0; j < points.length; j++) {
      if (i === j) continue;
      const d = Math.sqrt(sqDist(points[i], points[j]));
      if (assignments[j] === ci) {
        sameSum += d;
        sameCnt++;
      } else {
        otherSums[assignments[j]] += d;
        otherCnts[assignments[j]]++;
      }
    }
    const a = sameCnt > 0 ? sameSum / sameCnt : 0;
    let b = Infinity;
    for (let c = 0; c < k; c++) {
      if (c === ci || otherCnts[c] === 0) continue;
      const avg = otherSums[c] / otherCnts[c];
      if (avg < b) b = avg;
    }
    if (!Number.isFinite(b) || Math.max(a, b) === 0) continue;
    total += (b - a) / Math.max(a, b);
  }
  return Number((total / points.length).toFixed(3));
}

export interface LloydFrame {
  readonly title: string;
  readonly phase: 'init' | 'assign' | 'update' | 'converged';
  readonly centroids: readonly Centroid[];
  readonly prevCentroids?: readonly Centroid[];
  readonly assignments: readonly number[] | null;
  readonly switchedIndices?: readonly number[];
  readonly wcss: number | null;
  readonly note: string;
}

export function buildLloydFrames(
  points: readonly CityPin[],
  startCentroids: readonly Centroid[],
): LloydFrame[] {
  const frames: LloydFrame[] = [
    {
      title: 'Step 0: Drop Starting Hubs',
      phase: 'init',
      centroids: startCentroids,
      assignments: null,
      wcss: null,
      note: 'Zero neighborhood labels exist! We drop 4 starting hubs (centroids) near the middle of the city. Every home pin starts gray and unassigned. Click Next Step to assign each home to its closest hub.',
    },
  ];

  let centroids = [...startCentroids];
  let prevAssignments: number[] | null = null;

  for (let iter = 1; iter <= 5; iter++) {
    const assignments = assignPoints(points, centroids);
    const wcssAssign = computeWcss(points, assignments, centroids);
    const switchedIndices: number[] = prevAssignments
      ? assignments.reduce<number[]>((acc, a, idx) => {
          if (a !== prevAssignments![idx]) acc.push(idx);
          return acc;
        }, [])
      : [];
    const changed = !prevAssignments || switchedIndices.length > 0;

    let assignNote: string;
    if (!changed) {
      assignNote = `Converged (stopped moving)! Zero homes switched hubs, so the loop finishes cleanly at a Total Distance Score (WCSS) of ${wcssAssign.toLocaleString()}.`;
    } else if (!prevAssignments) {
      assignNote = `Every home locks onto whichever hub (centroid) is closest in straight-line distance. Total Distance Score (WCSS) = ${wcssAssign.toLocaleString()}. Click Next Step to slide each hub to its group center.`;
    } else {
      const noun = switchedIndices.length === 1 ? 'home switched' : 'homes switched';
      assignNote = `${switchedIndices.length} border ${noun} to a closer hub (highlighted with rings) in straight-line distance, dropping Total Distance Score (WCSS) to ${wcssAssign.toLocaleString()}.`;
    }

    frames.push({
      title: changed ? `Round ${iter}A: Assign Nearest Hub` : `Round ${iter}A: Converged (Stopped Moving)`,
      phase: changed ? 'assign' : 'converged',
      centroids,
      assignments,
      switchedIndices: prevAssignments ? switchedIndices : undefined,
      wcss: wcssAssign,
      note: assignNote,
    });

    if (!changed) break;

    const nextCentroids = recomputeCentroids(points, assignments, centroids);
    const wcssMove = computeWcss(points, assignments, nextCentroids);
    frames.push({
      title: `Round ${iter}B: Move Hubs to Center`,
      phase: 'update',
      centroids: nextCentroids,
      prevCentroids: centroids,
      assignments,
      wcss: wcssMove,
      note: `Each hub (centroid) glides from its faded ghost ring to the exact center of gravity (average X, average Y) of its assigned homes, cutting Total Distance Score (WCSS) down to ${wcssMove.toLocaleString()}!`,
    });

    centroids = nextCentroids;
    prevAssignments = assignments;
  }

  return frames;
}

// Deterministic well-spread initial centroids for K = 1..8 on CITY_PINS
const SMART_INITS: Record<number, readonly Centroid[]> = {
  1: [{ x: 50, y: 50 }],
  2: [{ x: 22, y: 50 }, { x: 78, y: 50 }],
  3: [{ x: 22, y: 78 }, { x: 78, y: 76 }, { x: 50, y: 24 }],
  4: [{ x: 20, y: 80 }, { x: 80, y: 78 }, { x: 22, y: 22 }, { x: 78, y: 22 }],
  5: [{ x: 16, y: 82 }, { x: 28, y: 74 }, { x: 78, y: 78 }, { x: 22, y: 22 }, { x: 78, y: 22 }],
  6: [{ x: 16, y: 82 }, { x: 28, y: 74 }, { x: 72, y: 80 }, { x: 84, y: 72 }, { x: 22, y: 22 }, { x: 78, y: 22 }],
  7: [{ x: 16, y: 82 }, { x: 28, y: 74 }, { x: 72, y: 80 }, { x: 84, y: 72 }, { x: 16, y: 24 }, { x: 29, y: 22 }, { x: 78, y: 22 }],
  8: [{ x: 16, y: 82 }, { x: 28, y: 74 }, { x: 72, y: 80 }, { x: 84, y: 72 }, { x: 16, y: 24 }, { x: 29, y: 22 }, { x: 71, y: 26 }, { x: 84, y: 18 }],
};

export function runConvergedKMeans(points: readonly CityPin[], k: number, customInit?: readonly Centroid[]) {
  let centroids = [...(customInit ?? SMART_INITS[k] ?? SMART_INITS[4])];
  let assignments = assignPoints(points, centroids);
  for (let iter = 0; iter < 12; iter++) {
    const next = recomputeCentroids(points, assignments, centroids);
    const nextA = assignPoints(points, next);
    const same = nextA.every((a, i) => a === assignments[i]);
    centroids = next;
    assignments = nextA;
    if (same) break;
  }
  return {
    centroids,
    assignments,
    wcss: computeWcss(points, assignments, centroids),
    silhouette: computeSilhouette(points, assignments, k),
  };
}
