// Pure deterministic 1D Gradient Boosted Trees engine on hourly bike-share demand
// for Gradient Boosting (/learn/gradient-boosting).

export interface BikePoint {
  readonly hour: number; // 6..21
  readonly rentals: number; // bikes rented
}

// 16 hourly observations: morning commute peak (~8-9am), midday plateau, evening peak (~17-18pm)
// Subtle noise on hours 11 and 15 so aggressive boosting visibly overfits!
export const BIKE_TRAIN: readonly BikePoint[] = [
  { hour: 6, rentals: 42 },
  { hour: 7, rentals: 118 },
  { hour: 8, rentals: 196 },
  { hour: 9, rentals: 174 },
  { hour: 10, rentals: 112 },
  { hour: 11, rentals: 192 }, // sharp noisy spike (true ~120)
  { hour: 12, rentals: 124 },
  { hour: 13, rentals: 128 },
  { hour: 14, rentals: 134 },
  { hour: 15, rentals: 58 }, // sharp noisy dip (true ~140)
  { hour: 16, rentals: 178 },
  { hour: 17, rentals: 248 },
  { hour: 18, rentals: 232 },
  { hour: 19, rentals: 168 },
  { hour: 20, rentals: 106 },
  { hour: 21, rentals: 64 },
];

// Clean unseen test demand measured on a different weekday
export const BIKE_TEST: readonly BikePoint[] = [
  { hour: 7, rentals: 116 },
  { hour: 8.5, rentals: 188 },
  { hour: 11, rentals: 120 }, // clean weekday at 11:00 -> punishes memorizing spike!
  { hour: 12.5, rentals: 126 },
  { hour: 14, rentals: 132 },
  { hour: 15, rentals: 142 }, // clean weekday at 15:00 -> punishes memorizing dip!
  { hour: 17.5, rentals: 242 },
  { hour: 19.5, rentals: 138 },
];

interface RegNode1D {
  readonly isLeaf: boolean;
  readonly value: number;
  readonly threshold?: number;
  readonly left?: RegNode1D;
  readonly right?: RegNode1D;
}

function mean(vals: readonly number[]): number {
  if (vals.length === 0) return 0;
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}

function sse(vals: readonly number[]): number {
  const m = mean(vals);
  return vals.reduce((acc, v) => acc + (v - m) * (v - m), 0);
}

function fitRegTree1D(
  xs: readonly number[],
  ys: readonly number[],
  maxDepth: number,
  depth = 0,
): RegNode1D {
  const val = Number(mean(ys).toFixed(4));
  if (depth >= maxDepth || xs.length <= 2) {
    return { isLeaf: true, value: val };
  }

  const uniq = [...new Set(xs)].sort((a, b) => a - b);
  let bestTh: number | null = null;
  let bestErr = sse(ys);

  for (let i = 0; i < uniq.length - 1; i++) {
    const th = Number(((uniq[i] + uniq[i + 1]) / 2).toFixed(2));
    const lY: number[] = [];
    const rY: number[] = [];
    for (let j = 0; j < xs.length; j++) {
      if (xs[j] < th) lY.push(ys[j]);
      else rY.push(ys[j]);
    }
    if (lY.length === 0 || rY.length === 0) continue;
    const err = sse(lY) + sse(rY);
    if (err < bestErr - 1e-6) {
      bestErr = err;
      bestTh = th;
    }
  }

  if (bestTh === null) {
    return { isLeaf: true, value: val };
  }

  const lX: number[] = [];
  const lY: number[] = [];
  const rX: number[] = [];
  const rY: number[] = [];
  for (let j = 0; j < xs.length; j++) {
    if (xs[j] < bestTh) {
      lX.push(xs[j]);
      lY.push(ys[j]);
    } else {
      rX.push(xs[j]);
      rY.push(ys[j]);
    }
  }

  return {
    isLeaf: false,
    value: val,
    threshold: bestTh,
    left: fitRegTree1D(lX, lY, maxDepth, depth + 1),
    right: fitRegTree1D(rX, rY, maxDepth, depth + 1),
  };
}

function predRegTree1D(node: RegNode1D, x: number): number {
  if (node.isLeaf || node.threshold === undefined) return node.value;
  return x < node.threshold ? predRegTree1D(node.left!, x) : predRegTree1D(node.right!, x);
}

export interface BoostingState {
  readonly basePred: number;
  readonly trees: readonly RegNode1D[];
  readonly lr: number;
}

export function trainGbm1D(
  data: readonly BikePoint[],
  nRounds: number,
  lr: number,
  maxDepth = 2,
): BoostingState {
  const xs = data.map((d) => d.hour);
  const ys = data.map((d) => d.rentals);
  const basePred = Number(mean(ys).toFixed(3));
  const current = ys.map(() => basePred);
  const trees: RegNode1D[] = [];

  for (let m = 0; m < nRounds; m++) {
    const residuals = ys.map((y, i) => Number((y - current[i]).toFixed(4)));
    const tree = fitRegTree1D(xs, residuals, maxDepth);
    trees.push(tree);
    for (let i = 0; i < xs.length; i++) {
      current[i] = Number((current[i] + lr * predRegTree1D(tree, xs[i])).toFixed(4));
    }
  }

  return { basePred, trees, lr };
}

export function predictGbm1D(model: BoostingState, x: number): number {
  let pred = model.basePred;
  for (const t of model.trees) {
    pred += model.lr * predRegTree1D(t, x);
  }
  return Number(pred.toFixed(2));
}

export function rmseGbm1D(model: BoostingState, data: readonly BikePoint[]): number {
  const mse =
    data.reduce((acc, p) => {
      const err = p.rentals - predictGbm1D(model, p.hour);
      return acc + err * err;
    }, 0) / data.length;
  return Number(Math.sqrt(mse).toFixed(1));
}
