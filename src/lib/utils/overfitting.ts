// Pure deterministic math helpers and café iced-coffee datasets for
// the flagship Overfitting & Underfitting guide (/learn/overfitting-underfitting).

export interface CoffeeDay {
  readonly tempC: number; // 6°C to 34°C
  readonly cups: number; // daily iced coffees sold
}

/** Smooth non-linear ground truth: rises quickly in warm weather, plateaus in high heat */
export function trueCoffeeDemand(tempC: number): number {
  const u = (tempC - 6) / 28; // 0..1
  return 28 + 132 * (1 - Math.exp(-3.1 * u)) - 14 * Math.max(0, u - 0.72) ** 2 * 10;
}

// 11 training days with realistic real-world daily noise (sunny/rainy blips)
export const COFFEE_TRAIN_11: readonly CoffeeDay[] = [
  { tempC: 7, cups: 36 },
  { tempC: 10, cups: 72 },
  { tempC: 12.5, cups: 78 },
  { tempC: 15, cups: 118 },
  { tempC: 17.5, cups: 106 },
  { tempC: 20, cups: 146 },
  { tempC: 22.5, cups: 126 },
  { tempC: 25, cups: 156 },
  { tempC: 27.5, cups: 138 },
  { tempC: 30, cups: 158 },
  { tempC: 33, cups: 134 },
];

// 11 unseen test days from the exact same neighbourhood café
export const COFFEE_TEST_11: readonly CoffeeDay[] = [
  { tempC: 8.5, cups: 58 },
  { tempC: 11, cups: 82 },
  { tempC: 14, cups: 102 },
  { tempC: 16.5, cups: 118 },
  { tempC: 19, cups: 130 },
  { tempC: 21.5, cups: 140 },
  { tempC: 24, cups: 146 },
  { tempC: 26.5, cups: 149 },
  { tempC: 29, cups: 148 },
  { tempC: 31.5, cups: 147 },
  { tempC: 33.5, cups: 142 },
];

// Additional 24 realistic days for the "Add More Data" overfitting cure
export const COFFEE_EXTRA_24: readonly CoffeeDay[] = Array.from({ length: 24 }, (_, i) => {
  const tempC = Number((7.2 + (i / 23) * 26.1).toFixed(1));
  const noise = [7, -6, 8, -9, 5, -4, 10, -7, 6, -8, 4, -5, 9, -6, 5, -7, 8, -5, 6, -8, 4, -6, 7, -5][i];
  return {
    tempC,
    cups: Math.round(trueCoffeeDemand(tempC) + noise),
  };
});

/** Normalise temperature to [-1, 1] for numerically stable polynomial Vandermonde matrices */
function normX(tempC: number): number {
  return (tempC - 20) / 14;
}

/** Solve symmetric/general linear system A * w = b via Gaussian elimination with partial pivoting */
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
    }
    const pivot = M[col][col];
    if (Math.abs(pivot) < 1e-12) continue;

    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let sum = M[i][n];
    for (let j = i + 1; j < n; j++) sum -= M[i][j] * x[j];
    x[i] = Math.abs(M[i][i]) < 1e-12 ? 0 : sum / M[i][i];
  }
  return x;
}

export interface PolyFitResult {
  readonly weights: number[];
  readonly trainRmse: number;
  readonly testRmse: number;
  readonly weightNorm: number;
}

export function predictPoly(weights: readonly number[], tempC: number): number {
  const u = normX(tempC);
  let y = 0;
  let uPow = 1;
  for (let j = 0; j < weights.length; j++) {
    y += weights[j] * uPow;
    uPow *= u;
  }
  return y;
}

export function computeRmse(weights: readonly number[], points: readonly CoffeeDay[]): number {
  if (points.length === 0) return 0;
  let sumSq = 0;
  for (const p of points) {
    const err = p.cups - predictPoly(weights, p.tempC);
    sumSq += err * err;
  }
  return Math.sqrt(sumSq / points.length);
}

/** Fit degree-d polynomial with Ridge penalty lambda (unpenalised intercept w[0]) */
export function fitPolyRidge(
  train: readonly CoffeeDay[],
  degree: number,
  lambda = 1e-7,
  test: readonly CoffeeDay[] = COFFEE_TEST_11,
): PolyFitResult {
  const p = degree + 1;
  const n = train.length;

  // Build normal equations: (Phi^T Phi + lambda * I*) w = Phi^T y
  const XtX: number[][] = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  const Xty: number[] = new Array<number>(p).fill(0);

  for (let i = 0; i < n; i++) {
    const u = normX(train[i].tempC);
    const phi: number[] = new Array<number>(p);
    phi[0] = 1;
    for (let j = 1; j < p; j++) phi[j] = phi[j - 1] * u;

    for (let r = 0; r < p; r++) {
      Xty[r] += phi[r] * train[i].cups;
      for (let c = 0; c < p; c++) {
        XtX[r][c] += phi[r] * phi[c];
      }
    }
  }

  for (let j = 1; j < p; j++) {
    XtX[j][j] += lambda;
  }

  const weights = solveLinearSystem(XtX, Xty);
  const weightNorm = Math.sqrt(weights.slice(1).reduce((acc, w) => acc + w * w, 0));

  return {
    weights,
    trainRmse: computeRmse(weights, train),
    testRmse: computeRmse(weights, test),
    weightNorm,
  };
}

/** Generate 10 distinct deterministic 11-day training samples to visualise Bias vs Variance */
export function generateSampleDatasets(count = 10): CoffeeDay[][] {
  const temps = [7, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30, 33];
  const samples: CoffeeDay[][] = [];
  for (let s = 0; s < count; s++) {
    let seed = (s + 1) * 2654435761;
    const nextRand = () => {
      seed = (seed ^ (seed << 13)) >>> 0;
      seed = (seed ^ (seed >>> 17)) >>> 0;
      seed = (seed ^ (seed << 5)) >>> 0;
      return seed / 4294967296;
    };
    const days = temps.map((t) => {
      // Triangular noise roughly +-14 cups
      const noise = (nextRand() + nextRand() - 1) * 18;
      return { tempC: t, cups: Math.round(trueCoffeeDemand(t) + noise) };
    });
    samples.push(days);
  }
  return samples;
}
