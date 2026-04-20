// browser-math computation engine.
// Pure functions only — no React, no side effects, deterministic output.

import { SURFACE_FNS, type SurfaceType } from '@lib/generators/lossSurface';

export type { SurfaceType };

export interface DescentPoint {
  x: number;
  y: number;
  z: number;
  gradX: number;
  gradY: number;
}

// Numerical gradient via central finite differences.
// eps = 0.001 gives accurate gradients across all four surface types.
function numericalGradient(
  fn: (x: number, y: number) => number,
  x: number,
  y: number,
  eps = 0.001,
): { gradX: number; gradY: number } {
  const gradX = (fn(x + eps, y) - fn(x - eps, y)) / (2 * eps);
  const gradY = (fn(x, y + eps) - fn(x, y - eps)) / (2 * eps);
  return { gradX, gradY };
}

// Computes a gradient descent path on the given surface.
// Returns one entry per step including the starting position.
// All coordinates stay within [-3, 3] (clamped).
export function gradientDescent(options: {
  surfaceType: SurfaceType;
  learningRate: number;
  startX: number;
  startY: number;
  steps: number;
}): DescentPoint[] {
  const { surfaceType, learningRate, startX, startY, steps } = options;
  const fn = SURFACE_FNS[surfaceType];
  const path: DescentPoint[] = [];

  let x = startX;
  let y = startY;

  for (let i = 0; i <= steps; i++) {
    const z = fn(x, y);
    const { gradX, gradY } = numericalGradient(fn, x, y);
    path.push({ x, y, z, gradX, gradY });

    // Gradient descent update: move in the negative gradient direction.
    x = Math.max(-3, Math.min(3, x - learningRate * gradX));
    y = Math.max(-3, Math.min(3, y - learningRate * gradY));
  }

  return path;
}

// ─── Polynomial fitting (used by the Overfitting playground) ─────────────────
// Fit a polynomial of degree `d` to (xs, ys) via ridge-regularised least squares.
// Returns coefficients [c0, c1, …, cd] such that
//     ŷ(x) = c0 + c1·x + c2·x² + … + cd·x^d.
// `lambda = 0` is plain OLS; positive lambda shrinks the fit toward 0 (L2 /
// ridge regression), which is exactly the regularisation mechanism the
// Overfitting & Underfitting chapter demonstrates.
// Uses the normal equations (VᵀV + λI) c = Vᵀy with Gauss-Jordan elimination.
// Stable enough for degrees up to ~15 on standardised x in [-1, 1].

export function polyfit(xs: number[], ys: number[], d: number, lambda = 0): number[] {
  const n = xs.length;
  const D = d + 1;
  // Vandermonde matrix: V[i][j] = xs[i]^j
  const V: number[][] = Array.from({ length: n }, () => new Array<number>(D));
  for (let i = 0; i < n; i++) {
    let p = 1;
    for (let j = 0; j < D; j++) {
      V[i][j] = p;
      p *= xs[i];
    }
  }
  // Normal equations: VᵀV c = Vᵀy (+ λI c for ridge)
  const A: number[][] = Array.from({ length: D }, () => new Array<number>(D).fill(0));
  const b: number[] = new Array<number>(D).fill(0);
  for (let i = 0; i < D; i++) {
    for (let j = 0; j < D; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += V[k][i] * V[k][j];
      A[i][j] = s;
    }
    let by = 0;
    for (let k = 0; k < n; k++) by += V[k][i] * ys[k];
    b[i] = by;
    // Ridge: add λ to diagonal (skip the intercept column so regularisation
    // does not pull the overall mean toward zero — standard Bayesian default).
    if (lambda > 0 && i > 0) A[i][i] += lambda;
  }
  return gaussJordanSolve(A, b);
}

// Evaluate a polynomial defined by coefficients `coefs` at a single x.
export function polyval(coefs: number[], x: number): number {
  let y = 0;
  let p = 1;
  for (let i = 0; i < coefs.length; i++) {
    y += coefs[i] * p;
    p *= x;
  }
  return y;
}

// Mean-squared error between predictions and targets.
export function mse(preds: number[], targets: number[]): number {
  let s = 0;
  for (let i = 0; i < preds.length; i++) {
    const d = preds[i] - targets[i];
    s += d * d;
  }
  return s / preds.length;
}

// Solve Ax = b in place using Gauss-Jordan elimination with partial pivoting.
// `A` and `b` are modified. Returns the solution vector x.
function gaussJordanSolve(A: number[][], b: number[]): number[] {
  const n = A.length;
  // Build augmented matrix [A | b]
  const M: number[][] = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    // Partial pivoting — find row with largest |pivot| below-or-at current row
    let pivotRow = col;
    let best = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > best) {
        best = v;
        pivotRow = r;
      }
    }
    if (best < 1e-12) {
      // Singular or near-singular — return zero vector as a graceful fallback.
      return new Array<number>(n).fill(0);
    }
    if (pivotRow !== col) [M[col], M[pivotRow]] = [M[pivotRow], M[col]];
    // Normalise pivot row
    const pivot = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= pivot;
    // Eliminate column in all other rows
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}
