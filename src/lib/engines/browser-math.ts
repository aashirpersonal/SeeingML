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
