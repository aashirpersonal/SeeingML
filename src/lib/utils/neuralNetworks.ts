// Pure deterministic helpers for Neural Networks & the Perceptron
// (/learn/neural-networks).

export interface DayPoint {
  readonly id: string;
  readonly x1: number; // Temperature normalised 0..10
  readonly x2: number; // Sunshine normalised 0..10
  readonly go: boolean; // True = Great Beach Day
}

export const BEACH_DAYS: readonly DayPoint[] = [
  { id: 'g1', x1: 8.2, x2: 8.6, go: true },
  { id: 'g2', x1: 7.4, x2: 7.8, go: true },
  { id: 'g3', x1: 9.0, x2: 6.4, go: true },
  { id: 'g4', x1: 6.6, x2: 9.2, go: true },
  { id: 'g5', x1: 7.8, x2: 5.8, go: true },
  { id: 'g6', x1: 5.8, x2: 8.0, go: true },
  { id: 'n1', x1: 2.0, x2: 2.4, go: false },
  { id: 'n2', x1: 3.4, x2: 1.8, go: false },
  { id: 'n3', x1: 1.6, x2: 5.2, go: false },
  { id: 'n4', x1: 4.8, x2: 2.6, go: false },
  { id: 'n5', x1: 3.8, x2: 4.4, go: false },
  { id: 'n6', x1: 6.2, x2: 2.2, go: false },
];

export function sigmoid(z: number): number {
  const clamped = Math.max(-20, Math.min(20, z));
  return Number((1 / (1 + Math.exp(-clamped))).toFixed(4));
}

export function relu(z: number): number {
  return z > 0 ? z : 0;
}

// Target smooth solar output curve across x in [0, 10]
export function targetWave(x: number): number {
  const v = 50 + 32 * Math.sin((x - 1.2) * 0.68) - 10 * Math.cos(x * 1.15);
  return Number(v.toFixed(2));
}

// Piecewise-linear ReLU sum approximating targetWave using k hidden ReLU units
// Constructed via exact knots along [0, 10] so each extra ReLU adds a crisp hinge!
export function reluApprox(x: number, nUnits: 1 | 2 | 4 | 8): number {
  const knotsByN: Record<1 | 2 | 4 | 8, readonly number[]> = {
    1: [0, 10],
    2: [0, 4.6, 10],
    4: [0, 2.5, 5.2, 7.8, 10],
    8: [0, 1.25, 2.5, 3.75, 5.0, 6.25, 7.5, 8.75, 10],
  };
  const knots = knotsByN[nUnits];
  const ys = knots.map((k) => targetWave(k));

  // Piecewise linear interpolation = exact sum of (nUnits) ReLU hinge functions!
  // f(x) = y0 + s0*(x-k0) + sum_{i=1}^{m-1} (s_i - s_{i-1}) * ReLU(x - k_i)
  let slopePrev = (ys[1] - ys[0]) / (knots[1] - knots[0]);
  let val = ys[0] + slopePrev * (x - knots[0]);
  for (let i = 1; i < knots.length - 1; i++) {
    const slopeCurr = (ys[i + 1] - ys[i]) / (knots[i + 1] - knots[i]);
    const deltaSlope = slopeCurr - slopePrev;
    val += deltaSlope * relu(x - knots[i]);
    slopePrev = slopeCurr;
  }
  return Number(val.toFixed(2));
}

// Exact 2-hidden-neuron network solving XOR cleanly on [0, 1]^2
// h1 = sigmoid(10*(x1 + x2 - 0.5))  (OR gate)
// h2 = sigmoid(10*(x1 + x2 - 1.5))  (AND gate)
// out = sigmoid(10*(h1 - h2 - 0.5)) (OR minus AND = XOR!)
export function xorNetProb(x1: number, x2: number): number {
  const h1 = sigmoid(10 * (x1 + x2 - 0.5));
  const h2 = sigmoid(10 * (x1 + x2 - 1.5));
  return sigmoid(10 * (h1 - h2 - 0.5));
}
