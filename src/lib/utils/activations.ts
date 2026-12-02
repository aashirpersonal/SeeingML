// Pure deterministic activation functions and learning slopes (derivatives) for
// Activation Functions (/learn/activation-functions).

export type ActivationKey = 'relu' | 'sigmoid' | 'tanh' | 'leaky' | 'gelu';

export interface ActivationSpec {
  readonly id: ActivationKey;
  readonly name: string;
  readonly range: string;
  readonly shortRule: string;
  readonly whereUsed: string;
  readonly summary: string;
  readonly yMin: number;
  readonly yMax: number;
  readonly yTicks: readonly number[];
  readonly fn: (z: number) => number;
  readonly deriv: (z: number) => number;
}

function round4(v: number): number {
  return Number(v.toFixed(4));
}

function sig(z: number): number {
  const c = Math.max(-20, Math.min(20, z));
  return 1 / (1 + Math.exp(-c));
}

// Hendrycks & Gimpel (2016) standard GELU tanh approximation
function geluRaw(z: number): number {
  const k = Math.sqrt(2 / Math.PI);
  return 0.5 * z * (1 + Math.tanh(k * (z + 0.044715 * z * z * z)));
}

export const ACTIVATIONS: readonly ActivationSpec[] = [
  {
    id: 'relu',
    name: 'ReLU',
    range: '0 and up (never negative)',
    shortRule: 'Zero if negative, unchanged if positive',
    whereUsed: 'most hidden layers (fast everyday default)',
    summary:
      'Turns negative scores into 0 and lets positive scores pass straight through unchanged, keeping a steady learning slope of 1.0 on active neurons.',
    yMin: -1.2,
    yMax: 5.2,
    yTicks: [-1, 0, 1, 2, 3, 4, 5],
    fn: (z) => round4(z > 0 ? z : 0),
    deriv: (z) => (z > 0 ? 1 : 0),
  },
  {
    id: 'sigmoid',
    name: 'Sigmoid',
    range: '0% to 100% (0.0 to 1.0)',
    shortRule: 'Squishes scores into 0% to 100%',
    whereUsed: 'final yes/no probability outputs',
    summary:
      'Squishes any score neatly into a smooth 0% to 100% probability, but its tiny peak slope (0.25) and flat outer ends stall deep hidden layers.',
    yMin: -0.2,
    yMax: 1.2,
    yTicks: [0, 0.25, 0.5, 0.75, 1],
    fn: (z) => round4(sig(z)),
    deriv: (z) => {
      const s = sig(z);
      return round4(s * (1 - s));
    },
  },
  {
    id: 'tanh',
    name: 'Tanh',
    range: '-1.0 to +1.0 (centered at 0)',
    shortRule: 'Squishes scores into -1 to +1',
    whereUsed: 'hidden layers needing balanced negative-to-positive outputs',
    summary:
      'A centered S-curve running from -1 to +1 with a stronger center slope (1.0 at zero), yet its outer ends still flatten out toward zero.',
    yMin: -1.25,
    yMax: 1.25,
    yTicks: [-1, -0.5, 0, 0.5, 1],
    fn: (z) => round4(Math.tanh(z)),
    deriv: (z) => {
      const t = Math.tanh(z);
      return round4(1 - t * t);
    },
  },
  {
    id: 'leaky',
    name: 'Leaky ReLU',
    range: 'any negative or positive number',
    shortRule: 'Passes positives, lets negatives trickle through',
    whereUsed: 'hidden layers when Standard ReLU neurons get stuck at zero',
    summary:
      'Works like ReLU for positive scores, while keeping a gentle tilted ramp (0.10 shown here, often 0.01 in practice) for negatives so neurons never freeze.',
    yMin: -1.2,
    yMax: 5.2,
    yTicks: [-1, 0, 1, 2, 3, 4, 5],
    fn: (z) => round4(z > 0 ? z : 0.1 * z),
    deriv: (z) => (z > 0 ? 1 : 0.1),
  },
  {
    id: 'gelu',
    name: 'GELU',
    range: 'slightly below 0 and up',
    shortRule: 'Smooth rounded bend near zero',
    whereUsed: 'modern language models and AI assistants',
    summary:
      'A smooth, rounded cousin of ReLU with no sharp corner at zero, allowing gentle negative signals and smoother optimization in very deep networks.',
    yMin: -1.2,
    yMax: 5.2,
    yTicks: [-1, 0, 1, 2, 3, 4, 5],
    fn: (z) => round4(geluRaw(z)),
    deriv: (z) => {
      const eps = 0.001;
      return round4((geluRaw(z + eps) - geluRaw(z - eps)) / (2 * eps));
    },
  },
];
