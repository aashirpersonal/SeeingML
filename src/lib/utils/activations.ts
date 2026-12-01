// Pure deterministic activation functions and exact derivatives for
// Activation Functions (/learn/activation-functions).

export type ActivationKey = 'relu' | 'sigmoid' | 'tanh' | 'leaky' | 'gelu';

export interface ActivationSpec {
  readonly id: ActivationKey;
  readonly name: string;
  readonly range: string;
  readonly whereUsed: string;
  readonly summary: string;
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
    range: '[0, ∞)',
    whereUsed: 'Default hidden layers in CNNs and classic MLPs',
    summary: 'Outputs 0 for negatives and passes positives straight through with slope 1.0, eliminating positive-side vanishing gradients at almost zero compute cost.',
    fn: (z) => round4(z > 0 ? z : 0),
    deriv: (z) => (z > 0 ? 1 : 0),
  },
  {
    id: 'sigmoid',
    name: 'Sigmoid',
    range: '(0, 1)',
    whereUsed: 'Binary classification output layers (probabilities)',
    summary: 'Squashes any number neatly into (0, 1), but its derivative peaks at just 0.25 and vanishes near 0 for large |z|, making deep hidden layers stall.',
    fn: (z) => round4(sig(z)),
    deriv: (z) => {
      const s = sig(z);
      return round4(s * (1 - s));
    },
  },
  {
    id: 'tanh',
    name: 'Tanh',
    range: '(-1, 1)',
    whereUsed: 'Recurrent gates (LSTM/GRU) and centered hidden layers',
    summary: 'Zero-centered version of Sigmoid ranging from -1 to +1 with stronger peak slope (1.0 at z = 0), yet still saturates flat to 0 slope in the tails.',
    fn: (z) => round4(Math.tanh(z)),
    deriv: (z) => {
      const t = Math.tanh(z);
      return round4(1 - t * t);
    },
  },
  {
    id: 'leaky',
    name: 'Leaky ReLU',
    range: '(-∞, ∞)',
    whereUsed: 'Deep CNNs & GANs prone to Dying ReLU',
    summary: 'Keeps a gentle non-zero slope (e.g., 0.10 shown here, typically 0.01 in practice) for negative inputs so neurons never get permanently stuck at zero gradient.',
    fn: (z) => round4(z > 0 ? z : 0.1 * z),
    deriv: (z) => (z > 0 ? 1 : 0.1),
  },
  {
    id: 'gelu',
    name: 'GELU',
    range: '[-0.17, ∞)',
    whereUsed: 'Modern Transformers & LLMs (GPT, BERT, Gemini)',
    summary: 'Smooth, probabilistic cousin of ReLU that curves softly around zero instead of snapping sharply, allowing tiny negative gradients and cleaner optimisation in deep Transformers.',
    fn: (z) => round4(geluRaw(z)),
    deriv: (z) => {
      const eps = 0.001;
      return round4((geluRaw(z + eps) - geluRaw(z - eps)) / (2 * eps));
    },
  },
];
