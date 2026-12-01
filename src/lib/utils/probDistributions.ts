// Pure deterministic helpers for Probability Distributions (/learn/probability-distributions).
// All outputs rounded cleanly so SSR and browser hydration match identically.

import { mulberry32 } from './dataSplits';
export { normalCdf, normalPdf } from './imbalancedData';

function logFactorial(n: number): number {
  let sum = 0;
  for (let i = 2; i <= n; i++) sum += Math.log(i);
  return sum;
}

export function binomialPmf(k: number, n: number, p: number): number {
  if (k < 0 || k > n) return 0;
  if (p <= 0) return k === 0 ? 1 : 0;
  if (p >= 1) return k === n ? 1 : 0;
  const logComb = logFactorial(n) - logFactorial(k) - logFactorial(n - k);
  const val = Math.exp(logComb + k * Math.log(p) + (n - k) * Math.log(1 - p));
  return Number(val.toFixed(5));
}

export function poissonPmf(k: number, lambda: number): number {
  if (k < 0 || lambda <= 0) return 0;
  const val = Math.exp(k * Math.log(lambda) - lambda - logFactorial(k));
  return Number(val.toFixed(5));
}

export function exponentialPdf(x: number, meanWait: number): number {
  if (x < 0 || meanWait <= 0) return 0;
  const rate = 1 / meanWait;
  return Number((rate * Math.exp(-rate * x)).toFixed(5));
}

/** Generate deterministic sample means from a non-normal parent population to illustrate the CLT */
export function buildCltHistogram(
  parent: 'dice' | 'skewed',
  sampleSize: number,
  trials = 300,
): { bins: number[]; mean: number; sd: number } {
  const rand = mulberry32(parent === 'dice' ? 101 : 202);
  const means: number[] = [];

  for (let t = 0; t < trials; t++) {
    let sum = 0;
    for (let i = 0; i < sampleSize; i++) {
      const u = rand();
      if (parent === 'dice') {
        // Uniform on [1, 6]
        sum += 1 + Math.floor(u * 6);
      } else {
        // Heavy right-skewed exponential-like spend mapped to [1, 6]
        const raw = -Math.log(Math.max(1e-4, 1 - u)) * 1.1;
        sum += Math.min(6, 1 + raw);
      }
    }
    means.push(sum / sampleSize);
  }

  const binCount = 15;
  const bins = new Array<number>(binCount).fill(0);
  for (const m of means) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor(((m - 1) / 5) * binCount)));
    bins[idx]++;
  }
  const mean = means.reduce((a, b) => a + b, 0) / means.length;
  const variance = means.reduce((a, m) => a + (m - mean) ** 2, 0) / means.length;

  return {
    bins,
    mean: Number(mean.toFixed(2)),
    sd: Number(Math.sqrt(variance).toFixed(2)),
  };
}

// 48 realistic right-skewed online order values (£) for the Log Transform lab
export const SKEWED_ORDERS_GBP: readonly number[] = [
  11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
  24, 26, 27, 29, 31, 33, 35, 37, 39, 42, 45, 48,
  52, 56, 61, 67, 73, 81, 90, 99, 112, 126, 142, 160,
  185, 212, 245, 285, 330, 390, 460, 540, 640, 760, 910, 1100,
];
