// Pure deterministic math helpers for the flagship Imbalanced Data guide
// (/learn/imbalanced-data). Computes exact smooth score densities, confusion
// matrices, Precision/Recall/F1, and synced ROC + PR curves at any prevalence.

/** Abramowitz & Stegun error-function approximation (max error < 1.5e-7) */
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

/** Normal CDF P(X <= x) for N(mean, sd^2) */
export function normalCdf(x: number, mean: number, sd: number): number {
  return 0.5 * (1 + erf((x - mean) / (sd * Math.SQRT2)));
}

/** Normal PDF density for visualising score distributions */
export function normalPdf(x: number, mean: number, sd: number): number {
  const z = (x - mean) / sd;
  return Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
}

// Screening model score distributions on [0, 1]:
// Healthy patients cluster near 0.28; sick patients cluster near 0.67 (good but realistic overlap!)
export const NEG_MEAN = 0.28;
export const NEG_SD = 0.16;
export const POS_MEAN = 0.67;
export const POS_SD = 0.17;

export interface ConfusionMetrics {
  readonly total: number;
  readonly positives: number;
  readonly negatives: number;
  readonly tp: number;
  readonly fn: number;
  readonly fp: number;
  readonly tn: number;
  readonly accuracy: number;
  readonly precision: number;
  readonly recall: number; // TPR
  readonly fpr: number;
  readonly f1: number;
}

export function evaluateImbalanced(
  prevalencePct: number,
  threshold: number,
  total = 1000,
  lazyModel = false,
): ConfusionMetrics {
  const positives = Math.max(1, Math.round((total * prevalencePct) / 100));
  const negatives = total - positives;

  if (lazyModel) {
    return {
      total,
      positives,
      negatives,
      tp: 0,
      fn: positives,
      fp: 0,
      tn: negatives,
      accuracy: negatives / total,
      precision: 0,
      recall: 0,
      fpr: 0,
      f1: 0,
    };
  }

  // Exact tail probabilities P(score >= threshold)
  const tpr = 1 - normalCdf(threshold, POS_MEAN, POS_SD);
  const fpr = 1 - normalCdf(threshold, NEG_MEAN, NEG_SD);

  const tp = Math.round(positives * tpr);
  const fn = positives - tp;
  const fp = Math.round(negatives * fpr);
  const tn = negatives - fp;

  const accuracy = (tp + tn) / total;
  const precision = tp + fp === 0 ? 1 : tp / (tp + fp);
  const recall = tp / positives;
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);

  return {
    total,
    positives,
    negatives,
    tp,
    fn,
    fp,
    tn,
    accuracy,
    precision,
    recall,
    fpr,
    f1,
  };
}

export interface CurvePoint {
  readonly threshold: number;
  readonly fpr: number;
  readonly tpr: number; // recall
  readonly precision: number;
}

/** Build smooth ROC and Precision-Recall curves + exact trapezoid AUCs at a given prevalence */
export function buildRocAndPr(prevalencePct: number): {
  points: CurvePoint[];
  rocAuc: number;
  prAuc: number;
  baselinePr: number;
} {
  const prev = prevalencePct / 100;
  const points: CurvePoint[] = [];

  // Sweep threshold from 1.05 down to -0.05 so FPR and Recall rise cleanly from 0 to 1
  const steps = 60;
  for (let i = 0; i <= steps; i++) {
    const t = 1.05 - (i / steps) * 1.1;
    const tpr = 1 - normalCdf(t, POS_MEAN, POS_SD);
    const fpr = 1 - normalCdf(t, NEG_MEAN, NEG_SD);
    const tpRate = prev * tpr;
    const fpRate = (1 - prev) * fpr;
    const precision = tpRate + fpRate < 1e-9 ? 1 : tpRate / (tpRate + fpRate);
    points.push({ threshold: t, fpr, tpr, precision });
  }

  // Trapezoidal area under ROC (x = fpr, y = tpr) and PR (x = tpr, y = precision)
  let rocAuc = 0;
  let prAuc = 0;
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1];
    const b = points[i];
    rocAuc += ((b.fpr - a.fpr) * (a.tpr + b.tpr)) / 2;
    prAuc += ((b.tpr - a.tpr) * (a.precision + b.precision)) / 2;
  }

  return {
    points,
    rocAuc: Math.min(0.99, Math.max(0.5, rocAuc)),
    prAuc: Math.min(0.99, Math.max(prev, prAuc)),
    baselinePr: prev,
  };
}
