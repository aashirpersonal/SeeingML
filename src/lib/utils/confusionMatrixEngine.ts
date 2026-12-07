/**
 * Pure classification metrics, multi-class N x N analysis, analytical
 * threshold / ROC / Precision-Recall curve engine, array parser, sklearn
 * snippet generator, and URL state serializer.
 *
 * Deterministic, zero React or DOM imports. All float outputs are cleanly
 * rounded so Node SSR and browser hydration match identically.
 */

export type PlaygroundMode = 'threshold' | 'matrix';
export type MatrixSize = 2 | 3 | 4;

export type ScenarioId =
  | 'bank-fraud'
  | 'cancer-screening'
  | 'spam-filter'
  | 'balanced-lab';

export type BinaryMetricKey =
  | 'precision'
  | 'recall'
  | 'f1'
  | 'accuracy'
  | 'specificity'
  | 'fpr'
  | 'fnr'
  | 'npv'
  | 'balancedAccuracy'
  | 'f05'
  | 'f2'
  | 'mcc'
  | 'kappa';

export interface MetricFormulaText {
  readonly symbolic: string;
  readonly substituted: string;
}

export interface BinaryMetrics {
  readonly tp: number;
  readonly fp: number;
  readonly fn: number;
  readonly tn: number;
  readonly total: number;
  readonly actualPositives: number;
  readonly actualNegatives: number;
  readonly predictedPositives: number;
  readonly predictedNegatives: number;
  readonly prevalence: number;
  readonly accuracy: number;
  readonly balancedAccuracy: number;
  readonly precision: number;
  readonly recall: number;
  readonly specificity: number;
  readonly f1: number;
  readonly f05: number;
  readonly f2: number;
  readonly fpr: number;
  readonly fnr: number;
  readonly npv: number;
  readonly mcc: number;
  readonly kappa: number;
  readonly zeroDenominators: Readonly<Record<BinaryMetricKey, boolean>>;
  readonly formulas: Readonly<Record<BinaryMetricKey, MetricFormulaText>>;
}

export interface PerClassMetrics {
  readonly index: number;
  readonly label: string;
  readonly tp: number;
  readonly fp: number;
  readonly fn: number;
  readonly tn: number;
  readonly support: number;
  readonly predicted: number;
  readonly precision: number;
  readonly recall: number;
  readonly f1: number;
  readonly zeroPrecision: boolean;
  readonly zeroRecall: boolean;
  readonly zeroF1: boolean;
  readonly precisionFormula: string;
  readonly recallFormula: string;
  readonly f1Formula: string;
}

export interface MultiClassMetrics {
  readonly size: MatrixSize;
  readonly total: number;
  readonly correct: number;
  readonly accuracy: number;
  readonly balancedAccuracy: number;
  readonly macroPrecision: number;
  readonly macroRecall: number;
  readonly macroF1: number;
  readonly microPrecision: number;
  readonly microRecall: number;
  readonly microF1: number;
  readonly weightedPrecision: number;
  readonly weightedRecall: number;
  readonly weightedF1: number;
  readonly mcc: number;
  readonly kappa: number;
  readonly perClass: readonly PerClassMetrics[];
}

export interface ThresholdScenarioPreset {
  readonly id: ScenarioId;
  readonly name: string;
  readonly shortLabel: string;
  readonly positiveLabel: string;
  readonly negativeLabel: string;
  readonly sampleSize: number;
  readonly prevalence: number;
  readonly defaultSkill: number;
  readonly defaultThreshold: number;
  readonly paradoxThreshold: number;
  readonly summary: string;
  readonly costNote: string;
}

export interface DensityPoint {
  readonly score: number;
  readonly negDensity: number;
  readonly posDensity: number;
}

export interface RocPoint {
  readonly threshold: number;
  readonly fpr: number;
  readonly tpr: number;
}

export interface PrPoint {
  readonly threshold: number;
  readonly recall: number;
  readonly precision: number;
}

export interface ThresholdScenarioResult {
  readonly scenario: ThresholdScenarioPreset;
  readonly threshold: number;
  readonly skill: number;
  readonly tp: number;
  readonly fp: number;
  readonly fn: number;
  readonly tn: number;
  readonly metrics: BinaryMetrics;
  readonly activeRocPoint: RocPoint;
  readonly activePrPoint: PrPoint;
  readonly densityCurve: readonly DensityPoint[];
  readonly maxDensity: number;
  readonly rocCurve: readonly RocPoint[];
  readonly prCurve: readonly PrPoint[];
  readonly rocAuc: number;
  readonly prAuc: number;
  readonly optimalF1Threshold: number;
  readonly optimalF1Score: number;
  readonly coachVerdict: {
    readonly tone: 'warning' | 'good' | 'info';
    readonly headline: string;
    readonly detail: string;
  };
}

export interface MatrixPreset {
  readonly id: string;
  readonly name: string;
  readonly size: MatrixSize;
  readonly labels: readonly string[];
  readonly matrix: readonly (readonly number[])[];
  readonly description: string;
}

export interface PlaygroundState {
  readonly mode: PlaygroundMode;
  readonly presetId: ScenarioId;
  readonly threshold: number;
  readonly skill: number;
  readonly matrixSize: MatrixSize;
  readonly matrix: readonly (readonly number[])[];
  readonly labels: readonly string[];
}

export interface ParseMatrixResult {
  readonly ok: boolean;
  readonly size?: MatrixSize;
  readonly matrix?: number[][];
  readonly error?: string;
}

export const THRESHOLD_SCENARIOS: readonly ThresholdScenarioPreset[] = [
  {
    id: 'bank-fraud',
    name: 'Bank Fraud Alerts',
    shortLabel: 'Bank Fraud 1%',
    positiveLabel: 'Fraud',
    negativeLabel: 'Legitimate',
    sampleSize: 1000,
    prevalence: 0.01,
    defaultSkill: 2.3,
    defaultThreshold: 0.56,
    paradoxThreshold: 0.78,
    summary: '10 real fraud events hidden inside 1,000 card transactions.',
    costNote: 'High threshold triggers the Accuracy Paradox (~99% accuracy while missing almost all fraud).',
  },
  {
    id: 'cancer-screening',
    name: 'Hospital Cancer Screening',
    shortLabel: 'Cancer Screening 5%',
    positiveLabel: 'Malignant',
    negativeLabel: 'Healthy',
    sampleSize: 1000,
    prevalence: 0.05,
    defaultSkill: 2.1,
    defaultThreshold: 0.44,
    paradoxThreshold: 0.82,
    summary: '50 malignant scans out of 1,000 routine hospital screenings.',
    costNote: 'Missing a real case (FN) is far more dangerous than ordering a follow-up biopsy (FP).',
  },
  {
    id: 'spam-filter',
    name: 'Email Spam Filter',
    shortLabel: 'Spam Filter 30%',
    positiveLabel: 'Spam',
    negativeLabel: 'Inbox',
    sampleSize: 1000,
    prevalence: 0.3,
    defaultSkill: 2.0,
    defaultThreshold: 0.58,
    paradoxThreshold: 0.88,
    summary: '300 spam messages and 700 normal emails arriving daily.',
    costNote: 'Burying a real invoice or offer letter (FP) hurts users, so higher Precision is prized.',
  },
  {
    id: 'balanced-lab',
    name: 'Balanced Classifier',
    shortLabel: 'Balanced 50%',
    positiveLabel: 'Positive',
    negativeLabel: 'Negative',
    sampleSize: 1000,
    prevalence: 0.5,
    defaultSkill: 1.8,
    defaultThreshold: 0.5,
    paradoxThreshold: 0.86,
    summary: '500 positive and 500 negative examples for symmetric intuition.',
    costNote: 'Clean baseline where Accuracy, Balanced Accuracy, and F1 align closely near tau = 0.50.',
  },
] as const;

export const MATRIX_PRESETS: readonly MatrixPreset[] = [
  {
    id: 'clean-2x2',
    name: 'Clean 2x2',
    size: 2,
    labels: ['Positive', 'Negative'],
    matrix: [
      [42, 8],
      [6, 144],
    ],
    description: 'Strong binary classifier with balanced errors.',
  },
  {
    id: 'imbalanced-fraud',
    name: 'Imbalanced Fraud',
    size: 2,
    labels: ['Fraud', 'Legitimate'],
    matrix: [
      [2, 8],
      [1, 989],
    ],
    description: '99.1% accuracy, yet only 20% recall and 0.31 F1.',
  },
  {
    id: 'multiclass-3x3',
    name: '3x3 Classifier',
    size: 3,
    labels: ['Cat', 'Dog', 'Fox'],
    matrix: [
      [42, 6, 2],
      [5, 38, 7],
      [3, 9, 38],
    ],
    description: 'Three-class animal detector with Dog/Fox confusion.',
  },
  {
    id: 'triage-4x4',
    name: '4x4 Medical Triage',
    size: 4,
    labels: ['Critical', 'Urgent', 'Standard', 'Low'],
    matrix: [
      [18, 3, 1, 0],
      [4, 34, 6, 1],
      [0, 7, 52, 9],
      [0, 1, 8, 66],
    ],
    description: 'Imbalanced 4-level ER triage comparing Macro vs Weighted F1.',
  },
] as const;

export const DEFAULT_LABELS_BY_SIZE: Readonly<Record<MatrixSize, readonly string[]>> = {
  2: ['Positive', 'Negative'],
  3: ['Cat', 'Dog', 'Fox'],
  4: ['Critical', 'Urgent', 'Standard', 'Low'],
};

export const DEFAULT_MATRICES_BY_SIZE: Readonly<Record<MatrixSize, readonly (readonly number[])[]>> = {
  2: [
    [42, 8],
    [6, 144],
  ],
  3: [
    [42, 6, 2],
    [5, 38, 7],
    [3, 9, 38],
  ],
  4: [
    [18, 3, 1, 0],
    [4, 34, 6, 1],
    [0, 7, 52, 9],
    [0, 1, 8, 66],
  ],
};

export const DEFAULT_PLAYGROUND_STATE: PlaygroundState = {
  mode: 'threshold',
  presetId: 'bank-fraud',
  threshold: 0.56,
  skill: 2.3,
  matrixSize: 2,
  matrix: DEFAULT_MATRICES_BY_SIZE[2],
  labels: DEFAULT_LABELS_BY_SIZE[2],
};

export function round2(v: number): number {
  return Number((Number.isFinite(v) ? v : 0).toFixed(2));
}

export function round4(v: number): number {
  return Number((Number.isFinite(v) ? v : 0).toFixed(4));
}

export function formatPct(v: number, digits = 1): string {
  const safe = Number.isFinite(v) ? v : 0;
  return `${(safe * 100).toFixed(digits)}%`;
}

export function formatScore(v: number, digits = 3): string {
  const safe = Number.isFinite(v) ? v : 0;
  return safe.toFixed(digits);
}

function clampInt(n: number): number {
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(9999999, Math.round(n)));
}

function safeDiv(num: number, den: number): { value: number; zero: boolean } {
  if (!Number.isFinite(den) || den <= 0) {
    return { value: 0, zero: true };
  }
  return { value: num / den, zero: false };
}

/**
 * Abramowitz & Stegun 7.1.26 rational approximation to erf(x)
 * Maximum absolute error < 1.5e-7.
 */
export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const p = 0.3275911;
  const t = 1 / (1 + p * ax);
  const poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
  const y = 1 - poly * Math.exp(-ax * ax);
  return sign * y;
}

export function normalCdf(x: number, mu: number, sigma: number): number {
  return 0.5 * (1 + erf((x - mu) / (sigma * Math.SQRT2)));
}

export function normalPdf(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

export function getScenarioPreset(id: ScenarioId): ThresholdScenarioPreset {
  return THRESHOLD_SCENARIOS.find((s) => s.id === id) ?? THRESHOLD_SCENARIOS[0];
}

/**
 * Computes all standard binary confusion matrix metrics with safe
 * divide-by-zero handling and substituted formula strings.
 */
export function computeBinaryMetrics(
  rawTp: number,
  rawFp: number,
  rawFn: number,
  rawTn: number,
): BinaryMetrics {
  const tp = clampInt(rawTp);
  const fp = clampInt(rawFp);
  const fn = clampInt(rawFn);
  const tn = clampInt(rawTn);

  const total = tp + fp + fn + tn;
  const actualPositives = tp + fn;
  const actualNegatives = tn + fp;
  const predictedPositives = tp + fp;
  const predictedNegatives = tn + fn;

  const prevalenceRes = safeDiv(actualPositives, total);
  const accuracyRes = safeDiv(tp + tn, total);
  const precisionRes = safeDiv(tp, predictedPositives);
  const recallRes = safeDiv(tp, actualPositives);
  const specificityRes = safeDiv(tn, actualNegatives);
  const fprRes = safeDiv(fp, actualNegatives);
  const fnrRes = safeDiv(fn, actualPositives);
  const npvRes = safeDiv(tn, predictedNegatives);

  const balAccZero = actualPositives === 0 || actualNegatives === 0;
  const balancedAccuracy =
    actualPositives > 0 && actualNegatives > 0
      ? 0.5 * (recallRes.value + specificityRes.value)
      : actualPositives > 0
        ? recallRes.value
        : actualNegatives > 0
          ? specificityRes.value
          : 0;

  const f1Res = safeDiv(2 * tp, 2 * tp + fp + fn);
  const f05Res = safeDiv(5 * tp, 5 * tp + fn + 4 * fp);
  const f2Res = safeDiv(5 * tp, 5 * tp + 4 * fn + fp);

  const mccDenProd = predictedPositives * actualPositives * actualNegatives * predictedNegatives;
  const mccDen = Math.sqrt(mccDenProd);
  const mccZero = mccDen <= 0;
  const mcc = mccZero ? 0 : (tp * tn - fp * fn) / mccDen;

  const po = total > 0 ? (tp + tn) / total : 0;
  const pe =
    total > 0
      ? (predictedPositives * actualPositives + predictedNegatives * actualNegatives) /
        (total * total)
      : 0;
  const kappaZero = total === 0 || Math.abs(1 - pe) <= 1e-12;
  const kappa = kappaZero ? 0 : (po - pe) / (1 - pe);

  const zeroDenominators: Record<BinaryMetricKey, boolean> = {
    precision: precisionRes.zero,
    recall: recallRes.zero,
    f1: f1Res.zero,
    accuracy: accuracyRes.zero,
    specificity: specificityRes.zero,
    fpr: fprRes.zero,
    fnr: fnrRes.zero,
    npv: npvRes.zero,
    balancedAccuracy: balAccZero,
    f05: f05Res.zero,
    f2: f2Res.zero,
    mcc: mccZero,
    kappa: kappaZero,
  };

  const formulas: Record<BinaryMetricKey, MetricFormulaText> = {
    precision: {
      symbolic: 'TP / (TP + FP)',
      substituted: `${tp} / (${tp} + ${fp})`,
    },
    recall: {
      symbolic: 'TP / (TP + FN)',
      substituted: `${tp} / (${tp} + ${fn})`,
    },
    f1: {
      symbolic: '2·TP / (2·TP + FP + FN)',
      substituted: `2×${tp} / (2×${tp} + ${fp} + ${fn})`,
    },
    accuracy: {
      symbolic: '(TP + TN) / N',
      substituted: `(${tp} + ${tn}) / ${total}`,
    },
    specificity: {
      symbolic: 'TN / (TN + FP)',
      substituted: `${tn} / (${tn} + ${fp})`,
    },
    fpr: {
      symbolic: 'FP / (FP + TN)',
      substituted: `${fp} / (${fp} + ${tn})`,
    },
    fnr: {
      symbolic: 'FN / (FN + TP)',
      substituted: `${fn} / (${fn} + ${tp})`,
    },
    npv: {
      symbolic: 'TN / (TN + FN)',
      substituted: `${tn} / (${tn} + ${fn})`,
    },
    balancedAccuracy: {
      symbolic: '(TPR + TNR) / 2',
      substituted: `(${formatPct(recallRes.value)} + ${formatPct(specificityRes.value)}) / 2`,
    },
    f05: {
      symbolic: '5·TP / (5·TP + 4·FP + FN)',
      substituted: `5×${tp} / (5×${tp} + 4×${fp} + ${fn})`,
    },
    f2: {
      symbolic: '5·TP / (5·TP + FP + 4·FN)',
      substituted: `5×${tp} / (5×${tp} + ${fp} + 4×${fn})`,
    },
    mcc: {
      symbolic: '(TP·TN - FP·FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))',
      substituted: `(${tp}×${tn} - ${fp}×${fn}) / sqrt(${predictedPositives}×${actualPositives}×${actualNegatives}×${predictedNegatives})`,
    },
    kappa: {
      symbolic: '(p_o - p_e) / (1 - p_e)',
      substituted: `(${po.toFixed(3)} - ${pe.toFixed(3)}) / (1 - ${pe.toFixed(3)})`,
    },
  };

  return {
    tp,
    fp,
    fn,
    tn,
    total,
    actualPositives,
    actualNegatives,
    predictedPositives,
    predictedNegatives,
    prevalence: round4(prevalenceRes.value),
    accuracy: round4(accuracyRes.value),
    balancedAccuracy: round4(balancedAccuracy),
    precision: round4(precisionRes.value),
    recall: round4(recallRes.value),
    specificity: round4(specificityRes.value),
    f1: round4(f1Res.value),
    f05: round4(f05Res.value),
    f2: round4(f2Res.value),
    fpr: round4(fprRes.value),
    fnr: round4(fnrRes.value),
    npv: round4(npvRes.value),
    mcc: round4(mcc),
    kappa: round4(kappa),
    zeroDenominators,
    formulas,
  };
}

/**
 * Computes multi-class metrics for any 2x2, 3x3, or 4x4 matrix where
 * rows = Actual class and columns = Predicted class.
 */
export function computeMultiClassMetrics(
  rawMatrix: readonly (readonly number[])[],
  rawLabels: readonly string[],
): MultiClassMetrics {
  const rawSize = rawMatrix.length;
  const size: MatrixSize = rawSize === 4 ? 4 : rawSize === 3 ? 3 : 2;
  const matrix: number[][] = Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) => clampInt(rawMatrix[r]?.[c] ?? 0)),
  );
  const labels = Array.from(
    { length: size },
    (_, i) => rawLabels[i]?.trim() || `Class ${i + 1}`,
  );

  let total = 0;
  let correct = 0;
  const rowSums = new Array<number>(size).fill(0);
  const colSums = new Array<number>(size).fill(0);

  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const val = matrix[r][c];
      total += val;
      rowSums[r] += val;
      colSums[c] += val;
      if (r === c) correct += val;
    }
  }

  const perClass: PerClassMetrics[] = [];
  let sumP = 0;
  let sumR = 0;
  let sumF1 = 0;
  let weightedPNum = 0;
  let weightedRNum = 0;
  let weightedF1Num = 0;
  let recallActiveClasses = 0;
  let recallActiveSum = 0;

  for (let i = 0; i < size; i++) {
    const tp = matrix[i][i];
    const fp = colSums[i] - tp;
    const fn = rowSums[i] - tp;
    const tn = total - tp - fp - fn;
    const support = rowSums[i];
    const predicted = colSums[i];

    const pRes = safeDiv(tp, predicted);
    const rRes = safeDiv(tp, support);
    const f1Res = safeDiv(2 * tp, 2 * tp + fp + fn);

    sumP += pRes.value;
    sumR += rRes.value;
    sumF1 += f1Res.value;

    weightedPNum += support * pRes.value;
    weightedRNum += support * rRes.value;
    weightedF1Num += support * f1Res.value;

    if (support > 0) {
      recallActiveClasses += 1;
      recallActiveSum += rRes.value;
    }

    perClass.push({
      index: i,
      label: labels[i],
      tp,
      fp,
      fn,
      tn,
      support,
      predicted,
      precision: round4(pRes.value),
      recall: round4(rRes.value),
      f1: round4(f1Res.value),
      zeroPrecision: pRes.zero,
      zeroRecall: rRes.zero,
      zeroF1: f1Res.zero,
      precisionFormula: `${tp} / (${tp} + ${fp})`,
      recallFormula: `${tp} / (${tp} + ${fn})`,
      f1Formula: `2×${tp} / (2×${tp} + ${fp} + ${fn})`,
    });
  }

  const accuracy = total > 0 ? correct / total : 0;
  const balancedAccuracy =
    recallActiveClasses > 0 ? recallActiveSum / recallActiveClasses : 0;

  // Gorodkin multi-class MCC (matches scikit-learn matthews_corrcoef)
  let sumPt = 0;
  let sumP2 = 0;
  let sumT2 = 0;
  for (let k = 0; k < size; k++) {
    sumPt += colSums[k] * rowSums[k];
    sumP2 += colSums[k] * colSums[k];
    sumT2 += rowSums[k] * rowSums[k];
  }
  const mccNum = correct * total - sumPt;
  const mccDen = Math.sqrt(
    Math.max(0, (total * total - sumP2) * (total * total - sumT2)),
  );
  const mcc = mccDen > 0 ? mccNum / mccDen : 0;

  // Multi-class Cohen's Kappa
  const pe = total > 0 ? sumPt / (total * total) : 0;
  const kappa = total > 0 && Math.abs(1 - pe) > 1e-12 ? (accuracy - pe) / (1 - pe) : 0;

  return {
    size,
    total,
    correct,
    accuracy: round4(accuracy),
    balancedAccuracy: round4(balancedAccuracy),
    macroPrecision: round4(sumP / size),
    macroRecall: round4(sumR / size),
    macroF1: round4(sumF1 / size),
    microPrecision: round4(accuracy),
    microRecall: round4(accuracy),
    microF1: round4(accuracy),
    weightedPrecision: round4(total > 0 ? weightedPNum / total : 0),
    weightedRecall: round4(total > 0 ? weightedRNum / total : 0),
    weightedF1: round4(total > 0 ? weightedF1Num / total : 0),
    mcc: round4(mcc),
    kappa: round4(kappa),
    perClass,
  };
}

/**
 * Truncated Gaussian class-conditional score model on [0, 1].
 * Keeps smooth bell curves cleanly bounded inside [0, 1] while preserving
 * exact binormal separation d' = (mu1 - mu0) / sigma.
 */
const SCORE_SIGMA = 0.11;

function truncatedNormalCdf(x: number, mu: number, sigma: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const c0 = normalCdf(0, mu, sigma);
  const c1 = normalCdf(1, mu, sigma);
  const span = c1 - c0;
  if (span <= 1e-12) return x >= mu ? 1 : 0;
  return Math.max(0, Math.min(1, (normalCdf(x, mu, sigma) - c0) / span));
}

function truncatedNormalPdf(x: number, mu: number, sigma: number): number {
  if (x < 0 || x > 1) return 0;
  const span = normalCdf(1, mu, sigma) - normalCdf(0, mu, sigma);
  if (span <= 1e-12) return 0;
  return normalPdf(x, mu, sigma) / span;
}

function scoreDistributionParams(skillDPrime: number): {
  muNeg: number;
  muPos: number;
  sigma: number;
} {
  const clampedSkill = Math.max(0.4, Math.min(3.6, skillDPrime));
  const halfGap = (clampedSkill * SCORE_SIGMA) / 2;
  return {
    muNeg: 0.5 - halfGap,
    muPos: 0.5 + halfGap,
    sigma: SCORE_SIGMA,
  };
}

function countsAtThreshold(
  scenario: ThresholdScenarioPreset,
  threshold: number,
  muNeg: number,
  muPos: number,
  sigma: number,
): {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  tprSmooth: number;
  fprSmooth: number;
  precSmooth: number;
} {
  const t = Math.max(0.01, Math.min(0.99, threshold));
  const tprSmooth = 1 - truncatedNormalCdf(t, muPos, sigma);
  const fprSmooth = 1 - truncatedNormalCdf(t, muNeg, sigma);

  const actualPos = Math.round(scenario.sampleSize * scenario.prevalence);
  const actualNeg = scenario.sampleSize - actualPos;

  const tp = Math.max(0, Math.min(actualPos, Math.round(actualPos * tprSmooth)));
  const fn = actualPos - tp;
  const fp = Math.max(0, Math.min(actualNeg, Math.round(actualNeg * fprSmooth)));
  const tn = actualNeg - fp;

  const posMass = scenario.prevalence * tprSmooth;
  const negMass = (1 - scenario.prevalence) * fprSmooth;
  const precSmooth =
    posMass + negMass > 1e-12 ? posMass / (posMass + negMass) : 1;

  return { tp, fp, fn, tn, tprSmooth, fprSmooth, precSmooth };
}

/**
 * Finds the threshold in [0.02, 0.98] (0.01 grid) that maximizes the exact
 * displayed binary F1 score, breaking ties by smooth analytical F1.
 */
export function findOptimalF1Threshold(
  scenario: ThresholdScenarioPreset,
  skillDPrime: number,
): { threshold: number; f1: number } {
  const { muNeg, muPos, sigma } = scoreDistributionParams(skillDPrime);
  let bestThreshold = 0.5;
  let bestDiscreteF1 = -1;
  let bestSmoothF1 = -1;

  for (let i = 2; i <= 98; i++) {
    const t = i / 100;
    const { tp, fp, fn, tn, tprSmooth, precSmooth } = countsAtThreshold(
      scenario,
      t,
      muNeg,
      muPos,
      sigma,
    );
    const discreteF1 = computeBinaryMetrics(tp, fp, fn, tn).f1;
    const smoothF1 =
      tprSmooth + precSmooth > 1e-12
        ? (2 * tprSmooth * precSmooth) / (tprSmooth + precSmooth)
        : 0;

    if (
      discreteF1 > bestDiscreteF1 + 1e-9 ||
      (Math.abs(discreteF1 - bestDiscreteF1) <= 1e-9 && smoothF1 > bestSmoothF1)
    ) {
      bestDiscreteF1 = discreteF1;
      bestSmoothF1 = smoothF1;
      bestThreshold = t;
    }
  }

  return {
    threshold: round2(bestThreshold),
    f1: round4(Math.max(0, bestDiscreteF1)),
  };
}

function buildCoachVerdict(
  scenario: ThresholdScenarioPreset,
  metrics: BinaryMetrics,
  rocAuc: number,
  prAuc: number,
  threshold: number,
  optimalF1Threshold: number,
): { tone: 'warning' | 'good' | 'info'; headline: string; detail: string } {
  const accPct = formatPct(metrics.accuracy);
  const recPct = formatPct(metrics.recall);
  const precPct = formatPct(metrics.precision);
  const f1Str = metrics.f1.toFixed(2);
  const posLower = scenario.positiveLabel.toLowerCase();
  const cutoffPct = Math.round(threshold * 100);
  const bestPct = Math.round(optimalF1Threshold * 100);

  // Accuracy Paradox detection on imbalanced scenarios
  if (scenario.prevalence <= 0.1 && metrics.accuracy >= 0.94 && metrics.recall <= 0.25) {
    return {
      tone: 'warning',
      headline: 'Accuracy Paradox Alert',
      detail: `Blocking almost nothing hits ${accPct} accuracy, yet ${metrics.fn} of ${metrics.actualPositives} real ${posLower} cases slip right past (Recall = ${recPct}, F1 = ${f1Str}). Slide the cutoff left toward ${bestPct}% or click Best Balance.`,
    };
  }

  // Zero predicted positives
  if (metrics.predictedPositives === 0) {
    return {
      tone: 'warning',
      headline: 'Cutoff Too High: Zero Alerts',
      detail: `At a ${cutoffPct}% cutoff, nothing triggers the alarm (0 caught, 0 false alarms), so all ${metrics.actualPositives} real ${posLower} cases are missed. Drag the purple cutoff line left to start catching them.`,
    };
  }

  // Very low precision / alarm fatigue
  if (metrics.precision < 0.25 && metrics.recall >= 0.7) {
    return {
      tone: 'warning',
      headline: 'Catching Most Cases, Many False Alarms',
      detail: `You catch ${metrics.tp} of ${metrics.actualPositives} real ${posLower} cases (${recPct} Recall), but ${metrics.fp} false alarms pull Precision down to ${precPct}. Slide the cutoff right if too many false alarms overwhelm your team.`,
    };
  }

  // Cancer screening safety check
  if (scenario.id === 'cancer-screening' && metrics.recall >= 0.88) {
    return {
      tone: 'good',
      headline: 'High-Safety Screening Zone',
      detail: `You catch ${metrics.tp} of ${metrics.actualPositives} malignant scans (${recPct} Recall, only ${metrics.fn} missed) while flagging ${metrics.fp} healthy scans for follow-up checks (Precision = ${precPct}, F1 = ${f1Str}).`,
    };
  }

  // Spam filter precision check
  if (scenario.id === 'spam-filter' && metrics.precision >= 0.9 && metrics.recall >= 0.55) {
    return {
      tone: 'good',
      headline: 'Inbox-Safe Precision Zone',
      detail: `${precPct} of flagged messages are true spam (only ${metrics.fp} real emails mistakenly filtered) while still blocking ${recPct} of incoming spam (F1 = ${f1Str}).`,
    };
  }

  // Near optimal F1 sweet spot
  if (Math.abs(threshold - optimalF1Threshold) <= 0.04) {
    return {
      tone: 'good',
      headline: 'Smart Balance (Near Peak F1)',
      detail: `At a ${cutoffPct}% cutoff, you catch ${metrics.tp} of ${metrics.actualPositives} ${posLower} cases (${recPct} Recall) with ${precPct} Precision (F1 = ${f1Str}, ROC-AUC = ${rocAuc.toFixed(2)}, PR-AUC = ${prAuc.toFixed(2)}).`,
    };
  }

  return {
    tone: 'info',
    headline: 'Live Cutoff Tradeoff',
    detail: `At a ${cutoffPct}% cutoff, you catch ${metrics.tp} of ${metrics.actualPositives} ${posLower} cases (${recPct} Recall) with ${metrics.fp} false alarms (${precPct} Precision, F1 = ${f1Str}). Best F1 sits near ${bestPct}%.`,
  };
}

/**
 * Runs the complete analytical Threshold Theatre calculation for a given
 * scenario, threshold tau in [0.01, 0.99], and model separation skill d'.
 */
export function computeThresholdScenario(
  scenarioId: ScenarioId,
  rawThreshold: number,
  rawSkill: number,
): ThresholdScenarioResult {
  const scenario = getScenarioPreset(scenarioId);
  const threshold = round2(Math.max(0.01, Math.min(0.99, rawThreshold)));
  const skill = round2(Math.max(0.4, Math.min(3.6, rawSkill)));
  const { muNeg, muPos, sigma } = scoreDistributionParams(skill);

  // 1. Exact density curve (101 points across [0, 1])
  const densityCurve: DensityPoint[] = [];
  let maxDensity = 0.001;
  for (let i = 0; i <= 100; i++) {
    const score = round2(i / 100);
    const negDensity = round4(truncatedNormalPdf(score, muNeg, sigma));
    const posDensity = round4(truncatedNormalPdf(score, muPos, sigma));
    if (negDensity > maxDensity) maxDensity = negDensity;
    if (posDensity > maxDensity) maxDensity = posDensity;
    densityCurve.push({ score, negDensity, posDensity });
  }

  // 2. Exact 101-point ROC & PR curves sweeping threshold from 1.00 down to 0.00
  const rocCurve: RocPoint[] = [];
  const prCurve: PrPoint[] = [];

  for (let i = 100; i >= 0; i--) {
    const t = i / 100;
    const tpr = i === 100 ? 0 : i === 0 ? 1 : 1 - truncatedNormalCdf(t, muPos, sigma);
    const fpr = i === 100 ? 0 : i === 0 ? 1 : 1 - truncatedNormalCdf(t, muNeg, sigma);
    const posMass = scenario.prevalence * tpr;
    const negMass = (1 - scenario.prevalence) * fpr;
    const precision =
      i === 100
        ? 1
        : posMass + negMass > 1e-12
          ? posMass / (posMass + negMass)
          : scenario.prevalence;

    rocCurve.push({
      threshold: round2(t),
      fpr: round4(fpr),
      tpr: round4(tpr),
    });
    prCurve.push({
      threshold: round2(t),
      recall: round4(tpr),
      precision: round4(precision),
    });
  }

  // Trapezoidal ROC-AUC & PR-AUC
  let rocAucSum = 0;
  let prAucSum = 0;
  for (let i = 0; i < rocCurve.length - 1; i++) {
    const dxRoc = rocCurve[i + 1].fpr - rocCurve[i].fpr;
    rocAucSum += dxRoc * 0.5 * (rocCurve[i].tpr + rocCurve[i + 1].tpr);

    const dxPr = prCurve[i + 1].recall - prCurve[i].recall;
    prAucSum += dxPr * 0.5 * (prCurve[i].precision + prCurve[i + 1].precision);
  }
  const rocAuc = round4(Math.max(0, Math.min(1, rocAucSum)));
  const prAuc = round4(Math.max(0, Math.min(1, prAucSum)));

  // 3. Exact integer confusion matrix at current threshold
  const active = countsAtThreshold(scenario, threshold, muNeg, muPos, sigma);
  const metrics = computeBinaryMetrics(active.tp, active.fp, active.fn, active.tn);

  // 4. Optimal F1 threshold
  const opt = findOptimalF1Threshold(scenario, skill);

  // 5. Coach verdict
  const coachVerdict = buildCoachVerdict(
    scenario,
    metrics,
    rocAuc,
    prAuc,
    threshold,
    opt.threshold,
  );

  return {
    scenario,
    threshold,
    skill,
    tp: active.tp,
    fp: active.fp,
    fn: active.fn,
    tn: active.tn,
    metrics,
    activeRocPoint: {
      threshold,
      fpr: round4(active.fprSmooth),
      tpr: round4(active.tprSmooth),
    },
    activePrPoint: {
      threshold,
      recall: round4(active.tprSmooth),
      precision: round4(active.precSmooth),
    },
    densityCurve,
    maxDensity: round4(maxDensity),
    rocCurve,
    prCurve,
    rocAuc,
    prAuc,
    optimalF1Threshold: opt.threshold,
    optimalF1Score: opt.f1,
    coachVerdict,
  };
}

/**
 * Parses a pasted Python/NumPy 2D list, CSV block, or whitespace table
 * into a validated 2x2, 3x3, or 4x4 non-negative integer confusion matrix.
 */
export function parseMatrixInput(raw: string): ParseMatrixResult {
  const trimmed = raw.trim();
  if (!trimmed) {
    return {
      ok: false,
      error: 'Paste a 2x2, 3x3, or 4x4 matrix such as [[50, 10], [5, 100]] or CSV rows.',
    };
  }

  // Strip common wrappers like np.array(...) or array(...)
  const unwrapped = trimmed
    .replace(/^(?:np\.)?array\s*\(/i, '')
    .replace(/\)\s*$/, '')
    .trim();

  let rows: string[][] = [];

  // Branch 1: Nested bracket notation [[...], [...]] or NumPy [[50 10]\n [5 100]]
  if (unwrapped.includes('[')) {
    const rowMatches = [...unwrapped.matchAll(/\[([^\[\]]+)\]/g)];
    if (rowMatches.length >= 2) {
      rows = rowMatches
        .map((m) =>
          m[1]
            .trim()
            .split(/[\s,;]+/)
            .filter(Boolean),
        )
        .filter((r) => r.length > 0);
    }
  }

  // Branch 2: Line-delimited CSV, TSV, or space-separated rows
  if (rows.length === 0) {
    const lines = unwrapped
      .split(/\r?\n|;/)
      .map((l) => l.trim())
      .filter(Boolean);
    rows = lines
      .map((l) =>
        l
          .replace(/^[\[\(]+|[\]\)]+$/g, '')
          .trim()
          .split(/[\s,]+/)
          .filter(Boolean),
      )
      .filter((r) => r.length > 0);
  }

  const rowCount = rows.length;
  if (rowCount < 2 || rowCount > 4) {
    return {
      ok: false,
      error: `Found ${rowCount} row${rowCount === 1 ? '' : 's'}. Paste a square 2x2, 3x3, or 4x4 matrix.`,
    };
  }

  const parsed: number[][] = [];
  for (let r = 0; r < rowCount; r++) {
    if (rows[r].length !== rowCount) {
      return {
        ok: false,
        error: `Row ${r + 1} has ${rows[r].length} values, expected ${rowCount} to match a ${rowCount}x${rowCount} square matrix.`,
      };
    }
    const numRow: number[] = [];
    for (let c = 0; c < rowCount; c++) {
      const token = rows[r][c];
      if (!/^\d+$/.test(token)) {
        return {
          ok: false,
          error: `Invalid count "${token}" at row ${r + 1}, column ${c + 1}. Use non-negative whole integers.`,
        };
      }
      numRow.push(clampInt(Number(token)));
    }
    parsed.push(numRow);
  }

  return {
    ok: true,
    size: rowCount as MatrixSize,
    matrix: parsed,
  };
}

/**
 * Generates a copy-ready Python scikit-learn snippet matching the exact
 * confusion matrix counts and class labels.
 */
export function generateSklearnSnippet(
  matrix: readonly (readonly number[])[],
  labels: readonly string[],
): string {
  const size = matrix.length;
  const safeLabels = Array.from({ length: size }, (_, i) =>
    (labels[i]?.trim() || `Class ${i + 1}`).replace(/\\/g, '\\\\').replace(/"/g, '\\"'),
  );
  const labelList = safeLabels.map((l) => `"${l}"`).join(', ');
  const matrixRows = matrix
    .map((row) => `    [${row.map((v) => clampInt(v)).join(', ')}],`)
    .join('\n');

  if (size === 2) {
    return [
      'import numpy as np',
      'from sklearn.metrics import (',
      '    accuracy_score,',
      '    classification_report,',
      '    confusion_matrix,',
      '    f1_score,',
      '    matthews_corrcoef,',
      '    precision_score,',
      '    recall_score,',
      ')',
      '',
      '# Rows = Actual, Columns = Predicted (index 0 = Positive class)',
      `labels = [${labelList}]`,
      'cm = np.array([',
      matrixRows,
      '])',
      '',
      '# Reconstruct y_true and y_pred from counts',
      'y_true = np.repeat(np.arange(len(labels)), cm.sum(axis=1))',
      'y_pred = np.concatenate([np.repeat(np.arange(len(labels)), row) for row in cm])',
      '',
      'print("Confusion Matrix:\\n", confusion_matrix(y_true, y_pred, labels=[0, 1]))',
      'print(classification_report(y_true, y_pred, labels=[0, 1], target_names=labels, digits=4, zero_division=0))',
      'print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")',
      'print(f"Precision: {precision_score(y_true, y_pred, pos_label=0, zero_division=0):.4f}")',
      'print(f"Recall:    {recall_score(y_true, y_pred, pos_label=0, zero_division=0):.4f}")',
      'print(f"F1 Score:  {f1_score(y_true, y_pred, pos_label=0, zero_division=0):.4f}")',
      'print(f"MCC:       {matthews_corrcoef(y_true, y_pred):.4f}")',
    ].join('\n');
  }

  return [
    'import numpy as np',
    'from sklearn.metrics import (',
    '    accuracy_score,',
    '    classification_report,',
    '    confusion_matrix,',
    '    f1_score,',
    '    matthews_corrcoef,',
    ')',
    '',
    '# Rows = Actual, Columns = Predicted',
    `labels = [${labelList}]`,
    'cm = np.array([',
    matrixRows,
    '])',
    '',
    '# Reconstruct y_true and y_pred from counts',
    'y_true = np.repeat(np.arange(len(labels)), cm.sum(axis=1))',
    'y_pred = np.concatenate([np.repeat(np.arange(len(labels)), row) for row in cm])',
    '',
    'idx = list(range(len(labels)))',
    'print("Confusion Matrix:\\n", confusion_matrix(y_true, y_pred, labels=idx))',
    'print(classification_report(y_true, y_pred, labels=idx, target_names=labels, digits=4, zero_division=0))',
    'print(f"Accuracy:    {accuracy_score(y_true, y_pred):.4f}")',
    'print(f"Macro F1:    {f1_score(y_true, y_pred, average=\'macro\', zero_division=0):.4f}")',
    'print(f"Micro F1:    {f1_score(y_true, y_pred, average=\'micro\', zero_division=0):.4f}")',
    'print(f"Weighted F1: {f1_score(y_true, y_pred, average=\'weighted\', zero_division=0):.4f}")',
    'print(f"MCC:         {matthews_corrcoef(y_true, y_pred):.4f}")',
  ].join('\n');
}

/**
 * Serializes current playground state into compact URL query parameters.
 */
export function serializePlaygroundToQuery(state: PlaygroundState): string {
  const params = new URLSearchParams();
  params.set('mode', state.mode);

  if (state.mode === 'threshold') {
    params.set('preset', state.presetId);
    params.set('t', state.threshold.toFixed(2));
    params.set('skill', state.skill.toFixed(2));
  } else {
    params.set('size', String(state.matrixSize));
    const flat = state.matrix
      .slice(0, state.matrixSize)
      .flatMap((row) => row.slice(0, state.matrixSize).map((v) => String(clampInt(v))));
    params.set('vals', flat.join(','));
    const defaults = DEFAULT_LABELS_BY_SIZE[state.matrixSize];
    const cleanLabels = state.labels.slice(0, state.matrixSize).map((l, i) => l.trim() || defaults[i]);
    const isDefaultLabels = cleanLabels.every((l, i) => l === defaults[i]);
    if (!isDefaultLabels) {
      params.set('labels', cleanLabels.join(','));
    }
  }

  return params.toString();
}

/**
 * Parses URL search parameters back into a validated PlaygroundState.
 */
export function parsePlaygroundFromSearch(search: string): PlaygroundState {
  const params = new URLSearchParams(search);
  const rawMode = params.get('mode');
  const mode: PlaygroundMode = rawMode === 'matrix' ? 'matrix' : 'threshold';

  const rawPreset = params.get('preset');
  const validPreset = THRESHOLD_SCENARIOS.find((s) => s.id === rawPreset);
  const preset = validPreset ?? THRESHOLD_SCENARIOS[0];

  const rawT = params.get('t');
  const parsedT = rawT !== null && rawT.trim() !== '' ? Number(rawT) : Number.NaN;
  const threshold = Number.isFinite(parsedT)
    ? round2(Math.max(0.01, Math.min(0.99, parsedT)))
    : preset.defaultThreshold;

  const rawSkill = params.get('skill');
  const parsedSkill =
    rawSkill !== null && rawSkill.trim() !== '' ? Number(rawSkill) : Number.NaN;
  const skill = Number.isFinite(parsedSkill)
    ? round2(Math.max(0.4, Math.min(3.6, parsedSkill)))
    : preset.defaultSkill;

  const rawSizeParam = params.get('size');
  const rawSize =
    rawSizeParam !== null && rawSizeParam.trim() !== '' ? Number(rawSizeParam) : 2;
  const matrixSize: MatrixSize = rawSize === 4 ? 4 : rawSize === 3 ? 3 : 2;

  let matrix: readonly (readonly number[])[] = DEFAULT_MATRICES_BY_SIZE[matrixSize];
  const rawVals = params.get('vals');
  if (rawVals) {
    const parts = rawVals.split(',').map((s) => Number(s.trim()));
    if (
      parts.length === matrixSize * matrixSize &&
      parts.every((n) => Number.isFinite(n) && n >= 0)
    ) {
      matrix = Array.from({ length: matrixSize }, (_, r) =>
        parts.slice(r * matrixSize, (r + 1) * matrixSize).map((v) => clampInt(v)),
      );
    }
  }

  let labels: readonly string[] = DEFAULT_LABELS_BY_SIZE[matrixSize];
  const rawLabels = params.get('labels');
  if (rawLabels) {
    const parts = rawLabels.split(',').map((s) => s.trim().slice(0, 18));
    if (parts.length === matrixSize && parts.every((l) => l.length > 0)) {
      labels = parts;
    }
  }

  return {
    mode,
    presetId: preset.id,
    threshold,
    skill,
    matrixSize,
    matrix,
    labels,
  };
}
