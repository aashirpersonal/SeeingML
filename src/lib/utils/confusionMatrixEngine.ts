// Copyright (c) 2026 Muhammad Aashir Irshad (SeeingML). All Rights Reserved.
// Proprietary & excluded from the MIT License. See LICENSE-TOOLS for terms.
// Unauthorized copying, redistribution, or derivative use is prohibited.

/**
 * Pure classification metrics, Wilson 95% confidence intervals, medical
 * diagnostic ratios (LR+, LR-, Youden's J), multi-class N x N analysis,
 * analytical Threshold Theatre, exact empirical ROC / PR curve engine for
 * real (y_true, y_score) data, (y_true, y_pred) matrix builder, sklearn
 * snippet generator, Markdown/CSV report exporters, and URL state serializer.
 *
 * Deterministic, zero React or DOM imports.
 */

export type PlaygroundMode = 'matrix' | 'threshold';
export type CalculatorInputTab = 'counts' | 'preds' | 'scores';
export type ActualAxis = 'rows' | 'cols';
export type MatrixSize = 2 | 3 | 4;

export type ScenarioId =
  | 'bank-fraud'
  | 'cancer-screening'
  | 'spam-filter'
  | 'balanced-lab';

export type BinaryMetricKey =
  | 'precision'
  | 'recall'
  | 'specificity'
  | 'f1'
  | 'accuracy'
  | 'fpr'
  | 'fnr'
  | 'npv'
  | 'prevalence'
  | 'lrPlus'
  | 'lrMinus'
  | 'youdenJ'
  | 'balancedAccuracy'
  | 'f05'
  | 'f2'
  | 'mcc'
  | 'kappa';

export interface MetricFormulaText {
  readonly symbolic: string;
  readonly substituted: string;
}

export interface WilsonInterval {
  readonly low: number;
  readonly high: number;
  readonly valid: boolean;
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
  readonly lrPlus: number;
  readonly lrPlusInfinite: boolean;
  readonly lrMinus: number;
  readonly lrMinusInfinite: boolean;
  readonly youdenJ: number;
  readonly mcc: number;
  readonly kappa: number;
  readonly zeroDenominators: Readonly<Record<BinaryMetricKey, boolean>>;
  readonly formulas: Readonly<Record<BinaryMetricKey, MetricFormulaText>>;
  readonly ci: {
    readonly accuracy: WilsonInterval;
    readonly precision: WilsonInterval;
    readonly recall: WilsonInterval;
    readonly specificity: WilsonInterval;
    readonly npv: WilsonInterval;
    readonly fpr: WilsonInterval;
    readonly fnr: WilsonInterval;
    readonly prevalence: WilsonInterval;
  };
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
  readonly accuracyCi: WilsonInterval;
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

export interface CutoffMarkerPoint {
  readonly threshold: number;
  readonly scoreValue: number;
  readonly fpr: number;
  readonly tpr: number;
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
  readonly bestF1Marker: CutoffMarkerPoint;
  readonly optimalYoudenThreshold: number;
  readonly optimalYoudenJ: number;
  readonly bestYoudenMarker: CutoffMarkerPoint;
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

export interface ScoreSample {
  readonly yTrue: 0 | 1;
  readonly yScore: number;
}

export interface ParseScoresResult {
  readonly ok: boolean;
  readonly samples?: readonly ScoreSample[];
  readonly positiveLabel?: string;
  readonly negativeLabel?: string;
  readonly minScore?: number;
  readonly maxScore?: number;
  readonly error?: string;
}

export interface EmpiricalScoreResult {
  readonly sampleCount: number;
  readonly positiveCount: number;
  readonly negativeCount: number;
  readonly prevalence: number;
  readonly minScore: number;
  readonly maxScore: number;
  readonly threshold: number;
  readonly tp: number;
  readonly fp: number;
  readonly fn: number;
  readonly tn: number;
  readonly metrics: BinaryMetrics;
  readonly rocCurve: readonly RocPoint[];
  readonly prCurve: readonly PrPoint[];
  readonly rocAuc: number;
  readonly prAuc: number;
  readonly activeRocPoint: RocPoint;
  readonly activePrPoint: PrPoint;
  readonly bestF1Marker: CutoffMarkerPoint;
  readonly bestYoudenMarker: CutoffMarkerPoint;
}

export interface ParsePredictionsResult {
  readonly ok: boolean;
  readonly size?: MatrixSize;
  readonly labels?: string[];
  readonly matrix?: number[][];
  readonly sampleCount?: number;
  readonly error?: string;
}

export interface ParseMatrixResult {
  readonly ok: boolean;
  readonly size?: MatrixSize;
  readonly matrix?: number[][];
  readonly error?: string;
}

export interface PlaygroundState {
  readonly mode: PlaygroundMode;
  readonly calcInputTab: CalculatorInputTab;
  readonly actualAxis: ActualAxis;
  readonly presetId: ScenarioId;
  readonly threshold: number;
  readonly skill: number;
  readonly matrixSize: MatrixSize;
  readonly matrix: readonly (readonly number[])[];
  readonly labels: readonly string[];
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
    costNote: 'Clean baseline where Accuracy, Balanced Accuracy, and F1 align closely near 50%.',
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
    id: 'diagnostic-test',
    name: 'Medical Test 2x2',
    size: 2,
    labels: ['Disease +', 'Disease -'],
    matrix: [
      [45, 10],
      [5, 40],
    ],
    description: 'Classic 100-patient diagnostic screening matrix (Sens 81.8%, Spec 88.9%).',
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

export const SCORE_SAMPLE_DATASETS = [
  {
    id: 'diagnostic-40',
    name: '40-Patient Diagnostic Test',
    description: 'Biomarker probability scores for 40 clinical patients (14 disease+, 26 disease-).',
    yTrue:
      '1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0',
    yScore:
      '0.96,0.92,0.89,0.85,0.81,0.77,0.72,0.68,0.63,0.58,0.51,0.44,0.36,0.22,0.74,0.65,0.54,0.48,0.42,0.39,0.35,0.31,0.29,0.26,0.24,0.21,0.19,0.18,0.16,0.15,0.13,0.12,0.11,0.09,0.08,0.07,0.06,0.05,0.04,0.02',
  },
  {
    id: 'fraud-50',
    name: '50-Tx Imbalanced Fraud (10%)',
    description: '5 real fraud alerts buried among 45 normal transactions.',
    yTrue:
      '1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0',
    yScore:
      '0.94,0.82,0.69,0.55,0.31,0.87,0.76,0.64,0.59,0.52,0.47,0.43,0.39,0.36,0.33,0.29,0.27,0.25,0.23,0.21,0.20,0.18,0.17,0.16,0.15,0.14,0.13,0.12,0.11,0.10,0.09,0.09,0.08,0.08,0.07,0.07,0.06,0.06,0.05,0.05,0.04,0.04,0.03,0.03,0.02,0.02,0.02,0.01,0.01,0.01',
  },
] as const;

export const PREDICTION_SAMPLE_DATASETS = [
  {
    id: 'binary-preds',
    name: 'Binary Labels (0/1)',
    yTrue: '1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0',
    yPred: '1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0',
  },
  {
    id: 'multiclass-preds',
    name: '3-Class Animals (Cat/Dog/Fox)',
    yTrue: 'Cat, Cat, Cat, Cat, Cat, Dog, Dog, Dog, Dog, Dog, Fox, Fox, Fox, Fox, Fox',
    yPred: 'Cat, Cat, Cat, Cat, Dog, Dog, Dog, Dog, Fox, Cat, Fox, Fox, Fox, Dog, Fox',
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

/**
 * Defaults directly to Calculator ("I Have My Numbers") so visitors
 * searching for a confusion matrix calculator can enter counts immediately,
 * while the Visual Sandbox hero card sits 1 click away.
 */
export const DEFAULT_PLAYGROUND_STATE: PlaygroundState = {
  mode: 'matrix',
  calcInputTab: 'counts',
  actualAxis: 'rows',
  presetId: 'bank-fraud',
  threshold: 0.56,
  skill: 2.3,
  matrixSize: 2,
  matrix: DEFAULT_MATRICES_BY_SIZE[2],
  labels: DEFAULT_LABELS_BY_SIZE[2],
};

export function round2(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.round((v + Math.sign(v) * 1e-12) * 100) / 100;
}

export function round4(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return Math.round((v + Math.sign(v) * 1e-12) * 10000) / 10000;
}

/**
 * Half-up decimal formatter avoiding IEEE-754 double-rounding drift
 * (e.g. 170/210 = 0.8095238... consistently formats as 81.0% and 0.810).
 */
export function formatPct(v: number, digits = 1): string {
  const safe = Number.isFinite(v) ? v * 100 : 0;
  const factor = 10 ** digits;
  const rounded = Math.round((safe + (safe >= 0 ? 1e-11 : -1e-11)) * factor) / factor;
  return `${rounded.toFixed(digits)}%`;
}

export function formatScore(v: number, digits = 3): string {
  const safe = Number.isFinite(v) ? v : 0;
  const factor = 10 ** digits;
  const rounded = Math.round((safe + (safe >= 0 ? 1e-11 : -1e-11)) * factor) / factor;
  return rounded.toFixed(digits);
}

export function formatRatio(v: number, isInfinite: boolean): string {
  if (isInfinite) return '∞';
  if (!Number.isFinite(v)) return '0.00';
  return v >= 100 ? v.toFixed(1) : v.toFixed(2);
}

export function formatCI(ci: WilsonInterval, digits = 1): string {
  if (!ci.valid) return 'n/a';
  return `${formatPct(ci.low, digits)} to ${formatPct(ci.high, digits)}`;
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
 * Exact 95% Wilson score confidence interval for a binomial proportion.
 */
export function computeWilsonCI(successes: number, trials: number): WilsonInterval {
  if (!Number.isFinite(trials) || trials <= 0 || successes < 0 || successes > trials) {
    return { low: 0, high: 0, valid: false };
  }
  const z = 1.959963984540054;
  const z2 = z * z;
  const p = successes / trials;
  const denom = 1 + z2 / trials;
  const center = (p + z2 / (2 * trials)) / denom;
  const half = (z * Math.sqrt((p * (1 - p)) / trials + z2 / (4 * trials * trials))) / denom;
  return {
    low: Math.max(0, center - half),
    high: Math.min(1, center + half),
    valid: true,
  };
}

/**
 * Transposes a display matrix into canonical [actual][predicted] orientation
 * when the user switches to "Columns = Actual" (medical / textbook style).
 */
export function normalizeMatrixToActualRows(
  displayMatrix: readonly (readonly number[])[],
  actualAxis: ActualAxis,
): number[][] {
  const n = displayMatrix.length;
  if (actualAxis === 'rows') {
    return Array.from({ length: n }, (_, r) =>
      Array.from({ length: n }, (_, c) => clampInt(displayMatrix[r]?.[c] ?? 0)),
    );
  }
  return Array.from({ length: n }, (_, actual) =>
    Array.from({ length: n }, (_, pred) => clampInt(displayMatrix[pred]?.[actual] ?? 0)),
  );
}

/**
 * Abramowitz & Stegun 7.1.26 rational approximation to erf(x).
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
 * Computes all standard ML + clinical diagnostic binary metrics with full
 * floating precision, safe divide-by-zero flags, substituted formula strings,
 * and Wilson 95% confidence intervals.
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

  // Medical likelihood ratios & Youden's J
  const lrPlusInfinite = fprRes.value === 0 && recallRes.value > 0;
  const lrPlusZero = actualPositives === 0 || actualNegatives === 0 || (fprRes.value === 0 && recallRes.value === 0);
  const lrPlus = lrPlusInfinite ? Infinity : fprRes.value > 0 ? recallRes.value / fprRes.value : 0;

  const lrMinusInfinite = specificityRes.value === 0 && fnrRes.value > 0;
  const lrMinusZero = actualPositives === 0 || actualNegatives === 0 || (specificityRes.value === 0 && fnrRes.value === 0);
  const lrMinus = lrMinusInfinite ? Infinity : specificityRes.value > 0 ? fnrRes.value / specificityRes.value : 0;

  const youdenJ = balAccZero ? 0 : recallRes.value + specificityRes.value - 1;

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
    specificity: specificityRes.zero,
    f1: f1Res.zero,
    accuracy: accuracyRes.zero,
    fpr: fprRes.zero,
    fnr: fnrRes.zero,
    npv: npvRes.zero,
    prevalence: prevalenceRes.zero,
    lrPlus: lrPlusZero,
    lrMinus: lrMinusZero,
    youdenJ: balAccZero,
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
    specificity: {
      symbolic: 'TN / (TN + FP)',
      substituted: `${tn} / (${tn} + ${fp})`,
    },
    f1: {
      symbolic: '2·TP / (2·TP + FP + FN)',
      substituted: `2×${tp} / (2×${tp} + ${fp} + ${fn})`,
    },
    accuracy: {
      symbolic: '(TP + TN) / N',
      substituted: `(${tp} + ${tn}) / ${total}`,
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
    prevalence: {
      symbolic: '(TP + FN) / N',
      substituted: `(${tp} + ${fn}) / ${total}`,
    },
    lrPlus: {
      symbolic: 'Sensitivity / (1 - Specificity)',
      substituted: `${formatPct(recallRes.value)} / ${formatPct(fprRes.value)}`,
    },
    lrMinus: {
      symbolic: '(1 - Sensitivity) / Specificity',
      substituted: `${formatPct(fnrRes.value)} / ${formatPct(specificityRes.value)}`,
    },
    youdenJ: {
      symbolic: 'Sensitivity + Specificity - 1',
      substituted: `${formatScore(recallRes.value)} + ${formatScore(specificityRes.value)} - 1`,
    },
    balancedAccuracy: {
      symbolic: '(Sens + Spec) / 2',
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
    prevalence: prevalenceRes.value,
    accuracy: accuracyRes.value,
    balancedAccuracy,
    precision: precisionRes.value,
    recall: recallRes.value,
    specificity: specificityRes.value,
    f1: f1Res.value,
    f05: f05Res.value,
    f2: f2Res.value,
    fpr: fprRes.value,
    fnr: fnrRes.value,
    npv: npvRes.value,
    lrPlus,
    lrPlusInfinite,
    lrMinus,
    lrMinusInfinite,
    youdenJ,
    mcc,
    kappa,
    zeroDenominators,
    formulas,
    ci: {
      accuracy: computeWilsonCI(tp + tn, total),
      precision: computeWilsonCI(tp, predictedPositives),
      recall: computeWilsonCI(tp, actualPositives),
      specificity: computeWilsonCI(tn, actualNegatives),
      npv: computeWilsonCI(tn, predictedNegatives),
      fpr: computeWilsonCI(fp, actualNegatives),
      fnr: computeWilsonCI(fn, actualPositives),
      prevalence: computeWilsonCI(actualPositives, total),
    },
  };
}

/**
 * Computes multi-class metrics for canonical [actual][predicted] 2x2, 3x3, or 4x4 matrices.
 * Keeps full floating precision so Accuracy (e.g. 81.0%) and Micro F1 (0.810) round consistently.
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
      precision: pRes.value,
      recall: rRes.value,
      f1: f1Res.value,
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

  const pe = total > 0 ? sumPt / (total * total) : 0;
  const kappa = total > 0 && Math.abs(1 - pe) > 1e-12 ? (accuracy - pe) / (1 - pe) : 0;

  return {
    size,
    total,
    correct,
    accuracy,
    accuracyCi: computeWilsonCI(correct, total),
    balancedAccuracy,
    macroPrecision: sumP / size,
    macroRecall: sumR / size,
    macroF1: sumF1 / size,
    microPrecision: accuracy,
    microRecall: accuracy,
    microF1: accuracy,
    weightedPrecision: total > 0 ? weightedPNum / total : 0,
    weightedRecall: total > 0 ? weightedRNum / total : 0,
    weightedF1: total > 0 ? weightedF1Num / total : 0,
    mcc,
    kappa,
    perClass,
  };
}

/**
 * Truncated Gaussian class-conditional score model on [0, 1].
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
  const precSmooth = posMass + negMass > 1e-12 ? posMass / (posMass + negMass) : 1;

  return { tp, fp, fn, tn, tprSmooth, fprSmooth, precSmooth };
}

export function findOptimalCutoffs(
  scenario: ThresholdScenarioPreset,
  skillDPrime: number,
): {
  bestF1: CutoffMarkerPoint;
  bestYouden: CutoffMarkerPoint;
} {
  const { muNeg, muPos, sigma } = scoreDistributionParams(skillDPrime);

  let bestF1Threshold = 0.5;
  let bestDiscreteF1 = -1;
  let bestSmoothF1 = -1;
  let bestF1Metrics = computeBinaryMetrics(0, 0, 0, 0);

  let bestYoudenThreshold = 0.5;
  let bestDiscreteYouden = -2;
  let bestSmoothYouden = -2;
  let bestYoudenMetrics = computeBinaryMetrics(0, 0, 0, 0);

  for (let i = 2; i <= 98; i++) {
    const t = i / 100;
    const { tp, fp, fn, tn, tprSmooth, fprSmooth, precSmooth } = countsAtThreshold(
      scenario,
      t,
      muNeg,
      muPos,
      sigma,
    );
    const m = computeBinaryMetrics(tp, fp, fn, tn);
    const smoothF1 =
      tprSmooth + precSmooth > 1e-12
        ? (2 * tprSmooth * precSmooth) / (tprSmooth + precSmooth)
        : 0;
    const smoothYouden = tprSmooth - fprSmooth;

    if (
      m.f1 > bestDiscreteF1 + 1e-9 ||
      (Math.abs(m.f1 - bestDiscreteF1) <= 1e-9 && smoothF1 > bestSmoothF1)
    ) {
      bestDiscreteF1 = m.f1;
      bestSmoothF1 = smoothF1;
      bestF1Threshold = t;
      bestF1Metrics = m;
    }

    if (
      m.youdenJ > bestDiscreteYouden + 1e-9 ||
      (Math.abs(m.youdenJ - bestDiscreteYouden) <= 1e-9 && smoothYouden > bestSmoothYouden)
    ) {
      bestDiscreteYouden = m.youdenJ;
      bestSmoothYouden = smoothYouden;
      bestYoudenThreshold = t;
      bestYoudenMetrics = m;
    }
  }

  return {
    bestF1: {
      threshold: round2(bestF1Threshold),
      scoreValue: bestF1Metrics.f1,
      fpr: bestF1Metrics.fpr,
      tpr: bestF1Metrics.recall,
      recall: bestF1Metrics.recall,
      precision: bestF1Metrics.zeroDenominators.precision ? 1 : bestF1Metrics.precision,
    },
    bestYouden: {
      threshold: round2(bestYoudenThreshold),
      scoreValue: bestYoudenMetrics.youdenJ,
      fpr: bestYoudenMetrics.fpr,
      tpr: bestYoudenMetrics.recall,
      recall: bestYoudenMetrics.recall,
      precision: bestYoudenMetrics.zeroDenominators.precision ? 1 : bestYoudenMetrics.precision,
    },
  };
}

export function findOptimalF1Threshold(
  scenario: ThresholdScenarioPreset,
  skillDPrime: number,
): { threshold: number; f1: number } {
  const { bestF1 } = findOptimalCutoffs(scenario, skillDPrime);
  return { threshold: bestF1.threshold, f1: bestF1.scoreValue };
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
  const f1Str = formatScore(metrics.f1, 2);
  const posLower = scenario.positiveLabel.toLowerCase();
  const cutoffPct = Math.round(threshold * 100);
  const bestPct = Math.round(optimalF1Threshold * 100);

  if (scenario.prevalence <= 0.1 && metrics.accuracy >= 0.94 && metrics.recall <= 0.25) {
    return {
      tone: 'warning',
      headline: 'Accuracy Paradox Alert',
      detail: `Blocking almost nothing hits ${accPct} accuracy, yet ${metrics.fn} of ${metrics.actualPositives} real ${posLower} cases slip right past (Recall = ${recPct}, F1 = ${f1Str}). Slide the cutoff left toward ${bestPct}% or click Best Balance.`,
    };
  }

  if (metrics.predictedPositives === 0) {
    return {
      tone: 'warning',
      headline: 'Cutoff Too High: Zero Alerts',
      detail: `At a ${cutoffPct}% cutoff, nothing triggers the alarm (0 caught, 0 false alarms), so all ${metrics.actualPositives} real ${posLower} cases are missed. Drag the purple cutoff line left to start catching them.`,
    };
  }

  if (metrics.precision < 0.25 && metrics.recall >= 0.7) {
    return {
      tone: 'warning',
      headline: 'Catching Most Cases, Many False Alarms',
      detail: `You catch ${metrics.tp} of ${metrics.actualPositives} real ${posLower} cases (${recPct} Recall), but ${metrics.fp} false alarms pull Precision down to ${precPct}. Slide the cutoff right if too many false alarms overwhelm your team.`,
    };
  }

  if (scenario.id === 'cancer-screening' && metrics.recall >= 0.88) {
    return {
      tone: 'good',
      headline: 'High-Sensitivity Screening Zone',
      detail: `You catch ${metrics.tp} of ${metrics.actualPositives} malignant scans (${recPct} Sensitivity, only ${metrics.fn} missed) with ${formatPct(metrics.specificity)} Specificity (${metrics.fp} follow-up alerts, F1 = ${f1Str}).`,
    };
  }

  if (scenario.id === 'spam-filter' && metrics.precision >= 0.9 && metrics.recall >= 0.55) {
    return {
      tone: 'good',
      headline: 'Inbox-Safe Precision Zone',
      detail: `${precPct} of flagged messages are true spam (only ${metrics.fp} real emails mistakenly filtered) while still blocking ${recPct} of incoming spam (F1 = ${f1Str}).`,
    };
  }

  if (Math.abs(threshold - optimalF1Threshold) <= 0.04) {
    return {
      tone: 'good',
      headline: 'Smart Balance (Near Peak F1)',
      detail: `At a ${cutoffPct}% cutoff, you catch ${metrics.tp} of ${metrics.actualPositives} ${posLower} cases (${recPct} Recall) with ${precPct} Precision (F1 = ${f1Str}, ROC-AUC = ${formatScore(rocAuc, 2)}, PR-AUC = ${formatScore(prAuc, 2)}).`,
    };
  }

  return {
    tone: 'info',
    headline: 'Live Cutoff Tradeoff',
    detail: `At a ${cutoffPct}% cutoff, you catch ${metrics.tp} of ${metrics.actualPositives} ${posLower} cases (${recPct} Recall) with ${metrics.fp} false alarms (${precPct} Precision, F1 = ${f1Str}). Best F1 sits near ${bestPct}%.`,
  };
}

/**
 * Runs the analytical Threshold Theatre scenario. Active ROC & PR marker dots
 * use the exact discrete matrix rates (metrics.fpr, metrics.recall, metrics.precision)
 * so the 2x2 matrix and curve readouts always match to the exact digit.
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

    rocCurve.push({ threshold: round2(t), fpr: round4(fpr), tpr: round4(tpr) });
    prCurve.push({ threshold: round2(t), recall: round4(tpr), precision: round4(precision) });
  }

  let rocAucSum = 0;
  let prAucSum = 0;
  for (let i = 0; i < rocCurve.length - 1; i++) {
    rocAucSum +=
      (rocCurve[i + 1].fpr - rocCurve[i].fpr) * 0.5 * (rocCurve[i].tpr + rocCurve[i + 1].tpr);
    prAucSum +=
      (prCurve[i + 1].recall - prCurve[i].recall) *
      0.5 *
      (prCurve[i].precision + prCurve[i + 1].precision);
  }
  const rocAuc = Math.max(0, Math.min(1, rocAucSum));
  const prAuc = Math.max(0, Math.min(1, prAucSum));

  const active = countsAtThreshold(scenario, threshold, muNeg, muPos, sigma);
  const metrics = computeBinaryMetrics(active.tp, active.fp, active.fn, active.tn);
  const { bestF1, bestYouden } = findOptimalCutoffs(scenario, skill);

  const coachVerdict = buildCoachVerdict(
    scenario,
    metrics,
    rocAuc,
    prAuc,
    threshold,
    bestF1.threshold,
  );

  // Use exact discrete matrix metrics for active dots so matrix & curves agree 100%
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
      fpr: metrics.fpr,
      tpr: metrics.recall,
    },
    activePrPoint: {
      threshold,
      recall: metrics.recall,
      precision: metrics.zeroDenominators.precision ? 1 : metrics.precision,
    },
    densityCurve,
    maxDensity: round4(maxDensity),
    rocCurve,
    prCurve,
    rocAuc,
    prAuc,
    optimalF1Threshold: bestF1.threshold,
    optimalF1Score: bestF1.scoreValue,
    bestF1Marker: bestF1,
    optimalYoudenThreshold: bestYouden.threshold,
    optimalYoudenJ: bestYouden.scoreValue,
    bestYoudenMarker: bestYouden,
    coachVerdict,
  };
}

// ============================================================================
// REAL MODEL OUTPUT PARSERS: (y_true + y_pred) & (y_true + y_score)
// ============================================================================

function splitTokenList(raw: string): string[] {
  const cleaned = raw
    .trim()
    .replace(/^(?:np\.)?array\s*\(/i, '')
    .replace(/\)\s*$/, '')
    .replace(/^[\[\(]+|[\]\)]+$/g, '')
    .trim();
  if (!cleaned) return [];
  return cleaned
    .split(/[\s,;]+/)
    .map((tok) => tok.replace(/^['"]+|['"]+$/g, '').trim())
    .filter(Boolean);
}

const POSITIVE_LABEL_HINTS = new Set([
  '1',
  'true',
  'yes',
  'y',
  'pos',
  'positive',
  'fraud',
  'malignant',
  'spam',
  'disease',
  'disease+',
  'disease +',
  '+',
]);

function isPositiveHint(label: string): boolean {
  return POSITIVE_LABEL_HINTS.has(label.trim().toLowerCase());
}

function trySplitTwoColumnCsv(raw: string): { col1: string[]; col2: string[] } | null {
  const lines = raw
    .trim()
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 2) return null;

  const parsedRows = lines.map((line) =>
    line
      .split(/[,\t;]+|\s{2,}/)
      .map((cell) => cell.replace(/^['"]+|['"]+$/g, '').trim())
      .filter(Boolean),
  );
  if (!parsedRows.every((r) => r.length >= 2)) return null;

  // Detect optional header row (e.g. "y_true,y_score" or "actual,pred")
  let startIdx = 0;
  const first0 = parsedRows[0][0].toLowerCase();
  const first1 = parsedRows[0][1].toLowerCase();
  if (
    first0.includes('true') ||
    first0.includes('actual') ||
    first0.includes('label') ||
    first1.includes('score') ||
    first1.includes('pred') ||
    first1.includes('prob')
  ) {
    startIdx = 1;
  }

  const col1: string[] = [];
  const col2: string[] = [];
  for (let i = startIdx; i < parsedRows.length; i++) {
    col1.push(parsedRows[i][0]);
    col2.push(parsedRows[i][1]);
  }
  if (col1.length < 2) return null;
  return { col1, col2 };
}

/**
 * Parses (y_true, y_pred) arrays (or a single 2-column CSV in rawTrue)
 * and builds an exact 2x2, 3x3, or 4x4 confusion matrix.
 */
export function parsePredictionsInput(
  rawTrue: string,
  rawPred: string,
): ParsePredictionsResult {
  let yTrue: string[] = [];
  let yPred: string[] = [];

  if (rawTrue.trim() && !rawPred.trim()) {
    const csv = trySplitTwoColumnCsv(rawTrue);
    if (csv) {
      yTrue = csv.col1;
      yPred = csv.col2;
    }
  }

  if (yTrue.length === 0) {
    yTrue = splitTokenList(rawTrue);
    yPred = splitTokenList(rawPred);
  }

  if (yTrue.length === 0 || yPred.length === 0) {
    return {
      ok: false,
      error:
        'Paste both y_true and y_pred lists (e.g. [1, 0, 1, 1] and [1, 0, 0, 1]), or paste a 2-column CSV into y_true.',
    };
  }

  if (yTrue.length !== yPred.length) {
    return {
      ok: false,
      error: `Length mismatch: y_true has ${yTrue.length} items while y_pred has ${yPred.length} items.`,
    };
  }

  const uniqueSet = new Set<string>([...yTrue, ...yPred]);
  const uniqueLabels = [...uniqueSet];
  if (uniqueLabels.length < 2 || uniqueLabels.length > 4) {
    return {
      ok: false,
      error: `Found ${uniqueLabels.length} unique class${uniqueLabels.length === 1 ? '' : 'es'}. This matrix builder supports 2, 3, or 4 classes.`,
    };
  }

  // Sort labels sensibly: for binary, put Positive/1/True at index 0 so TP sits at [0,0]
  if (uniqueLabels.length === 2) {
    const [a, b] = uniqueLabels;
    if (isPositiveHint(b) && !isPositiveHint(a)) {
      uniqueLabels[0] = b;
      uniqueLabels[1] = a;
    } else if (!isPositiveHint(a) && !isPositiveHint(b) && a > b) {
      uniqueLabels.sort();
    }
  } else {
    uniqueLabels.sort();
  }

  const size = uniqueLabels.length as MatrixSize;
  const labelIndex = new Map<string, number>(uniqueLabels.map((l, i) => [l, i]));
  const matrix = Array.from({ length: size }, () => new Array<number>(size).fill(0));

  for (let i = 0; i < yTrue.length; i++) {
    const r = labelIndex.get(yTrue[i])!;
    const c = labelIndex.get(yPred[i])!;
    matrix[r][c] += 1;
  }

  const displayLabels = uniqueLabels.map((l) => {
    if (size === 2 && l === '1') return 'Positive (1)';
    if (size === 2 && l === '0') return 'Negative (0)';
    return l.slice(0, 18);
  });

  return {
    ok: true,
    size,
    labels: displayLabels,
    matrix,
    sampleCount: yTrue.length,
  };
}

/**
 * Parses binary ground truth (y_true) and continuous model scores (y_score),
 * either as two separate lists or a 2-column CSV pasted into rawTrue.
 */
export function parseScoresInput(
  rawTrue: string,
  rawScore: string,
): ParseScoresResult {
  let trueTokens: string[] = [];
  let scoreTokens: string[] = [];

  if (rawTrue.trim() && !rawScore.trim()) {
    const csv = trySplitTwoColumnCsv(rawTrue);
    if (csv) {
      trueTokens = csv.col1;
      scoreTokens = csv.col2;
    }
  }

  if (trueTokens.length === 0) {
    trueTokens = splitTokenList(rawTrue);
    scoreTokens = splitTokenList(rawScore);
  }

  if (trueTokens.length === 0 || scoreTokens.length === 0) {
    return {
      ok: false,
      error:
        'Paste binary y_true labels (0/1) and continuous y_score probabilities (e.g. 0.92, 0.41...), or paste a 2-column CSV into y_true.',
    };
  }

  if (trueTokens.length !== scoreTokens.length) {
    return {
      ok: false,
      error: `Length mismatch: y_true has ${trueTokens.length} values while y_score has ${scoreTokens.length} values.`,
    };
  }

  const uniqueTrue = [...new Set(trueTokens)];
  if (uniqueTrue.length !== 2) {
    return {
      ok: false,
      error: `ROC and PR curves require exactly 2 classes in y_true (found ${uniqueTrue.length}). Include at least one positive and one negative sample.`,
    };
  }

  // Determine which label is Positive (1)
  let posToken = uniqueTrue[0];
  let negToken = uniqueTrue[1];
  if (isPositiveHint(uniqueTrue[1]) && !isPositiveHint(uniqueTrue[0])) {
    posToken = uniqueTrue[1];
    negToken = uniqueTrue[0];
  } else if (!isPositiveHint(uniqueTrue[0]) && !isPositiveHint(uniqueTrue[1])) {
    const sorted = [...uniqueTrue].sort();
    negToken = sorted[0];
    posToken = sorted[1];
  }

  const samples: ScoreSample[] = [];
  let minScore = Infinity;
  let maxScore = -Infinity;

  for (let i = 0; i < trueTokens.length; i++) {
    const score = Number(scoreTokens[i]);
    if (!Number.isFinite(score)) {
      return {
        ok: false,
        error: `Invalid numeric score "${scoreTokens[i]}" at position ${i + 1}.`,
      };
    }
    if (score < minScore) minScore = score;
    if (score > maxScore) maxScore = score;
    samples.push({
      yTrue: trueTokens[i] === posToken ? 1 : 0,
      yScore: score,
    });
  }

  return {
    ok: true,
    samples,
    positiveLabel: posToken === '1' ? 'Positive' : posToken.slice(0, 16),
    negativeLabel: negToken === '0' ? 'Negative' : negToken.slice(0, 16),
    minScore,
    maxScore,
  };
}

/**
 * Computes exact empirical ROC curve, trapezoidal ROC-AUC, Precision-Recall
 * curve, Average Precision (PR-AUC), Max F1 cutoff, Max Youden's J cutoff,
 * and live confusion matrix at activeThreshold from real (y_true, y_score) samples.
 */
export function computeEmpiricalCurves(
  samples: readonly ScoreSample[],
  rawThreshold: number,
): EmpiricalScoreResult {
  const n = samples.length;
  const sorted = [...samples].sort((a, b) => b.yScore - a.yScore);
  const posTotal = sorted.reduce((acc, s) => acc + s.yTrue, 0);
  const negTotal = n - posTotal;

  const minScore = n > 0 ? sorted[n - 1].yScore : 0;
  const maxScore = n > 0 ? sorted[0].yScore : 1;
  const clampedThreshold = Math.max(minScore - 1e-6, Math.min(maxScore + 1e-6, rawThreshold));

  // Build exact tie-grouped ROC and PR curves (matches sklearn roc_curve & precision_recall_curve)
  const rocCurve: RocPoint[] = [{ threshold: maxScore + 1e-6, fpr: 0, tpr: 0 }];
  const prCurve: PrPoint[] = [{ threshold: maxScore + 1e-6, recall: 0, precision: 1 }];

  let tpCum = 0;
  let fpCum = 0;
  let i = 0;

  let bestF1Marker: CutoffMarkerPoint = {
    threshold: maxScore,
    scoreValue: -1,
    fpr: 0,
    tpr: 0,
    recall: 0,
    precision: 1,
  };
  let bestYoudenMarker: CutoffMarkerPoint = {
    threshold: maxScore,
    scoreValue: -2,
    fpr: 0,
    tpr: 0,
    recall: 0,
    precision: 1,
  };

  while (i < sorted.length) {
    const score = sorted[i].yScore;
    while (i < sorted.length && sorted[i].yScore === score) {
      if (sorted[i].yTrue === 1) tpCum += 1;
      else fpCum += 1;
      i += 1;
    }

    const tpr = posTotal > 0 ? tpCum / posTotal : 0;
    const fpr = negTotal > 0 ? fpCum / negTotal : 0;
    const prec = tpCum + fpCum > 0 ? tpCum / (tpCum + fpCum) : 1;
    const f1 = tpr + prec > 0 ? (2 * tpr * prec) / (tpr + prec) : 0;
    const youden = tpr - fpr;

    rocCurve.push({ threshold: score, fpr, tpr });
    prCurve.push({ threshold: score, recall: tpr, precision: prec });

    if (f1 > bestF1Marker.scoreValue + 1e-12) {
      bestF1Marker = {
        threshold: score,
        scoreValue: f1,
        fpr,
        tpr,
        recall: tpr,
        precision: prec,
      };
    }

    if (youden > bestYoudenMarker.scoreValue + 1e-12) {
      bestYoudenMarker = {
        threshold: score,
        scoreValue: youden,
        fpr,
        tpr,
        recall: tpr,
        precision: prec,
      };
    }
  }

  // Ensure (1, 1) ROC endpoint
  const lastRoc = rocCurve[rocCurve.length - 1];
  if (lastRoc.fpr < 1 || lastRoc.tpr < 1) {
    rocCurve.push({ threshold: minScore - 1e-6, fpr: 1, tpr: 1 });
  }

  // Exact trapezoidal ROC-AUC
  let rocAuc = 0;
  for (let k = 0; k < rocCurve.length - 1; k++) {
    rocAuc +=
      (rocCurve[k + 1].fpr - rocCurve[k].fpr) * 0.5 * (rocCurve[k].tpr + rocCurve[k + 1].tpr);
  }

  // Exact scikit-learn Average Precision (stepwise sum (R_k - R_{k-1}) * P_k)
  let prAuc = 0;
  for (let k = 1; k < prCurve.length; k++) {
    prAuc += (prCurve[k].recall - prCurve[k - 1].recall) * prCurve[k].precision;
  }

  // Exact confusion matrix at active threshold (score >= threshold => predicted positive)
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (const s of sorted) {
    const predPos = s.yScore >= clampedThreshold;
    if (s.yTrue === 1 && predPos) tp += 1;
    else if (s.yTrue === 1 && !predPos) fn += 1;
    else if (s.yTrue === 0 && predPos) fp += 1;
    else tn += 1;
  }

  const metrics = computeBinaryMetrics(tp, fp, fn, tn);

  return {
    sampleCount: n,
    positiveCount: posTotal,
    negativeCount: negTotal,
    prevalence: n > 0 ? posTotal / n : 0,
    minScore,
    maxScore,
    threshold: clampedThreshold,
    tp,
    fp,
    fn,
    tn,
    metrics,
    rocCurve,
    prCurve,
    rocAuc: Math.max(0, Math.min(1, rocAuc)),
    prAuc: Math.max(0, Math.min(1, prAuc)),
    activeRocPoint: {
      threshold: clampedThreshold,
      fpr: metrics.fpr,
      tpr: metrics.recall,
    },
    activePrPoint: {
      threshold: clampedThreshold,
      recall: metrics.recall,
      precision: metrics.zeroDenominators.precision ? 1 : metrics.precision,
    },
    bestF1Marker,
    bestYoudenMarker,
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

  const unwrapped = trimmed
    .replace(/^(?:np\.)?array\s*\(/i, '')
    .replace(/\)\s*$/, '')
    .trim();

  let rows: string[][] = [];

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
 * canonical [actual][predicted] confusion matrix and class labels.
 */
export function generateSklearnSnippet(
  canonicalMatrix: readonly (readonly number[])[],
  labels: readonly string[],
): string {
  const size = canonicalMatrix.length;
  const safeLabels = Array.from({ length: size }, (_, i) =>
    (labels[i]?.trim() || `Class ${i + 1}`).replace(/\\/g, '\\\\').replace(/"/g, '\\"'),
  );
  const labelList = safeLabels.map((l) => `"${l}"`).join(', ');
  const matrixRows = canonicalMatrix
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
      '# Canonical scikit-learn orientation: Rows = Actual, Columns = Predicted (index 0 = Positive)',
      `labels = [${labelList}]`,
      'cm = np.array([',
      matrixRows,
      '])',
      '',
      'y_true = np.repeat(np.arange(len(labels)), cm.sum(axis=1))',
      'y_pred = np.concatenate([np.repeat(np.arange(len(labels)), row) for row in cm])',
      '',
      'print("Confusion Matrix:\\n", confusion_matrix(y_true, y_pred, labels=[0, 1]))',
      'print(classification_report(y_true, y_pred, labels=[0, 1], target_names=labels, digits=4, zero_division=0))',
      'print(f"Accuracy:    {accuracy_score(y_true, y_pred):.4f}")',
      'print(f"Precision:   {precision_score(y_true, y_pred, pos_label=0, zero_division=0):.4f}")',
      'print(f"Sensitivity: {recall_score(y_true, y_pred, pos_label=0, zero_division=0):.4f}")',
      'print(f"Specificity: {recall_score(y_true, y_pred, pos_label=1, zero_division=0):.4f}")',
      'print(f"F1 Score:    {f1_score(y_true, y_pred, pos_label=0, zero_division=0):.4f}")',
      'print(f"MCC:         {matthews_corrcoef(y_true, y_pred):.4f}")',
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
    '# Canonical scikit-learn orientation: Rows = Actual, Columns = Predicted',
    `labels = [${labelList}]`,
    'cm = np.array([',
    matrixRows,
    '])',
    '',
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

export function generateEmpiricalRocSklearnSnippet(
  samples: readonly ScoreSample[],
  threshold: number,
): string {
  const yTrueArr = samples.map((s) => s.yTrue).join(', ');
  const yScoreArr = samples.map((s) => Number(s.yScore.toFixed(4))).join(', ');
  return [
    'import numpy as np',
    'from sklearn.metrics import (',
    '    average_precision_score,',
    '    confusion_matrix,',
    '    f1_score,',
    '    precision_recall_curve,',
    '    roc_auc_score,',
    '    roc_curve,',
    ')',
    '',
    `y_true = np.array([${yTrueArr}])`,
    `y_score = np.array([${yScoreArr}])`,
    `threshold = ${threshold.toFixed(4)}`,
    'y_pred = (y_score >= threshold).astype(int)',
    '',
    'fpr, tpr, roc_thresholds = roc_curve(y_true, y_score)',
    'prec, rec, pr_thresholds = precision_recall_curve(y_true, y_score)',
    '',
    'print(f"ROC-AUC: {roc_auc_score(y_true, y_score):.4f}")',
    'print(f"PR-AUC (Average Precision): {average_precision_score(y_true, y_score):.4f}")',
    'print(f"F1 @ threshold {threshold:.4f}: {f1_score(y_true, y_pred, zero_division=0):.4f}")',
    'print("Confusion Matrix (rows=Actual [1,0], cols=Pred [1,0]):\\n", confusion_matrix(y_true, y_pred, labels=[1, 0]))',
  ].join('\n');
}

/**
 * Generates a clean GitHub/Notion/Markdown table of metrics + 95% Wilson CIs
 * for researchers, papers, PR descriptions, and student reports.
 */
export function generateMetricsMarkdownTable(options: {
  title: string;
  binary?: BinaryMetrics | null;
  multi?: MultiClassMetrics | null;
  rocAuc?: number | null;
  prAuc?: number | null;
}): string {
  const lines: string[] = [`### ${options.title}`, ''];

  if (options.binary) {
    const m = options.binary;
    lines.push(
      `Confusion Matrix: TP = ${m.tp}, FP = ${m.fp}, FN = ${m.fn}, TN = ${m.tn} (N = ${m.total})`,
      '',
      '| Metric | Value | 95% Wilson CI | Formula |',
      '| --- | ---: | --- | --- |',
      `| Accuracy | ${formatPct(m.accuracy)} | ${formatCI(m.ci.accuracy)} | ${m.formulas.accuracy.substituted} |`,
      `| Precision (PPV) | ${formatPct(m.precision)} | ${formatCI(m.ci.precision)} | ${m.formulas.precision.substituted} |`,
      `| Recall (Sensitivity / TPR) | ${formatPct(m.recall)} | ${formatCI(m.ci.recall)} | ${m.formulas.recall.substituted} |`,
      `| Specificity (TNR) | ${formatPct(m.specificity)} | ${formatCI(m.ci.specificity)} | ${m.formulas.specificity.substituted} |`,
      `| F1-Score | ${formatScore(m.f1)} | n/a | ${m.formulas.f1.substituted} |`,
      `| Negative Predictive Value (NPV) | ${formatPct(m.npv)} | ${formatCI(m.ci.npv)} | ${m.formulas.npv.substituted} |`,
      `| False Positive Rate (FPR) | ${formatPct(m.fpr)} | ${formatCI(m.ci.fpr)} | ${m.formulas.fpr.substituted} |`,
      `| False Negative Rate (FNR) | ${formatPct(m.fnr)} | ${formatCI(m.ci.fnr)} | ${m.formulas.fnr.substituted} |`,
      `| Prevalence | ${formatPct(m.prevalence)} | ${formatCI(m.ci.prevalence)} | ${m.formulas.prevalence.substituted} |`,
      `| Positive Likelihood Ratio (LR+) | ${formatRatio(m.lrPlus, m.lrPlusInfinite)} | n/a | ${m.formulas.lrPlus.substituted} |`,
      `| Negative Likelihood Ratio (LR-) | ${formatRatio(m.lrMinus, m.lrMinusInfinite)} | n/a | ${m.formulas.lrMinus.substituted} |`,
      `| Youden's J | ${formatScore(m.youdenJ)} | n/a | ${m.formulas.youdenJ.substituted} |`,
      `| Balanced Accuracy | ${formatPct(m.balancedAccuracy)} | n/a | ${m.formulas.balancedAccuracy.substituted} |`,
      `| Matthews Correlation (MCC) | ${formatScore(m.mcc)} | n/a | All 4 cells |`,
      `| Cohen's Kappa | ${formatScore(m.kappa)} | n/a | ${m.formulas.kappa.substituted} |`,
    );
    if (typeof options.rocAuc === 'number') {
      lines.push(`| ROC-AUC | ${formatScore(options.rocAuc)} | n/a | Area(TPR vs FPR) |`);
    }
    if (typeof options.prAuc === 'number') {
      lines.push(`| PR-AUC | ${formatScore(options.prAuc)} | n/a | Area(Precision vs Recall) |`);
    }
    return lines.join('\n');
  }

  if (options.multi) {
    const mc = options.multi;
    lines.push(
      `Total samples: ${mc.total} (${mc.correct} correct)`,
      '',
      '| Overall Metric | Value |',
      '| --- | ---: |',
      `| Accuracy (95% Wilson CI: ${formatCI(mc.accuracyCi)}) | ${formatPct(mc.accuracy)} |`,
      `| Balanced Accuracy | ${formatPct(mc.balancedAccuracy)} |`,
      `| Macro F1 | ${formatScore(mc.macroF1)} |`,
      `| Micro F1 | ${formatScore(mc.microF1)} |`,
      `| Weighted F1 | ${formatScore(mc.weightedF1)} |`,
      `| Matthews Correlation (MCC) | ${formatScore(mc.mcc)} |`,
      `| Cohen's Kappa | ${formatScore(mc.kappa)} |`,
      '',
      '| Class | Precision | Recall | F1-Score | Support |',
      '| --- | ---: | ---: | ---: | ---: |',
      ...mc.perClass.map(
        (c) =>
          `| ${c.label} | ${formatPct(c.precision)} | ${formatPct(c.recall)} | ${formatScore(c.f1)} | ${c.support} |`,
      ),
    );
    return lines.join('\n');
  }

  return '';
}

function csvCell(v: string | number): string {
  const s = String(v);
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Generates a downloadable CSV report of all computed metrics (with Wilson 95% CIs).
 */
export function generateMetricsCsv(options: {
  binary?: BinaryMetrics | null;
  multi?: MultiClassMetrics | null;
  rocAuc?: number | null;
  prAuc?: number | null;
}): string {
  const rows: string[] = [];

  if (options.binary) {
    const m = options.binary;
    rows.push('Metric,Value,CI_95_Low,CI_95_High,Formula');
    const pushBin = (
      name: string,
      val: string,
      ci: WilsonInterval | null,
      formula: string,
    ) => {
      rows.push(
        [
          csvCell(name),
          csvCell(val),
          csvCell(ci?.valid ? formatScore(ci.low, 4) : ''),
          csvCell(ci?.valid ? formatScore(ci.high, 4) : ''),
          csvCell(formula),
        ].join(','),
      );
    };

    pushBin('TP', String(m.tp), null, 'True Positives');
    pushBin('FP', String(m.fp), null, 'False Positives');
    pushBin('FN', String(m.fn), null, 'False Negatives');
    pushBin('TN', String(m.tn), null, 'True Negatives');
    pushBin('Total (N)', String(m.total), null, 'TP + FP + FN + TN');
    pushBin('Accuracy', formatScore(m.accuracy, 4), m.ci.accuracy, m.formulas.accuracy.substituted);
    pushBin('Precision (PPV)', formatScore(m.precision, 4), m.ci.precision, m.formulas.precision.substituted);
    pushBin('Recall (Sensitivity / TPR)', formatScore(m.recall, 4), m.ci.recall, m.formulas.recall.substituted);
    pushBin('Specificity (TNR)', formatScore(m.specificity, 4), m.ci.specificity, m.formulas.specificity.substituted);
    pushBin('F1-Score', formatScore(m.f1, 4), null, m.formulas.f1.substituted);
    pushBin('F0.5-Score', formatScore(m.f05, 4), null, m.formulas.f05.substituted);
    pushBin('F2-Score', formatScore(m.f2, 4), null, m.formulas.f2.substituted);
    pushBin('Negative Predictive Value (NPV)', formatScore(m.npv, 4), m.ci.npv, m.formulas.npv.substituted);
    pushBin('False Positive Rate (FPR)', formatScore(m.fpr, 4), m.ci.fpr, m.formulas.fpr.substituted);
    pushBin('False Negative Rate (FNR)', formatScore(m.fnr, 4), m.ci.fnr, m.formulas.fnr.substituted);
    pushBin('Prevalence', formatScore(m.prevalence, 4), m.ci.prevalence, m.formulas.prevalence.substituted);
    pushBin('Positive Likelihood Ratio (LR+)', formatRatio(m.lrPlus, m.lrPlusInfinite), null, m.formulas.lrPlus.substituted);
    pushBin('Negative Likelihood Ratio (LR-)', formatRatio(m.lrMinus, m.lrMinusInfinite), null, m.formulas.lrMinus.substituted);
    pushBin("Youden's J", formatScore(m.youdenJ, 4), null, m.formulas.youdenJ.substituted);
    pushBin('Balanced Accuracy', formatScore(m.balancedAccuracy, 4), null, m.formulas.balancedAccuracy.substituted);
    pushBin('Matthews Correlation (MCC)', formatScore(m.mcc, 4), null, m.formulas.mcc.substituted);
    pushBin("Cohen's Kappa", formatScore(m.kappa, 4), null, m.formulas.kappa.substituted);
    if (typeof options.rocAuc === 'number') {
      pushBin('ROC-AUC', formatScore(options.rocAuc, 4), null, 'Area(TPR vs FPR)');
    }
    if (typeof options.prAuc === 'number') {
      pushBin('PR-AUC', formatScore(options.prAuc, 4), null, 'Area(Precision vs Recall)');
    }
    return rows.join('\n');
  }

  if (options.multi) {
    const mc = options.multi;
    rows.push('Scope,Metric,Value,Support');
    rows.push(`Overall,Accuracy,${formatScore(mc.accuracy, 4)},${mc.total}`);
    rows.push(`Overall,Accuracy_CI95_Low,${formatScore(mc.accuracyCi.low, 4)},${mc.total}`);
    rows.push(`Overall,Accuracy_CI95_High,${formatScore(mc.accuracyCi.high, 4)},${mc.total}`);
    rows.push(`Overall,Balanced Accuracy,${formatScore(mc.balancedAccuracy, 4)},${mc.total}`);
    rows.push(`Overall,Macro Precision,${formatScore(mc.macroPrecision, 4)},${mc.total}`);
    rows.push(`Overall,Macro Recall,${formatScore(mc.macroRecall, 4)},${mc.total}`);
    rows.push(`Overall,Macro F1,${formatScore(mc.macroF1, 4)},${mc.total}`);
    rows.push(`Overall,Micro F1,${formatScore(mc.microF1, 4)},${mc.total}`);
    rows.push(`Overall,Weighted F1,${formatScore(mc.weightedF1, 4)},${mc.total}`);
    rows.push(`Overall,MCC,${formatScore(mc.mcc, 4)},${mc.total}`);
    rows.push(`Overall,Cohen Kappa,${formatScore(mc.kappa, 4)},${mc.total}`);
    for (const c of mc.perClass) {
      rows.push(`${csvCell(c.label)},Precision,${formatScore(c.precision, 4)},${c.support}`);
      rows.push(`${csvCell(c.label)},Recall,${formatScore(c.recall, 4)},${c.support}`);
      rows.push(`${csvCell(c.label)},F1-Score,${formatScore(c.f1, 4)},${c.support}`);
    }
    return rows.join('\n');
  }

  return '';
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
    if (state.calcInputTab !== 'counts') {
      params.set('tab', state.calcInputTab);
    }
    if (state.actualAxis === 'cols') {
      params.set('axis', 'cols');
    }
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
  // Preserve default 'matrix' unless explicitly '?mode=threshold' (or legacy '?preset=...')
  const hasPresetOnly = !rawMode && params.has('preset');
  const mode: PlaygroundMode =
    rawMode === 'threshold' || hasPresetOnly ? 'threshold' : 'matrix';

  const rawTab = params.get('tab');
  const calcInputTab: CalculatorInputTab =
    rawTab === 'preds' || rawTab === 'scores' ? rawTab : 'counts';

  const actualAxis: ActualAxis = params.get('axis') === 'cols' ? 'cols' : 'rows';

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
    calcInputTab,
    actualAxis,
    presetId: preset.id,
    threshold,
    skill,
    matrixSize,
    matrix,
    labels,
  };
}
