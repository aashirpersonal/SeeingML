// Pure deterministic datasets and fence calculations for
// Missing Data & Outliers (/learn/data-quality-outliers).

import { computeSummary } from './descriptiveStats';

export interface PatientSurveyRow {
  readonly id: string;
  readonly name: string;
  readonly age: number;
  readonly reportedIncomeK: number | null; // null = left blank
  readonly trueIncomeK: number; // hidden ground truth to illustrate bias
  readonly riskGroup: 'Low' | 'Elevated';
}

// High-income patients often leave the optional salary box blank (MNAR!)
export const PATIENT_SURVEY: readonly PatientSurveyRow[] = [
  { id: 'p1', name: 'Row 1', age: 29, reportedIncomeK: 34, trueIncomeK: 34, riskGroup: 'Low' },
  { id: 'p2', name: 'Row 2', age: 35, reportedIncomeK: 42, trueIncomeK: 42, riskGroup: 'Low' },
  { id: 'p3', name: 'Row 3', age: 41, reportedIncomeK: 48, trueIncomeK: 48, riskGroup: 'Low' },
  { id: 'p4', name: 'Row 4', age: 46, reportedIncomeK: 55, trueIncomeK: 55, riskGroup: 'Low' },
  { id: 'p5', name: 'Row 5', age: 52, reportedIncomeK: null, trueIncomeK: 135, riskGroup: 'Elevated' },
  { id: 'p6', name: 'Row 6', age: 38, reportedIncomeK: 39, trueIncomeK: 39, riskGroup: 'Low' },
  { id: 'p7', name: 'Row 7', age: 61, reportedIncomeK: null, trueIncomeK: 160, riskGroup: 'Elevated' },
  { id: 'p8', name: 'Row 8', age: 33, reportedIncomeK: 46, trueIncomeK: 46, riskGroup: 'Low' },
  { id: 'p9', name: 'Row 9', age: 58, reportedIncomeK: null, trueIncomeK: 145, riskGroup: 'Elevated' },
  { id: 'p10', name: 'Row 10', age: 44, reportedIncomeK: 51, trueIncomeK: 51, riskGroup: 'Low' },
];

// 14 normal daily bakery checkouts (£)
export const BASE_DAILY_SALES: readonly number[] = [
  280, 310, 325, 340, 355, 360, 370, 385, 395, 410, 425, 440, 465, 490,
];

export function evaluateOutlierFences(values: readonly number[]) {
  const s = computeSummary(values);
  const iqrLo = Number((s.q1 - 1.5 * s.iqr).toFixed(1));
  const iqrHi = Number((s.q3 + 1.5 * s.iqr).toFixed(1));
  const zLo = Number((s.mean - 2.5 * s.sd).toFixed(1));
  const zHi = Number((s.mean + 2.5 * s.sd).toFixed(1));

  const iqrFlagged = values.filter((v) => v < iqrLo || v > iqrHi);
  const zFlagged = values.filter((v) => v < zLo || v > zHi);

  return {
    summary: s,
    iqrLo,
    iqrHi,
    zLo,
    zHi,
    iqrFlagged,
    zFlagged,
  };
}
