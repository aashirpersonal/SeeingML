// Pure deterministic helpers and realistic 40-patient clinical dataset for
// the flagship Cross-Validation guide (/learn/cross-validation).

import { shuffleDeterministic } from './dataSplits';

export interface ClinicPatient {
  readonly id: number;
  readonly biomarker: number; // 0..100 blood score
  readonly positive: 0 | 1; // 1 = needs treatment, 0 = healthy
}

// 40 realistic clinic patients with clean signal + realistic borderline overlap around 45-60
export const CLINIC_PATIENTS_40: readonly ClinicPatient[] = [
  { id: 1, biomarker: 14, positive: 0 },
  { id: 2, biomarker: 18, positive: 0 },
  { id: 3, biomarker: 21, positive: 0 },
  { id: 4, biomarker: 24, positive: 0 },
  { id: 5, biomarker: 27, positive: 0 },
  { id: 6, biomarker: 29, positive: 0 },
  { id: 7, biomarker: 31, positive: 0 },
  { id: 8, biomarker: 34, positive: 0 },
  { id: 9, biomarker: 36, positive: 0 },
  { id: 10, biomarker: 38, positive: 0 },
  { id: 11, biomarker: 40, positive: 0 },
  { id: 12, biomarker: 42, positive: 0 },
  { id: 13, biomarker: 44, positive: 0 },
  { id: 14, biomarker: 46, positive: 1 }, // borderline positive
  { id: 15, biomarker: 47, positive: 0 },
  { id: 16, biomarker: 49, positive: 0 },
  { id: 17, biomarker: 51, positive: 1 },
  { id: 18, biomarker: 52, positive: 0 }, // borderline healthy
  { id: 19, biomarker: 54, positive: 1 },
  { id: 20, biomarker: 55, positive: 0 }, // borderline healthy
  { id: 21, biomarker: 57, positive: 1 },
  { id: 22, biomarker: 58, positive: 1 },
  { id: 23, biomarker: 60, positive: 0 }, // outlier healthy
  { id: 24, biomarker: 62, positive: 1 },
  { id: 25, biomarker: 64, positive: 1 },
  { id: 26, biomarker: 66, positive: 1 },
  { id: 27, biomarker: 68, positive: 1 },
  { id: 28, biomarker: 70, positive: 1 },
  { id: 29, biomarker: 72, positive: 1 },
  { id: 30, biomarker: 74, positive: 1 },
  { id: 31, biomarker: 76, positive: 1 },
  { id: 32, biomarker: 79, positive: 1 },
  { id: 33, biomarker: 81, positive: 1 },
  { id: 34, biomarker: 84, positive: 1 },
  { id: 35, biomarker: 86, positive: 1 },
  { id: 36, biomarker: 88, positive: 1 },
  { id: 37, biomarker: 91, positive: 1 },
  { id: 38, biomarker: 93, positive: 1 },
  { id: 39, biomarker: 39, positive: 1 }, // tricky positive
  { id: 40, biomarker: 63, positive: 0 }, // tricky healthy
];

/** Choose the smallest cutoff among the candidates tied for best training accuracy. */
function fitThreshold(train: readonly ClinicPatient[]): number {
  let bestCut = 50;
  let bestTrainAcc = -1;
  for (let cut = 20; cut <= 85; cut += 2) {
    let ok = 0;
    for (const p of train) {
      if ((p.biomarker >= cut ? 1 : 0) === p.positive) ok++;
    }
    const acc = ok / (train.length || 1);
    if (acc > bestTrainAcc) {
      bestTrainAcc = acc;
      bestCut = cut;
    }
  }

  return bestCut;
}

export function fitAndScoreThreshold(
  train: readonly ClinicPatient[],
  val: readonly ClinicPatient[],
): number {
  const bestCut = fitThreshold(train);
  let valOk = 0;
  for (const p of val) {
    if ((p.biomarker >= bestCut ? 1 : 0) === p.positive) valOk++;
  }
  return valOk / (val.length || 1);
}

/** Run 12 distinct random 80/20 splits on the 40-patient dataset to show single-split roulette */
export function runSplitRoulette(count = 12): number[] {
  const seeds = [2, 5, 9, 14, 19, 24, 31, 37, 44, 52, 61, 73];
  return seeds.slice(0, count).map((seed) => {
    const shuffled = shuffleDeterministic(CLINIC_PATIENTS_40, seed);
    const val = shuffled.slice(0, 8);
    const train = shuffled.slice(8);
    return fitAndScoreThreshold(train, val);
  });
}

export interface KFoldResult {
  readonly k: number;
  readonly foldScores: number[];
  readonly predictions: ReadonlyArray<{
    patient: ClinicPatient;
    fold: number;
    threshold: number;
    correct: boolean;
  }>;
  readonly mean: number;
  readonly std: number;
}

export function runKFoldCV(k: number, seed = 17): KFoldResult {
  const shuffled = shuffleDeterministic(CLINIC_PATIENTS_40, seed);
  const n = shuffled.length;
  const foldScores: number[] = [];
  const predictions: KFoldResult['predictions'][number][] = [];

  for (let f = 0; f < k; f++) {
    const start = Math.floor((f * n) / k);
    const end = Math.floor(((f + 1) * n) / k);
    const val = shuffled.slice(start, end);
    const train = [...shuffled.slice(0, start), ...shuffled.slice(end)];
    const threshold = fitThreshold(train);
    let hits = 0;
    for (const patient of val) {
      const correct = Number(patient.biomarker >= threshold) === patient.positive;
      predictions.push({ patient, fold: f + 1, threshold, correct });
      if (correct) hits++;
    }
    foldScores.push(hits / val.length);
  }

  const mean = foldScores.reduce((a, b) => a + b, 0) / foldScores.length;
  const variance =
    foldScores.reduce((a, s) => a + (s - mean) ** 2, 0) / Math.max(1, foldScores.length - 1);

  return {
    k,
    foldScores,
    predictions: predictions.sort((a, b) => a.patient.id - b.patient.id),
    mean,
    std: Math.sqrt(variance),
  };
}
