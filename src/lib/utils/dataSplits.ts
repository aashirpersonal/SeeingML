// Pure deterministic helpers for the Train, Validation, and Test Splits guide
// (/learn/train-validation-test-splits). Zero React/DOM dependencies.

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleDeterministic<T>(items: readonly T[], seed: number): T[] {
  const arr = [...items];
  const rand = mulberry32(seed);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/**
 * Simulated realistic model quality & test score stability for a dataset of N rows
 * split into trainPct / valPct / testPct.
 */
export function evaluateSplitStability(
  totalRows: number,
  trainPct: number,
  valPct: number,
  testPct: number,
  seed: number,
) {
  const nTrain = Math.max(5, Math.round((totalRows * trainPct) / 100));
  const nVal = Math.max(0, Math.round((totalRows * valPct) / 100));
  const nTest = Math.max(1, totalRows - nTrain - nVal);

  // True model accuracy improves with more training examples (learning curve saturation)
  const trueAcc = Math.min(0.89, 0.62 + 0.28 * (1 - Math.exp(-nTrain / 45)));

  // 95% confidence half-width on test accuracy: 1.96 * sqrt(p*(1-p)/nTest)
  const marginOfError = 1.96 * Math.sqrt((trueAcc * (1 - trueAcc)) / nTest);

  // Deterministic draw of 5 test accuracies to show score wobble
  const rand = mulberry32(seed * 97 + nTrain * 13 + nTest * 7);
  const draws: number[] = [];
  for (let i = 0; i < 5; i++) {
    let correct = 0;
    for (let j = 0; j < nTest; j++) {
      if (rand() < trueAcc) correct++;
    }
    draws.push(correct / nTest);
  }

  return {
    nTrain,
    nVal,
    nTest,
    trueAcc,
    reportedTestAcc: draws[0],
    marginOfError,
    draws,
  };
}

export interface PeekingTrial {
  readonly trial: number;
  readonly valScore: number;
  readonly bestSoFarOnHoldout: number;
  readonly trueProdScore: number;
}

/**
 * Simulates winner's curse when repeatedly checking candidates on a finite holdout set.
 * Each candidate has ~80% true accuracy, plus random finite-sample noise on the holdout.
 */
export function buildPeekingCurve(maxTrials = 25, seed = 42): PeekingTrial[] {
  const rand = mulberry32(seed);
  const out: PeekingTrial[] = [];
  let bestHoldout = 0;
  let chosenTrue = 0.8;

  for (let t = 1; t <= maxTrials; t++) {
    // Box-Muller approximate normal noise
    const u1 = Math.max(1e-6, rand());
    const u2 = rand();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const zTrue = Math.sqrt(-2 * Math.log(Math.max(1e-6, rand()))) * Math.cos(2 * Math.PI * rand());

    // True accuracy hovers cleanly around 80% (+/- 1.5%)
    const trueAcc = Math.max(0.75, Math.min(0.84, 0.8 + zTrue * 0.014));
    // Finite holdout (say 80 rows) adds ~4.2% noise
    const holdoutScore = Math.max(0.68, Math.min(0.96, trueAcc + z * 0.042));

    if (holdoutScore > bestHoldout) {
      bestHoldout = holdoutScore;
      chosenTrue = trueAcc;
    }

    out.push({
      trial: t,
      valScore: holdoutScore,
      bestSoFarOnHoldout: bestHoldout,
      trueProdScore: chosenTrue,
    });
  }
  return out;
}

export interface MonthlySalesPoint {
  readonly monthIndex: number; // 0..23
  readonly label: string;
  readonly salesK: number; // £k
}

// 24 months of bakery/cafe revenue showing upward trend + summer peaks
export const CAFE_MONTHLY_SALES: readonly MonthlySalesPoint[] = Array.from({ length: 24 }, (_, i) => {
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const year = i < 12 ? 'Y1' : 'Y2';
  const trend = 22 + i * 1.15;
  const season = Math.sin(((i - 2) / 12) * Math.PI * 2) * 7.5;
  const wobble = [1.2, -0.8, 0.5, 1.4, -1.1, 0.9, 1.8, -0.5, -1.3, 0.7, -0.9, 2.1][i % 12];
  return {
    monthIndex: i,
    label: `${months[i % 12]} ${year}`,
    salesK: Number((trend + season + wobble).toFixed(1)),
  };
});

export interface RareItem {
  readonly id: number;
  readonly isFraud: boolean;
}

// 40 transactions with exactly 4 rare fraud events (10%)
export const RARE_EVENTS_40: readonly RareItem[] = Array.from({ length: 40 }, (_, i) => ({
  id: i,
  isFraud: i === 3 || i === 14 || i === 25 || i === 36,
}));

export function splitRareEvents(
  items: readonly RareItem[],
  stratified: boolean,
  seed: number,
  testFraction = 0.25,
): { train: RareItem[]; test: RareItem[] } {
  if (!stratified) {
    const shuffled = shuffleDeterministic(items, seed);
    const nTest = Math.round(items.length * testFraction);
    return {
      test: shuffled.slice(0, nTest),
      train: shuffled.slice(nTest),
    };
  }
  const frauds = shuffleDeterministic(items.filter((x) => x.isFraud), seed + 11);
  const safes = shuffleDeterministic(items.filter((x) => !x.isFraud), seed + 29);
  const nTestFraud = Math.max(1, Math.round(frauds.length * testFraction));
  const nTestSafe = Math.round(safes.length * testFraction);

  const test = shuffleDeterministic(
    [...frauds.slice(0, nTestFraud), ...safes.slice(0, nTestSafe)],
    seed + 53,
  );
  const train = shuffleDeterministic(
    [...frauds.slice(nTestFraud), ...safes.slice(nTestSafe)],
    seed + 71,
  );
  return { train, test };
}
