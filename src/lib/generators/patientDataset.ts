// Patient age vs blood pressure dataset generator.
// Used by ScatterBoundaryPlayground when 'outlierCount' is present in values (patient mode).
//
// Generates a fixed base cluster of 200 patients with seed 42, then applies
// quality problems on top: noise (measurement variability), injected impossible records,
// missing values (hollow circles), and systematic calibration bias on the older ward.

export interface PatientPoint {
  age: number;
  bp: number;
  missing: boolean;
  isInjectedError: boolean;
  isBiased: boolean;
}

export interface PatientDatasetOptions {
  noiseLevel: number;     // 0–1 — multiplicative spread on base cluster
  outlierCount: number;   // 0–20 — number of impossible records to inject
  missingFraction: number;// 0–0.4 — fraction of base patients marked as hollow
  systematicBias: number; // 0–50 mmHg — upward shift for age > 55 ward
}

// Mulberry32 PRNG — same algorithm used in randomClassificationDataset.ts for consistency.
function mulberry32(seed: number): () => number {
  let s = seed;
  return function () {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Box-Muller transform for N(0,1) samples.
function stdNormal(rand: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Fixed impossible records — same set used regardless of seed so they always appear at the
// same positions when outlierCount is increased.
const IMPOSSIBLE_RECORDS: Array<{ age: number; bp: number }> = [
  { age: -5, bp: 120 },
  { age: -12, bp: 85 },
  { age: 0, bp: 145 },
  { age: 3, bp: 220 },
  { age: 155, bp: 180 },
  { age: 140, bp: 90 },
  { age: 45, bp: 0 },
  { age: 62, bp: 0 },
  { age: 78, bp: 5 },
  { age: 35, bp: 295 },
  { age: 55, bp: 310 },
  { age: 200, bp: 130 },
  { age: -8, bp: 200 },
  { age: 170, bp: 70 },
  { age: 30, bp: 1 },
  { age: 90, bp: 0 },
  { age: -20, bp: 165 },
  { age: 120, bp: 305 },
  { age: 8, bp: 185 },
  { age: 250, bp: 110 },
];

// BASE_COUNT: number of base (non-injected) patients. Fixed for a consistent cluster.
const BASE_COUNT = 200;

export function generatePatientDataset(options: PatientDatasetOptions): PatientPoint[] {
  const { noiseLevel, outlierCount, missingFraction, systematicBias } = options;

  // Separate seeds for base data, missing, and bias so each parameter is independent.
  const baseRand = mulberry32(42);
  const missingRand = mulberry32(137);

  // Base spread: at noiseLevel = 0, measurements are tight; at 1, heavily spread.
  const baseNoiseAge = 6 + noiseLevel * 14;   // ± std for age perturbation
  const baseNoiseBP = 8 + noiseLevel * 25;     // ± std for BP perturbation

  const base: PatientPoint[] = [];

  for (let i = 0; i < BASE_COUNT; i++) {
    // Age: uniform base between 25 and 80, then perturb with noise.
    const ageBase = 25 + baseRand() * 55;
    const age = ageBase + stdNormal(baseRand) * baseNoiseAge * 0.4;

    // BP: slight upward trend with age (roughly 0.6 mmHg per year above 25), plus noise.
    const bpBase = 78 + (ageBase - 25) * 0.65;
    const bp = bpBase + stdNormal(baseRand) * baseNoiseBP;

    // Systematic bias: shift older ward (age > 55) blood pressure readings upward.
    const inOlderWard = age > 55;
    const biasedBP = inOlderWard ? bp + systematicBias : bp;

    base.push({
      age: Math.max(-30, Math.min(200, age)),
      bp: Math.max(0, Math.min(320, biasedBP)),
      missing: false,
      isInjectedError: false,
      isBiased: inOlderWard && systematicBias > 0,
    });
  }

  // Apply missing fraction to base patients.
  const missingCount = Math.round(BASE_COUNT * missingFraction);
  // Shuffle indices with missingRand to pick which patients are missing.
  const indices = Array.from({ length: BASE_COUNT }, (_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(missingRand() * (i + 1));
    [indices[i], indices[j]] = [indices[j]!, indices[i]!];
  }
  for (let k = 0; k < missingCount; k++) {
    const idx = indices[k];
    if (idx !== undefined) base[idx]!.missing = true;
  }

  // Append injected error records (always after base patients so they can be keyed separately).
  const errors: PatientPoint[] = IMPOSSIBLE_RECORDS.slice(0, Math.min(outlierCount, IMPOSSIBLE_RECORDS.length)).map((r) => ({
    age: r.age,
    bp: r.bp,
    missing: false,
    isInjectedError: true,
    isBiased: false,
  }));

  return [...base, ...errors];
}

// ─── Feature Selection Dataset ────────────────────────────────────────────────
// Used by ScatterBoundaryPlayground in feature selection mode.
// Generates n patients with 6 features (all normalised to [0,1]) and a binary
// readmitted target. Correlations with target are structured so that prior
// admissions and length of stay are strong, medications is moderate (and
// correlated with prior admissions), age is moderate non-linear, distance is
// weak, and id_digit_sum is pure noise.

export interface FeatureSelectionPoint {
  prior_admissions: number;
  length_of_stay: number;
  age: number;
  medications: number;
  distance_km: number;
  id_digit_sum: number;
  readmitted: number;
}

export function generateFeatureSelectionDataset(seed: number = 42, n: number = 200): FeatureSelectionPoint[] {
  const rand = mulberry32(seed);
  const pts: FeatureSelectionPoint[] = [];

  for (let i = 0; i < n; i++) {
    // Latent health severity drives correlated clinical features.
    const s = rand() * 0.6 + 0.2; // [0.2, 0.8]

    // prior_admissions: strong positive signal, 0–7 raw, normalised /7
    const priorRaw = Math.min(7, Math.floor(s * 5 + rand() * 1.5));
    const prior_admissions = priorRaw / 7;

    // length_of_stay: strong positive signal, partially independent, 0–16 raw, normalised /16
    const stayRaw = Math.min(16, Math.floor(s * 12 + rand() * 4));
    const length_of_stay = stayRaw / 16;

    // medications: moderate signal, correlated with prior_admissions, 0–8 raw, normalised /8
    const medsRaw = Math.min(8, Math.floor(prior_admissions * 0.7 * 7 + rand() * 3));
    const medications = medsRaw / 8;

    // age: moderate non-linear signal (elevated risk >65), 18–89 raw, normalised to [0,1]
    const rawAge = 18 + Math.floor(rand() * 72);
    const age = (rawAge - 18) / 72;
    const ageSignal = rawAge > 65 ? 0.3 : 0.0;

    // distance_km: weak signal, 0–50 raw, normalised /50
    const distRaw = rand() * 50;
    const distance_km = distRaw / 50;
    const distSignal = distRaw < 5 ? 0.05 : 0.0;

    // id_digit_sum: pure noise, 0–44 raw, normalised /44
    const id_digit_sum = Math.floor(rand() * 45) / 44;

    // Readmission probability from clinical features only (noise feature excluded)
    const p = Math.min(1, Math.max(0,
      0.10
      + 0.35 * prior_admissions
      + 0.25 * length_of_stay
      + 0.15 * medications
      + ageSignal
      + distSignal
    ));

    pts.push({
      prior_admissions,
      length_of_stay,
      age,
      medications,
      distance_km,
      id_digit_sum,
      readmitted: rand() < p ? 1 : 0,
    });
  }

  return pts;
}
