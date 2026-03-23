export interface ClassificationPoint {
  x: number;
  y: number;
  classLabel: number;
}

export interface ClassificationDatasetOptions {
  numClasses: number;
  pointsPerClass: number;
  noiseLevel: number; // 0–1; scales the Gaussian std
  seed?: number;
}

// Mulberry32 PRNG — deterministic, fast, adequate statistical quality for visualisation.
function mulberry32(seed: number): () => number {
  return function () {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Box-Muller transform — generates a pair of independent standard normal samples.
function gaussianPair(rand: () => number): [number, number] {
  let u = 0;
  let v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  const mag = Math.sqrt(-2.0 * Math.log(u));
  return [mag * Math.cos(2.0 * Math.PI * v), mag * Math.sin(2.0 * Math.PI * v)];
}

// Class centres are arranged so that at low noise the clusters are clearly separated.
// For 2 classes: diagonal arrangement. For 3 classes: equilateral triangle.
const CLASS_CENTERS_2: [number, number][] = [
  [-1.3, -0.7],
  [1.3, 0.7],
];

const CLASS_CENTERS_3: [number, number][] = [
  [0.0, 1.6],
  [-1.4, -0.8],
  [1.4, -0.8],
];

export function randomClassificationDataset(
  options: ClassificationDatasetOptions,
): ClassificationPoint[] {
  const { numClasses, pointsPerClass, noiseLevel } = options;

  // Seed encodes all three parameters so changing any of them regenerates fresh data.
  const effectiveSeed =
    (options.seed ?? 42) + numClasses * 97 + pointsPerClass * 3 + Math.round(noiseLevel * 1000);
  const rand = mulberry32(effectiveSeed);

  const centers = numClasses === 2 ? CLASS_CENTERS_2 : CLASS_CENTERS_3;

  // Noise level 0 → std ≈ 0.22 (tight clusters). Noise level 1 → std ≈ 1.52 (heavy overlap).
  const std = 0.22 + noiseLevel * 1.3;

  const points: ClassificationPoint[] = [];

  for (let c = 0; c < numClasses; c++) {
    const [cx, cy] = centers[c];
    for (let i = 0; i < pointsPerClass; i++) {
      const [nx, ny] = gaussianPair(rand);
      points.push({
        x: cx + nx * std,
        y: cy + ny * std,
        classLabel: c,
      });
    }
  }

  return points;
}
