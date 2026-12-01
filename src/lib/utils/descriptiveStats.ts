// Pure deterministic helpers and real-world datasets for
// Descriptive Statistics & Data Foundations (/learn/descriptive-statistics).

export interface NeighbourhoodRow {
  readonly id: string;
  readonly name: string;
  readonly monthlyRent: number; // £
  readonly rooms: number; // discrete numerical
  readonly walkMins: number; // continuous numerical
  readonly epcRating: 'A' | 'B' | 'C' | 'D'; // ordinal categorical
  readonly borough: 'Camden' | 'Hackney' | 'Greenwich' | 'Richmond'; // nominal categorical
}

export const SAMPLE_FLATS_TABLE: readonly NeighbourhoodRow[] = [
  { id: 'f1', name: 'Flat 1', monthlyRent: 1650, rooms: 1, walkMins: 4.5, epcRating: 'B', borough: 'Hackney' },
  { id: 'f2', name: 'Flat 2', monthlyRent: 2150, rooms: 2, walkMins: 7.2, epcRating: 'C', borough: 'Camden' },
  { id: 'f3', name: 'Flat 3', monthlyRent: 1480, rooms: 1, walkMins: 11.0, epcRating: 'D', borough: 'Greenwich' },
  { id: 'f4', name: 'Flat 4', monthlyRent: 2680, rooms: 3, walkMins: 3.1, epcRating: 'A', borough: 'Richmond' },
  { id: 'f5', name: 'Flat 5', monthlyRent: 1920, rooms: 2, walkMins: 6.4, epcRating: 'B', borough: 'Hackney' },
];

// 9 neighbourhood annual salaries (£k) — 10th dot is draggable up to £450k!
export const BASE_SALARIES_K: readonly number[] = [32, 36, 39, 41, 43, 46, 49, 52, 56];

export function computeMean(values: readonly number[]): number {
  if (values.length === 0) return 0;
  return Number((values.reduce((a, b) => a + b, 0) / values.length).toFixed(2));
}

export function computeQuantile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return Number((sorted[lo] * (1 - frac) + sorted[hi] * frac).toFixed(2));
}

export function computeSummary(values: readonly number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  const mean = computeMean(sorted);
  const q1 = computeQuantile(sorted, 0.25);
  const median = computeQuantile(sorted, 0.5);
  const q3 = computeQuantile(sorted, 0.75);
  const iqr = Number((q3 - q1).toFixed(2));
  const variance =
    sorted.reduce((acc, v) => acc + (v - mean) ** 2, 0) / Math.max(1, sorted.length);
  const sd = Number(Math.sqrt(variance).toFixed(2));
  return {
    sorted,
    min: sorted[0] ?? 0,
    max: sorted[sorted.length - 1] ?? 0,
    mean,
    median,
    q1,
    q3,
    iqr,
    variance: Number(variance.toFixed(2)),
    sd,
  };
}

// Two takeaway delivery apps with the EXACT SAME 25-minute mean, controllable spread!
export function generateDeliveryTimes(spreadLevel: number): number[] {
  // Symmetric z-offsets with exact mean 0 and unit RMS
  const zOffsets = [-1.62, -1.25, -0.92, -0.62, -0.35, -0.1, 0.1, 0.35, 0.62, 0.92, 1.25, 1.62];
  return zOffsets.map((z) => Number(Math.max(4, Math.min(58, 25 + z * spreadLevel)).toFixed(1)));
}

// Three distinct real-world datasets sharing nearly identical mean (~50) and SD (~18)
export interface DistributionShape {
  readonly id: 'symmetric' | 'right-skew' | 'bimodal';
  readonly label: string;
  readonly story: string;
  readonly values: readonly number[];
}

export const SHAPE_EXAMPLES: readonly DistributionShape[] = [
  {
    id: 'symmetric',
    label: 'Symmetric Bell (Adult Commute Mins)',
    story: 'Mean and Median sit right on top of each other. Classic symmetric shape where average describes a typical commuter honestly.',
    values: [16, 24, 30, 35, 39, 43, 46, 48, 50, 52, 54, 57, 61, 65, 70, 76, 84],
  },
  {
    id: 'right-skew',
    label: 'Right-Skewed (Café Order Spend £)',
    story: 'Most customers spend £20 to £40, while a handful of big office catering orders pull the Mean far to the right of the Median!',
    values: [18, 21, 23, 25, 27, 29, 31, 33, 36, 40, 46, 54, 66, 78, 92, 108, 125],
  },
  {
    id: 'bimodal',
    label: 'Two Peaks / Bimodal (Restaurant Rush)',
    story: 'Lunch crowd clusters around 25 mins and dinner rush clusters around 75 mins. The 50-minute Mean lands right in the empty trough where almost nobody sits!',
    values: [18, 21, 23, 25, 26, 28, 30, 32, 50, 68, 70, 72, 74, 75, 77, 79, 82],
  },
];
