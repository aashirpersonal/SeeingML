// Pure, deterministic math utilities for the Linear Regression visual story labs.
// Zero React, zero DOM — keeps all interactive labs clean and fast.

export interface HomePoint {
  readonly id: string;
  readonly label: string;
  readonly sizeSqm: number; // 25 – 145 m²
  readonly priceK: number;  // £150k – £950k
  readonly isOutlier?: boolean;
}

export interface LineFit {
  readonly slope: number;     // £k per m²
  readonly intercept: number; // £k base price at 0 m²
  readonly mae: number;       // average absolute miss (£k)
  readonly rmse: number;      // root mean squared miss (£k)
  readonly mse: number;       // mean squared error (£k²)
}

export const LONDON_HOMES: readonly HomePoint[] = [
  { id: 'h1',  label: 'Studio flat, Hackney',         sizeSqm: 34,  priceK: 265 },
  { id: 'h2',  label: '1-bed flat, Peckham',          sizeSqm: 46,  priceK: 310 },
  { id: 'h3',  label: '1-bed flat, Finsbury Park',    sizeSqm: 54,  priceK: 375 },
  { id: 'h4',  label: '2-bed flat, Brixton',          sizeSqm: 66,  priceK: 390 },
  { id: 'h5',  label: '2-bed flat, Walthamstow',      sizeSqm: 76,  priceK: 460 },
  { id: 'h6',  label: '2-bed flat, Clapham',          sizeSqm: 86,  priceK: 455 },
  { id: 'h7',  label: '3-bed terrace, Ealing',        sizeSqm: 98,  priceK: 530 },
  { id: 'h8',  label: '3-bed house, Greenwich',       sizeSqm: 110, priceK: 540 },
  { id: 'h9',  label: '3-bed house, Chiswick',        sizeSqm: 122, priceK: 615 },
  { id: 'h10', label: '4-bed family home, Richmond',  sizeSqm: 134, priceK: 645 },
];

export const PENTHOUSE_OUTLIER: HomePoint = {
  id: 'mayfair-penthouse',
  label: 'Luxury studio, Mayfair',
  sizeSqm: 44,
  priceK: 910,
  isOutlier: true,
};

export function predictPrice(slope: number, intercept: number, sizeSqm: number): number {
  return intercept + slope * sizeSqm;
}

export function evaluateLine(
  points: readonly HomePoint[],
  slope: number,
  intercept: number,
): LineFit {
  if (points.length === 0) {
    return { slope, intercept, mae: 0, rmse: 0, mse: 0 };
  }
  let sumAbs = 0;
  let sumSq = 0;
  for (const p of points) {
    const err = predictPrice(slope, intercept, p.sizeSqm) - p.priceK;
    sumAbs += Math.abs(err);
    sumSq += err * err;
  }
  const mse = sumSq / points.length;
  return {
    slope,
    intercept,
    mae: sumAbs / points.length,
    rmse: Math.sqrt(mse),
    mse,
  };
}

/** Exact ordinary least squares (OLS) best-fit line. */
export function fitOLS(points: readonly HomePoint[]): LineFit {
  const n = points.length;
  if (n === 0) return { slope: 0, intercept: 0, mae: 0, rmse: 0, mse: 0 };
  if (n === 1) return evaluateLine(points, 0, points[0].priceK);

  let meanX = 0;
  let meanY = 0;
  for (const p of points) {
    meanX += p.sizeSqm;
    meanY += p.priceK;
  }
  meanX /= n;
  meanY /= n;

  let num = 0;
  let den = 0;
  for (const p of points) {
    const dx = p.sizeSqm - meanX;
    num += dx * (p.priceK - meanY);
    den += dx * dx;
  }
  const slope = den > 1e-9 ? num / den : 0;
  const intercept = meanY - slope * meanX;
  return evaluateLine(points, slope, intercept);
}

/** Outlier-resistant Huber-weighted linear fit via IRLS (18 deterministic iterations). */
export function fitRobust(points: readonly HomePoint[], delta = 45): LineFit {
  const n = points.length;
  if (n <= 2) return fitOLS(points);

  let { slope, intercept } = fitOLS(points);
  const weights = new Array<number>(n).fill(1);

  for (let iter = 0; iter < 18; iter++) {
    for (let i = 0; i < n; i++) {
      const r = Math.abs(predictPrice(slope, intercept, points[i].sizeSqm) - points[i].priceK);
      weights[i] = r <= delta ? 1 : delta / r;
    }

    let wSum = 0;
    let meanX = 0;
    let meanY = 0;
    for (let i = 0; i < n; i++) {
      wSum += weights[i];
      meanX += weights[i] * points[i].sizeSqm;
      meanY += weights[i] * points[i].priceK;
    }
    meanX /= wSum;
    meanY /= wSum;

    let num = 0;
    let den = 0;
    for (let i = 0; i < n; i++) {
      const dx = points[i].sizeSqm - meanX;
      num += weights[i] * dx * (points[i].priceK - meanY);
      den += weights[i] * dx * dx;
    }
    slope = den > 1e-9 ? num / den : 0;
    intercept = meanY - slope * meanX;
  }

  return evaluateLine(points, slope, intercept);
}

/**
 * One gradient descent step computed in centred coordinates (x - meanX) so
 * slope and intercept converge smoothly and visibly without ill-conditioning.
 */
export function gradientStepLine(
  points: readonly HomePoint[],
  slope: number,
  intercept: number,
  stepStrength: number, // 0.12 = gentle, 0.38 = just right, 1.06 = overshooting/reckless
): { slope: number; intercept: number } {
  const n = points.length;
  if (n === 0) return { slope, intercept };

  let meanX = 0;
  for (const p of points) meanX += p.sizeSqm;
  meanX /= n;

  let varX = 0;
  for (const p of points) varX += (p.sizeSqm - meanX) ** 2;
  varX = Math.max(varX / n, 1);

  // Value of line at meanX (orthogonal to slope!)
  const midY = intercept + slope * meanX;

  let dMidY = 0;
  let dSlope = 0;
  for (const p of points) {
    const cx = p.sizeSqm - meanX;
    const pred = midY + slope * cx;
    const err = pred - p.priceK;
    dMidY += (2 / n) * err;
    dSlope += (2 / n) * err * cx;
  }

  // Exact optimal step for quadratic bowl is 0.5 in normalised curvature (varX).
  const nextMidY = midY - stepStrength * 0.5 * dMidY;
  const nextSlope = Math.max(-4, Math.min(11, slope - (stepStrength * 0.5 * dSlope) / varX));
  const nextIntercept = nextMidY - nextSlope * meanX;

  return { slope: nextSlope, intercept: nextIntercept };
}

/** Builds a smooth error-vs-slope curve keeping the line anchored through the data mean. */
export function buildSlopeBowl(
  points: readonly HomePoint[],
  minSlope = 0,
  maxSlope = 8,
  samples = 65,
): Array<{ slope: number; rmse: number }> {
  const n = points.length;
  let meanX = 0;
  let meanY = 0;
  for (const p of points) {
    meanX += p.sizeSqm;
    meanY += p.priceK;
  }
  meanX /= n;
  meanY /= n;

  const curve: Array<{ slope: number; rmse: number }> = [];
  for (let i = 0; i < samples; i++) {
    const s = minSlope + (i / (samples - 1)) * (maxSlope - minSlope);
    const b = meanY - s * meanX;
    curve.push({ slope: s, rmse: evaluateLine(points, s, b).rmse });
  }
  return curve;
}
