// Pure deterministic math helpers and real-world bank card datasets for
// the flagship Logistic Regression guide (/learn/logistic-regression).
// Zero React/DOM imports so every lab stays small, testable, and predictable.

export interface CardTx1D {
  readonly id: string;
  readonly amount: number; // GBP (£)
  readonly fraud: 0 | 1;
  readonly label: string;
}

export interface CardTx2D {
  readonly id: string;
  readonly amount: number; // GBP (£0 - £1200)
  readonly distanceKm: number; // km from home (0 - 500)
  readonly fraud: 0 | 1;
  readonly label: string;
}

export interface RingTx {
  readonly id: string;
  readonly amount: number; // GBP (£0 - £1000)
  readonly lateNight: number; // hours past 6 PM (0 - 8)
  readonly fraud: 0 | 1;
  readonly label: string;
}

// 14 realistic bank card transactions for 1D sigmoid & linear failure labs
export const CARD_TX_1D: readonly CardTx1D[] = [
  { id: 't1', amount: 18, fraud: 0, label: '£18 Morning coffee & croissant' },
  { id: 't2', amount: 42, fraud: 0, label: '£42 Local supermarket shop' },
  { id: 't3', amount: 75, fraud: 0, label: '£75 Train ticket to Reading' },
  { id: 't4', amount: 120, fraud: 0, label: '£120 Dinner with friends' },
  { id: 't5', amount: 175, fraud: 0, label: '£175 Running shoes online' },
  { id: 't6', amount: 240, fraud: 0, label: '£240 Dentist checkup' },
  { id: 't7', amount: 310, fraud: 0, label: '£310 Weekend hotel stay' },
  { id: 't8', amount: 290, fraud: 1, label: '£290 Gift cards bought abroad' },
  { id: 't9', amount: 380, fraud: 1, label: '£380 Unrecognised electronics' },
  { id: 't10', amount: 460, fraud: 1, label: '£460 Luxury trainers (3 AM)' },
  { id: 't11', amount: 550, fraud: 1, label: '£550 Wire transfer overseas' },
  { id: 't12', amount: 640, fraud: 1, label: '£640 Phone order, new address' },
  { id: 't13', amount: 740, fraud: 1, label: '£740 Designer watch purchase' },
  { id: 't14', amount: 850, fraud: 1, label: '£850 Crypto voucher top-up' },
];

// Extreme confirmed fraud purchase that flattens a straight OLS line on 0/1 outcomes
// while leaving logistic regression's saturating S-curve completely unbothered!
export const EXTREME_FRAUD_WIRE: CardTx1D = {
  id: 'mega-fraud',
  amount: 2200,
  fraud: 1,
  label: '£2,200 Overseas luxury wire (confirmed fraud!)',
};

// 22 realistic 2D transactions (Amount £ vs Distance from home km)
export const CARD_TX_2D: readonly CardTx2D[] = [
  // Safe local / low-to-medium spend
  { id: 'd1', amount: 45, distanceKm: 5, fraud: 0, label: '£45 Groceries (5 km)' },
  { id: 'd2', amount: 110, distanceKm: 18, fraud: 0, label: '£110 Family dinner (18 km)' },
  { id: 'd3', amount: 220, distanceKm: 12, fraud: 0, label: '£220 Bike repair (12 km)' },
  { id: 'd4', amount: 360, distanceKm: 25, fraud: 0, label: '£360 Home appliance (25 km)' },
  { id: 'd5', amount: 520, distanceKm: 15, fraud: 0, label: '£520 Local furniture store (15 km)' },
  { id: 'd6', amount: 85, distanceKm: 130, fraud: 0, label: '£85 Day-trip lunch (130 km)' },
  { id: 'd7', amount: 160, distanceKm: 210, fraud: 0, label: '£160 Weekend B&B (210 km)' },
  { id: 'd8', amount: 260, distanceKm: 95, fraud: 0, label: '£260 Outlet shopping (95 km)' },
  { id: 'd9', amount: 70, distanceKm: 340, fraud: 0, label: '£70 Airport meal (340 km)' },
  { id: 'd10', amount: 410, distanceKm: 80, fraud: 0, label: '£410 Car tyres (80 km)' },
  { id: 'd11', amount: 300, distanceKm: 175, fraud: 0, label: '£300 Conference hotel (175 km)' },
  // Fraudulent (higher spend and/or far from home)
  { id: 'f1', amount: 480, distanceKm: 360, fraud: 1, label: '£480 Phone shop (360 km)' },
  { id: 'f2', amount: 640, distanceKm: 260, fraud: 1, label: '£640 Gift cards (260 km)' },
  { id: 'f3', amount: 790, distanceKm: 140, fraud: 1, label: '£790 Laptop order (140 km)' },
  { id: 'f4', amount: 920, distanceKm: 420, fraud: 1, label: '£920 Jewellery store (420 km)' },
  { id: 'f5', amount: 310, distanceKm: 450, fraud: 1, label: '£310 Overseas ATM (450 km)' },
  { id: 'f6', amount: 550, distanceKm: 410, fraud: 1, label: '£550 Designer sneakers (410 km)' },
  { id: 'f7', amount: 860, distanceKm: 290, fraud: 1, label: '£860 Electronics hub (290 km)' },
  { id: 'f8', amount: 1050, distanceKm: 190, fraud: 1, label: '£1,050 Watch boutique (190 km)' },
  { id: 'f9', amount: 720, distanceKm: 460, fraud: 1, label: '£720 Wire transfer (460 km)' },
  { id: 'f10', amount: 1020, distanceKm: 75, fraud: 1, label: '£1,020 Rush voucher (75 km)' },
  { id: 'f11', amount: 430, distanceKm: 280, fraud: 1, label: '£430 Unfamiliar store (280 km)' },
];

// Non-linear fraud pattern: tiny card-testing probes (£3-£15) AND huge spikes (£650+)
// are fraud, while normal everyday spending (£50-£420) is safe.
export const CARD_TEST_RING: readonly RingTx[] = [
  // Tiny card-testing probes (fraud = 1)
  { id: 'r1', amount: 4, lateNight: 6.2, fraud: 1, label: '£4 Card-test probe (12:10 AM)' },
  { id: 'r2', amount: 9, lateNight: 5.1, fraud: 1, label: '£9 Micro-charge test (11:05 PM)' },
  { id: 'r3', amount: 14, lateNight: 7.0, fraud: 1, label: '£14 Foreign app probe (1:00 AM)' },
  { id: 'r4', amount: 22, lateNight: 3.4, fraud: 1, label: '£22 Unknown donation test' },
  { id: 'r5', amount: 11, lateNight: 2.1, fraud: 1, label: '£11 Automated check charge' },
  // Normal everyday spend (safe = 0)
  { id: 'r6', amount: 120, lateNight: 1.5, fraud: 0, label: '£120 Weekly shop' },
  { id: 'r7', amount: 165, lateNight: 2.8, fraud: 0, label: '£165 Dinner out' },
  { id: 'r8', amount: 210, lateNight: 4.5, fraud: 0, label: '£210 Train & hotel' },
  { id: 'r9', amount: 245, lateNight: 1.2, fraud: 0, label: '£245 Coat purchase' },
  { id: 'r10', amount: 290, lateNight: 3.9, fraud: 0, label: '£290 Home supplies' },
  { id: 'r11', amount: 330, lateNight: 6.0, fraud: 0, label: '£330 Flight booking' },
  { id: 'r12', amount: 380, lateNight: 2.4, fraud: 0, label: '£380 Bicycle gear' },
  { id: 'r13', amount: 190, lateNight: 5.8, fraud: 0, label: '£190 Late concert tickets' },
  { id: 'r14', amount: 260, lateNight: 7.2, fraud: 0, label: '£260 Online groceries' },
  { id: 'r15', amount: 145, lateNight: 4.2, fraud: 0, label: '£145 Pharmacy & gifts' },
  // Huge cash-out spikes (fraud = 1)
  { id: 'r16', amount: 640, lateNight: 2.2, fraud: 1, label: '£640 Bulk gift cards' },
  { id: 'r17', amount: 720, lateNight: 5.5, fraud: 1, label: '£720 Phone order abroad' },
  { id: 'r18', amount: 810, lateNight: 3.8, fraud: 1, label: '£810 Luxury handbag' },
  { id: 'r19', amount: 890, lateNight: 6.8, fraud: 1, label: '£890 Crypto voucher' },
  { id: 'r20', amount: 950, lateNight: 1.9, fraud: 1, label: '£950 Wire transfer' },
];

export function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/** Predict fraud probability from 1D amount using steepness k (per £100) and midpoint (£) */
export function predictSigmoid1D(amount: number, steepness: number, midpoint: number): number {
  return sigmoid(steepness * ((amount - midpoint) / 100));
}

/** Ordinary Least Squares straight line on (amount, fraud) to show why linear regression breaks */
export function fitLinear1D(points: readonly CardTx1D[]): { slope: number; intercept: number } {
  const n = points.length;
  if (n === 0) return { slope: 0, intercept: 0.5 };
  let sumX = 0;
  let sumY = 0;
  for (const p of points) {
    sumX += p.amount;
    sumY += p.fraud;
  }
  const mx = sumX / n;
  const my = sumY / n;
  let num = 0;
  let den = 0;
  for (const p of points) {
    const dx = p.amount - mx;
    num += dx * (p.fraud - my);
    den += dx * dx;
  }
  const slope = den === 0 ? 0 : num / den;
  return { slope, intercept: my - slope * mx };
}

/** Single-point binary cross-entropy (log-loss) clamped safely away from 0/1 */
export function singleLogLoss(prob: number, y: 0 | 1): number {
  const p = Math.min(0.9995, Math.max(0.0005, prob));
  return y === 1 ? -Math.log(p) : -Math.log(1 - p);
}

/** Mean binary cross-entropy across 1D points given steepness (per £100) and midpoint (£) */
export function computeLogLoss1D(
  points: readonly CardTx1D[],
  steepness: number,
  midpoint: number,
): number {
  if (points.length === 0) return 0;
  let sum = 0;
  for (const pt of points) {
    sum += singleLogLoss(predictSigmoid1D(pt.amount, steepness, midpoint), pt.fraud);
  }
  return sum / points.length;
}

/** Confusion matrix counts for 1D points at a chosen probability threshold */
export function evaluateConfusion1D(
  points: readonly CardTx1D[],
  steepness: number,
  midpoint: number,
  threshold: number,
): { tp: number; fp: number; tn: number; fn: number; accuracy: number } {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (const pt of points) {
    const pred = predictSigmoid1D(pt.amount, steepness, midpoint) >= threshold ? 1 : 0;
    if (pred === 1 && pt.fraud === 1) tp++;
    else if (pred === 1 && pt.fraud === 0) fp++;
    else if (pred === 0 && pt.fraud === 0) tn++;
    else fn++;
  }
  const total = points.length || 1;
  return { tp, fp, tn, fn, accuracy: (tp + tn) / total };
}

/** Fit 1D logistic regression with mild L2 regularisation (prevents divergence on clean splits) */
export function fitLogistic1D(
  points: readonly CardTx1D[],
  iterations = 600,
): { steepness: number; midpoint: number; logLoss: number } {
  // Work in scaled coordinates u = amount / 100
  let w = 0.2;
  let b = -0.6;
  const lr = 0.18;
  const l2 = 0.004;
  const n = points.length || 1;

  for (let iter = 0; iter < iterations; iter++) {
    let gw = 0;
    let gb = 0;
    for (const pt of points) {
      const u = pt.amount / 100;
      const p = sigmoid(w * u + b);
      const err = p - pt.fraud;
      gw += err * u;
      gb += err;
    }
    w -= lr * (gw / n + l2 * w);
    b -= lr * (gb / n);
  }

  const steepness = Number(Math.max(0.15, Math.min(6, w)).toFixed(4));
  const midpoint = Number((Math.abs(w) < 1e-4 ? 300 : (-b / w) * 100).toFixed(2));
  return {
    steepness,
    midpoint,
    logLoss: Number(computeLogLoss1D(points, steepness, midpoint).toFixed(4)),
  };
}

/** One gradient descent step on 1D logistic regression in (steepness, midpoint) space */
export function stepLogistic1D(
  points: readonly CardTx1D[],
  steepness: number,
  midpoint: number,
  lr = 0.35,
): { steepness: number; midpoint: number } {
  // Parameterise z = w * u + b where u = amount / 100, w = steepness, b = -steepness * (midpoint / 100)
  const n = points.length || 1;
  const w = steepness;
  const b = -steepness * (midpoint / 100);
  let gw = 0;
  let gb = 0;
  for (const pt of points) {
    const u = pt.amount / 100;
    const p = sigmoid(w * u + b);
    const err = p - pt.fraud;
    gw += err * u;
    gb += err;
  }
  const nextW = Math.max(0.15, Math.min(4.5, w - lr * (gw / n + 0.005 * w)));
  const nextB = b - lr * 1.4 * (gb / n);
  const nextMid = Math.max(60, Math.min(780, (-nextB / nextW) * 100));
  return { steepness: nextW, midpoint: nextMid };
}

export interface Logistic2DFit {
  readonly w1: number; // weight on amount / 1000
  readonly w2: number; // weight on distanceKm / 500
  readonly b: number;
  readonly accuracy: number;
  readonly logLoss: number;
}

export function predictLogistic2D(
  amount: number,
  distanceKm: number,
  fit: { w1: number; w2: number; b: number },
): number {
  const x1 = amount / 1000;
  const x2 = distanceKm / 500;
  return sigmoid(fit.w1 * x1 + fit.w2 * x2 + fit.b);
}

export function fitLogistic2D(
  points: readonly CardTx2D[],
  threshold = 0.5,
): Logistic2DFit {
  let w1 = 0.5;
  let w2 = 0.5;
  let b = -0.5;
  const lr = 0.9;
  const l2 = 0.006;
  const n = points.length || 1;

  for (let iter = 0; iter < 500; iter++) {
    let g1 = 0;
    let g2 = 0;
    let gb = 0;
    for (const pt of points) {
      const x1 = pt.amount / 1000;
      const x2 = pt.distanceKm / 500;
      const p = sigmoid(w1 * x1 + w2 * x2 + b);
      const err = p - pt.fraud;
      g1 += err * x1;
      g2 += err * x2;
      gb += err;
    }
    w1 -= lr * (g1 / n + l2 * w1);
    w2 -= lr * (g2 / n + l2 * w2);
    b -= lr * (gb / n);
  }

  const rw1 = Number(w1.toFixed(4));
  const rw2 = Number(w2.toFixed(4));
  const rb = Number(b.toFixed(4));

  let correct = 0;
  let lossSum = 0;
  for (const pt of points) {
    const p = predictLogistic2D(pt.amount, pt.distanceKm, { w1: rw1, w2: rw2, b: rb });
    lossSum += singleLogLoss(p, pt.fraud);
    if ((p >= threshold ? 1 : 0) === pt.fraud) correct++;
  }

  return {
    w1: rw1,
    w2: rw2,
    b: rb,
    accuracy: Number((correct / n).toFixed(4)),
    logLoss: Number((lossSum / n).toFixed(4)),
  };
}
