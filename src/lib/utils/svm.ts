// Pure deterministic datasets and RBF evaluator for
// Support Vector Machines (/learn/support-vector-machines).

export interface ChipPoint {
  readonly id: string;
  readonly x: number; // 0..100
  readonly y: number; // 0..100
  readonly label: 1 | -1; // 1 = Pass (green), -1 = Defect (coral)
  readonly isSV?: boolean;
}

// Lab 1: Clean linearly separable chips around x + y = 100
// Support vectors sit exactly along x + y = 84 (coral) and x + y = 116 (green)
export const SVM_SEPARABLE: readonly ChipPoint[] = [
  // Defect (-1): x + y <= 84
  { id: 'd1', x: 16, y: 24, label: -1 },
  { id: 'd2', x: 24, y: 42, label: -1 },
  { id: 'd3', x: 14, y: 58, label: -1 },
  { id: 'd4', x: 36, y: 20, label: -1 },
  { id: 'd5', x: 48, y: 18, label: -1 },
  { id: 'd6', x: 26, y: 58, label: -1, isSV: true }, // x+y = 84
  { id: 'd7', x: 52, y: 32, label: -1, isSV: true }, // x+y = 84
  // Pass (+1): x + y >= 116
  { id: 'p1', x: 84, y: 78, label: 1 },
  { id: 'p2', x: 76, y: 62, label: 1 },
  { id: 'p3', x: 88, y: 44, label: 1 },
  { id: 'p4', x: 64, y: 84, label: 1 },
  { id: 'p5', x: 56, y: 78, label: 1 },
  { id: 'p6', x: 46, y: 70, label: 1, isSV: true }, // x+y = 116
  { id: 'p7', x: 72, y: 44, label: 1, isSV: true }, // x+y = 116
];

// Lab 2: Overlapping chips with 2 noisy outliers crossing the margin
export const SVM_NOISY: readonly ChipPoint[] = [
  { id: 'n1', x: 18, y: 22, label: -1 },
  { id: 'n2', x: 26, y: 44, label: -1 },
  { id: 'n3', x: 16, y: 62, label: -1 },
  { id: 'n4', x: 38, y: 26, label: -1 },
  { id: 'n5', x: 46, y: 34, label: -1 },
  { id: 'n6', x: 28, y: 56, label: -1 },
  { id: 'n7', x: 56, y: 54, label: -1 }, // noisy coral outlier sitting in green territory!
  { id: 'p1', x: 84, y: 76, label: 1 },
  { id: 'p2', x: 74, y: 60, label: 1 },
  { id: 'p3', x: 86, y: 46, label: 1 },
  { id: 'p4', x: 62, y: 82, label: 1 },
  { id: 'p5', x: 52, y: 72, label: 1 },
  { id: 'p6', x: 70, y: 44, label: 1 },
  { id: 'p7', x: 46, y: 48, label: 1 }, // borderline green dot inside margin
];

// Lab 3: Concentric rings (inner safe green core, outer defective coral ring)
export const SVM_RINGS: readonly ChipPoint[] = (() => {
  const pts: ChipPoint[] = [];
  // 10 inner Pass points (radius 8..18 around 50,50)
  for (let i = 0; i < 10; i++) {
    const ang = (i / 10) * Math.PI * 2 + 0.2;
    const rad = i % 2 === 0 ? 10 : 17;
    pts.push({
      id: `in-${i}`,
      x: Number((50 + Math.cos(ang) * rad).toFixed(1)),
      y: Number((50 + Math.sin(ang) * rad).toFixed(1)),
      label: 1,
    });
  }
  // 14 outer Defect points (radius 33..41 around 50,50)
  for (let i = 0; i < 14; i++) {
    const ang = (i / 14) * Math.PI * 2;
    const rad = i % 2 === 0 ? 35 : 40;
    pts.push({
      id: `out-${i}`,
      x: Number((50 + Math.cos(ang) * rad).toFixed(1)),
      y: Number((50 + Math.sin(ang) * rad).toFixed(1)),
      label: -1,
    });
  }
  return pts;
})();

// Lab 4: Curved crescent dataset for RBF gamma playground
export const SVM_CURVED: readonly ChipPoint[] = [
  // Upper-left green arch
  { id: 'g1', x: 18, y: 42, label: 1 },
  { id: 'g2', x: 26, y: 66, label: 1 },
  { id: 'g3', x: 38, y: 78, label: 1 },
  { id: 'g4', x: 54, y: 76, label: 1 },
  { id: 'g5', x: 66, y: 60, label: 1 },
  { id: 'g6', x: 34, y: 58, label: 1 },
  { id: 'g7', x: 48, y: 64, label: 1 },
  { id: 'g8', x: 76, y: 24, label: 1 }, // lone noisy green outlier in coral zone!
  // Lower-right coral arch
  { id: 'c1', x: 34, y: 34, label: -1 },
  { id: 'c2', x: 48, y: 22, label: -1 },
  { id: 'c3', x: 64, y: 20, label: -1 },
  { id: 'c4', x: 78, y: 34, label: -1 },
  { id: 'c5', x: 84, y: 54, label: -1 },
  { id: 'c6', x: 56, y: 38, label: -1 },
  { id: 'c7', x: 70, y: 42, label: -1 },
  { id: 'c8', x: 24, y: 22, label: -1 },
];

// Deterministic kernel score f(x, y) = sum_i label_i * exp(-gamma * ||p - p_i||^2)
// Coordinates normalized to [0, 1] so gamma values 0.4, 8, 95 behave intuitively!
export function rbfDecisionScore(
  x: number,
  y: number,
  gammaScaled: number,
): number {
  const nx = x / 100;
  const ny = y / 100;
  let sum = 0;
  for (const p of SVM_CURVED) {
    const dx = nx - p.x / 100;
    const dy = ny - p.y / 100;
    const d2 = dx * dx + dy * dy;
    sum += p.label * Math.exp(-gammaScaled * d2);
  }
  return Number(sum.toFixed(4));
}
