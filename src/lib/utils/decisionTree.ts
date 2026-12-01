// Pure deterministic CART decision tree helpers and loan-approval dataset
// for Decision Trees (/learn/decision-trees).

export interface LoanApplicant {
  readonly id: string;
  readonly credit: number; // 500..800
  readonly income: number; // 20..100 (£k)
  readonly approved: boolean;
}

// 24 training applicants + 12 held-out test applicants
// Main rule: Credit >= 640 AND Income >= 45 (or very high credit >= 730)
// Includes 2 realistic noisy training rows so deep trees visibly overfit!
export const LOAN_TRAIN: readonly LoanApplicant[] = [
  // Approved cluster (high credit + solid income)
  { id: 't1', credit: 660, income: 58, approved: true },
  { id: 't2', credit: 685, income: 72, approved: true },
  { id: 't3', credit: 710, income: 64, approved: true },
  { id: 't4', credit: 740, income: 85, approved: true },
  { id: 't5', credit: 770, income: 68, approved: true },
  { id: 't6', credit: 755, income: 48, approved: true },
  { id: 't7', credit: 695, income: 90, approved: true },
  { id: 't8', credit: 650, income: 82, approved: true },
  { id: 't9', credit: 725, income: 52, approved: true },
  { id: 't10', credit: 785, income: 56, approved: true },
  { id: 't11', credit: 760, income: 50, approved: true },
  { id: 't12', credit: 565, income: 64, approved: true }, // noisy outlier in rejected zone
  // Rejected cluster (low credit or low income < 45)
  { id: 'r1', credit: 520, income: 32, approved: false },
  { id: 'r2', credit: 545, income: 44, approved: false },
  { id: 'r3', credit: 580, income: 28, approved: false },
  { id: 'r4', credit: 605, income: 38, approved: false },
  { id: 'r5', credit: 535, income: 78, approved: false },
  { id: 'r6', credit: 590, income: 86, approved: false },
  { id: 'r7', credit: 620, income: 70, approved: false },
  { id: 'r8', credit: 665, income: 26, approved: false },
  { id: 'r9', credit: 690, income: 34, approved: false },
  { id: 'r10', credit: 735, income: 38, approved: false },
  { id: 'r11', credit: 612, income: 54, approved: false },
  { id: 'r12', credit: 715, income: 78, approved: false }, // noisy outlier in approved zone
];

export const LOAN_TEST: readonly LoanApplicant[] = [
  { id: 'v1', credit: 675, income: 62, approved: true },
  { id: 'v2', credit: 716, income: 76, approved: true }, // near noisy r12 -> hurt by depth-6 sliver!
  { id: 'v3', credit: 765, income: 55, approved: true },
  { id: 'v4', credit: 655, income: 86, approved: true },
  { id: 'v5', credit: 714, income: 80, approved: true }, // near noisy r12 -> hurt by depth-6 sliver!
  { id: 'v6', credit: 700, income: 52, approved: true },
  { id: 'v7', credit: 530, income: 40, approved: false },
  { id: 'v8', credit: 566, income: 66, approved: false }, // near noisy t12 -> hurt by depth-6 sliver!
  { id: 'v9', credit: 615, income: 48, approved: false },
  { id: 'v10', credit: 670, income: 30, approved: false },
  { id: 'v11', credit: 710, income: 32, approved: false },
  { id: 'v12', credit: 750, income: 36, approved: false },
];

export function giniFromP(p: number): number {
  const clamped = Math.max(0, Math.min(1, p));
  return Number((2 * clamped * (1 - clamped)).toFixed(4));
}

export function entropyFromP(p: number): number {
  if (p <= 0 || p >= 1) return 0;
  return Number((-(p * Math.log2(p) + (1 - p) * Math.log2(1 - p))).toFixed(4));
}

export function groupGini(rows: readonly LoanApplicant[]): number {
  if (rows.length === 0) return 0;
  const pos = rows.filter((r) => r.approved).length;
  return giniFromP(pos / rows.length);
}

export function evaluateSplit(
  rows: readonly LoanApplicant[],
  feature: 'credit' | 'income',
  threshold: number,
) {
  const left = rows.filter((r) => r[feature] < threshold);
  const right = rows.filter((r) => r[feature] >= threshold);
  const parentGini = groupGini(rows);
  const leftGini = groupGini(left);
  const rightGini = groupGini(right);
  const weightedGini =
    rows.length === 0
      ? 0
      : Number(((left.length / rows.length) * leftGini + (right.length / rows.length) * rightGini).toFixed(4));
  const gain = Number(Math.max(0, parentGini - weightedGini).toFixed(4));

  return {
    left,
    right,
    leftApproved: left.filter((r) => r.approved).length,
    leftRejected: left.filter((r) => !r.approved).length,
    rightApproved: right.filter((r) => r.approved).length,
    rightRejected: right.filter((r) => !r.approved).length,
    parentGini,
    leftGini,
    rightGini,
    weightedGini,
    gain,
  };
}

export interface TreeNode {
  readonly isLeaf: boolean;
  readonly prediction: boolean;
  readonly approvedCount: number;
  readonly totalCount: number;
  readonly gini: number;
  readonly feature?: 'credit' | 'income';
  readonly threshold?: number;
  readonly left?: TreeNode;
  readonly right?: TreeNode;
}

export function trainCartTree(
  rows: readonly LoanApplicant[],
  maxDepth: number,
  depth = 0,
): TreeNode {
  const approvedCount = rows.filter((r) => r.approved).length;
  const totalCount = rows.length;
  const prediction = approvedCount >= totalCount - approvedCount;
  const nodeGini = groupGini(rows);

  if (depth >= maxDepth || nodeGini === 0 || totalCount <= 1) {
    return { isLeaf: true, prediction, approvedCount, totalCount, gini: nodeGini };
  }

  let bestFeature: 'credit' | 'income' | null = null;
  let bestThreshold = 0;
  let bestGain = 0;

  for (const feature of ['credit', 'income'] as const) {
    const vals = [...new Set(rows.map((r) => r[feature]))].sort((a, b) => a - b);
    for (let i = 0; i < vals.length - 1; i++) {
      const th = Number(((vals[i] + vals[i + 1]) / 2).toFixed(1));
      const ev = evaluateSplit(rows, feature, th);
      if (ev.left.length === 0 || ev.right.length === 0) continue;
      if (ev.gain > bestGain + 1e-6) {
        bestGain = ev.gain;
        bestFeature = feature;
        bestThreshold = th;
      }
    }
  }

  if (!bestFeature || bestGain <= 0.0001) {
    return { isLeaf: true, prediction, approvedCount, totalCount, gini: nodeGini };
  }

  const leftRows = rows.filter((r) => r[bestFeature!] < bestThreshold);
  const rightRows = rows.filter((r) => r[bestFeature!] >= bestThreshold);

  return {
    isLeaf: false,
    prediction,
    approvedCount,
    totalCount,
    gini: nodeGini,
    feature: bestFeature,
    threshold: bestThreshold,
    left: trainCartTree(leftRows, maxDepth, depth + 1),
    right: trainCartTree(rightRows, maxDepth, depth + 1),
  };
}

export function predictCartTree(node: TreeNode, credit: number, income: number): boolean {
  if (node.isLeaf || !node.feature || node.threshold === undefined) {
    return node.prediction;
  }
  const val = node.feature === 'credit' ? credit : income;
  return val < node.threshold
    ? predictCartTree(node.left!, credit, income)
    : predictCartTree(node.right!, credit, income);
}

export function countLeaves(node: TreeNode): number {
  if (node.isLeaf) return 1;
  return countLeaves(node.left!) + countLeaves(node.right!);
}

export interface PartitionRect {
  readonly xMin: number;
  readonly xMax: number;
  readonly yMin: number;
  readonly yMax: number;
  readonly approved: boolean;
}

export function collectPartitions(
  node: TreeNode,
  bounds = { xMin: 500, xMax: 800, yMin: 20, yMax: 100 },
): PartitionRect[] {
  if (node.isLeaf || !node.feature || node.threshold === undefined) {
    return [{ ...bounds, approved: node.prediction }];
  }
  if (node.feature === 'credit') {
    const th = Math.max(bounds.xMin, Math.min(bounds.xMax, node.threshold));
    return [
      ...collectPartitions(node.left!, { ...bounds, xMax: th }),
      ...collectPartitions(node.right!, { ...bounds, xMin: th }),
    ];
  }
  const th = Math.max(bounds.yMin, Math.min(bounds.yMax, node.threshold));
  return [
    ...collectPartitions(node.left!, { ...bounds, yMax: th }),
    ...collectPartitions(node.right!, { ...bounds, yMin: th }),
  ];
}
