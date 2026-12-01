// Pure deterministic helpers and coffee-roast dataset for
// K-Nearest Neighbours (/learn/k-nearest-neighbours).

export interface CoffeeBean {
  readonly id: string;
  readonly sweetness: number; // 0..100
  readonly body: number; // 0..100
  readonly roast: 'Light' | 'Dark';
}

// 22 specialty coffees (Light = bright/fruity lower body; Dark = bold/chocolatey higher body)
// Includes 2 realistic noisy beans near the middle to demonstrate K=1 overfitting!
export const COFFEE_BEANS: readonly CoffeeBean[] = [
  // Light Roast cluster (lower body, higher sweetness)
  { id: 'l1', sweetness: 78, body: 18, roast: 'Light' },
  { id: 'l2', sweetness: 86, body: 26, roast: 'Light' },
  { id: 'l3', sweetness: 68, body: 24, roast: 'Light' },
  { id: 'l4', sweetness: 72, body: 36, roast: 'Light' },
  { id: 'l5', sweetness: 84, body: 40, roast: 'Light' },
  { id: 'l6', sweetness: 60, body: 30, roast: 'Light' },
  { id: 'l7', sweetness: 56, body: 18, roast: 'Light' },
  { id: 'l8', sweetness: 90, body: 46, roast: 'Light' },
  { id: 'l9', sweetness: 64, body: 46, roast: 'Light' },
  { id: 'l10', sweetness: 50, body: 38, roast: 'Light' },
  { id: 'l11', sweetness: 34, body: 72, roast: 'Light' }, // noisy outlier in Dark zone!
  // Dark Roast cluster (richer body, lower sweetness)
  { id: 'd1', sweetness: 20, body: 78, roast: 'Dark' },
  { id: 'd2', sweetness: 28, body: 88, roast: 'Dark' },
  { id: 'd3', sweetness: 16, body: 64, roast: 'Dark' },
  { id: 'd4', sweetness: 32, body: 60, roast: 'Dark' },
  { id: 'd5', sweetness: 44, body: 76, roast: 'Dark' },
  { id: 'd6', sweetness: 24, body: 50, roast: 'Dark' },
  { id: 'd7', sweetness: 46, body: 88, roast: 'Dark' },
  { id: 'd8', sweetness: 56, body: 68, roast: 'Dark' },
  { id: 'd9', sweetness: 38, body: 48, roast: 'Dark' },
  { id: 'd10', sweetness: 62, body: 82, roast: 'Dark' },
  { id: 'd11', sweetness: 76, body: 32, roast: 'Dark' }, // noisy outlier in Light zone!
];

export interface RankedNeighbour {
  readonly bean: CoffeeBean;
  readonly dist: number;
}

export function queryKnn(
  sweetness: number,
  body: number,
  k: number,
  weighted = false,
): {
  neighbours: RankedNeighbour[];
  radius: number;
  lightScore: number;
  darkScore: number;
  winner: 'Light' | 'Dark';
} {
  const sorted = COFFEE_BEANS.map((bean) => ({
    bean,
    dist: Number(Math.hypot(bean.sweetness - sweetness, bean.body - body).toFixed(2)),
  })).sort((a, b) => a.dist - b.dist);

  const neighbours = sorted.slice(0, k);
  const radius = neighbours[neighbours.length - 1]?.dist ?? 0;

  let lightScore = 0;
  let darkScore = 0;
  for (const nb of neighbours) {
    const w = weighted ? 1 / Math.max(1, nb.dist) : 1;
    if (nb.bean.roast === 'Light') lightScore += w;
    else darkScore += w;
  }

  return {
    neighbours,
    radius: Number(radius.toFixed(1)),
    lightScore: Number(lightScore.toFixed(2)),
    darkScore: Number(darkScore.toFixed(2)),
    winner: lightScore >= darkScore ? 'Light' : 'Dark',
  };
}
