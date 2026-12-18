// Illustrative floor area, price and annual upkeep, in comparable units.
export type Point = [number, number, number];
const flats: Point[] = [
  [-2.1, -1.4, -1.1],
  [-1.8, -1.6, -1.7],
  [-1.5, -0.9, -0.4],
  [-1.2, -1.1, -1.4],
  [-0.9, -0.5, -1.2],
  [-0.7, -0.8, 0.3],
  [-0.4, -0.1, -0.7],
  [-0.2, -0.4, 0.1],
  [0.0, 0.2, -0.6],
  [0.2, -0.2, 0.8],
  [0.4, 0.5, -0.1],
  [0.7, 0.3, 1.0],
  [0.9, 0.9, 0.3],
  [1.2, 0.7, 1.5],
  [1.4, 1.2, 0.2],
  [1.7, 1.0, 1.7],
  [1.9, 1.6, 0.9],
  [2.1, 1.3, 1.5],
];

const mean = [0, 1, 2].map((col) => flats.reduce((sum, p) => sum + p[col], 0) / flats.length);
const degree = Math.PI / 180;
const dot = (p: Point, q: Point) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
export const scale = ([x, y, z]: Point, t: number): Point => [x * t, y * t, z * t];

function makeCloud(withUpkeep: boolean) {
  const points = flats.map<Point>(([x, y, z]) => [
    x - mean[0],
    y - mean[1],
    withUpkeep ? z - mean[2] : 0,
  ]);
  const spread = points.reduce((sum, p) => sum + dot(p, p), 0);

  // Power iteration on XᵀX. Both fixed datasets have a well-separated first
  // eigenvalue. Normalize after each step and round only the final angles.
  let axis: Point = [1, 0, 0];
  for (let i = 0; i < 20; i++) {
    const next: Point = [0, 0, 0];
    for (const p of points) {
      const score = dot(p, axis);
      for (let j = 0; j < 3; j++) next[j] += p[j] * score;
    }
    axis = scale(next, 1 / Math.hypot(...next));
  }
  const turn = Math.round(Math.atan2(axis[1], axis[0]) / degree);
  const tilt = Math.round(Math.asin(axis[2]) / degree);
  return { points, spread, turn, tilt };
}

export const plane = makeCloud(false);
export const space = makeCloud(true);

export function project(data: typeof plane, turn: number, tilt: number) {
  const a = turn * degree;
  const b = tilt * degree;
  const axis: Point = [Math.cos(a) * Math.cos(b), Math.sin(a) * Math.cos(b), Math.sin(b)];
  let kept = 0;
  const rows = data.points.map((point) => {
    const score = dot(point, axis);
    kept += score * score;
    return { point, score, shadow: scale(axis, score) };
  });
  const variance = kept / (rows.length - 1);
  const totalVariance = data.spread / (rows.length - 1);
  const pct = Math.round((100 * kept) / data.spread);
  const misses = data.spread - kept;
  return { axis, rows, variance, totalVariance, pct, misses };
}

export type Projection = ReturnType<typeof project>;
