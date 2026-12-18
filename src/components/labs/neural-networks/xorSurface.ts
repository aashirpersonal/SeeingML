// Work in tenths so even a corner exactly on the threshold is unambiguous.
export const THRESHOLD = 5;
export type Settings = { xWeight: number; yWeight: number; bias: number };
export const initialSettings: Settings = { xWeight: 10, yWeight: 10, bias: 0 };

export function evaluate(s: number, hidden: boolean) {
  const first = Math.max(0, s);
  const second = Math.max(0, s - 10);
  const score = hidden ? first - 2 * second : s;
  return { first, second, score, on: score >= THRESHOLD };
}

type Point = { x: number; y: number; s: number };
type Segment = [Point, Point];

function crossing(a: Point, b: Point, s: number): Point {
  const t = (s - a.s) / (b.s - a.s);
  return { x: a.x + t * (b.x - a.x), y: a.y + t * (b.y - a.y), s };
}

// Each face is planar between successive ReLU hinges and threshold crossings.
// Cutting the unit square at these exact lines avoids a sampled approximation.
function split(polygon: Point[], level: number): Point[][] {
  if (!polygon.some((p) => p.s < level) || !polygon.some((p) => p.s > level)) return [polygon];
  const low: Point[] = [],
    high: Point[] = [];
  polygon.forEach((p, i) => {
    const q = polygon[(i + 1) % polygon.length];
    if (p.s <= level) low.push(p);
    if (p.s >= level) high.push(p);
    if ((p.s - level) * (q.s - level) < 0) {
      const c = crossing(p, q, level);
      low.push(c);
      high.push(c);
    }
  });
  return [low, high];
}

export function xorSurface({ xWeight, yWeight, bias }: Settings, hidden: boolean) {
  const point = (x: number, y: number) => ({ x, y, s: xWeight * x + yWeight * y + bias });
  const square = [point(0, 0), point(1, 0), point(1, 1), point(0, 1)];
  const corners = square.map((p) => {
    const result = evaluate(p.s, hidden);
    const expected = p.x !== p.y;
    return { ...p, ...result, expected, correct: result.on === expected };
  });
  const levels = hidden ? [0, THRESHOLD, 10, 20 - THRESHOLD] : [THRESHOLD];
  let polygons = [square];
  for (const level of levels) polygons = polygons.flatMap((poly) => split(poly, level));
  const faces = polygons.map((points) => {
    const mid = points.reduce((sum, p) => sum + p.s, 0) / points.length;
    return { points, on: evaluate(mid, hidden).on };
  });

  const contours: Segment[] = [];
  for (const level of hidden ? [THRESHOLD, 20 - THRESHOLD] : [THRESHOLD]) {
    const edge = polygons
      .map((poly) => poly.filter((p) => p.s === level))
      .find((line) => line.length === 2);
    if (edge) contours.push([edge[0], edge[1]]);
  }

  const grid: Segment[] = [];
  function addLine(a: Point, b: Point) {
    const stops = [a, b];
    if (hidden) {
      for (const level of [0, 10]) {
        if ((a.s - level) * (b.s - level) < 0) stops.push(crossing(a, b, level));
      }
      stops.sort((p, q) => p.s - q.s);
    }
    for (let i = 1; i < stops.length; i++) grid.push([stops[i - 1], stops[i]]);
  }
  for (let i = 0; i <= 12; i++) {
    addLine(point(0, i / 12), point(1, i / 12));
    addLine(point(i / 12, 0), point(i / 12, 1));
  }

  // Use the same vertical scale for both architectures. The linear score
  // bounds the folded score’s distance from the plane, even at the hinges.
  const extent = Math.max(15, ...corners.map((p) => Math.abs(p.s - THRESHOLD)));
  const world = (p: Point, score = evaluate(p.s, hidden).score): [number, number, number] => [
    (p.x - 0.5) * 3.5,
    (1.48 * (score - THRESHOLD)) / extent,
    (0.5 - p.y) * 3.5,
  ];
  return { corners, faces, contours, grid, world };
}

export type Surface = ReturnType<typeof xorSurface>;
