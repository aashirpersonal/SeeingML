export type Point = { x: number; y: number; z: number };
export type Frame = {
  hubs: readonly Point[];
  assigned: number[];
  cost: number;
  phase: 'Assigned' | 'Moved' | 'Converged';
};

const offsets = [-1, 1];
export const BINS = [
  [2, 8],
  [9, 8],
  [2, 2],
  [9, 2],
].flatMap(([x, z]) =>
  offsets.flatMap((dx) =>
    offsets.flatMap((dy) => offsets.map((dz) => ({ x: x + dx, y: 5 + dy, z: z + dz }))),
  ),
);

export const CROWDED = [
  { x: 1, y: 5, z: 9 },
  { x: 3, y: 5, z: 9 },
  { x: 2, y: 5, z: 1 },
  { x: 9, y: 4, z: 5 },
];

const squared = (a: Point, b: Point) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2;

// Replay the same four uniform variates so a reader can reproduce each example.
// The first draw is uniform over observations. Later weights are nearest D².
export function plusStart(points: Point[]) {
  const hubs: Point[] = [];
  for (const u of [0.04, 0.38, 0.24, 0.76]) {
    const weights = points.map((p) =>
      hubs.length ? Math.min(...hubs.map((hub) => squared(p, hub))) : 1,
    );
    let ticket = u * weights.reduce((sum, w) => sum + w, 0);
    hubs.push(points[weights.findIndex((w) => (ticket -= w) < 0)]);
  }
  return hubs;
}

export const SPREAD = plusStart(BINS);

export function trace(start: readonly Point[]) {
  const frames: Frame[] = [];
  const record = (hubs: readonly Point[], assigned: number[], phase: Frame['phase']) => {
    const cost = BINS.reduce((sum, p, i) => sum + squared(p, hubs[assigned[i]]), 0);
    frames.push({ hubs, assigned, cost, phase });
  };

  let hubs = start;
  let previous: number[] = [];
  for (;;) {
    const assigned = BINS.map((p) => {
      const distances = hubs.map((h) => squared(p, h));
      return distances.indexOf(Math.min(...distances));
    });
    if (assigned.every((id, i) => id === previous[i])) {
      record(hubs, assigned, 'Converged');
      return frames;
    }
    record(hubs, assigned, 'Assigned');
    hubs = hubs.map((hub, id) => {
      const group = BINS.filter((_, i) => assigned[i] === id);
      if (!group.length) return hub;
      const mean = (axis: keyof Point) => group.reduce((s, p) => s + p[axis], 0) / group.length;
      return { x: mean('x'), y: mean('y'), z: mean('z') };
    });
    record(hubs, assigned, 'Moved');
    previous = assigned;
  }
}
