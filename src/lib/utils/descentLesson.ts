// A smooth two-parameter teaching objective, shared by the static plot and replay.
export function descentPoint(x: number, y: number) {
  const offset = x + 0.28 * Math.sin(2 * y);
  const loss = 0.55 * offset ** 2 + 0.18 * y ** 2;
  return {
    x,
    y,
    loss,
    dx: 1.1 * offset,
    dy: 0.616 * offset * Math.cos(2 * y) + 0.36 * y,
    u: 334 + 139 * (x + 0.43 * y),
    v: 256 + 62 * (y - 0.2 * x) - 72 * loss,
  };
}

export const stepSizes = [0.12, 0.46, 1.38] as const;

export function descentRun(rate: number) {
  const steps = [descentPoint(-1.48, -1.1)];
  for (let i = 0; i < 12; i++) {
    const { x, y, dx, dy } = steps[i];
    steps.push(descentPoint(x - rate * dx, y - rate * dy));
  }
  return steps;
}
