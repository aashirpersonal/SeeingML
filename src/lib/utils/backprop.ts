// Pure deterministic Forward + Backward pass computation graph engine
// for Backpropagation (/learn/backpropagation).

export interface BackpropTrace {
  readonly x: number;
  readonly w1: number;
  readonly b1: number;
  readonly w2: number;
  readonly target: number;
  // Forward values
  readonly z1: number;
  readonly h: number;
  readonly yHat: number;
  readonly err: number;
  readonly loss: number;
  // Backward gradients (dLoss / d...)
  readonly dYHat: number;
  readonly dW2: number;
  readonly dH: number;
  readonly dZ1: number;
  readonly dW1: number;
  readonly dB1: number;
}

function r3(v: number): number {
  return Number(v.toFixed(3));
}

export function traceTinyNet(
  x: number,
  w1: number,
  b1: number,
  w2: number,
  target = 8,
): BackpropTrace {
  const z1 = r3(w1 * x + b1);
  const h = r3(z1 > 0 ? z1 : 0);
  const yHat = r3(w2 * h);
  const err = r3(yHat - target);
  const loss = r3(0.5 * err * err);

  const dYHat = err;
  const dW2 = r3(dYHat * h);
  const dH = r3(dYHat * w2);
  const dZ1 = z1 > 0 ? dH : 0;
  const dW1 = r3(dZ1 * x);
  const dB1 = dZ1;

  return { x, w1, b1, w2, target, z1, h, yHat, err, loss, dYHat, dW2, dH, dZ1, dW1, dB1 };
}

export function runBackpropTrajectory(steps = 10, lr = 0.04): BackpropTrace[] {
  let w1 = 0.8;
  let b1 = 0.4;
  let w2 = 1.5;
  const history: BackpropTrace[] = [];

  for (let s = 0; s <= steps; s++) {
    const tr = traceTinyNet(2.0, r3(w1), r3(b1), r3(w2), 8.0);
    history.push(tr);
    w1 = r3(w1 - lr * tr.dW1);
    b1 = r3(b1 - lr * tr.dB1);
    w2 = r3(w2 - lr * tr.dW2);
  }
  return history;
}

export function lossAtW1(
  x: number,
  w1: number,
  b1: number,
  w2: number,
  target: number,
): number {
  const z = w1 * x + b1;
  const h = z > 0 ? z : 0;
  const err = w2 * h - target;
  return 0.5 * err * err;
}

export function numericalGradW1(
  x: number,
  w1: number,
  b1: number,
  w2: number,
  target: number,
  eps: number,
): number {
  const baseLoss = lossAtW1(x, w1, b1, w2, target);
  const nudgedLoss = lossAtW1(x, w1 + eps, b1, w2, target);
  return Number(((nudgedLoss - baseLoss) / eps).toFixed(4));
}
