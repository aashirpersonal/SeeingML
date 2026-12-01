// Pure deterministic 1D bowl, 2D ravine (SGD / Momentum / Adam), and LR schedule
// helpers for Gradient Descent (/learn/gradient-descent).

function r3(v: number): number {
  return Number(v.toFixed(3));
}

export interface Step1D {
  readonly step: number;
  readonly w: number;
  readonly loss: number;
}

// L(w) = (w - 3)^2 -> dL/dw = 2(w - 3), minimum at w = 3
export function simulate1DBowl(lr: number, nSteps = 14): Step1D[] {
  const out: Step1D[] = [];
  let w = -2.2;
  for (let s = 0; s <= nSteps; s++) {
    const loss = r3((w - 3) * (w - 3));
    out.push({ step: s, w: r3(w), loss });
    const grad = 2 * (w - 3);
    w = r3(w - lr * grad);
    if (Math.abs(w) > 18) {
      out.push({ step: s + 1, w: r3(Math.max(-18, Math.min(18, w))), loss: r3((w - 3) * (w - 3)) });
      break;
    }
  }
  return out;
}

export interface Point2D {
  readonly x: number;
  readonly y: number;
  readonly loss: number;
}

// Narrow ill-conditioned canyon: L(x, y) = 0.08*x^2 + 4.8*y^2
// grad_x = 0.16*x, grad_y = 9.6*y -> 60x steeper vertically than horizontally!
function ravineLoss(x: number, y: number): number {
  return r3(0.08 * x * x + 4.8 * y * y);
}

export function simulateRavine(opt: 'sgd' | 'momentum' | 'adam', steps = 26): Point2D[] {
  let x = -3.6;
  let y = 1.15;
  let vx = 0;
  let vy = 0;
  let mx = 0;
  let my = 0;
  let sx = 0;
  let sy = 0;

  const path: Point2D[] = [{ x, y, loss: ravineLoss(x, y) }];

  for (let t = 1; t <= steps; t++) {
    const gx = 0.16 * x;
    const gy = 9.6 * y;

    if (opt === 'sgd') {
      const lr = 0.203; // just below vertical stability ceiling (2/9.6 = 0.2083) -> classic zig-zag!
      x = r3(x - lr * gx);
      y = r3(y - lr * gy);
    } else if (opt === 'momentum') {
      const lr = 0.14;
      const beta = 0.82;
      vx = r3(beta * vx + gx);
      vy = r3(beta * vy + gy);
      x = r3(x - lr * vx);
      y = r3(y - lr * vy);
    } else {
      const lr = 0.22;
      const b1 = 0.85;
      const b2 = 0.99;
      const eps = 1e-8;
      mx = b1 * mx + (1 - b1) * gx;
      my = b1 * my + (1 - b1) * gy;
      sx = b2 * sx + (1 - b2) * gx * gx;
      sy = b2 * sy + (1 - b2) * gy * gy;
      const mxh = mx / (1 - Math.pow(b1, t));
      const myh = my / (1 - Math.pow(b1, t));
      const sxh = sx / (1 - Math.pow(b2, t));
      const syh = sy / (1 - Math.pow(b2, t));
      x = r3(x - lr * (mxh / (Math.sqrt(sxh) + eps)));
      y = r3(y - lr * (myh / (Math.sqrt(syh) + eps)));
    }
    path.push({ x, y, loss: ravineLoss(x, y) });
  }
  return path;
}

export function scheduleLr(mode: 'constant' | 'step' | 'cosine', epoch: number): number {
  const peak = 0.003;
  if (mode === 'constant') return peak;
  if (mode === 'step') {
    if (epoch < 40) return peak;
    if (epoch < 75) return Number((peak * 0.3).toFixed(5));
    return Number((peak * 0.08).toFixed(5));
  }
  // Warmup (epochs 0..12) + Cosine Annealing (12..100)
  if (epoch <= 12) {
    return Number((peak * Math.max(0.05, epoch / 12)).toFixed(5));
  }
  const progress = (epoch - 12) / 88;
  const val = peak * (0.04 + 0.96 * 0.5 * (1 + Math.cos(Math.PI * progress)));
  return Number(val.toFixed(5));
}
