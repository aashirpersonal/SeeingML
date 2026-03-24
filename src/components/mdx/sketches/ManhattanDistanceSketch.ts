import type p5Type from 'p5';
import type { SketchFactory } from '../P5Figure';

// Zoomed into energy 0.1–0.5, acousticness 0.7–1.0 to clearly show A and B.
//
// Animation phases (by frameCount):
//    0– 20: dots A and B fade in
//   20– 50: Euclidean dashed line draws B→A
//   50– 80: Manhattan horizontal leg draws B → corner
//   80–110: Manhattan vertical leg draws corner → A
//  110–130: step and total labels fade in
//  135+:    noLoop()
const ManhattanDistanceSketch: SketchFactory = (p, getColors) => {
  p.setup = () => {
    p.createCanvas(10, 10);
    const parent = (p as any).canvas?.parentElement as HTMLElement | null;
    if (parent) p.resizeCanvas(parent.offsetWidth, parent.offsetHeight);
    p.textFont('system-ui, sans-serif');
  };

  p.draw = () => {
    const c = getColors();
    const f = p.frameCount;
    const W = p.width;
    const H = p.height;

    // Zoomed axis ranges
    const eMin = 0.1, eMax = 0.5;
    const aMin = 0.7, aMax = 1.0;

    const padL = W * 0.15;
    const padR = W * 0.08;
    const padT = H * 0.12;
    const padB = H * 0.18;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const sx = (e: number) => padL + ((e - eMin) / (eMax - eMin)) * plotW;
    const sy = (a: number) => padT + (1 - (a - aMin) / (aMax - aMin)) * plotH;

    // Song positions in zoomed space
    const A = { x: sx(0.31), y: sy(0.88) }; // higher acousticness → lower y (higher on screen)
    const B = { x: sx(0.28), y: sy(0.82) };
    const corner = { x: A.x, y: B.y };      // Manhattan elbow: A's x, B's y

    const dotR   = Math.max(6, W * 0.018);
    const labelSz = Math.max(10, W * 0.030);
    const stepSz  = Math.max(9,  W * 0.024);
    const axisSz  = Math.max(9,  W * 0.026);
    const tickSz  = Math.max(8,  W * 0.020);

    const ca = (hex: string, a: number) => {
      const col = p.color(hex);
      return p.color(p.red(col), p.green(col), p.blue(col), a);
    };

    // --- Background ---
    p.background(p.color(c.bg));

    // --- Grid ---
    p.stroke(p.color(c.border));
    p.strokeWeight(0.5);
    for (const v of [0.2, 0.3, 0.4]) {
      p.line(sx(v), padT, sx(v), padT + plotH);
    }
    for (const v of [0.75, 0.80, 0.85, 0.90, 0.95]) {
      p.line(padL, sy(v), padL + plotW, sy(v));
    }

    // --- Axes ---
    p.stroke(p.color(c.border));
    p.strokeWeight(1);
    p.line(padL, padT, padL, padT + plotH);
    p.line(padL, padT + plotH, padL + plotW, padT + plotH);

    // --- Tick labels ---
    p.noStroke();
    p.textSize(tickSz);
    p.fill(p.color(c.textSubtle));
    p.textAlign(p.CENTER, p.TOP);
    for (const v of [0.2, 0.3, 0.4]) {
      p.text(v.toFixed(1), sx(v), padT + plotH + 5);
    }
    p.textAlign(p.RIGHT, p.CENTER);
    for (const v of [0.80, 0.90]) {
      p.text(v.toFixed(2), padL - 5, sy(v));
    }

    // --- Axis labels ---
    p.fill(p.color(c.textMuted));
    p.textSize(axisSz);
    p.textAlign(p.CENTER, p.CENTER);
    p.text('Energy \u2192', padL + plotW / 2, H - padB * 0.35);
    p.push();
    p.translate(padL * 0.28, padT + plotH / 2);
    p.rotate(-p.HALF_PI);
    p.text('\u2191 Acousticness', 0, 0);
    p.pop();

    // Phase 2: Euclidean dashed line B→A (f 20–50)
    if (f >= 20) {
      const t = p.constrain(p.map(f, 20, 50, 0, 1), 0, 1);
      const ac = p.color(c.accent);
      p.stroke(p.red(ac), p.green(ac), p.blue(ac), 140);
      p.strokeWeight(1.5);
      try {
        (p as any).drawingContext.setLineDash([6, 4]);
      } catch (_) { /* no-op */ }
      p.line(B.x, B.y, p.lerp(B.x, A.x, t), p.lerp(B.y, A.y, t));
      try {
        (p as any).drawingContext.setLineDash([]);
      } catch (_) { /* no-op */ }
    }

    // Phase 3: Manhattan horizontal B → corner (f 50–80)
    if (f >= 50) {
      const t = p.constrain(p.map(f, 50, 80, 0, 1), 0, 1);
      p.stroke(p.color(c.textMuted));
      p.strokeWeight(2.5);
      p.line(B.x, B.y, p.lerp(B.x, corner.x, t), B.y);
    }

    // Phase 4: Manhattan vertical corner → A (f 80–110)
    if (f >= 80) {
      const t = p.constrain(p.map(f, 80, 110, 0, 1), 0, 1);
      p.stroke(p.color(c.textMuted));
      p.strokeWeight(2.5);
      p.line(corner.x, B.y, corner.x, p.lerp(B.y, A.y, t));
      // Right-angle marker at the corner: small square in the interior of the angle
      const sq = Math.max(5, W * 0.012);
      p.noFill();
      p.stroke(p.color(c.textMuted));
      p.strokeWeight(1.5);
      // Corner is at (A.x, B.y). Horizontal comes from the left, vertical goes up.
      // Interior of the right angle is up-left from the corner → square extends left and up.
      p.rect(corner.x - sq, corner.y - sq, sq, sq);
    }

    // Phase 1: dots A and B (f 0–20)
    const dotAlpha = p.constrain(p.map(f, 0, 20, 0, 255), 0, 255);
    if (dotAlpha > 0) {
      const drawDot = (pos: { x: number; y: number }, label: string) => {
        const ac = p.color(c.accent);
        const r = p.red(ac), g = p.green(ac), b = p.blue(ac);
        p.stroke(r, g, b, dotAlpha);
        p.strokeWeight(2);
        p.fill(r, g, b, dotAlpha * 0.85);
        p.ellipse(pos.x, pos.y, dotR * 2);
        p.noStroke();
        p.textAlign(p.RIGHT, p.CENTER);
        p.textSize(labelSz);
        p.fill(r, g, b, dotAlpha);
        p.text(label, pos.x - dotR - 5, pos.y);
      };
      drawDot(B, 'B');
      drawDot(A, 'A');
    }

    // Phase 5: labels (f 110–130)
    if (f >= 110) {
      const la = p.constrain(p.map(f, 110, 130, 0, 255), 0, 255);
      p.noStroke();

      // Δe = 0.03 below midpoint of horizontal leg
      p.textSize(stepSz);
      p.textAlign(p.CENTER, p.TOP);
      p.fill(ca(c.textMuted, la));
      p.text('\u0394e = 0.03', (B.x + corner.x) / 2, B.y + 6);

      // Δa = 0.06 right of midpoint of vertical leg
      p.textAlign(p.LEFT, p.CENTER);
      p.fill(ca(c.textMuted, la));
      p.text('\u0394a = 0.06', corner.x + 6, (corner.y + A.y) / 2);

      // Manhattan total
      p.textSize(labelSz);
      p.textAlign(p.CENTER, p.BOTTOM);
      p.fill(ca(c.textMuted, la));
      p.text('Manhattan total = 0.09', padL + plotW / 2, padT - 5);

      // Euclidean near midpoint of dashed line
      const midEx = (A.x + B.x) / 2;
      const midEy = (A.y + B.y) / 2;
      p.textSize(stepSz);
      p.textAlign(p.RIGHT, p.CENTER);
      p.fill(ca(c.accent, la * 0.8));
      p.text('Euclidean = 0.07', midEx - dotR - 8, midEy - 12);
    }

    if (f >= 135) p.noLoop();
  };

  p.windowResized = () => {
    const parent = (p as any).canvas?.parentElement as HTMLElement | null;
    if (parent) p.resizeCanvas(parent.offsetWidth, parent.offsetHeight);
  };
};

export default ManhattanDistanceSketch;
