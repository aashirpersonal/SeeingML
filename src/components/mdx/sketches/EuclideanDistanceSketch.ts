import type p5Type from 'p5';
import type { SketchFactory } from '../P5Figure';

// Animation phases (by frameCount):
//   0– 30: all three dots fade in
//  30– 60: line A→B draws from A toward B
//  60– 90: line A→C draws from A toward C
//  90–110: distance labels fade in at line midpoints
// 110–120: legend fades in
// 120+:    noLoop()
const EuclideanDistanceSketch: SketchFactory = (p, getColors) => {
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

    // Layout: padded plot area
    const padL = W * 0.14;
    const padR = W * 0.05;
    const padT = H * 0.06;
    const padB = H * 0.16;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    // Feature-space → canvas coordinate mapping
    const sx = (energy: number) => padL + energy * plotW;
    const sy = (acousticness: number) => padT + (1 - acousticness) * plotH;

    // Song positions (energy, acousticness)
    const A = { x: sx(0.31), y: sy(0.88) }; // jazz — high acousticness, low energy
    const B = { x: sx(0.28), y: sy(0.82) }; // folk — very close to A
    const C = { x: sx(0.91), y: sy(0.05) }; // pop  — high energy, low acousticness

    const dotR = Math.max(6, W * 0.018);
    const labelSz = Math.max(10, W * 0.030);
    const genreSz = Math.max(9, W * 0.022);
    const axisSz  = Math.max(9, W * 0.026);

    // Helper: create a p5.Color with alpha applied
    const ca = (hex: string, a: number) => {
      const col = p.color(hex);
      return p.color(p.red(col), p.green(col), p.blue(col), a);
    };

    // --- Background ---
    p.background(p.color(c.bg));

    // --- Subtle grid lines ---
    p.stroke(p.color(c.border));
    p.strokeWeight(0.5);
    for (const v of [0.25, 0.5, 0.75]) {
      p.line(sx(v), padT, sx(v), padT + plotH);
      p.line(padL, sy(v), padL + plotW, sy(v));
    }

    // --- Axes ---
    p.stroke(p.color(c.border));
    p.strokeWeight(1);
    p.line(padL, padT, padL, padT + plotH);
    p.line(padL, padT + plotH, padL + plotW, padT + plotH);

    // --- Axis labels ---
    p.noStroke();
    p.fill(p.color(c.textMuted));
    p.textAlign(p.CENTER, p.CENTER);
    p.textSize(axisSz);
    p.text('Energy \u2192', padL + plotW / 2, H - padB * 0.35);
    p.push();
    p.translate(padL * 0.28, padT + plotH / 2);
    p.rotate(-p.HALF_PI);
    p.text('\u2191 Acousticness', 0, 0);
    p.pop();

    // Phase 2: line A→B (f 30–60)
    if (f >= 30) {
      const t = p.constrain(p.map(f, 30, 60, 0, 1), 0, 1);
      p.stroke(p.color(c.accent));
      p.strokeWeight(2);
      p.noFill();
      p.line(A.x, A.y, p.lerp(A.x, B.x, t), p.lerp(A.y, B.y, t));
    }

    // Phase 3: line A→C (f 60–90)
    if (f >= 60) {
      const t = p.constrain(p.map(f, 60, 90, 0, 1), 0, 1);
      p.stroke(ca(c.textMuted, 180));
      p.strokeWeight(1.5);
      p.line(A.x, A.y, p.lerp(A.x, C.x, t), p.lerp(A.y, C.y, t));
    }

    // Phase 1: dots (f 0–30)
    const dotAlpha = p.constrain(p.map(f, 0, 30, 0, 255), 0, 255);

    const drawDot = (
      pos: { x: number; y: number },
      label: string,
      genre: string,
      hex: string,
      a: number
    ) => {
      const col = p.color(hex);
      const r = p.red(col), g = p.green(col), b = p.blue(col);
      p.stroke(r, g, b, a);
      p.strokeWeight(2);
      p.fill(r, g, b, a * 0.85);
      p.ellipse(pos.x, pos.y, dotR * 2);
      p.noStroke();
      p.textAlign(p.RIGHT, p.CENTER);
      p.textSize(labelSz);
      p.fill(r, g, b, a);
      p.text(label, pos.x - dotR - 5, pos.y - 3);
      p.textSize(genreSz);
      const mc = p.color(c.textMuted);
      p.fill(p.red(mc), p.green(mc), p.blue(mc), a * 0.8);
      p.text(genre, pos.x - dotR - 5, pos.y + labelSz * 0.75);
    };

    if (dotAlpha > 0) {
      drawDot(C, 'C', 'pop', c.textMuted, dotAlpha);
      drawDot(B, 'B', 'folk', c.accent, dotAlpha * 0.8);
      drawDot(A, 'A', 'jazz', c.accent, dotAlpha);
    }

    // Phase 4: distance labels (f 90–110)
    if (f >= 90) {
      const la = p.constrain(p.map(f, 90, 110, 0, 255), 0, 255);
      p.noStroke();
      p.textSize(labelSz * 1.05);
      // A–B label near midpoint (offset away from line)
      p.textAlign(p.RIGHT, p.CENTER);
      p.fill(ca(c.accent, la));
      p.text('0.07', (A.x + B.x) / 2 - 8, (A.y + B.y) / 2 - 14);
      // A–C label near midpoint
      p.textAlign(p.LEFT, p.CENTER);
      p.fill(ca(c.textMuted, la));
      p.text('1.02', (A.x + C.x) / 2 + 8, (A.y + C.y) / 2 - 14);
    }

    // Phase 5: legend then stop (f 110–120)
    if (f >= 110) {
      const la = p.constrain(p.map(f, 110, 120, 0, 255), 0, 255);
      p.noStroke();
      p.textSize(genreSz);
      p.textAlign(p.RIGHT, p.BOTTOM);
      p.fill(ca(c.textSubtle, la));
      p.text('Closer \u2192 more similar', W - padR, H - padB * 0.08);
    }

    if (f >= 120) p.noLoop();
  };

  p.windowResized = () => {
    const parent = (p as any).canvas?.parentElement as HTMLElement | null;
    if (parent) p.resizeCanvas(parent.offsetWidth, parent.offsetHeight);
  };
};

export default EuclideanDistanceSketch;
