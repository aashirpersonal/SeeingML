import type p5Type from 'p5';
import type { SketchFactory } from '../P5Figure';

// Two panels separated by a divider.
// LEFT  — same direction, different magnitudes  → cos θ ≈ 1.0
// RIGHT — same magnitudes, different directions → cos θ ≈ 0.71
//
// Animation phases (by frameCount):
//    0– 40: vectors grow from origin (both panels simultaneously)
//   40– 70: angle arcs draw
//   70– 90: cosine similarity labels fade in
//   90–110: Euclidean indicator lines fade in
//  110+:    gentle idle pulse (keep looping — IntersectionObserver pauses when off-screen)
const CosineSimilaritySketch: SketchFactory = (p, getColors) => {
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

    // Vector geometry
    // Left panel: both vectors at angle -50° (upper-right), one long, one short
    const angleL = -Math.PI * 0.45;          // same direction for both
    const vLongBase  = W * 0.17;
    const vShortBase = W * 0.085;

    // Right panel: two vectors at different angles
    // Vector 1: 60° above horizontal → -PI/3
    // Vector 2: 15° above horizontal → -PI/12
    // Angle between them: 45° → cos(45°) ≈ 0.71
    const angleR1 = -Math.PI / 3;
    const angleR2 = -Math.PI / 12;
    const vSideBase = W * 0.16;

    // Idle pulse amplitude (±5%, starts after frame 110)
    const pulse = f >= 110 ? 1 + 0.05 * Math.sin(f * 0.05) : 1;
    const vLong  = vLongBase  * pulse;
    const vShort = vShortBase * pulse;
    const vSide  = vSideBase  * pulse;

    // Origins — placed in the lower-left quadrant of each panel
    const origL = { x: W * 0.17, y: H * 0.66 };
    const origR = { x: W * 0.67, y: H * 0.66 };

    // Endpoint helpers
    const ep = (ox: number, oy: number, len: number, ang: number) => ({
      x: ox + len * Math.cos(ang),
      y: oy + len * Math.sin(ang),
    });

    const longEnd  = ep(origL.x, origL.y, vLong,  angleL);
    const shortEnd = ep(origL.x, origL.y, vShort, angleL);
    const vec1End  = ep(origR.x, origR.y, vSide,  angleR1);
    const vec2End  = ep(origR.x, origR.y, vSide,  angleR2);

    // Animation progress for vector drawing (f 0–40)
    const vecT = p.constrain(p.map(f, 0, 40, 0, 1), 0, 1);

    // Helper: p5.Color with alpha
    const ca = (hex: string, a: number) => {
      const col = p.color(hex);
      return p.color(p.red(col), p.green(col), p.blue(col), a);
    };

    // Helper: draw an arrow from (ox,oy) to (ex,ey)
    const arrow = (
      ox: number, oy: number,
      ex: number, ey: number,
      hex: string, alpha: number,
      sw = 2.5
    ) => {
      const col = p.color(hex);
      const r = p.red(col), g = p.green(col), b = p.blue(col);
      p.stroke(r, g, b, alpha);
      p.strokeWeight(sw);
      p.line(ox, oy, ex, ey);
      const ang = Math.atan2(ey - oy, ex - ox);
      const hl = Math.max(8, W * 0.022);
      const ha = 0.45;
      p.fill(r, g, b, alpha);
      p.noStroke();
      p.triangle(
        ex, ey,
        ex - hl * Math.cos(ang - ha), ey - hl * Math.sin(ang - ha),
        ex - hl * Math.cos(ang + ha), ey - hl * Math.sin(ang + ha)
      );
    };

    // --- Background ---
    p.background(p.color(c.bg));

    // --- Panel divider ---
    p.stroke(p.color(c.border));
    p.strokeWeight(1.5);
    p.line(W / 2, H * 0.04, W / 2, H * 0.96);

    // --- Panel titles ---
    p.noStroke();
    p.textAlign(p.CENTER, p.TOP);
    p.textSize(Math.max(10, W * 0.028));
    p.fill(p.color(c.textSubtle));
    p.text('Same direction', W * 0.25, H * 0.04);
    p.text('Different directions', W * 0.75, H * 0.04);

    // --- Sub-labels ---
    p.textSize(Math.max(9, W * 0.022));
    p.fill(p.color(c.textMuted));
    p.text('cos\u03b8 \u2248 1.0', W * 0.25, H * 0.04 + Math.max(10, W * 0.028) * 1.5);
    p.text('cos\u03b8 \u2248 0.71', W * 0.75, H * 0.04 + Math.max(10, W * 0.028) * 1.5);

    // --- Origin dots ---
    p.noStroke();
    p.fill(p.color(c.textSubtle));
    p.ellipse(origL.x, origL.y, 6);
    p.ellipse(origR.x, origR.y, 6);

    // --- Phase 2: angle arcs (f 40–70) ---
    if (f >= 40) {
      const arcT = p.constrain(p.map(f, 40, 70, 0, 1), 0, 1);
      const arcR = Math.max(14, W * 0.04);
      p.noFill();
      p.stroke(p.color(c.textSubtle));
      p.strokeWeight(1.2);

      // Left: tiny arc showing θ ≈ 0° (both vectors same angle — arc spans a small wedge)
      const tinySpan = (Math.PI / 36) * arcT; // 5° max
      p.arc(origL.x, origL.y, arcR * 2, arcR * 2, angleL - tinySpan, angleL + tinySpan);

      // Right: visible arc spanning 45° between the two vectors
      p.arc(origR.x, origR.y, arcR * 2, arcR * 2, angleR1, angleR2);
    }

    // --- θ labels (appear with arcs, f 50–70) ---
    if (f >= 50) {
      const la = p.constrain(p.map(f, 50, 70, 0, 255), 0, 255);
      const arcR = Math.max(14, W * 0.04);
      const tsz = Math.max(9, W * 0.022);
      p.noStroke();
      p.textSize(tsz);

      // Left θ ≈ 0°
      p.fill(ca(c.textSubtle, la));
      p.textAlign(p.LEFT, p.CENTER);
      p.text('\u03b8\u22480\u00b0', origL.x + arcR + 4, origL.y - arcR * 0.5);

      // Right θ = 45° — place at midpoint of the arc
      const midAng = (angleR1 + angleR2) / 2;
      const labelDist = arcR * 1.6;
      p.fill(ca(c.textSubtle, la));
      p.textAlign(p.CENTER, p.CENTER);
      p.text('\u03b8=45\u00b0',
        origR.x + labelDist * Math.cos(midAng),
        origR.y + labelDist * Math.sin(midAng)
      );
    }

    // --- Phase 3: similarity pill labels (f 70–90) ---
    if (f >= 70) {
      const la = p.constrain(p.map(f, 70, 90, 0, 255), 0, 255);
      const pillY = H * 0.90;
      const pillW = Math.max(80, W * 0.15);
      const pillH = Math.max(20, H * 0.07);
      const pillR = pillH / 2;
      const tsz = Math.max(9, W * 0.024);

      // Left pill — accent fill
      const ac = p.color(c.accent);
      p.fill(p.red(ac), p.green(ac), p.blue(ac), la * 0.18);
      p.noStroke();
      p.rect(W * 0.25 - pillW / 2, pillY - pillH / 2, pillW, pillH, pillR);
      p.fill(p.red(ac), p.green(ac), p.blue(ac), la);
      p.textSize(tsz);
      p.textAlign(p.CENTER, p.CENTER);
      p.text('Cosine: 1.0', W * 0.25, pillY);

      // Right pill — textMuted fill
      const mc = p.color(c.textMuted);
      p.fill(p.red(mc), p.green(mc), p.blue(mc), la * 0.18);
      p.noStroke();
      p.rect(W * 0.75 - pillW / 2, pillY - pillH / 2, pillW, pillH, pillR);
      p.fill(p.red(mc), p.green(mc), p.blue(mc), la);
      p.textAlign(p.CENTER, p.CENTER);
      p.text('Cosine: 0.71', W * 0.75, pillY);
    }

    // --- Phase 4: Euclidean distance indicator (f 90–110) ---
    if (f >= 90) {
      const la = p.constrain(p.map(f, 90, 110, 0, 255), 0, 255);
      // Left: dashed line between long and short vector tips
      try {
        (p as any).drawingContext.setLineDash([4, 3]);
      } catch (_) { /* no-op */ }
      p.stroke(ca(c.textSubtle, la));
      p.strokeWeight(1);
      p.line(longEnd.x, longEnd.y, shortEnd.x, shortEnd.y);
      try {
        (p as any).drawingContext.setLineDash([]);
      } catch (_) { /* no-op */ }
      const tsz = Math.max(8, W * 0.020);
      p.noStroke();
      p.textSize(tsz);
      p.fill(ca(c.textSubtle, la));
      p.textAlign(p.LEFT, p.CENTER);
      p.text('Euclidean \u2260 0',
        (longEnd.x + shortEnd.x) / 2 + 5,
        (longEnd.y + shortEnd.y) / 2
      );
    }

    // --- Vectors (drawn last so they appear on top of arcs) ---
    // LEFT: long vector (full opacity), short vector (60% opacity)
    const curLongEnd  = ep(origL.x, origL.y, vLong  * vecT, angleL);
    const curShortEnd = ep(origL.x, origL.y, vShort * vecT, angleL);
    const curVec1End  = ep(origR.x, origR.y, vSide  * vecT, angleR1);
    const curVec2End  = ep(origR.x, origR.y, vSide  * vecT, angleR2);

    arrow(origL.x, origL.y, curLongEnd.x,  curLongEnd.y,  c.accent,   255);
    arrow(origL.x, origL.y, curShortEnd.x, curShortEnd.y, c.accent,   160, 2.0);
    arrow(origR.x, origR.y, curVec1End.x,  curVec1End.y,  c.accent,   255);
    arrow(origR.x, origR.y, curVec2End.x,  curVec2End.y,  c.textMuted, 220);

    // Vector labels (fade in toward end of vector animation)
    if (vecT > 0.75) {
      const la = p.constrain(p.map(f, 30, 40, 0, 255), 0, 255);
      const tsz = Math.max(9, W * 0.022);
      p.noStroke();
      p.textSize(tsz);

      p.fill(ca(c.accent, la));
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text('quiet jazz', longEnd.x + 6, longEnd.y - 2);

      p.fill(ca(c.accent, la * 0.65));
      p.textAlign(p.LEFT, p.TOP);
      p.text('soft jazz', shortEnd.x + 6, shortEnd.y + 2);

      p.fill(ca(c.accent, la));
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text('classical', vec1End.x + 6, vec1End.y - 2);

      const mc = p.color(c.textMuted);
      p.fill(p.red(mc), p.green(mc), p.blue(mc), la);
      p.textAlign(p.LEFT, p.BOTTOM);
      p.text('rock', vec2End.x + 6, vec2End.y - 2);
    }

    // Keep looping for the idle pulse (IntersectionObserver pauses when off-screen)
  };

  p.windowResized = () => {
    const parent = (p as any).canvas?.parentElement as HTMLElement | null;
    if (parent) p.resizeCanvas(parent.offsetWidth, parent.offsetHeight);
  };
};

export default CosineSimilaritySketch;
