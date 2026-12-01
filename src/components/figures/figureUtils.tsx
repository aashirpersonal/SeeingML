import type { ReactNode, SVGAttributes } from 'react';

type DominantBaseline = SVGAttributes<SVGTextElement>['dominantBaseline'];

// ── Text halo ────────────────────────────────────────────────────────────────
// Use on every label near a line or shape.
// paintOrder="stroke" renders the stroke behind the fill, producing a clean
// background halo that prevents overlap without needing a background rect.

interface HaloTextProps {
  x: number;
  y: number;
  fill: string;
  bg: string;
  fontSize?: number;
  textAnchor?: 'start' | 'middle' | 'end';
  dominantBaseline?: DominantBaseline;
  children: ReactNode;
  opacity?: number;
}

export function HaloText({
  x,
  y,
  fill,
  bg,
  fontSize = 12,
  textAnchor = 'middle',
  dominantBaseline = 'auto',
  children,
  opacity = 1,
}: HaloTextProps) {
  return (
    <text
      x={x}
      y={y}
      fontSize={fontSize}
      textAnchor={textAnchor}
      dominantBaseline={dominantBaseline}
      fill={fill}
      stroke={bg}
      strokeWidth={4}
      paintOrder="stroke"
      opacity={opacity}
      style={{ userSelect: 'none' }}
    >
      {children}
    </text>
  );
}

// ── Rounded rect ─────────────────────────────────────────────────────────────

interface RoundedRectProps {
  x: number;
  y: number;
  width: number;
  height: number;
  fill: string;
  stroke?: string;
  strokeWidth?: number;
  rx?: number;
  ry?: number;
  opacity?: number;
}

export function RoundedRect({
  x,
  y,
  width,
  height,
  fill,
  stroke,
  strokeWidth = 1,
  rx = 6,
  ry = 6,
  opacity = 1,
}: RoundedRectProps) {
  return (
    <rect
      x={x}
      y={y}
      width={width}
      height={height}
      fill={fill}
      stroke={stroke ?? 'none'}
      strokeWidth={strokeWidth}
      rx={rx}
      ry={ry}
      opacity={opacity}
    />
  );
}

// ── Ease functions ────────────────────────────────────────────────────────────

export const ease = {
  outCubic: (t: number) => 1 - Math.pow(1 - t, 3),
  outQuad: (t: number) => 1 - Math.pow(1 - t, 2),
  inOutCubic: (t: number) =>
    t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2,
  linear: (t: number) => t,
};

// ── Local progress window ─────────────────────────────────────────────────────
// Maps a global animation progress (0→1) to a local 0→1 window.
// e.g. localProgress(0.3, 0.6, 0.45) → 0.5
// Used to sequence phases within a single animation.

export function localProgress(
  start: number,
  end: number,
  global: number,
): number {
  if (global <= start) return 0;
  if (global >= end) return 1;
  return (global - start) / (end - start);
}

// ── Arrow ────────────────────────────────────────────────────────────────────
// Shared arrow component for figures. Draws a line from (x1,y1) to (x2,y2)
// ending in a filled triangular head. The line is shortened by ~60% of the
// head size so the shaft doesn't poke through the head.
//
// Several existing figures still define a local `Arrow` with the exact same
// signature (e.g. EigenvectorComparisonFigure); use this one in new figures.

interface ArrowProps {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  color: string;
  opacity?: number;
  strokeWidth?: number;
  dashed?: boolean;
  headSize?: number;
}

export function Arrow({
  x1,
  y1,
  x2,
  y2,
  color,
  opacity = 1,
  strokeWidth = 2,
  dashed = false,
  headSize = 7,
}: ArrowProps) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.sqrt(dx * dx + dy * dy);
  if (len < 4) return null;
  const nx = dx / len;
  const ny = dy / len;
  const HS = headSize;
  const lx2 = x2 - nx * HS * 0.6;
  const ly2 = y2 - ny * HS * 0.6;
  const pts = `${x2},${y2} ${x2 - nx * HS - ny * HS * 0.45},${y2 - ny * HS + nx * HS * 0.45} ${x2 - nx * HS + ny * HS * 0.45},${y2 - ny * HS - nx * HS * 0.45}`;
  return (
    <g opacity={opacity}>
      <line
        x1={x1}
        y1={y1}
        x2={lx2}
        y2={ly2}
        stroke={color}
        strokeWidth={strokeWidth}
        strokeDasharray={dashed ? '5 3' : undefined}
      />
      <polygon points={pts} fill={color} />
    </g>
  );
}
