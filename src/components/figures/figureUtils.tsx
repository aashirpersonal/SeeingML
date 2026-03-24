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
