// Four side-by-side panels showing scatter + covariance ellipse for
// Pearson correlations r = 0.00, 0.50, 0.85, 0.99. Each panel uses the same
// 80 Gaussian samples generated via Cholesky of the appropriate covariance.
// Animation: panels appear left-to-right, within each panel points fade in
// then the ellipse sweeps around. One-shot on scroll-in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 820;
const VBH = 340;

const PANEL_W = (VBW - 60) / 4;
const PANEL_H = 220;
const PANEL_Y = 50;
const PANEL_GAP = 12;

const N_POINTS = 80;
const CORRELATIONS = [0.0, 0.5, 0.85, 0.99];

// Seeded PRNG and Box-Muller
function mulberry32(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}
function stdNorm(rand: () => number): number {
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Generate N points with correlation r via Cholesky: x = z1, y = r z1 + sqrt(1-r²) z2
function generatePoints(n: number, r: number, seed: number): [number, number][] {
  const rand = mulberry32(seed);
  const pts: [number, number][] = [];
  const sqrtOneMinusR2 = Math.sqrt(Math.max(0, 1 - r * r));
  for (let i = 0; i < n; i++) {
    const z1 = stdNorm(rand);
    const z2 = stdNorm(rand);
    const x = z1;
    const y = r * z1 + sqrtOneMinusR2 * z2;
    pts.push([x, y]);
  }
  return pts;
}

const PANEL_POINTS: [number, number][][] = CORRELATIONS.map((r, i) =>
  generatePoints(N_POINTS, r, 7 + i * 31),
);

function panelX(i: number): number {
  return 30 + i * (PANEL_W + PANEL_GAP);
}

// Data range for scaling — clamp at ±3 std
const DATA_MIN = -3.2;
const DATA_MAX = 3.2;

function dataToX(x: number, px0: number): number {
  return px0 + 12 + ((x - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_W - 24);
}
function dataToY(y: number, py0: number): number {
  return py0 + 12 + (1 - (y - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_H - 24);
}

export default function CorrelationEllipseFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const t0Ref  = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      t0Ref.current = null;
      setElapsedMs(0);
      return;
    }
    const tick = () => {
      const now = performance.now();
      if (t0Ref.current === null) t0Ref.current = now;
      const ms = now - t0Ref.current;
      setElapsedMs(Math.min(ms, DURATION_MS));
      if (ms < DURATION_MS) rafRef.current = requestAnimationFrame(tick);
      else rafRef.current = null;
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [animate]);

  const p = elapsedMs / DURATION_MS;
  // Each panel fades in across 0.25s with 0.15s stagger
  const panelOps = CORRELATIONS.map((_r, i) => ease.outCubic(localProgress(i * 0.13, i * 0.13 + 0.30, p)));

  // Confidence ellipse parameters:
  // For r ∈ (-1, 1), the 1-sigma ellipse has semi-axes along
  // (cos 45°, sin 45°) scaled by sqrt(1+r) and (-sin 45°, cos 45°) scaled by sqrt(1-r)
  // multiplied by some factor for visibility (use 1.8σ)
  const ELLIPSE_SCALE = 1.8;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {CORRELATIONS.map((r, i) => {
        const px0 = panelX(i);
        const py0 = PANEL_Y;
        const op = panelOps[i];
        const pts = PANEL_POINTS[i];
        const pointsOp = ease.outCubic(localProgress(i * 0.13 + 0.05, i * 0.13 + 0.25, p));
        const ellipseOp = ease.outCubic(localProgress(i * 0.13 + 0.15, i * 0.13 + 0.30, p));

        // Ellipse in data-space: rotated by 45° (principal axis of positive correlation)
        // Semi-axis along major (45° direction): ELLIPSE_SCALE * sqrt(1 + |r|)
        // Semi-axis along minor (135° direction): ELLIPSE_SCALE * sqrt(1 - |r|)
        const major = ELLIPSE_SCALE * Math.sqrt(1 + Math.abs(r));
        const minor = ELLIPSE_SCALE * Math.sqrt(Math.max(0.01, 1 - Math.abs(r)));
        // Ellipse centre in screen-pixel coords
        const cx = dataToX(0, px0);
        const cy = dataToY(0, py0);
        // Convert axis lengths from data-units to pixel-units using the x-scale factor
        const pxPerUnit = (PANEL_W - 24) / (DATA_MAX - DATA_MIN);
        const rxPx = major * pxPerUnit;
        const ryPx = minor * pxPerUnit;
        const rotationDeg = r >= 0 ? 45 : -45; // tilt of the ellipse

        return (
          <g key={`panel-${i}`} opacity={op}>
            <rect x={px0} y={py0} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

            {/* r = ... label above */}
            <HaloText x={px0 + PANEL_W / 2} y={30}
              fill={colors.text} bg={colors.bgSubtle} fontSize={14} textAnchor="middle">
              {`r = ${r.toFixed(2)}`}
            </HaloText>

            {/* Axes */}
            <line x1={px0 + 12} y1={py0 + PANEL_H / 2} x2={px0 + PANEL_W - 12} y2={py0 + PANEL_H / 2}
              stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.5} />
            <line x1={px0 + PANEL_W / 2} y1={py0 + 12} x2={px0 + PANEL_W / 2} y2={py0 + PANEL_H - 12}
              stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.5} />

            {/* Points */}
            <g opacity={pointsOp}>
              {pts.map(([x, y], idx) => (
                <circle key={idx}
                  cx={dataToX(x, px0)} cy={dataToY(y, py0)}
                  r={2.5} fill={colors.accent} opacity={0.65} />
              ))}
            </g>

            {/* Ellipse */}
            <g opacity={ellipseOp}>
              <ellipse
                cx={cx} cy={cy}
                rx={rxPx} ry={ryPx}
                transform={`rotate(${rotationDeg} ${cx} ${cy})`}
                fill="none" stroke={colors.accent} strokeWidth={1.75}
              />
            </g>

            {/* Bottom annotation */}
            <HaloText x={px0 + PANEL_W / 2} y={py0 + PANEL_H + 20}
              fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
              {r === 0 ? 'independent — r² = 0%' :
               r === 0.5 ? 'moderate — r² = 25%' :
               r === 0.85 ? 'strong — r² = 72%' :
               'near-duplicate — r² = 98%'}
            </HaloText>
          </g>
        );
      })}

      <HaloText x={VBW / 2} y={VBH - 6}
        fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
        r² is the share of one feature's variance explained by the other
      </HaloText>
    </svg>
  );
}
