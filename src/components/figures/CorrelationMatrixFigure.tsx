// 10×10 correlation heatmap showing pairwise correlations for a toy housing
// dataset. Rows and columns are feature names: sqft, rooms, bathrooms, age,
// garages, lot_size, bedrooms, floors, year_built, crime_rate. Highly correlated
// pairs (sqft/rooms/bedrooms) cluster in the upper-left.
// Animation: rows fade in top-to-bottom. After all rows, the strong (|r|≥0.7)
// cells pulse gently once to draw attention to the redundancy clusters.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 720;
const VBH = 460;

const FEATURES = [
  'sqft', 'rooms', 'bedrooms', 'baths', 'lot_size',
  'garages', 'floors', 'age', 'year_built', 'crime_rate',
];

// Pre-computed Pearson correlation values — diagonal is 1, upper half mirrors lower.
// Designed so sqft/rooms/bedrooms/baths cluster (high positive correlation) and
// age/year_built are near-perfectly negatively correlated by definition.
const M: number[][] = [
  [ 1.00, 0.91, 0.78, 0.72, 0.55,  0.42,  0.28, -0.18, 0.12, -0.21],
  [ 0.91, 1.00, 0.89, 0.74, 0.48,  0.39,  0.22, -0.15, 0.09, -0.18],
  [ 0.78, 0.89, 1.00, 0.68, 0.41,  0.33,  0.18, -0.12, 0.08, -0.17],
  [ 0.72, 0.74, 0.68, 1.00, 0.35,  0.38,  0.20, -0.11, 0.07, -0.15],
  [ 0.55, 0.48, 0.41, 0.35, 1.00,  0.29,  0.14, -0.08, 0.06, -0.12],
  [ 0.42, 0.39, 0.33, 0.38, 0.29,  1.00,  0.18, -0.06, 0.05, -0.10],
  [ 0.28, 0.22, 0.18, 0.20, 0.14,  0.18,  1.00, -0.04, 0.03, -0.07],
  [-0.18,-0.15,-0.12,-0.11,-0.08, -0.06, -0.04,  1.00,-0.98,  0.21],
  [ 0.12, 0.09, 0.08, 0.07, 0.06,  0.05,  0.03, -0.98, 1.00, -0.19],
  [-0.21,-0.18,-0.17,-0.15,-0.12, -0.10, -0.07,  0.21,-0.19,  1.00],
];

const N = FEATURES.length;
const GRID_LEFT = 98;
// GRID_TOP must be tall enough to fit rotated column labels (-45°) that extend
// up and to the right. Longest feature name is "crime_rate" (10 chars ~= 55 px
// at fontSize 10); at -45° this pushes roughly 40 px upward from the label's
// anchor, so we leave 75 px of headroom above the grid.
const GRID_TOP  = 75;
const CELL = 28;
const GRID_W = CELL * N;
const GRID_H = CELL * N;

// Value → colour interpolation (positive = accent, negative = warm-red, zero = bg-elevated)
function valueToColor(v: number, colors: FigureComponentProps['colors']): string {
  // Clamp to [-1, 1]
  const t = Math.max(-1, Math.min(1, v));
  if (t >= 0) {
    // interpolate accent at t=1 → bg-elevated at t=0
    return mixHex(colors.bgElevated, colors.accent, t);
  }
  // t < 0: interpolate warm-red at t=-1 → bg-elevated at t=0
  return mixHex(colors.bgElevated, '#c45c5c', -t);
}

function mixHex(aHex: string, bHex: string, t: number): string {
  const a = hexToRgb(aHex);
  const b = hexToRgb(bHex);
  const r = Math.round(a[0] + (b[0] - a[0]) * t);
  const g = Math.round(a[1] + (b[1] - a[1]) * t);
  const bl = Math.round(a[2] + (b[2] - a[2]) * t);
  return `rgb(${r}, ${g}, ${bl})`;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return [isNaN(r) ? 100 : r, isNaN(g) ? 100 : g, isNaN(b) ? 100 : b];
}

export default function CorrelationMatrixFigure({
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
  // Each row reveals in a ~0.08 window, with 0.05 stagger
  const rowOps = FEATURES.map((_f, i) => ease.outCubic(localProgress(0.05 + i * 0.06, 0.05 + i * 0.06 + 0.10, p)));
  const pulseOp = ease.outCubic(localProgress(0.80, 1.00, p));

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Title */}
      <HaloText x={VBW / 2} y={16}
        fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
        Pearson correlation matrix — 10 housing features
      </HaloText>

      {/* Column labels */}
      {FEATURES.map((f, j) => (
        <g key={`col-${j}`} transform={`translate(${GRID_LEFT + j * CELL + CELL / 2}, ${GRID_TOP - 8})`}>
          <text fontSize={10} fill={colors.textSubtle} textAnchor="start"
            transform="rotate(-45)">
            {f}
          </text>
        </g>
      ))}

      {/* Row labels + cells */}
      {FEATURES.map((f, i) => (
        <g key={`row-${i}`} opacity={rowOps[i]}>
          <HaloText x={GRID_LEFT - 6} y={GRID_TOP + i * CELL + CELL / 2 + 3}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="end">
            {f}
          </HaloText>
          {FEATURES.map((_g, j) => {
            const v = M[i][j];
            const isDiag = i === j;
            const isStrong = !isDiag && Math.abs(v) >= 0.7;
            return (
              <g key={`cell-${i}-${j}`}>
                <rect
                  x={GRID_LEFT + j * CELL} y={GRID_TOP + i * CELL}
                  width={CELL - 1} height={CELL - 1}
                  fill={isDiag ? colors.accent : valueToColor(v, colors)}
                  opacity={isDiag ? 0.9 : 1}
                />
                {isStrong && pulseOp > 0 && (
                  <rect
                    x={GRID_LEFT + j * CELL} y={GRID_TOP + i * CELL}
                    width={CELL - 1} height={CELL - 1}
                    fill="none"
                    stroke={Math.abs(v) >= 0.9 ? colors.text : colors.textMuted}
                    strokeWidth={1.5}
                    opacity={pulseOp}
                  />
                )}
                <text
                  x={GRID_LEFT + j * CELL + CELL / 2}
                  y={GRID_TOP + i * CELL + CELL / 2 + 3}
                  fontSize={Math.abs(v) >= 0.7 ? 8 : 7}
                  fill={Math.abs(v) >= 0.4 ? colors.bgSubtle : colors.textMuted}
                  textAnchor="middle"
                  fontWeight={Math.abs(v) >= 0.7 ? 600 : 400}
                >
                  {isDiag ? '1' : v.toFixed(2)}
                </text>
              </g>
            );
          })}
        </g>
      ))}

      {/* Legend */}
      {(() => {
        const legendY = GRID_TOP + GRID_H + 24;
        const legendW = 200;
        const legendX = (VBW - legendW) / 2;
        const stops = 50;
        return (
          <g opacity={pulseOp}>
            {Array.from({ length: stops }, (_v, i) => {
              const v = -1 + (2 * i) / (stops - 1);
              return (
                <rect key={i}
                  x={legendX + (i / stops) * legendW}
                  y={legendY} width={legendW / stops + 0.5} height={10}
                  fill={valueToColor(v, colors)} />
              );
            })}
            <HaloText x={legendX} y={legendY + 24}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              {'-1'}
            </HaloText>
            <HaloText x={legendX + legendW / 2} y={legendY + 24}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              0
            </HaloText>
            <HaloText x={legendX + legendW} y={legendY + 24}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              +1
            </HaloText>
            <HaloText x={VBW / 2} y={legendY + 38}
              fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              Cells outlined in white are highly correlated (|r| ≥ 0.7) — redundant feature candidates
            </HaloText>
          </g>
        );
      })()}
    </svg>
  );
}
