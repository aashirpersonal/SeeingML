// Bias-variance trade-off chart for k selection.
// Two curves on the same chart with k on a linear x-axis (2 to n=800, shown as log).
// Curve 1 "Estimate variance" (orange): high at k=2, falls as k increases, near zero at LOO.
// Curve 2 "Compute time" (accent): low at k=2, rises as k increases, very high at LOO.
// Vertical reference lines at k=5 and k=10. LOO annotation at far right.
// Both curves draw left to right simultaneously.
// DURATION_MS = 1800. One-shot on scroll-in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 1800;
const VBW = 800;
const VBH = 320;

// Precomputed values (variance / relative compute) — from chapter brief
const DATA_POINTS = [
  { k: 2,   variance: 0.95, compute: 0.02 },
  { k: 3,   variance: 0.75, compute: 0.04 },
  { k: 5,   variance: 0.45, compute: 0.06 },
  { k: 10,  variance: 0.20, compute: 0.13 },
  { k: 20,  variance: 0.10, compute: 0.25 },
  { k: 50,  variance: 0.04, compute: 0.63 },
  { k: 800, variance: 0.01, compute: 1.00 },
];

const MARGIN = { top: 36, right: 120, bottom: 60, left: 56 };
const PLOT_W = VBW - MARGIN.left - MARGIN.right;
const PLOT_H = VBH - MARGIN.top - MARGIN.bottom;

// Map k to x position using log scale manually
const K_MIN = 2;
const K_MAX = 800;

function kToX(k: number): number {
  return (Math.log(k) - Math.log(K_MIN)) / (Math.log(K_MAX) - Math.log(K_MIN)) * PLOT_W;
}

const ORANGE = '#e07b54';

function op(startMs: number, ms: number, durMs = 200): number {
  return ease.outCubic(Math.max(0, Math.min((ms - startMs) / durMs, 1)));
}

// Generate the SVG path string by clipping to progress fraction
function buildLinePath(
  pts: Array<{ k: number; y: number }>,
  progress: number,
): string {
  if (pts.length < 2 || progress <= 0) return '';
  // Total "length" estimate by summing x-gaps
  const xPts = pts.map((p) => kToX(p.k));
  const totalX = xPts[xPts.length - 1] - xPts[0];
  const targetX = xPts[0] + totalX * progress;

  const visible: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < pts.length; i++) {
    const x = xPts[i];
    const y = pts[i].y;
    if (x <= targetX) {
      visible.push({ x, y });
    } else {
      // Interpolate
      const prevX = xPts[i - 1];
      const prevY = pts[i - 1].y;
      const t = (targetX - prevX) / (x - prevX);
      visible.push({ x: targetX, y: prevY + t * (y - prevY) });
      break;
    }
  }
  if (visible.length < 2) return '';
  return visible.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
}

export default function CVComparisonFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const t0Ref = useRef<number | null>(null);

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
      if (ms < DURATION_MS) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
      }
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [animate]);

  const ms = elapsedMs;
  const drawProgress = ease.outCubic(Math.min(1, ms / 1400));
  const labelOp = op(1300, ms, 300);
  const refOp   = op(1100, ms, 300);

  // Scale y from 0..1 to plotH..0
  const varPts  = DATA_POINTS.map((d) => ({ k: d.k, y: (1 - d.variance) * PLOT_H }));
  const compPts = DATA_POINTS.map((d) => ({ k: d.k, y: (1 - d.compute) * PLOT_H }));

  const varPath  = buildLinePath(varPts,  drawProgress);
  const compPath = buildLinePath(compPts, drawProgress);

  // X-axis tick positions for log-scale labels
  const xTicks = [
    { k: 2,   label: '2' },
    { k: 5,   label: '5' },
    { k: 10,  label: '10' },
    { k: 20,  label: '20' },
    { k: 50,  label: '50' },
    { k: 800, label: 'n=800\n(LOO)' },
  ];

  // Y-axis ticks at 0, 0.25, 0.5, 0.75, 1.0
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];

  const x5  = kToX(5);
  const x10 = kToX(10);

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      <g transform={`translate(${MARGIN.left},${MARGIN.top})`}>

        {/* Plot background */}
        <rect width={PLOT_W} height={PLOT_H} fill={colors.bgElevated} rx={3} />

        {/* Y-axis grid lines */}
        {yTicks.map((t) => {
          const y = (1 - t) * PLOT_H;
          return (
            <g key={t}>
              <line
                x1={0} y1={y} x2={PLOT_W} y2={y}
                stroke={colors.border} strokeWidth={0.5} opacity={0.4}
              />
              <HaloText
                x={-6} y={y}
                fill={colors.textSubtle} bg={colors.bgSubtle}
                fontSize={9} textAnchor="end" dominantBaseline="middle"
              >
                {(t * 100).toFixed(0)}%
              </HaloText>
            </g>
          );
        })}

        {/* Axes */}
        <line x1={0} y1={0} x2={0} y2={PLOT_H} stroke={colors.border} strokeWidth={1.5} />
        <line x1={0} y1={PLOT_H} x2={PLOT_W} y2={PLOT_H} stroke={colors.border} strokeWidth={1.5} />

        {/* X-axis ticks */}
        {xTicks.map(({ k, label }) => {
          const x = kToX(k);
          const lines = label.split('\n');
          return (
            <g key={k}>
              <line x1={x} y1={PLOT_H} x2={x} y2={PLOT_H + 4} stroke={colors.border} strokeWidth={1} />
              {lines.map((line, i) => (
                <HaloText
                  key={i}
                  x={x} y={PLOT_H + 14 + i * 11}
                  fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={9} textAnchor="middle"
                >
                  {line}
                </HaloText>
              ))}
            </g>
          );
        })}

        {/* Reference lines at k=5 and k=10 */}
        {refOp > 0 && (
          <g opacity={refOp}>
            <line
              x1={x5} y1={0} x2={x5} y2={PLOT_H}
              stroke={colors.textMuted} strokeWidth={1.5} strokeDasharray="4 3"
            />
            <HaloText
              x={x5} y={-10}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={8} textAnchor="middle"
            >
              k=5
            </HaloText>
            <line
              x1={x10} y1={0} x2={x10} y2={PLOT_H}
              stroke={colors.textMuted} strokeWidth={1.5} strokeDasharray="4 3"
            />
            <HaloText
              x={x10} y={-10}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={8} textAnchor="middle"
            >
              k=10
            </HaloText>
            <HaloText
              x={x5 + (x10 - x5) / 2} y={-10}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={7} textAnchor="middle"
            >
              common choices
            </HaloText>
          </g>
        )}

        {/* Variance curve (orange) */}
        {varPath && (
          <path
            d={varPath}
            stroke={ORANGE}
            strokeWidth={2.5}
            fill="none"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {/* Compute time curve (accent) */}
        {compPath && (
          <path
            d={compPath}
            stroke={colors.accent}
            strokeWidth={2.5}
            fill="none"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {/* Axis labels */}
        <HaloText
          x={PLOT_W / 2} y={PLOT_H + 50}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={11} textAnchor="middle"
        >
          Number of folds (k) — log scale
        </HaloText>
        <text
          transform={`translate(-42,${PLOT_H / 2}) rotate(-90)`}
          textAnchor="middle"
          fontSize={11}
          fill={colors.textMuted}
          stroke={colors.bgSubtle}
          strokeWidth={4}
          paintOrder="stroke"
          style={{ userSelect: 'none' }}
        >
          Relative magnitude (0 – 1)
        </text>

        {/* Legend */}
        {labelOp > 0 && (
          <g opacity={labelOp}>
            <line x1={PLOT_W + 6} y1={12} x2={PLOT_W + 22} y2={12} stroke={ORANGE} strokeWidth={2.5} />
            <HaloText
              x={PLOT_W + 26} y={12}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={9} textAnchor="start" dominantBaseline="middle"
            >
              Estimate variance
            </HaloText>
            <line x1={PLOT_W + 6} y1={28} x2={PLOT_W + 22} y2={28} stroke={colors.accent} strokeWidth={2.5} />
            <HaloText
              x={PLOT_W + 26} y={28}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={9} textAnchor="start" dominantBaseline="middle"
            >
              Compute time
            </HaloText>

            {/* LOO annotation */}
            <HaloText
              x={kToX(800)} y={(1 - 0.92) * PLOT_H - 10}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={8} textAnchor="middle"
            >
              LOO: minimum
            </HaloText>
            <HaloText
              x={kToX(800)} y={(1 - 0.92) * PLOT_H + 2}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={8} textAnchor="middle"
            >
              variance, maximum
            </HaloText>
            <HaloText
              x={kToX(800)} y={(1 - 0.92) * PLOT_H + 14}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={8} textAnchor="middle"
            >
              compute
            </HaloText>
          </g>
        )}
      </g>
    </svg>
  );
}
