// Volume of the unit hypersphere (inscribed in the unit hypercube) as a
// fraction of the cube, plotted against dimension d from 1 to 20.
// At d=1 the ratio is 1.0 (line segment = line segment).
// At d=2 the ratio is π/4 ≈ 0.785 (disk inside square).
// By d=10 the ratio is < 0.003 — the ball vanishes relative to the corners.
// Animation: axes draw in, then bars fade in left-to-right one per dimension,
// then an annotation points at the d=10 collapse.
// One-shot on scroll-in, holds final frame.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 800;
const VBH = 340;
const M = { top: 40, right: 40, bottom: 60, left: 70 };
const INNER_W = VBW - M.left - M.right;
const INNER_H = VBH - M.top - M.bottom;

// Closed form: V(Bₙ(½)) / V(cube) = π^(n/2) / (2ⁿ Γ(n/2 + 1))
// We pre-compute by dimension 1..20 using log-gamma for stability.
function logGamma(x: number): number {
  // Stirling's approximation — accurate to < 1e-6 for x ≥ 1.
  return (x - 0.5) * Math.log(x) - x + 0.5 * Math.log(2 * Math.PI)
    + 1 / (12 * x) - 1 / (360 * x * x * x);
}

function ballToCubeRatio(d: number): number {
  const half = d / 2;
  // log(V_ball/V_cube) = (d/2)·log(π) − d·log(2) − logΓ(d/2 + 1)
  const logR = half * Math.log(Math.PI) - d * Math.log(2) - logGamma(half + 1);
  return Math.exp(logR);
}

const DIMS = Array.from({ length: 20 }, (_v, i) => i + 1);
const RATIOS = DIMS.map((d) => ballToCubeRatio(d));

// Log-scale y: 10^0 down to 10^-10
const Y_DOMAIN: [number, number] = [-10, 0];
const Y_TICKS = [0, -2, -4, -6, -8, -10];

function xScale(d: number): number {
  return M.left + INNER_W * ((d - 1) / (DIMS.length - 1));
}
function yScale(log10r: number): number {
  return M.top + INNER_H * (1 - (log10r - Y_DOMAIN[0]) / (Y_DOMAIN[1] - Y_DOMAIN[0]));
}

export default function DimVolumeCollapseFigure({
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
  const axesOp = ease.outCubic(localProgress(0.00, 0.25, p));
  // Bars reveal sequentially over 0.25–0.85
  const annotOp = ease.outCubic(localProgress(0.85, 1.00, p));

  const BAR_BODY_W = (INNER_W / DIMS.length) * 0.68;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Axes + ticks */}
      <g opacity={axesOp}>
        <line x1={M.left} x2={M.left + INNER_W} y1={M.top + INNER_H} y2={M.top + INNER_H}
          stroke={colors.border} strokeWidth={1} />
        <line x1={M.left} x2={M.left} y1={M.top} y2={M.top + INNER_H}
          stroke={colors.border} strokeWidth={1} />

        {DIMS.filter((d) => d % 2 === 1 || d === DIMS.length).map((d) => (
          <g key={`xt-${d}`}>
            <line x1={xScale(d)} x2={xScale(d)} y1={M.top + INNER_H} y2={M.top + INNER_H + 4}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(d)} y={M.top + INNER_H + 18}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              {String(d)}
            </HaloText>
          </g>
        ))}

        {Y_TICKS.map((t) => (
          <g key={`yt-${t}`}>
            <line x1={M.left - 4} x2={M.left} y1={yScale(t)} y2={yScale(t)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={M.left - 8} y={yScale(t)}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="end" dominantBaseline="middle">
              {t === 0 ? '1' : `10^${t}`}
            </HaloText>
          </g>
        ))}

        <HaloText x={M.left + INNER_W / 2} y={VBH - 14}
          fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
          Dimension (d)
        </HaloText>
        <g transform={`rotate(-90, 18, ${M.top + INNER_H / 2})`}>
          <HaloText x={18} y={M.top + INNER_H / 2}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            Ball volume / cube volume (log scale)
          </HaloText>
        </g>
      </g>

      {/* Bars — sequential reveal */}
      {DIMS.map((d, i) => {
        // Each bar reveals within a 30ms window starting at 0.25 + i * (0.6/20)
        const t0 = 0.25 + i * (0.60 / DIMS.length);
        const t1 = t0 + 0.05;
        const op = ease.outCubic(localProgress(t0, t1, p));
        if (op === 0) return null;
        const log10r = Math.log10(RATIOS[i]);
        const yTop = yScale(Math.max(log10r, Y_DOMAIN[0]));
        const yBot = yScale(Y_DOMAIN[0]);
        const barH = Math.max(yBot - yTop, 0);
        const x = xScale(d) - BAR_BODY_W / 2;
        const fill = d <= 3 ? colors.accent : d <= 6 ? '#d4904a' : colors.textSubtle;
        return (
          <g key={`bar-${d}`} opacity={op}>
            <rect x={x} y={yTop} width={BAR_BODY_W} height={barH}
              fill={fill} opacity={0.82} rx={1.5} />
          </g>
        );
      })}

      {/* Annotation — at d=10 pointing at the collapsed bar */}
      {annotOp > 0 && (
        <g opacity={annotOp}>
          <line x1={xScale(10)} x2={xScale(10) + 30} y1={yScale(Math.log10(RATIOS[9]))} y2={M.top + 8}
            stroke={colors.textSubtle} strokeWidth={1} strokeDasharray="3 2" />
          <HaloText x={xScale(10) + 36} y={M.top + 10}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="start">
            d = 10 → ball occupies 0.25% of the cube
          </HaloText>
          <HaloText x={xScale(20)} y={M.top + INNER_H - 4}
            fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="end">
            d = 20 → 10⁻⁸ of the cube volume
          </HaloText>
        </g>
      )}
    </svg>
  );
}
