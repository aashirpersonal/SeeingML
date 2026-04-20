// Fraction of a d-dimensional ball's volume inside an outer shell, as d grows.
// Outer shell = r > 0.9 of the ball's radius. Formula: 1 − 0.9^d.
// At d=1, ~10% of volume is in the shell. At d=5, 41%. At d=50, 99.5%.
// Animation: axes + curve draw in, then two reference dots (d=1, d=50)
// with a "volume lives at the surface" annotation.
// One-shot on scroll-in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2600;

const VBW = 800;
const VBH = 340;
const M = { top: 40, right: 40, bottom: 60, left: 70 };
const INNER_W = VBW - M.left - M.right;
const INNER_H = VBH - M.top - M.bottom;

const D_DOMAIN: [number, number] = [1, 60];
const D_TICKS = [1, 10, 20, 30, 40, 50, 60];

const Y_DOMAIN: [number, number] = [0, 1];
const Y_TICKS = [0, 0.25, 0.5, 0.75, 1];

const SHELL_CUTOFF = 0.9; // inner region up to 90% of the radius

function shellFraction(d: number): number {
  return 1 - Math.pow(SHELL_CUTOFF, d);
}

function xScale(d: number): number {
  return M.left + INNER_W * ((d - D_DOMAIN[0]) / (D_DOMAIN[1] - D_DOMAIN[0]));
}
function yScale(v: number): number {
  return M.top + INNER_H * (1 - (v - Y_DOMAIN[0]) / (Y_DOMAIN[1] - Y_DOMAIN[0]));
}

// Pre-compute the sampled curve at integer d from 1 to 60
const CURVE: { d: number; v: number }[] = Array.from({ length: 60 }, (_x, i) => {
  const d = i + 1;
  return { d, v: shellFraction(d) };
});

function buildPath(pts: { d: number; v: number }[]): string {
  if (pts.length === 0) return '';
  let out = `M ${xScale(pts[0].d)} ${yScale(pts[0].v)}`;
  for (let i = 1; i < pts.length; i++) {
    const prev = pts[i - 1];
    const cur  = pts[i];
    const midX = (xScale(prev.d) + xScale(cur.d)) / 2;
    const midY = (yScale(prev.v) + yScale(cur.v)) / 2;
    out += ` Q ${xScale(prev.d)} ${yScale(prev.v)} ${midX} ${midY}`;
    if (i === pts.length - 1) out += ` T ${xScale(cur.d)} ${yScale(cur.v)}`;
  }
  return out;
}

export default function DimShellConcentrationFigure({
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
  const curveReveal = ease.outCubic(localProgress(0.25, 0.70, p));
  const dotsOp = ease.outCubic(localProgress(0.70, 0.88, p));
  const annotOp = ease.outCubic(localProgress(0.88, 1.00, p));

  // Unique clip id for the curve reveal
  const uid = useRef(Math.random().toString(36).slice(2, 9)).current;
  const clipId = `dsc-clip-${uid}`;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <defs>
        <clipPath id={clipId}>
          <rect x={M.left} y={0} width={INNER_W * curveReveal} height={VBH} />
        </clipPath>
      </defs>

      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      <g opacity={axesOp}>
        <line x1={M.left} x2={M.left + INNER_W} y1={M.top + INNER_H} y2={M.top + INNER_H}
          stroke={colors.border} strokeWidth={1} />
        <line x1={M.left} x2={M.left} y1={M.top} y2={M.top + INNER_H}
          stroke={colors.border} strokeWidth={1} />

        {D_TICKS.map((d) => (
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
              {`${(t * 100).toFixed(0)}%`}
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
            Volume fraction in outer 10% shell
          </HaloText>
        </g>

        {/* 50% reference line */}
        <line x1={M.left} x2={M.left + INNER_W} y1={yScale(0.5)} y2={yScale(0.5)}
          stroke={colors.textSubtle} strokeWidth={1} strokeDasharray="3 2" opacity={0.4} />
      </g>

      {/* Curve */}
      {curveReveal > 0 && (
        <g clipPath={`url(#${clipId})`}>
          <path d={buildPath(CURVE)}
            stroke={colors.accent} strokeWidth={2.5} fill="none" />
        </g>
      )}

      {/* Reference dots at d = 1, 5, 20, 50 */}
      {dotsOp > 0 && [1, 5, 20, 50].map((d) => {
        const v = shellFraction(d);
        return (
          <g key={`dot-${d}`} opacity={dotsOp}>
            <circle cx={xScale(d)} cy={yScale(v)} r={4} fill={colors.accent} />
            <HaloText x={xScale(d)} y={yScale(v) - 10}
              fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              {d === 50 ? `d=${d}: ${(v * 100).toFixed(1)}%` : `d=${d}: ${(v * 100).toFixed(0)}%`}
            </HaloText>
          </g>
        );
      })}

      {/* Annotation */}
      {annotOp > 0 && (
        <g opacity={annotOp}>
          <HaloText x={xScale(45)} y={yScale(0.4)}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            Past d ≈ 30, essentially all
          </HaloText>
          <HaloText x={xScale(45)} y={yScale(0.32)}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            of the volume lives near the surface
          </HaloText>
        </g>
      )}
    </svg>
  );
}
