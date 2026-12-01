import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// Contour circles for L(w1,w2) = w1² + w2² — circles at these radii in math coords
const CONTOUR_RADII = [Math.sqrt(0.5), 1, Math.sqrt(2), Math.sqrt(3), Math.sqrt(5), Math.sqrt(8)];

// 8 positions clockwise from east, all at distance ~2 from origin
const ARROW_POS: readonly [number, number][] = [
  [ 2,    0   ],
  [ 1.4,  1.4 ],
  [ 0,    2   ],
  [-1.4,  1.4 ],
  [-2,    0   ],
  [-1.4, -1.4 ],
  [ 0,   -2   ],
  [ 1.4, -1.4 ],
];

// Arrow extends 0.5 math-units from position in gradient direction
const ARROW_LEN = 0.5;

export default function GradientContourMapFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // ── Square plot area centred in the canvas ──────────────────────────────────
  const pad  = Math.max(28, Math.min(width, height) * 0.08);
  const size = Math.min(width - 2 * pad, height - 2 * pad);
  const offX = (width  - size) / 2;
  const offY = (height - size) / 2;

  const xScale = d3.scaleLinear([-3, 3], [0, size]);
  const yScale = d3.scaleLinear([-3, 3], [size, 0]);

  const fsz = {
    small:  Math.max(9,  width * 0.016),
    medium: Math.max(10, width * 0.018),
  };

  const ticks = [-2, -1, 0, 1, 2];

  // Each arrow i fades in during its window [threshold, threshold+0.1]
  const arrowOp = ARROW_POS.map((_, i) => {
    const t0 = 0.10 + i * (0.80 / ARROW_POS.length);
    const t1 = t0 + 0.12;
    return ease.outCubic(localProgress(t0, t1, progress));
  });

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      <g transform={`translate(${offX},${offY})`}>

        {/* Axes */}
        <line x1={0} y1={yScale(0)} x2={size} y2={yScale(0)}
          stroke={colors.border} strokeWidth={1} opacity={0.5} />
        <line x1={xScale(0)} y1={0} x2={xScale(0)} y2={size}
          stroke={colors.border} strokeWidth={1} opacity={0.5} />

        {/* Tick marks and numeric labels */}
        {ticks.map((t) => (
          <g key={`xt${t}`}>
            <line x1={xScale(t)} y1={yScale(0) - 3} x2={xScale(t)} y2={yScale(0) + 3}
              stroke={colors.textSubtle} strokeWidth={1} />
            {t !== 0 && (
              <HaloText x={xScale(t)} y={yScale(0) + 14}
                fill={colors.textSubtle} bg={colors.bgSubtle}
                fontSize={fsz.small} textAnchor="middle">
                {t}
              </HaloText>
            )}
          </g>
        ))}
        {ticks.map((t) => (
          <g key={`yt${t}`}>
            <line x1={xScale(0) - 3} y1={yScale(t)} x2={xScale(0) + 3} y2={yScale(t)}
              stroke={colors.textSubtle} strokeWidth={1} />
            {t !== 0 && (
              <HaloText x={xScale(0) - 10} y={yScale(t)}
                fill={colors.textSubtle} bg={colors.bgSubtle}
                fontSize={fsz.small} textAnchor="end" dominantBaseline="middle">
                {t}
              </HaloText>
            )}
          </g>
        ))}

        {/* Axis labels */}
        <HaloText x={size + 4} y={yScale(0) + 4}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="start">
          w₁
        </HaloText>
        <HaloText x={xScale(0) + 4} y={-8}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="start">
          w₂
        </HaloText>

        {/* Contour circles (L = c → circle of radius √c) */}
        {CONTOUR_RADII.map((r, i) => {
          const cx = xScale(0);
          const cy = yScale(0);
          const rx = xScale(r) - xScale(0);     // pixels per radius unit
          const ry = yScale(0) - yScale(r);
          return (
            <ellipse key={i}
              cx={cx} cy={cy} rx={rx} ry={ry}
              fill="none" stroke={colors.border} strokeWidth={1} />
          );
        })}

        {/* Origin marker and label */}
        <circle cx={xScale(0)} cy={yScale(0)} r={4} fill={colors.textSubtle} />
        <HaloText x={xScale(0) + 8} y={yScale(0) - 8}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="start">
          minimum
        </HaloText>

        {/* Gradient arrows — appear one by one clockwise */}
        {ARROW_POS.map(([w1, w2], i) => {
          const op = arrowOp[i]!;
          if (op <= 0) return null;

          // Gradient direction = normalised (w1, w2)
          const mag = Math.sqrt(w1 * w1 + w2 * w2);
          const nW1 = w1 / mag;
          const nW2 = w2 / mag;

          const ax1 = xScale(w1);
          const ay1 = yScale(w2);
          const ax2 = xScale(w1 + nW1 * ARROW_LEN);
          const ay2 = yScale(w2 + nW2 * ARROW_LEN);

          const dx  = ax2 - ax1;
          const dy  = ay2 - ay1;
          const len = Math.sqrt(dx * dx + dy * dy);
          const ux  = len > 0 ? dx / len : 0;
          const uy  = len > 0 ? dy / len : 0;
          const hs  = 7; // head size px
          const hx  = ax2 - ux * hs;
          const hy  = ay2 - uy * hs;

          return (
            <g key={i} opacity={op}>
              <line x1={ax1} y1={ay1} x2={hx} y2={hy}
                stroke={colors.accent} strokeWidth={2} strokeLinecap="round" />
              <polygon
                points={`${ax2},${ay2} ${hx - uy * hs * 0.5},${hy + ux * hs * 0.5} ${hx + uy * hs * 0.5},${hy - ux * hs * 0.5}`}
                fill={colors.accent}
              />
            </g>
          );
        })}

      </g>
    </svg>
  );
}
