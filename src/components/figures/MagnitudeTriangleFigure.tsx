// Vector (3, 4): legs of the right triangle are 3 and 4; hypotenuse (magnitude) is 5.
// Animation phases: triangle fill → legs → leg labels → hypotenuse → magnitude label.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const VX = 3;
const VY = 4;

function arrowHeadPoints(x1: number, y1: number, x2: number, y2: number, size: number): string {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const pts: [number, number][] = [
    [x2, y2],
    [x2 - size * Math.cos(angle - 0.4), y2 - size * Math.sin(angle - 0.4)],
    [x2 - size * Math.cos(angle + 0.4), y2 - size * Math.sin(angle + 0.4)],
  ];
  return pts.map((p) => p.join(',')).join(' ');
}

export default function MagnitudeTriangleFigure({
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

  const triP   = ease.outCubic(localProgress(0.00, 0.25, progress));
  const legsP  = ease.outCubic(localProgress(0.25, 0.50, progress));
  const leg_lP = ease.outCubic(localProgress(0.50, 0.68, progress));
  const hypP   = ease.outCubic(localProgress(0.68, 0.88, progress));
  const magP   = ease.outCubic(localProgress(0.88, 1.00, progress));

  const pad = {
    top:    Math.max(20, height * 0.07),
    right:  Math.max(32, width * 0.08),
    bottom: Math.max(32, height * 0.11),
    left:   Math.max(36, width * 0.09),
  };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.015),
    medium: Math.max(10, width * 0.018),
    large:  Math.max(12, width * 0.022),
  };

  const xScale = d3.scaleLinear([-0.6, 4.2], [0, plotW]);
  const yScale = d3.scaleLinear([-0.4, 5.2], [plotH, 0]);

  const ox = xScale(0);
  const oy = yScale(0);
  const tx = xScale(VX);
  const ty = yScale(VY);
  // Corner of right angle: (VX, 0) — bottom-right of triangle
  const cx = xScale(VX);
  const cy = yScale(0);

  const xTicks = [0, 1, 2, 3];
  const yTicks = [0, 1, 2, 3, 4];

  // Hypotenuse animated tip
  const htx = ox + (tx - ox) * hypP;
  const hty = oy + (ty - oy) * hypP;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      <g transform={`translate(${pad.left},${pad.top})`}>

        {/* Axes */}
        <line x1={0} y1={oy} x2={plotW} y2={oy}
          stroke={colors.border} strokeWidth={1.5} />
        <line x1={ox} y1={0} x2={ox} y2={plotH}
          stroke={colors.border} strokeWidth={1.5} />

        {xTicks.map((t) => (
          <g key={`x${t}`}>
            <line x1={xScale(t)} y1={oy - 3} x2={xScale(t)} y2={oy + 3}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(t)} y={oy + 13} fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle">{t}</HaloText>
          </g>
        ))}
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line x1={ox - 3} y1={yScale(t)} x2={ox + 3} y2={yScale(t)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={ox - 7} y={yScale(t)} fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="end" dominantBaseline="middle">{t}</HaloText>
          </g>
        ))}

        {/* Triangle fill */}
        {triP > 0 && (
          <polygon
            points={`${ox},${oy} ${cx},${cy} ${tx},${ty}`}
            fill={colors.accent}
            opacity={triP * 0.12}
          />
        )}

        {/* Right-angle marker */}
        {legsP > 0 && (
          <rect x={cx - 8} y={cy - 8} width={8} height={8}
            fill="none" stroke={colors.textSubtle} strokeWidth={1}
            opacity={legsP * 0.8} />
        )}

        {/* Horizontal leg: origin → (3, 0) */}
        {legsP > 0 && (
          <line x1={ox} y1={oy} x2={cx} y2={cy}
            stroke={colors.textMuted} strokeWidth={2}
            strokeLinecap="round" opacity={legsP} />
        )}

        {/* Vertical leg: (3, 0) → (3, 4) */}
        {legsP > 0 && (
          <line x1={cx} y1={cy} x2={tx} y2={ty}
            stroke={colors.textMuted} strokeWidth={2}
            strokeLinecap="round" opacity={legsP} />
        )}

        {/* Leg labels */}
        {leg_lP > 0 && (
          <>
            <HaloText x={(ox + cx) / 2} y={oy + 15}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.medium} textAnchor="middle" opacity={leg_lP}>
              3
            </HaloText>
            <HaloText x={cx + 10} y={(cy + ty) / 2}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.medium} textAnchor="start" dominantBaseline="middle"
              opacity={leg_lP}>
              4
            </HaloText>
          </>
        )}

        {/* Hypotenuse (vector arrow) */}
        {hypP > 0 && (
          <>
            <line x1={ox} y1={oy} x2={htx} y2={hty}
              stroke={colors.accent} strokeWidth={3}
              strokeLinecap="round" />
            {hypP >= 0.9 && (
              <polygon points={arrowHeadPoints(ox, oy, tx, ty, 10)}
                fill={colors.accent} />
            )}
          </>
        )}

        {/* Vector tip dot */}
        {hypP >= 0.9 && (
          <circle cx={tx} cy={ty} r={4}
            fill={colors.accent} stroke={colors.bgSubtle} strokeWidth={1.5}
            opacity={magP} />
        )}

        {/* Magnitude label on hypotenuse */}
        {magP > 0 && (() => {
          const midX = (ox + tx) / 2;
          const midY = (oy + ty) / 2;
          const angle = Math.atan2(ty - oy, tx - ox);
          const perpX = -Math.sin(angle) * 16;
          const perpY =  Math.cos(angle) * 16;
          return (
            <>
              <HaloText x={midX + perpX} y={midY + perpY}
                fill={colors.accent} bg={colors.bgSubtle}
                fontSize={fsz.large} textAnchor="middle" dominantBaseline="middle"
                opacity={magP}>
                ‖v‖ = 5
              </HaloText>
              <HaloText x={tx + 10} y={ty - 6}
                fill={colors.textMuted} bg={colors.bgSubtle}
                fontSize={fsz.small} textAnchor="start" opacity={magP}>
                (3, 4)
              </HaloText>
            </>
          );
        })()}

      </g>
    </svg>
  );
}
