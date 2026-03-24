// Shear matrix [[1, 0.7], [0, 1]] applied to the unit square.
// e₁ = (1,0) stays fixed. e₂ animates from (0,1) to (0.7,1).
// Ghost unit square deforms into a parallelogram.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const E2_START_X = 0; const E2_START_Y = 1;
const E2_DEST_X  = 0.7; const E2_DEST_Y = 1;
const AMBER = '#f5a623';

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

export default function ColumnInterpretationFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // Phase windows within 0–1 global progress
  const initP    = ease.outCubic(localProgress(0.00, 0.25, progress));  // basis + ghost appear
  const col1P    = ease.outCubic(localProgress(0.40, 0.60, progress));  // col1 label fades in
  const e2MoveP  = ease.inOutCubic(localProgress(0.60, 0.87, progress)); // e₂ moves to dest
  const paraP    = ease.outCubic(localProgress(0.75, 1.00, progress));   // parallelogram fills

  const pad = {
    top:    Math.max(18, height * 0.07),
    right:  Math.max(28, width * 0.09),
    bottom: Math.max(28, height * 0.10),
    left:   Math.max(36, width * 0.10),
  };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.015),
    medium: Math.max(10, width * 0.018),
  };

  const xScale = d3.scaleLinear([-0.5, 2.5], [0, plotW]);
  const yScale = d3.scaleLinear([-0.5, 1.8], [plotH, 0]);
  const ox = xScale(0); const oy = yScale(0);

  // Current e₂ position (interpolates start → dest)
  const curE2x = E2_START_X + (E2_DEST_X - E2_START_X) * e2MoveP;
  const curE2y = E2_START_Y + (E2_DEST_Y - E2_START_Y) * e2MoveP;

  // e₁ fixed at (1,0)
  const e1tx = xScale(1); const e1ty = yScale(0);
  const e2tx = xScale(curE2x); const e2ty = yScale(curE2y);

  // Ghost corners: (0,0),(1,0),(1,1),(0,1)
  const ghostPts = [
    [xScale(0), yScale(0)],
    [xScale(1), yScale(0)],
    [xScale(1), yScale(1)],
    [xScale(0), yScale(1)],
  ].map(([x, y]) => `${x},${y}`).join(' ');

  // Deforming square top-left x: 0→0.7, top-right x: 1→1.7
  const tlX = 0 + 0.7 * paraP;
  const trX = 1 + 0.7 * paraP;
  const curSquarePts = [
    [xScale(0),   yScale(0)],
    [xScale(1),   yScale(0)],
    [xScale(trX), yScale(1)],
    [xScale(tlX), yScale(1)],
  ].map(([x, y]) => `${x},${y}`).join(' ');

  const xTicks = [0, 1, 2];
  const yTicks = [0, 1];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      <g transform={`translate(${pad.left},${pad.top})`}>

        {/* Axes */}
        <line x1={0} y1={oy} x2={plotW} y2={oy} stroke={colors.border} strokeWidth={1.5} />
        <line x1={ox} y1={0} x2={ox} y2={plotH} stroke={colors.border} strokeWidth={1.5} />
        {xTicks.map((tick) => (
          <g key={`x${tick}`}>
            <line x1={xScale(tick)} y1={oy - 3} x2={xScale(tick)} y2={oy + 3}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(tick)} y={oy + 14} fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle">{tick}</HaloText>
          </g>
        ))}
        {yTicks.map((tick) => (
          <g key={`y${tick}`}>
            <line x1={ox - 3} y1={yScale(tick)} x2={ox + 3} y2={yScale(tick)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={ox - 7} y={yScale(tick)} fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="end" dominantBaseline="middle">{tick}</HaloText>
          </g>
        ))}
        <circle cx={ox} cy={oy} r={3} fill={colors.textSubtle} />

        {/* Ghost unit square */}
        {initP > 0 && (
          <polygon points={ghostPts}
            fill={colors.accent} fillOpacity={0.06 * initP}
            stroke={colors.border} strokeWidth={1} strokeDasharray="4 3"
            opacity={initP} />
        )}

        {/* Deforming parallelogram (fades in once paraP > 0) */}
        {paraP > 0 && (
          <polygon points={curSquarePts}
            fill={colors.accent} fillOpacity={0.13 * paraP}
            stroke={colors.accent} strokeWidth={1.5}
            opacity={paraP} />
        )}

        {/* e₁ arrow */}
        {initP > 0 && (
          <>
            <line x1={ox} y1={oy}
              x2={ox + (e1tx - ox) * initP} y2={oy + (e1ty - oy) * initP}
              stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" opacity={initP} />
            {initP >= 0.85 && (
              <polygon points={arrowHead(ox, oy, e1tx, e1ty, 9)} fill={colors.accent} opacity={initP} />
            )}
            <HaloText x={e1tx + 7} y={e1ty + 14} fill={colors.accent} bg={colors.bgSubtle}
              fontSize={fsz.medium} textAnchor="start" opacity={initP}>e₁</HaloText>
          </>
        )}

        {/* e₂ arrow (moves as e2MoveP progresses) */}
        {initP > 0 && (
          <>
            <line x1={ox} y1={oy} x2={e2tx} y2={e2ty}
              stroke={AMBER} strokeWidth={2.5} strokeLinecap="round" opacity={initP} />
            {initP >= 0.85 && (
              <polygon points={arrowHead(ox, oy, e2tx, e2ty, 9)} fill={AMBER} opacity={initP} />
            )}
            <HaloText x={e2tx + 7} y={e2ty - 8} fill={AMBER} bg={colors.bgSubtle}
              fontSize={fsz.medium} textAnchor="start" opacity={initP}>e₂</HaloText>
          </>
        )}

        {/* col 1 label at e₁ tip */}
        {col1P > 0 && (
          <HaloText x={e1tx + 7} y={e1ty + 26} fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.small} textAnchor="start" opacity={col1P}>
            col 1 = (1, 0)
          </HaloText>
        )}

        {/* col 2 label follows e₂ tip */}
        {e2MoveP > 0 && (
          <HaloText x={e2tx + 7} y={e2ty - 20} fill={AMBER} bg={colors.bgSubtle}
            fontSize={fsz.small} textAnchor="start" opacity={e2MoveP}>
            col 2 = (0.7, 1)
          </HaloText>
        )}
      </g>
    </svg>
  );
}
