// Animates normalisation: vector (3, 4) shrinks to unit vector (0.6, 0.8).
// Arrow tip interpolates from (3, 4) → (0.6, 0.8); magnitude label fades from 5 to 1.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const OX = 0; const OY = 0;
const VX = 3; const VY = 4;
const UX = 0.6; const UY = 0.8;

function arrowHeadPoints(x1: number, y1: number, x2: number, y2: number, size: number): string {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const pts: [number, number][] = [
    [x2, y2],
    [x2 - size * Math.cos(angle - 0.4), y2 - size * Math.sin(angle - 0.4)],
    [x2 - size * Math.cos(angle + 0.4), y2 - size * Math.sin(angle + 0.4)],
  ];
  return pts.map((p) => p.join(',')).join(' ');
}

export default function UnitVectorNormalisationFigure({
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

  // Animation phases
  const axesP     = ease.outCubic(localProgress(0.00, 0.20, progress));
  const origP     = ease.outCubic(localProgress(0.20, 0.45, progress));
  const magLblP   = ease.outCubic(localProgress(0.45, 0.58, progress));
  // Shrink phase: tip moves from V to U
  const shrinkT   = ease.outCubic(localProgress(0.58, 0.88, progress));
  const unitLblP  = ease.outCubic(localProgress(0.88, 1.00, progress));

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

  const xScale = d3.scaleLinear([-0.5, 4.0], [0, plotW]);
  const yScale = d3.scaleLinear([-0.4, 5.0], [plotH, 0]);

  const sox = xScale(OX);
  const soy = yScale(OY);

  // Interpolated arrow tip
  const curVX = VX - (VX - UX) * shrinkT;
  const curVY = VY - (VY - UY) * shrinkT;
  const stx = xScale(curVX);
  const sty = yScale(curVY);

  // Static positions for labels
  const fullTx = xScale(VX);
  const fullTy = yScale(VY);

  // Magnitude interpolation (5 → 1) for display
  const curMag = (5 - (5 - 1) * shrinkT).toFixed(2);

  const xTicks = [0, 1, 2, 3];
  const yTicks = [0, 1, 2, 3, 4];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      <g transform={`translate(${pad.left},${pad.top})`}>

        {/* Axes */}
        {axesP > 0 && (
          <>
            <line x1={0} y1={soy} x2={plotW} y2={soy}
              stroke={colors.border} strokeWidth={1.5} opacity={axesP} />
            <line x1={sox} y1={0} x2={sox} y2={plotH}
              stroke={colors.border} strokeWidth={1.5} opacity={axesP} />

            {xTicks.map((t) => (
              <g key={`x${t}`} opacity={axesP}>
                <line x1={xScale(t)} y1={soy - 3} x2={xScale(t)} y2={soy + 3}
                  stroke={colors.textSubtle} strokeWidth={1} />
                <HaloText x={xScale(t)} y={soy + 13} fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={fsz.small} textAnchor="middle">{t}</HaloText>
              </g>
            ))}
            {yTicks.map((t) => (
              <g key={`y${t}`} opacity={axesP}>
                <line x1={sox - 3} y1={yScale(t)} x2={sox + 3} y2={yScale(t)}
                  stroke={colors.textSubtle} strokeWidth={1} />
                <HaloText x={sox - 7} y={yScale(t)} fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={fsz.small} textAnchor="end" dominantBaseline="middle">{t}</HaloText>
              </g>
            ))}
          </>
        )}

        {/* Ghost of original vector (fades as it shrinks) */}
        {origP > 0 && shrinkT < 0.95 && (
          <>
            <line x1={sox} y1={soy} x2={fullTx} y2={fullTy}
              stroke={colors.textSubtle} strokeWidth={1.5}
              strokeDasharray="4,3"
              opacity={origP * (1 - shrinkT * 0.85)}
              strokeLinecap="round" />
            <HaloText x={fullTx + 8} y={fullTy - 6}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="start"
              opacity={origP * (1 - shrinkT * 0.85)}>
              v = (3, 4)
            </HaloText>
          </>
        )}

        {/* Animated arrow */}
        {origP > 0 && (
          <>
            <line x1={sox} y1={soy} x2={stx} y2={sty}
              stroke={colors.accent} strokeWidth={3}
              strokeLinecap="round" opacity={origP} />
            {origP >= 0.85 && (
              <polygon points={arrowHeadPoints(sox, soy, stx, sty, 10)}
                fill={colors.accent} opacity={origP} />
            )}
            <circle cx={stx} cy={sty} r={4}
              fill={colors.accent} stroke={colors.bgSubtle} strokeWidth={1.5}
              opacity={origP} />
          </>
        )}

        {/* Magnitude label */}
        {magLblP > 0 && (() => {
          const angle = Math.atan2(sty - soy, stx - sox);
          const midX = (sox + stx) / 2;
          const midY = (soy + sty) / 2;
          const perpX = -Math.sin(angle) * 16;
          const perpY =  Math.cos(angle) * 16;
          return (
            <HaloText x={midX + perpX} y={midY + perpY}
              fill={colors.accent} bg={colors.bgSubtle}
              fontSize={fsz.large} textAnchor="middle" dominantBaseline="middle"
              opacity={magLblP}>
              ‖v‖ = {curMag}
            </HaloText>
          );
        })()}

        {/* Unit vector label (final state) */}
        {unitLblP > 0 && (
          <>
            <HaloText x={stx + 8} y={sty - 6}
              fill={colors.accent} bg={colors.bgSubtle}
              fontSize={fsz.medium} textAnchor="start" opacity={unitLblP}>
              û = (0.6, 0.8)
            </HaloText>
            <HaloText x={stx + 8} y={sty + 10}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="start" opacity={unitLblP}>
              ‖û‖ = 1.00
            </HaloText>
          </>
        )}
      </g>
    </svg>
  );
}
