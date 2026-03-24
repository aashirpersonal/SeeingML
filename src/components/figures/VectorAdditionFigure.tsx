// Tip-to-tail vector addition: A = (3, 1), B = (1, 2), A+B = (4, 3).
// Animation phases: A draws → pause → B translates to A's tip and draws → resultant draws → annotation fades in.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const AX = 3; const AY = 1;
const BX = 1; const BY = 2;
const SX = AX + BX; const SY = AY + BY; // (4, 3)

const RESULTANT_BLUE = '#4a9eff';

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

export default function VectorAdditionFigure({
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

  // Phases
  const aDrawP    = ease.outCubic(localProgress(0.00, 0.28, progress));
  const aLabelP   = ease.outCubic(localProgress(0.26, 0.34, progress));
  const bTranslP  = ease.outCubic(localProgress(0.34, 0.50, progress)); // B tail moving to A's tip
  const bDrawP    = ease.outCubic(localProgress(0.50, 0.70, progress));
  const bLabelP   = ease.outCubic(localProgress(0.68, 0.76, progress));
  const sumDrawP  = ease.outCubic(localProgress(0.76, 0.92, progress));
  const annotP    = ease.outCubic(localProgress(0.90, 1.00, progress));

  const pad = {
    top:    Math.max(20, height * 0.06),
    right:  Math.max(28, width * 0.06),
    bottom: Math.max(32, height * 0.10),
    left:   Math.max(36, width * 0.08),
  };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.015),
    medium: Math.max(10, width * 0.018),
    large:  Math.max(11, width * 0.021),
  };

  const xScale = d3.scaleLinear([-0.5, 5.2], [0, plotW]);
  const yScale = d3.scaleLinear([-0.5, 4.0], [plotH, 0]);

  const ox = xScale(0); const oy = yScale(0);
  const atx = xScale(AX); const aty = yScale(AY);
  const stx = xScale(SX); const sty = yScale(SY);

  // B drawn from A's tip; tail at (AX, AY), tip at (SX, SY)
  const bTailX = ox + (atx - ox) * bTranslP;
  const bTailY = oy + (aty - oy) * bTranslP;
  const bTipX  = bTailX + (stx - atx) * bDrawP;
  const bTipY  = bTailY + (sty - aty) * bDrawP;

  // Animated tips
  const aCurX = ox + (atx - ox) * aDrawP;
  const aCurY = oy + (aty - oy) * aDrawP;
  const sumCurX = ox + (stx - ox) * sumDrawP;
  const sumCurY = oy + (sty - oy) * sumDrawP;

  const xTicks = [0, 1, 2, 3, 4];
  const yTicks = [0, 1, 2, 3];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      <g transform={`translate(${pad.left},${pad.top})`}>

        {/* Axes */}
        <line x1={0} y1={oy} x2={plotW} y2={oy} stroke={colors.border} strokeWidth={1.5} />
        <line x1={ox} y1={0} x2={ox} y2={plotH} stroke={colors.border} strokeWidth={1.5} />
        {xTicks.map((t) => (
          <g key={`x${t}`}>
            <line x1={xScale(t)} y1={oy - 3} x2={xScale(t)} y2={oy + 3} stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(t)} y={oy + 13} fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={fsz.small} textAnchor="middle">{t}</HaloText>
          </g>
        ))}
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line x1={ox - 3} y1={yScale(t)} x2={ox + 3} y2={yScale(t)} stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={ox - 7} y={yScale(t)} fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={fsz.small} textAnchor="end" dominantBaseline="middle">{t}</HaloText>
          </g>
        ))}
        <circle cx={ox} cy={oy} r={3} fill={colors.textSubtle} />

        {/* Vector A */}
        {aDrawP > 0 && (
          <>
            <line x1={ox} y1={oy} x2={aCurX} y2={aCurY}
              stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
            {aDrawP >= 0.9 && (
              <polygon points={arrowHead(ox, oy, atx, aty, 10)} fill={colors.accent} />
            )}
          </>
        )}
        {aLabelP > 0 && (
          <HaloText x={atx + 8} y={aty - 6} fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.large} textAnchor="start" opacity={aLabelP}>
            A = (3, 1)
          </HaloText>
        )}

        {/* Vector B (translating tail, then drawing) */}
        {bTranslP > 0 && (
          <>
            <line x1={bTailX} y1={bTailY} x2={bTipX} y2={bTipY}
              stroke={colors.textMuted} strokeWidth={2.5} strokeLinecap="round"
              strokeDasharray={bDrawP > 0 ? undefined : '6,4'} />
            {bDrawP >= 0.9 && (
              <polygon points={arrowHead(bTailX, bTailY, stx, sty, 10)} fill={colors.textMuted} />
            )}
            <circle cx={bTailX} cy={bTailY} r={3} fill={colors.textMuted} opacity={0.7} />
          </>
        )}
        {bLabelP > 0 && (
          <HaloText x={stx + 8} y={sty - 6} fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={fsz.large} textAnchor="start" opacity={bLabelP}>
            B = (1, 2)
          </HaloText>
        )}

        {/* Resultant A+B */}
        {sumDrawP > 0 && (
          <>
            <line x1={ox} y1={oy} x2={sumCurX} y2={sumCurY}
              stroke={RESULTANT_BLUE} strokeWidth={3.5} strokeLinecap="round" />
            {sumDrawP >= 0.9 && (
              <polygon points={arrowHead(ox, oy, stx, sty, 11)} fill={RESULTANT_BLUE} />
            )}
          </>
        )}

        {/* Annotation */}
        {annotP > 0 && (
          <>
            <HaloText x={stx - 8} y={sty - 14} fill={RESULTANT_BLUE} bg={colors.bgSubtle}
              fontSize={fsz.large} textAnchor="end" opacity={annotP}>
              A + B = (4, 3)
            </HaloText>
            <HaloText x={plotW / 2} y={plotH + pad.bottom - 6}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle" opacity={annotP}>
              (3+1, 1+2) = (4, 3)
            </HaloText>
          </>
        )}
      </g>
    </svg>
  );
}
