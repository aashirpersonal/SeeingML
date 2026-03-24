// A = direction (0.8, 0.6), grows from |A|=1 to |A|=5. B = (0.75, 1.0), fixed.
// Dot product: 1.2 → 6.0. Cosine similarity: 0.96 throughout.
// One-shot scroll-triggered animation using createFigureStore.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// A direction and B fixed
const A_DIR_X = 0.8; const A_DIR_Y = 0.6;
const BX = 0.75;     const BY = 1.0;
const A_MAG_INIT = 1;
const A_MAG_FINAL = 5;
const COS_SIM = 0.96; // constant throughout

const DOT_INIT = 1.2;
const DOT_FINAL = 6.0;

const BLUE = '#4a9eff';

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

export default function CosineScaleInvarianceFigure({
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

  const drawP   = ease.outCubic(localProgress(0.00, 0.28, progress));
  const lblP    = ease.outCubic(localProgress(0.28, 0.42, progress));
  const growT   = ease.inOutCubic(localProgress(0.42, 0.88, progress)); // A grows
  const annotP  = ease.outCubic(localProgress(0.88, 1.00, progress));

  // Current A magnitude
  const curMag = A_MAG_INIT + (A_MAG_FINAL - A_MAG_INIT) * growT;
  const curDot = DOT_INIT + (DOT_FINAL - DOT_INIT) * growT;

  const pad = {
    top:    Math.max(20, height * 0.06),
    right:  Math.max(28, width * 0.06),
    bottom: Math.max(28, height * 0.09),
    left:   Math.max(36, width * 0.08),
  };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.015),
    medium: Math.max(10, width * 0.018),
    large:  Math.max(12, width * 0.022),
  };

  const xScale = d3.scaleLinear([-0.8, 6.0], [0, plotW]);
  const yScale = d3.scaleLinear([-0.8, 4.5], [plotH, 0]);

  const ox = xScale(0); const oy = yScale(0);

  // Current A endpoint
  const curAx = A_DIR_X * curMag;
  const curAy = A_DIR_Y * curMag;
  const atx = xScale(curAx); const aty = yScale(curAy);

  // B fixed
  const btx = xScale(BX); const bty = yScale(BY);

  // Initial A draw animation tip
  const initAtx = ox + (xScale(A_DIR_X) - ox) * drawP;
  const initAty = oy + (yScale(A_DIR_Y) - oy) * drawP;

  // Angle arc near origin
  const arcR = Math.min(plotW, plotH) * 0.10;
  const arcAngleA = -Math.atan2(A_DIR_Y, A_DIR_X); // screen y flipped
  const arcAngleB = -Math.atan2(BY, BX);
  const arcX1 = ox + arcR * Math.cos(arcAngleA);
  const arcY1 = oy + arcR * Math.sin(arcAngleA);
  const arcX2 = ox + arcR * Math.cos(arcAngleB);
  const arcY2 = oy + arcR * Math.sin(arcAngleB);
  const sweepFlag = arcAngleB < arcAngleA ? 1 : 0;

  // Readout panel — top right
  const panelW = Math.max(130, width * 0.26);
  const panelH = Math.max(58, height * 0.15);
  const panelX = width - panelW - 8;
  const panelY = pad.top + 4;

  const xTicks = [0, 1, 2, 3, 4, 5];
  const yTicks = [0, 1, 2, 3, 4];

  const showGrowth = growT > 0 || drawP >= 1;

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

        {/* Angle arc */}
        {drawP > 0 && (
          <path
            d={`M ${arcX1} ${arcY1} A ${arcR} ${arcR} 0 0 ${sweepFlag} ${arcX2} ${arcY2}`}
            fill="none" stroke={colors.border} strokeWidth={1.5} opacity={drawP * 0.8}
          />
        )}

        {/* B — fixed */}
        {drawP > 0 && (
          <>
            <line x1={ox} y1={oy} x2={ox + (btx - ox) * drawP} y2={oy + (bty - oy) * drawP}
              stroke={colors.textMuted} strokeWidth={2.5} strokeLinecap="round" opacity={drawP} />
            {drawP >= 0.9 && (
              <>
                <polygon points={arrowHead(ox, oy, btx, bty, 10)} fill={colors.textMuted} opacity={drawP} />
                <HaloText x={btx + 8} y={bty - 6} fill={colors.textMuted} bg={colors.bgSubtle}
                  fontSize={fsz.medium} textAnchor="start" opacity={drawP}>
                  B
                </HaloText>
              </>
            )}
          </>
        )}

        {/* A — draws initially at |A|=1, then grows */}
        {drawP > 0 && !showGrowth && (
          <>
            <line x1={ox} y1={oy} x2={initAtx} y2={initAty}
              stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
            {drawP >= 0.9 && (
              <polygon points={arrowHead(ox, oy, xScale(A_DIR_X), yScale(A_DIR_Y), 10)} fill={colors.accent} />
            )}
          </>
        )}
        {showGrowth && (
          <>
            <line x1={ox} y1={oy} x2={atx} y2={aty}
              stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
            <polygon points={arrowHead(ox, oy, atx, aty, 10)} fill={colors.accent} />
            <HaloText x={atx + 8} y={aty - 6} fill={colors.accent} bg={colors.bgSubtle}
              fontSize={fsz.medium} textAnchor="start">
              A
            </HaloText>
          </>
        )}

        {/* Post-growth annotation */}
        {annotP > 0 && (
          <>
            <HaloText x={xScale(3)} y={oy - 14} fill={colors.accent} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle" opacity={annotP}>
              Dot product: changed ×5
            </HaloText>
            <HaloText x={xScale(0.5)} y={yScale(2.5)} fill={BLUE} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="start" opacity={annotP}>
              Cosine similarity: unchanged
            </HaloText>
          </>
        )}
      </g>

      {/* Readout panel */}
      {lblP > 0 && (
        <>
          <rect x={panelX} y={panelY} width={panelW} height={panelH}
            rx={4} fill={colors.bgSubtle}
            stroke={colors.border} strokeWidth={1} opacity={lblP * 0.9} />
          <HaloText x={panelX + panelW / 2} y={panelY + 16}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.large} textAnchor="middle" opacity={lblP}>
            a · b = {curDot.toFixed(2)}
          </HaloText>
          <HaloText x={panelX + panelW / 2} y={panelY + panelH - 10}
            fill={BLUE} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="middle" opacity={lblP}>
            cos sim = {COS_SIM.toFixed(2)}
          </HaloText>
        </>
      )}
    </svg>
  );
}
