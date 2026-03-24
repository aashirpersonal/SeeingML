// v1=(2,1), v2=(−1,1) fixed. w = c₁v₁ + c₂v₂ animates through four (c₁,c₂) waypoints.
// Waypoints: (1,0)→(3,2)→(−1,4)→(0,0). Trail dots mark visited positions.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const V1X = 2; const V1Y = 1;
const V2X = -1; const V2Y = 1;

// Waypoints as (c1, c2) pairs and their resulting w vectors
const WPS = [
  { c1: 1,  c2: 0, wx:  2, wy:  1 },
  { c1: 3,  c2: 2, wx:  4, wy:  5 },
  { c1: -1, c2: 4, wx: -6, wy:  3 },
  { c1: 0,  c2: 0, wx:  0, wy:  0 },
];

const RESULT_BLUE = '#4a9eff';
const AMBER = '#f5a623';

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

export default function LinearCombinationDialsFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const v1P    = ease.outCubic(localProgress(0.00, 0.12, progress));
  const v2P    = ease.outCubic(localProgress(0.12, 0.24, progress));
  const w1P    = ease.outCubic(localProgress(0.24, 0.34, progress));
  const w12P   = ease.inOutCubic(localProgress(0.34, 0.52, progress));
  const w23P   = ease.inOutCubic(localProgress(0.52, 0.68, progress));
  const w34P   = ease.inOutCubic(localProgress(0.68, 0.84, progress));
  const annotP = ease.outCubic(localProgress(0.84, 1.00, progress));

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
  };

  const xScale = d3.scaleLinear([-7, 6], [0, plotW]);
  const yScale = d3.scaleLinear([-2, 7], [plotH, 0]);
  const ox = xScale(0); const oy = yScale(0);

  // Fixed vector endpoints
  const v1tx = xScale(V1X); const v1ty = yScale(V1Y);
  const v2tx = xScale(V2X); const v2ty = yScale(V2Y);

  // Current w position interpolated through waypoints
  let curWx: number; let curWy: number;
  let curC1: number; let curC2: number;
  if (w34P > 0) {
    curWx = WPS[2].wx + (WPS[3].wx - WPS[2].wx) * w34P;
    curWy = WPS[2].wy + (WPS[3].wy - WPS[2].wy) * w34P;
    curC1 = WPS[2].c1 + (WPS[3].c1 - WPS[2].c1) * w34P;
    curC2 = WPS[2].c2 + (WPS[3].c2 - WPS[2].c2) * w34P;
  } else if (w23P > 0) {
    curWx = WPS[1].wx + (WPS[2].wx - WPS[1].wx) * w23P;
    curWy = WPS[1].wy + (WPS[2].wy - WPS[1].wy) * w23P;
    curC1 = WPS[1].c1 + (WPS[2].c1 - WPS[1].c1) * w23P;
    curC2 = WPS[1].c2 + (WPS[2].c2 - WPS[1].c2) * w23P;
  } else if (w12P > 0) {
    curWx = WPS[0].wx + (WPS[1].wx - WPS[0].wx) * w12P;
    curWy = WPS[0].wy + (WPS[1].wy - WPS[0].wy) * w12P;
    curC1 = WPS[0].c1 + (WPS[1].c1 - WPS[0].c1) * w12P;
    curC2 = WPS[0].c2 + (WPS[1].c2 - WPS[0].c2) * w12P;
  } else {
    curWx = WPS[0].wx; curWy = WPS[0].wy;
    curC1 = WPS[0].c1; curC2 = WPS[0].c2;
  }

  const wtx = xScale(curWx); const wty = yScale(curWy);
  const wDrawP = Math.max(w1P, w12P > 0 ? 1 : 0, w23P > 0 ? 1 : 0, w34P > 0 ? 1 : 0);

  // Trail dots (waypoints that have been passed)
  const trailDots: Array<{ wx: number; wy: number }> = [];
  if (w12P >= 1 || w23P > 0 || w34P > 0) trailDots.push(WPS[0]);
  if (w23P >= 1 || w34P > 0) trailDots.push(WPS[1]);
  if (w34P >= 1) trailDots.push(WPS[2]);

  const xTicks = [-6, -4, -2, 0, 2, 4];
  const yTicks = [-1, 0, 1, 2, 3, 4, 5, 6];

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
            <HaloText x={xScale(tick)} y={oy + 13} fill={colors.textSubtle} bg={colors.bgSubtle}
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

        {/* Trail dots */}
        {trailDots.map((d, i) => (
          <circle key={i} cx={xScale(d.wx)} cy={yScale(d.wy)} r={5}
            fill={RESULT_BLUE} opacity={0.35} />
        ))}

        {/* v2 arrow */}
        {v2P > 0 && (
          <>
            <line x1={ox} y1={oy}
              x2={ox + (v2tx - ox) * v2P} y2={oy + (v2ty - oy) * v2P}
              stroke={AMBER} strokeWidth={2.5} strokeLinecap="round" />
            {v2P >= 0.9 && (
              <>
                <polygon points={arrowHead(ox, oy, v2tx, v2ty, 10)} fill={AMBER} />
                <HaloText x={v2tx - 10} y={v2ty - 6} fill={AMBER} bg={colors.bgSubtle}
                  fontSize={fsz.medium} textAnchor="end">v₂ = (−1, 1)</HaloText>
              </>
            )}
          </>
        )}

        {/* v1 arrow */}
        {v1P > 0 && (
          <>
            <line x1={ox} y1={oy}
              x2={ox + (v1tx - ox) * v1P} y2={oy + (v1ty - oy) * v1P}
              stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
            {v1P >= 0.9 && (
              <>
                <polygon points={arrowHead(ox, oy, v1tx, v1ty, 10)} fill={colors.accent} />
                <HaloText x={v1tx + 8} y={v1ty - 6} fill={colors.accent} bg={colors.bgSubtle}
                  fontSize={fsz.medium} textAnchor="start">v₁ = (2, 1)</HaloText>
              </>
            )}
          </>
        )}

        {/* w result arrow */}
        {wDrawP > 0 && (
          <>
            <line x1={ox} y1={oy}
              x2={ox + (wtx - ox) * wDrawP} y2={oy + (wty - oy) * wDrawP}
              stroke={RESULT_BLUE} strokeWidth={3} strokeLinecap="round" />
            {wDrawP >= 0.85 && (
              <polygon points={arrowHead(ox, oy, wtx, wty, 11)} fill={RESULT_BLUE} />
            )}
          </>
        )}

        {/* Annotation readout */}
        {annotP > 0 && wDrawP >= 1 && (
          <HaloText x={wtx + 10} y={wty - 8} fill={RESULT_BLUE} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="start" opacity={annotP}>
            {`w = (${curWx.toFixed(1)}, ${curWy.toFixed(1)})`}
          </HaloText>
        )}
      </g>

      {/* c₁, c₂ readout panel */}
      {w1P > 0 && (
        <>
          <rect x={pad.left + 4} y={pad.top + 4}
            width={Math.max(120, width * 0.22)} height={Math.max(48, height * 0.12)}
            rx={4} fill={colors.bgSubtle} stroke={colors.border} strokeWidth={1} opacity={0.9} />
          <HaloText
            x={pad.left + 4 + Math.max(120, width * 0.22) / 2}
            y={pad.top + 4 + Math.max(48, height * 0.12) * 0.38}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="middle">
            {`c₁ = ${curC1.toFixed(1)}`}
          </HaloText>
          <HaloText
            x={pad.left + 4 + Math.max(120, width * 0.22) / 2}
            y={pad.top + 4 + Math.max(48, height * 0.12) * 0.72}
            fill={AMBER} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="middle">
            {`c₂ = ${curC2.toFixed(1)}`}
          </HaloText>
        </>
      )}
    </svg>
  );
}
