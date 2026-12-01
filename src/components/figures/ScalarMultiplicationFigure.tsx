// v = (2, 1) shown at four scales: v (base), 2v (long), 0.5v (short), −v (reversed).
// Sequential reveal: v → 2v → 0.5v → −v.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const VX = 2; const VY = 1;

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

export default function ScalarMultiplicationFigure({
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

  const v1P    = ease.outCubic(localProgress(0.00, 0.22, progress));
  const v1LblP = ease.outCubic(localProgress(0.20, 0.28, progress));
  const v2P    = ease.outCubic(localProgress(0.30, 0.50, progress));
  const v2LblP = ease.outCubic(localProgress(0.48, 0.56, progress));
  const v05P   = ease.outCubic(localProgress(0.58, 0.74, progress));
  const v05LblP= ease.outCubic(localProgress(0.72, 0.80, progress));
  const vnP    = ease.outCubic(localProgress(0.82, 0.96, progress));
  const vnLblP = ease.outCubic(localProgress(0.94, 1.00, progress));

  const pad = {
    top:    Math.max(20, height * 0.06),
    right:  Math.max(40, width * 0.09),
    bottom: Math.max(32, height * 0.10),
    left:   Math.max(36, width * 0.08),
  };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.015),
    medium: Math.max(10, width * 0.018),
  };

  const xScale = d3.scaleLinear([-3.2, 5.2], [0, plotW]);
  const yScale = d3.scaleLinear([-1.8, 2.8], [plotH, 0]);

  const ox = xScale(0); const oy = yScale(0);

  // Four arrow endpoints
  const tip1x = xScale(VX);    const tip1y = yScale(VY);    // 1× v
  const tip2x = xScale(2*VX);  const tip2y = yScale(2*VY);  // 2× v
  const tip05x= xScale(0.5*VX);const tip05y= yScale(0.5*VY);// 0.5× v
  const tipNx = xScale(-VX);   const tipNy = yScale(-VY);   // −1× v

  // Animated tips
  const cur1x  = ox + (tip1x  - ox) * v1P;
  const cur1y  = oy + (tip1y  - oy) * v1P;
  const cur2x  = ox + (tip2x  - ox) * v2P;
  const cur2y  = oy + (tip2y  - oy) * v2P;
  const cur05x = ox + (tip05x - ox) * v05P;
  const cur05y = oy + (tip05y - oy) * v05P;
  const curNx  = ox + (tipNx  - ox) * vnP;
  const curNy  = oy + (tipNy  - oy) * vnP;

  const xTicks = [-2, -1, 0, 1, 2, 3, 4];
  const yTicks = [-1, 0, 1, 2];

  function Arrow(props: {
    x1: number; y1: number; x2: number; y2: number;
    tx: number; ty: number; // final tip for arrowhead
    color: string; sw: number; op: number; phase: number; dashed?: boolean
  }) {
    if (props.phase <= 0) return null;
    return (
      <>
        <line x1={props.x1} y1={props.y1} x2={props.x2} y2={props.y2}
          stroke={props.color} strokeWidth={props.sw} strokeLinecap="round"
          opacity={props.op}
          strokeDasharray={props.dashed ? '7,4' : undefined} />
        {props.phase >= 0.85 && (
          <polygon points={arrowHead(props.x1, props.y1, props.tx, props.ty, 9)}
            fill={props.color} opacity={props.op} />
        )}
      </>
    );
  }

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

        {/* 2v — longest positive */}
        <Arrow x1={ox} y1={oy} x2={cur2x} y2={cur2y} tx={tip2x} ty={tip2y}
          color={colors.accent} sw={3} op={1} phase={v2P} />
        {v2LblP > 0 && (
          <HaloText x={tip2x + 9} y={tip2y - 4} fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="start" opacity={v2LblP}>
            2v — same direction, double length
          </HaloText>
        )}

        {/* 1v — base */}
        <Arrow x1={ox} y1={oy} x2={cur1x} y2={cur1y} tx={tip1x} ty={tip1y}
          color={colors.accent} sw={2.5} op={1} phase={v1P} />
        {v1LblP > 0 && (
          <HaloText x={tip1x + 9} y={tip1y - 4} fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="start" opacity={v1LblP}>
            v = (2, 1)
          </HaloText>
        )}

        {/* 0.5v — shortest positive */}
        <Arrow x1={ox} y1={oy} x2={cur05x} y2={cur05y} tx={tip05x} ty={tip05y}
          color={colors.accent} sw={2} op={0.6} phase={v05P} />
        {v05LblP > 0 && (
          <HaloText x={tip05x + 9} y={tip05y - 4} fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="start" opacity={v05LblP * 0.8}>
            0.5v — same direction, half length
          </HaloText>
        )}

        {/* −v — reversed */}
        <Arrow x1={ox} y1={oy} x2={curNx} y2={curNy} tx={tipNx} ty={tipNy}
          color={colors.textMuted} sw={2.5} op={1} phase={vnP} dashed />
        {vnLblP > 0 && (
          <HaloText x={tipNx - 9} y={tipNy - 4} fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="end" opacity={vnLblP}>
            −v — direction reversed
          </HaloText>
        )}

        {/* Grouping labels */}
        {vnLblP > 0 && (
          <>
            <HaloText x={(ox + tip2x) / 2} y={pad.top * 0.5}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle" opacity={vnLblP * 0.7}>
              Positive scalars ↑ or ↓ length only
            </HaloText>
            <HaloText x={(ox + tipNx) / 2} y={plotH - 8}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle" opacity={vnLblP * 0.7}>
              Negative scalar flips direction
            </HaloText>
          </>
        )}
      </g>
    </svg>
  );
}
