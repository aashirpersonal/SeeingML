// e1=(1,0) fixed. e2 rotates from 90° toward 0° (collapse), holds, then returns.
// Looping animation showing how the span collapses when basis vectors become parallel.

import { useState, useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { HaloText } from './figureUtils';
import type { FigureComponentProps } from './types';

const CYCLE_MS = 4200;
const E1X = 1; const E1Y = 0;
const AMBER = '#f5a623';
const SPAN_BLUE = '#4a9eff';
const COLLAPSE_RED = '#e05c5c';

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

export default function BasisGridCollapseFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const startRef = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      startRef.current = null;
      setElapsedMs(0);
      return;
    }
    function tick() {
      const now = performance.now();
      if (startRef.current === null) startRef.current = now;
      setElapsedMs((now - startRef.current) % CYCLE_MS);
      rafRef.current = requestAnimationFrame(tick);
    }
    rafRef.current = requestAnimationFrame(tick);
    return () => { if (rafRef.current !== null) cancelAnimationFrame(rafRef.current); };
  }, [animate]);

  // e2 angle: uses sine wave so 90°→5°→90° smoothly
  const t = elapsedMs / CYCLE_MS; // 0→1
  const phase = Math.sin(Math.PI * t); // 0→1→0
  const e2AngleDeg = 5 + 85 * (1 - phase);
  const e2AngleRad = e2AngleDeg * Math.PI / 180;
  const e2x = Math.cos(e2AngleRad);
  const e2y = Math.sin(e2AngleRad);

  const isCollapsed = e2AngleDeg < 12;

  const pad = {
    top:    Math.max(20, height * 0.07),
    right:  Math.max(24, width * 0.06),
    bottom: Math.max(28, height * 0.09),
    left:   Math.max(36, width * 0.08),
  };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.015),
    medium: Math.max(10, width * 0.018),
  };

  const xScale = d3.scaleLinear([-3.5, 3.5], [0, plotW]);
  const yScale = d3.scaleLinear([-2.5, 2.5], [plotH, 0]);
  const ox = xScale(0); const oy = yScale(0);

  const mag = 1.5;
  const e1tx = xScale(E1X * mag); const e1ty = yScale(E1Y * mag);
  const e2tx = xScale(e2x * mag); const e2ty = yScale(e2y * mag);

  // Grid lines parallel to e1 and e2
  const gridLines: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
  const gridRange = 4;
  const extent = 5;
  for (let i = -gridRange; i <= gridRange; i++) {
    gridLines.push({
      x1: xScale(i * e2x - extent * E1X), y1: yScale(i * e2y - extent * E1Y),
      x2: xScale(i * e2x + extent * E1X), y2: yScale(i * e2y + extent * E1Y),
    });
    gridLines.push({
      x1: xScale(i * E1X - extent * e2x), y1: yScale(i * E1Y - extent * e2y),
      x2: xScale(i * E1X + extent * e2x), y2: yScale(i * E1Y + extent * e2y),
    });
  }

  // Span shading parallelogram
  const S = 3.2;
  const spanPoints = [
    [xScale( S * E1X + S * e2x), yScale( S * E1Y + S * e2y)],
    [xScale(-S * E1X + S * e2x), yScale(-S * E1Y + S * e2y)],
    [xScale(-S * E1X - S * e2x), yScale(-S * E1Y - S * e2y)],
    [xScale( S * E1X - S * e2x), yScale( S * E1Y - S * e2y)],
  ].map((p) => p.join(',')).join(' ');

  const spanOpacity = Math.max(0, 0.18 * Math.min(1, (e2AngleDeg - 5) / 20));

  const stateLabel = isCollapsed
    ? 'Span collapsed → 1D line only'
    : `Span = full 2D plane  (θ = ${Math.round(e2AngleDeg)}°)`;
  const labelColor = isCollapsed ? COLLAPSE_RED : colors.textMuted;

  const xTicks = [-2, -1, 0, 1, 2];
  const yTicks = [-2, -1, 0, 1, 2];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      <g transform={`translate(${pad.left},${pad.top})`}>

        {/* Span shading */}
        <polygon points={spanPoints} fill={SPAN_BLUE} opacity={spanOpacity} />

        {/* Grid lines */}
        {gridLines.map((l, i) => (
          <line key={i} x1={l.x1} y1={l.y1} x2={l.x2} y2={l.y2}
            stroke={colors.border} strokeWidth={0.8} opacity={0.5} />
        ))}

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

        {/* e1 arrow */}
        <line x1={ox} y1={oy} x2={e1tx} y2={e1ty}
          stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
        <polygon points={arrowHead(ox, oy, e1tx, e1ty, 10)} fill={colors.accent} />
        <HaloText x={e1tx + 8} y={e1ty - 4} fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="start">e₁</HaloText>

        {/* e2 arrow */}
        <line x1={ox} y1={oy} x2={e2tx} y2={e2ty}
          stroke={AMBER} strokeWidth={2.5} strokeLinecap="round" />
        <polygon points={arrowHead(ox, oy, e2tx, e2ty, 10)} fill={AMBER} />
        <HaloText x={e2tx + 8} y={e2ty - 4} fill={AMBER} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="start">e₂</HaloText>

        {/* State label */}
        <HaloText x={plotW / 2} y={plotH + pad.bottom - 6}
          fill={labelColor} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="middle">
          {stateLabel}
        </HaloText>
      </g>
    </svg>
  );
}
