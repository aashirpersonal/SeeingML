// Looping animation: Vector A fixed pointing right (3, 0). Vector B rotates from
// acute (24°) → perpendicular (90°) → obtuse (156°). Live dot product readout.
// Cycle: 1.5s acute phase → 1s perp phase → 1.5s obtuse hold → 2s pause before loop.

import { useState, useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { HaloText } from './figureUtils';
import type { FigureComponentProps } from './types';

const MAG_A = 3;
const MAG_B = 3;
const CYCLE_MS = 6000;

const NEG_RED = '#e05c5c';

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

export default function DotProductSignFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const startTimeRef = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      startTimeRef.current = null;
      setElapsedMs(0);
      return;
    }

    function tick() {
      const now = performance.now();
      if (startTimeRef.current === null) startTimeRef.current = now;
      const elapsed = (now - startTimeRef.current) % CYCLE_MS;
      setElapsedMs(elapsed);
      rafRef.current = requestAnimationFrame(tick);
    }

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [animate]);

  // Compute current B angle from elapsed
  const t = elapsedMs % CYCLE_MS;
  let bAngleDeg: number;
  let phaseLabel: string;
  if (t < 1500) {
    bAngleDeg = 24 + (90 - 24) * (t / 1500);
    phaseLabel = 'Acute angle → positive';
  } else if (t < 2500) {
    bAngleDeg = 90 + (156 - 90) * ((t - 1500) / 1000);
    phaseLabel = t < 1800 ? '90° → zero' : 'Obtuse angle → negative';
  } else {
    bAngleDeg = 156;
    phaseLabel = 'Obtuse angle → negative';
  }

  const bAngleRad = bAngleDeg * Math.PI / 180;
  const bx = MAG_B * Math.cos(bAngleRad);
  const by = MAG_B * Math.sin(bAngleRad);
  const dotProduct = MAG_A * MAG_B * Math.cos(bAngleRad);
  const thetaDeg = bAngleDeg;

  // Dot product colour
  const dpColor = dotProduct > 0.05
    ? colors.accent
    : dotProduct < -0.05
      ? NEG_RED
      : colors.textMuted;

  const pad = {
    top:    Math.max(20, height * 0.06),
    right:  Math.max(24, width * 0.05),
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

  const xScale = d3.scaleLinear([-4, 4], [0, plotW]);
  const yScale = d3.scaleLinear([-3, 3], [plotH, 0]);

  const ox = xScale(0); const oy = yScale(0);
  const atx = xScale(MAG_A); const aty = yScale(0); // A = (3, 0)
  const btx = xScale(bx);    const bty = yScale(by);

  // Angle arc near origin
  const arcR = Math.min(plotW, plotH) * 0.12;
  const arcAngleA = 0; // A points right → angle 0 in screen coords
  const arcAngleB_screen = -bAngleRad; // screen y flipped
  const arcX1 = ox + arcR * Math.cos(arcAngleA);
  const arcY1 = oy + arcR * Math.sin(arcAngleA);
  const arcX2 = ox + arcR * Math.cos(arcAngleB_screen);
  const arcY2 = oy + arcR * Math.sin(arcAngleB_screen);
  const sweepFlag = arcAngleB_screen < arcAngleA ? 1 : 0;

  // Readout panel — top right
  const panelW  = Math.max(110, width * 0.22);
  const panelH  = Math.max(52, height * 0.13);
  const panelX  = plotW - panelW + pad.left;
  const panelY  = pad.top + 4;

  const xTicks = [-3, -2, -1, 0, 1, 2, 3];
  const yTicks = [-2, -1, 0, 1, 2];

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

        {/* Angle arc */}
        <path
          d={`M ${arcX1} ${arcY1} A ${arcR} ${arcR} 0 0 ${sweepFlag} ${arcX2} ${arcY2}`}
          fill="none" stroke={colors.border} strokeWidth={1.5} opacity={0.7}
        />

        {/* Vector A — fixed */}
        <line x1={ox} y1={oy} x2={atx} y2={aty}
          stroke={colors.textMuted} strokeWidth={2.5} strokeLinecap="round" />
        <polygon points={arrowHead(ox, oy, atx, aty, 10)} fill={colors.textMuted} />
        <HaloText x={atx + 8} y={aty - 6} fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="start">
          A
        </HaloText>

        {/* Vector B — rotating */}
        <line x1={ox} y1={oy} x2={btx} y2={bty}
          stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
        <polygon points={arrowHead(ox, oy, btx, bty, 10)} fill={colors.accent} />
        <HaloText x={btx + 8} y={bty - 6} fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="start">
          B
        </HaloText>

        {/* Phase label */}
        <HaloText x={plotW / 2} y={plotH + pad.bottom - 6}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="middle">
          {phaseLabel}
        </HaloText>

      </g>

      {/* Readout panel — positioned in SVG absolute coords */}
      <rect x={panelX} y={panelY} width={panelW} height={panelH}
        rx={4} fill={colors.bgSubtle}
        stroke={colors.border} strokeWidth={1} opacity={0.9} />
      <HaloText x={panelX + panelW / 2} y={panelY + 15}
        fill={dpColor} bg={colors.bgSubtle}
        fontSize={fsz.large} textAnchor="middle">
        a · b = {dotProduct.toFixed(2)}
      </HaloText>
      <HaloText x={panelX + panelW / 2} y={panelY + panelH - 10}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={fsz.small} textAnchor="middle">
        θ = {Math.round(thetaDeg)}°
      </HaloText>
    </svg>
  );
}
