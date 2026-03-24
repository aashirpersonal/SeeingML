// Two side-by-side panels showing the same point P in two different bases.
// Left: standard basis e₁=(1,0), e₂=(0,1) — coordinates (3,2).
// Right: oblique basis e₁=(1,1), e₂=(1,−1) — same point, coordinates (2.5, 0.5).
// Sequential fade-in animation using createFigureStore.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// Point P in standard coords
const PX = 3; const PY = 2;

// Left panel: standard basis
const L_E1 = [1, 0]; const L_E2 = [0, 1];
const L_C1 = 3; const L_C2 = 2;

// Right panel: oblique basis e1=(1,1)/√2, e2=(1,-1)/√2, unnormalised for display
const R_E1 = [1, 1]; const R_E2 = [1, -1];
// 2.5*(1,1) + 0.5*(1,-1) = (2.5+0.5, 2.5-0.5) = (3,2) ✓
const R_C1 = 2.5; const R_C2 = 0.5;

const AMBER = '#f5a623';
const POINT_COLOR = '#e05c5c';

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

function Panel({
  ox, oy, xScale, yScale,
  e1, e2, c1, c2, px, py,
  accentColor, e2Color, bgColor,
  showGrid, showPoint, showDecomp, showLabel,
  fsz, panelLabel,
  coordLabel,
}: {
  ox: number; oy: number;
  xScale: d3.ScaleLinear<number, number>;
  yScale: d3.ScaleLinear<number, number>;
  e1: number[]; e2: number[]; c1: number; c2: number;
  px: number; py: number;
  accentColor: string; e2Color: string; bgColor: string;
  showGrid: number; showPoint: number; showDecomp: number; showLabel: number;
  fsz: { small: number; medium: number };
  panelLabel: string; coordLabel: string;
}) {
  const e1tx = xScale(e1[0]); const e1ty = yScale(e1[1]);
  const e2tx = xScale(e2[0]); const e2ty = yScale(e2[1]);
  const ptx  = xScale(px);    const pty  = yScale(py);

  // Grid lines: lines through n*e1 parallel to e2, and through n*e2 parallel to e1
  const gridLines: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
  const extent = 5;
  for (let i = -4; i <= 4; i++) {
    gridLines.push({
      x1: xScale(i * e1[0] - extent * e2[0]), y1: yScale(i * e1[1] - extent * e2[1]),
      x2: xScale(i * e1[0] + extent * e2[0]), y2: yScale(i * e1[1] + extent * e2[1]),
    });
    gridLines.push({
      x1: xScale(i * e2[0] - extent * e1[0]), y1: yScale(i * e2[1] - extent * e1[1]),
      x2: xScale(i * e2[0] + extent * e1[0]), y2: yScale(i * e2[1] + extent * e1[1]),
    });
  }

  // Decomposition lines: from origin to c1*e1, then to point P
  const mid1x = xScale(c1 * e1[0]); const mid1y = yScale(c1 * e1[1]);

  return (
    <>
      {/* Grid */}
      {showGrid > 0 && gridLines.map((l, i) => (
        <line key={`g${i}`} x1={l.x1} y1={l.y1} x2={l.x2} y2={l.y2}
          stroke="#888" strokeWidth={0.7} opacity={showGrid * 0.35} />
      ))}

      {/* Decomposition arrows */}
      {showDecomp > 0 && (
        <>
          <line x1={ox} y1={oy} x2={mid1x} y2={mid1y}
            stroke={accentColor} strokeWidth={1.5} strokeDasharray="5,3"
            opacity={showDecomp * 0.7} />
          <line x1={mid1x} y1={mid1y} x2={ptx} y2={pty}
            stroke={e2Color} strokeWidth={1.5} strokeDasharray="5,3"
            opacity={showDecomp * 0.7} />
        </>
      )}

      {/* Basis arrows */}
      {showGrid > 0 && (
        <>
          <line x1={ox} y1={oy} x2={e1tx} y2={e1ty}
            stroke={accentColor} strokeWidth={2.5} strokeLinecap="round" opacity={showGrid} />
          <polygon points={arrowHead(ox, oy, e1tx, e1ty, 9)} fill={accentColor} opacity={showGrid} />
          <HaloText x={e1tx + 7} y={e1ty - 4} fill={accentColor} bg={bgColor}
            fontSize={fsz.small} textAnchor="start" opacity={showGrid}>e₁</HaloText>

          <line x1={ox} y1={oy} x2={e2tx} y2={e2ty}
            stroke={e2Color} strokeWidth={2.5} strokeLinecap="round" opacity={showGrid} />
          <polygon points={arrowHead(ox, oy, e2tx, e2ty, 9)} fill={e2Color} opacity={showGrid} />
          <HaloText x={e2tx + 7} y={e2ty - 4} fill={e2Color} bg={bgColor}
            fontSize={fsz.small} textAnchor="start" opacity={showGrid}>e₂</HaloText>
        </>
      )}

      {/* Point P */}
      {showPoint > 0 && (
        <>
          <circle cx={ptx} cy={pty} r={5} fill={POINT_COLOR} opacity={showPoint} />
          <HaloText x={ptx + 9} y={pty - 6} fill={POINT_COLOR} bg={bgColor}
            fontSize={fsz.small} textAnchor="start" opacity={showPoint}>P</HaloText>
        </>
      )}

      {/* Coordinate label */}
      {showLabel > 0 && (
        <HaloText x={ptx + 9} y={pty + 14} fill={POINT_COLOR} bg={bgColor}
          fontSize={fsz.small} textAnchor="start" opacity={showLabel}>
          {coordLabel}
        </HaloText>
      )}

      {/* Panel label */}
      <HaloText x={ox} y={-8} fill="#888" bg={bgColor}
        fontSize={fsz.small} textAnchor="middle" opacity={0.8}>
        {panelLabel}
      </HaloText>
    </>
  );
}

export default function BasisChangeCoordinatesFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const leftGridP  = ease.outCubic(localProgress(0.00, 0.18, progress));
  const leftPointP = ease.outCubic(localProgress(0.18, 0.28, progress));
  const leftDecompP= ease.outCubic(localProgress(0.28, 0.40, progress));
  const leftLabelP = ease.outCubic(localProgress(0.38, 0.46, progress));
  const rightGridP = ease.outCubic(localProgress(0.46, 0.62, progress));
  const rightPointP= ease.outCubic(localProgress(0.62, 0.72, progress));
  const rightDecompP=ease.outCubic(localProgress(0.72, 0.84, progress));
  const rightLabelP= ease.outCubic(localProgress(0.82, 0.92, progress));

  const pad = {
    top:    Math.max(22, height * 0.08),
    right:  Math.max(16, width * 0.04),
    bottom: Math.max(28, height * 0.09),
    left:   Math.max(16, width * 0.04),
  };
  const gap = Math.max(8, width * 0.02);
  const totalW = width - pad.left - pad.right - gap;
  const panelW = totalW / 2;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.014),
    medium: Math.max(10, width * 0.017),
  };

  // Shared scale for both panels (data range -1 to 4)
  const dataMin = -0.8; const dataMax = 4.2;
  const xScaleL = d3.scaleLinear([dataMin, dataMax], [0, panelW]);
  const yScaleL = d3.scaleLinear([dataMin, dataMax], [plotH, 0]);
  const oxL = xScaleL(0); const oyL = yScaleL(0);

  // Right panel uses same scale range but shifted to oblique basis display
  const xScaleR = d3.scaleLinear([dataMin, dataMax], [0, panelW]);
  const yScaleR = d3.scaleLinear([dataMin, dataMax], [plotH, 0]);
  const oxR = xScaleR(0); const oyR = yScaleR(0);

  const leftOffsetX = pad.left;
  const rightOffsetX = pad.left + panelW + gap;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Divider */}
      <line
        x1={pad.left + panelW + gap / 2} y1={pad.top - 10}
        x2={pad.left + panelW + gap / 2} y2={height - pad.bottom + 8}
        stroke={colors.border} strokeWidth={1} opacity={0.5}
      />

      {/* Left panel: standard basis */}
      <g transform={`translate(${leftOffsetX},${pad.top})`}>
        {/* Axes */}
        <line x1={0} y1={oyL} x2={panelW} y2={oyL} stroke={colors.border} strokeWidth={1.2} />
        <line x1={oxL} y1={0} x2={oxL} y2={plotH} stroke={colors.border} strokeWidth={1.2} />
        <circle cx={oxL} cy={oyL} r={2.5} fill={colors.textSubtle} />

        <Panel
          ox={oxL} oy={oyL} xScale={xScaleL} yScale={yScaleL}
          e1={L_E1} e2={L_E2} c1={L_C1} c2={L_C2} px={PX} py={PY}
          accentColor={colors.accent} e2Color={AMBER} bgColor={colors.bgSubtle}
          showGrid={leftGridP} showPoint={leftPointP}
          showDecomp={leftDecompP} showLabel={leftLabelP}
          fsz={fsz}
          panelLabel="Standard basis"
          coordLabel="(3, 2)"
        />
      </g>

      {/* Right panel: oblique basis */}
      <g transform={`translate(${rightOffsetX},${pad.top})`}>
        {/* Axes */}
        <line x1={0} y1={oyR} x2={panelW} y2={oyR} stroke={colors.border} strokeWidth={1.2} />
        <line x1={oxR} y1={0} x2={oxR} y2={plotH} stroke={colors.border} strokeWidth={1.2} />
        <circle cx={oxR} cy={oyR} r={2.5} fill={colors.textSubtle} />

        <Panel
          ox={oxR} oy={oyR} xScale={xScaleR} yScale={yScaleR}
          e1={R_E1} e2={R_E2} c1={R_C1} c2={R_C2} px={PX} py={PY}
          accentColor={colors.accent} e2Color={AMBER} bgColor={colors.bgSubtle}
          showGrid={rightGridP} showPoint={rightPointP}
          showDecomp={rightDecompP} showLabel={rightLabelP}
          fsz={fsz}
          panelLabel="Oblique basis e₁=(1,1), e₂=(1,−1)"
          coordLabel="(2.5, 0.5)"
        />
      </g>
    </svg>
  );
}
