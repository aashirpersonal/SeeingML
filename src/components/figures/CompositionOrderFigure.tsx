// Two panels: AB vs BA using A = rotation 90° CCW, B = horizontal shear.
// Shows geometrically that AB ≠ BA — the two results occupy different regions of the plane.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const AB_COLOR = '#4a9eff';
const BA_COLOR = '#f5a623';

// A = rotation 90° CCW = [[0,−1],[1,0]], B = horizontal shear = [[1,1],[0,1]]
// AB = [[0,−1],[1,1]] — shear first, then rotate
// BA = [[1,−1],[1,0]] — rotate first, then shear
const UNIT:       [number, number][] = [[0,0],[1,0],[1,1],[0,1]];
const AB_CORNERS: [number, number][] = [[0,0],[0,1],[-1,2],[-1,1]];
const BA_CORNERS: [number, number][] = [[0,0],[1,1],[0,1],[-1,0]];

const XDOM: [number, number] = [-1.5, 1.8];
const YDOM: [number, number] = [-0.5, 2.4];

interface OrderPanelProps {
  px: number; py: number;
  panelW: number; panelH: number;
  corners: [number, number][];
  fillColor: string;
  title: string;
  subtitle: string;
  opacity: number;
  colors: {
    border: string; bgSubtle: string; text: string;
    textMuted: string; textSubtle: string;
  };
  fsz: { small: number; medium: number };
}

function OrderPanel({
  px, py, panelW, panelH,
  corners, fillColor, title, subtitle,
  opacity, colors, fsz,
}: OrderPanelProps) {
  const padT = Math.max(20, panelH * 0.17);
  const padB = Math.max(16, panelH * 0.13);
  const padL = Math.max(16, panelW * 0.10);
  const padR = Math.max(8,  panelW * 0.06);
  const plotW = panelW - padL - padR;
  const plotH = panelH - padT - padB;

  const xS = d3.scaleLinear(XDOM, [0, plotW]);
  const yS = d3.scaleLinear(YDOM, [plotH, 0]);
  const ox = xS(0); const oy = yS(0);

  const unitPts = UNIT.map(([x, y]) => `${xS(x)},${yS(y)}`).join(' ');
  const pts = corners.map(([x, y]) => `${xS(x)},${yS(y)}`).join(' ');

  return (
    <g transform={`translate(${px},${py})`} opacity={opacity}>
      <rect x={0} y={0} width={panelW} height={panelH}
        fill="none" stroke={colors.border} strokeWidth={1} rx={4} opacity={0.6} />
      <HaloText x={panelW / 2} y={padT * 0.48}
        fill={fillColor} bg={colors.bgSubtle}
        fontSize={fsz.medium} textAnchor="middle">{title}</HaloText>
      <HaloText x={panelW / 2} y={padT * 0.82}
        fill={colors.textSubtle} bg={colors.bgSubtle}
        fontSize={fsz.small} textAnchor="middle">{subtitle}</HaloText>

      <g transform={`translate(${padL},${padT})`}>
        {/* Light grid */}
        {[-1, 0, 1].map((n) => (
          <g key={`g${n}`}>
            <line x1={xS(n)} y1={0} x2={xS(n)} y2={plotH}
              stroke={colors.border} strokeWidth={0.5} opacity={0.25} />
            <line x1={0} y1={yS(n)} x2={plotW} y2={yS(n)}
              stroke={colors.border} strokeWidth={0.5} opacity={0.25} />
          </g>
        ))}
        {/* Axes */}
        <line x1={0} y1={oy} x2={plotW} y2={oy}
          stroke={colors.textSubtle} strokeWidth={1} opacity={0.5} />
        <line x1={ox} y1={0} x2={ox} y2={plotH}
          stroke={colors.textSubtle} strokeWidth={1} opacity={0.5} />
        <circle cx={ox} cy={oy} r={2} fill={colors.textSubtle} opacity={0.5} />
        {/* Ghost unit square */}
        <polygon points={unitPts} fill="none"
          stroke={colors.border} strokeWidth={1.2} strokeDasharray="4 3" opacity={0.55} />
        {/* Transformed result */}
        <polygon points={pts}
          fill={fillColor} fillOpacity={0.18}
          stroke={fillColor} strokeWidth={2} />
      </g>
    </g>
  );
}

export default function CompositionOrderFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const abP  = ease.outCubic(localProgress(0.00, 0.45, progress));
  const baP  = ease.outCubic(localProgress(0.40, 0.85, progress));
  const neqP = ease.outCubic(localProgress(0.82, 1.00, progress));

  const hGap   = Math.max(10, width * 0.025);
  const panelW = (width - 3 * hGap) / 2;
  const panelH = height;

  const fsz = {
    small:  Math.max(8,  width * 0.012),
    medium: Math.max(10, width * 0.016),
  };

  const dividerX = hGap + panelW + hGap / 2;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {abP > 0 && (
        <OrderPanel
          px={hGap} py={0}
          panelW={panelW} panelH={panelH}
          corners={AB_CORNERS}
          fillColor={AB_COLOR}
          title="AB"
          subtitle="shear first, then rotate"
          opacity={abP}
          colors={colors} fsz={fsz}
        />
      )}

      {neqP > 0 && (
        <HaloText
          x={dividerX} y={height / 2}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={Math.max(16, width * 0.028)}
          textAnchor="middle" dominantBaseline="middle"
          opacity={neqP}>
          ≠
        </HaloText>
      )}

      {baP > 0 && (
        <OrderPanel
          px={hGap * 2 + panelW} py={0}
          panelW={panelW} panelH={panelH}
          corners={BA_CORNERS}
          fillColor={BA_COLOR}
          title="BA"
          subtitle="rotate first, then shear"
          opacity={baP}
          colors={colors} fsz={fsz}
        />
      )}
    </svg>
  );
}
