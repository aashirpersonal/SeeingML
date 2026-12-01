// Four canonical 2×2 matrix transformations in a 2×2 panel grid.
// Each panel: ghost unit square, column arrows (e₁,e₂), transformed parallelogram.
// Panels fade in sequentially.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const AMBER = '#f5a623';

// Unit square corners: (0,0),(1,0),(1,1),(0,1)
// Transformed corners for M × each corner:
const PANELS = [
  {
    title: 'Rotation 90°',
    matLabel: '[[0,−1],[1,0]]',
    e1: [0, 1], e2: [-1, 0],
    // (0,0)→(0,0), (1,0)→(0,1), (1,1)→(−1,1), (0,1)→(−1,0)
    paraCorners: [[0,0],[0,1],[-1,1],[-1,0]],
  },
  {
    title: 'Scale ×2',
    matLabel: '[[2,0],[0,2]]',
    e1: [2, 0], e2: [0, 2],
    // (0,0)→(0,0),(1,0)→(2,0),(1,1)→(2,2),(0,1)→(0,2)
    paraCorners: [[0,0],[2,0],[2,2],[0,2]],
  },
  {
    title: 'Shear',
    matLabel: '[[1,0.8],[0,1]]',
    e1: [1, 0], e2: [0.8, 1],
    // (0,0)→(0,0),(1,0)→(1,0),(1,1)→(1.8,1),(0,1)→(0.8,1)
    paraCorners: [[0,0],[1,0],[1.8,1],[0.8,1]],
  },
  {
    title: 'Reflection',
    matLabel: '[[1,0],[0,−1]]',
    e1: [1, 0], e2: [0, -1],
    // (0,0)→(0,0),(1,0)→(1,0),(1,1)→(1,−1),(0,1)→(0,−1)
    paraCorners: [[0,0],[1,0],[1,-1],[0,-1]],
  },
];

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

interface PanelProps {
  px: number; py: number;    // top-left position of this panel
  panelW: number; panelH: number;
  title: string; matLabel: string;
  e1: number[]; e2: number[];
  paraCorners: number[][];
  ghostP: number; colP: number; paraP: number;
  colors: { accent: string; textMuted: string; textSubtle: string; border: string; bgSubtle: string; text: string };
  fsz: { small: number; medium: number };
}

function Panel({
  px, py, panelW, panelH,
  title, matLabel, e1, e2, paraCorners,
  ghostP, colP, paraP,
  colors, fsz,
}: PanelProps) {
  const padT = Math.max(20, panelH * 0.16);
  const padB = Math.max(18, panelH * 0.15);
  const padL = Math.max(16, panelW * 0.10);
  const padR = Math.max(10, panelW * 0.07);
  const plotW = panelW - padL - padR;
  const plotH = panelH - padT - padB;

  const xScale = d3.scaleLinear([-1.8, 2.8], [0, plotW]);
  const yScale = d3.scaleLinear([-1.8, 2.8], [plotH, 0]);
  const ox = xScale(0); const oy = yScale(0);

  // Ghost corners: (0,0),(1,0),(1,1),(0,1)
  const ghostPts = [
    [xScale(0), yScale(0)],
    [xScale(1), yScale(0)],
    [xScale(1), yScale(1)],
    [xScale(0), yScale(1)],
  ].map(([x, y]) => `${x},${y}`).join(' ');

  const paraPts = paraCorners.map(([cx, cy]) => `${xScale(cx)},${yScale(cy)}`).join(' ');

  const e1tx = xScale(e1[0]); const e1ty = yScale(e1[1]);
  const e2tx = xScale(e2[0]); const e2ty = yScale(e2[1]);
  const e1Mag = Math.hypot(e1tx - ox, e1ty - oy);
  const e2Mag = Math.hypot(e2tx - ox, e2ty - oy);

  return (
    <g transform={`translate(${px},${py})`}>
      {/* Panel border */}
      <rect x={0} y={0} width={panelW} height={panelH}
        fill="none" stroke={colors.border} strokeWidth={1} rx={4} opacity={0.6} />

      {/* Panel title */}
      <HaloText x={panelW / 2} y={padT * 0.52} fill={colors.text} bg={colors.bgSubtle}
        fontSize={fsz.medium} textAnchor="middle">{title}</HaloText>

      <g transform={`translate(${padL},${padT})`}>
        {/* Light grid */}
        {[-1,0,1,2].map((n) => (
          <g key={`g${n}`}>
            <line x1={xScale(n)} y1={0} x2={xScale(n)} y2={plotH}
              stroke={colors.border} strokeWidth={0.5} opacity={0.3} />
            <line x1={0} y1={yScale(n)} x2={plotW} y2={yScale(n)}
              stroke={colors.border} strokeWidth={0.5} opacity={0.3} />
          </g>
        ))}

        {/* Axes */}
        <line x1={0} y1={oy} x2={plotW} y2={oy} stroke={colors.textSubtle} strokeWidth={1} opacity={0.6} />
        <line x1={ox} y1={0} x2={ox} y2={plotH} stroke={colors.textSubtle} strokeWidth={1} opacity={0.6} />
        <circle cx={ox} cy={oy} r={2.5} fill={colors.textSubtle} opacity={0.6} />

        {/* Ghost unit square */}
        {ghostP > 0 && (
          <polygon points={ghostPts}
            fill="none" stroke={colors.border} strokeWidth={1.2} strokeDasharray="4 3"
            opacity={ghostP} />
        )}

        {/* Transformed parallelogram */}
        {paraP > 0 && (
          <polygon points={paraPts}
            fill={colors.accent} fillOpacity={0.12 * paraP}
            stroke={colors.accent} strokeWidth={1.5}
            opacity={paraP} />
        )}

        {/* e₁ column arrow */}
        {colP > 0 && e1Mag > 4 && (
          <>
            <line x1={ox} y1={oy}
              x2={ox + (e1tx - ox) * colP} y2={oy + (e1ty - oy) * colP}
              stroke={colors.accent} strokeWidth={2} strokeLinecap="round" opacity={colP} />
            {colP >= 0.85 && (
              <>
                <polygon points={arrowHead(ox, oy, e1tx, e1ty, 7)} fill={colors.accent} opacity={colP} />
                <HaloText x={e1tx + 5} y={e1ty - 4} fill={colors.accent} bg={colors.bgSubtle}
                  fontSize={fsz.small} textAnchor="start" opacity={colP}>c₁</HaloText>
              </>
            )}
          </>
        )}

        {/* e₂ column arrow */}
        {colP > 0 && e2Mag > 4 && (
          <>
            <line x1={ox} y1={oy}
              x2={ox + (e2tx - ox) * colP} y2={oy + (e2ty - oy) * colP}
              stroke={AMBER} strokeWidth={2} strokeLinecap="round" opacity={colP} />
            {colP >= 0.85 && (
              <>
                <polygon points={arrowHead(ox, oy, e2tx, e2ty, 7)} fill={AMBER} opacity={colP} />
                <HaloText x={e2tx + 5} y={e2ty - 4} fill={AMBER} bg={colors.bgSubtle}
                  fontSize={fsz.small} textAnchor="start" opacity={colP}>c₂</HaloText>
              </>
            )}
          </>
        )}
      </g>

      {/* Matrix label below plot */}
      <HaloText x={panelW / 2} y={panelH - padB * 0.35} fill={colors.textSubtle} bg={colors.bgSubtle}
        fontSize={fsz.small} textAnchor="middle">{matLabel}</HaloText>
    </g>
  );
}

export default function FourTransformsGalleryFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // Each panel starts 0.2 apart; within-panel phases span 0.45
  // Panel i: ghostWindow=[i*0.2, i*0.2+0.12], colWindow=[i*0.2+0.12, i*0.2+0.32], paraWindow=[i*0.2+0.28, i*0.2+0.45]
  const phases = PANELS.map((_, i) => ({
    ghostP: ease.outCubic(localProgress(i * 0.2,        i * 0.2 + 0.12, progress)),
    colP:   ease.outCubic(localProgress(i * 0.2 + 0.12, i * 0.2 + 0.32, progress)),
    paraP:  ease.outCubic(localProgress(i * 0.2 + 0.28, i * 0.2 + 0.45, progress)),
  }));

  const hGap = Math.max(10, width * 0.025);
  const vGap = Math.max(10, height * 0.03);
  const panelW = (width - 3 * hGap) / 2;
  const panelH = (height - 3 * vGap) / 2;

  const fsz = {
    small:  Math.max(8,  width * 0.012),
    medium: Math.max(9,  width * 0.015),
  };

  // Panel positions: [col, row] → [x, y]
  const positions = [
    [hGap,              vGap],               // top-left
    [hGap + panelW + hGap, vGap],            // top-right
    [hGap,              vGap + panelH + vGap], // bottom-left
    [hGap + panelW + hGap, vGap + panelH + vGap], // bottom-right
  ];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      {PANELS.map((panel, i) => (
        <Panel
          key={panel.title}
          px={positions[i][0]} py={positions[i][1]}
          panelW={panelW} panelH={panelH}
          title={panel.title} matLabel={panel.matLabel}
          e1={panel.e1} e2={panel.e2} paraCorners={panel.paraCorners}
          ghostP={phases[i].ghostP} colP={phases[i].colP} paraP={phases[i].paraP}
          colors={colors} fsz={fsz}
        />
      ))}
    </svg>
  );
}
