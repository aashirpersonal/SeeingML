// Three-stage horizontal: unit square → (apply B) → intermediate → (apply A) → AB result.
// Uses narrative example: A = vertical scale [[1,0],[0,2]], B = horizontal shear [[1,1],[0,1]].

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const AMBER = '#f5a623';
const BLUE  = '#4a9eff';

// Corners for each stage (natural coordinates)
const UNIT:     [number, number][] = [[0,0],[1,0],[1,1],[0,1]];
const AFTER_B:  [number, number][] = [[0,0],[1,0],[2,1],[1,1]]; // after shear B
const AFTER_AB: [number, number][] = [[0,0],[1,0],[2,2],[1,2]]; // after AB = shear then scale

const XDOM: [number, number] = [-0.25, 2.6];
const YDOM: [number, number] = [-0.25, 2.6];

interface StagePanelProps {
  px: number; py: number;
  panelW: number; panelH: number;
  corners: [number, number][];
  ghost?: [number, number][];
  fillColor: string;
  stageName: string;
  opacity: number;
  ghostOpacity: number;
  colors: { border: string; bgSubtle: string; textMuted: string; textSubtle: string };
  fsz: number;
}

function StagePanel({
  px, py, panelW, panelH,
  corners, ghost, fillColor, stageName,
  opacity, ghostOpacity, colors, fsz,
}: StagePanelProps) {
  const xS = d3.scaleLinear(XDOM, [0, panelW]);
  const yS = d3.scaleLinear(YDOM, [panelH, 0]);
  const ox = xS(0); const oy = yS(0);
  const pts = corners.map(([x, y]) => `${xS(x)},${yS(y)}`).join(' ');
  const ghostPts = ghost?.map(([x, y]) => `${xS(x)},${yS(y)}`).join(' ');

  return (
    <g transform={`translate(${px},${py})`} opacity={opacity}>
      <rect x={0} y={0} width={panelW} height={panelH}
        fill="none" stroke={colors.border} strokeWidth={1} rx={3} opacity={0.5} />
      <line x1={0} y1={oy} x2={panelW} y2={oy}
        stroke={colors.border} strokeWidth={1} opacity={0.4} />
      <line x1={ox} y1={0} x2={ox} y2={panelH}
        stroke={colors.border} strokeWidth={1} opacity={0.4} />
      {ghostPts && ghostOpacity > 0 && (
        <polygon points={ghostPts} fill="none"
          stroke={colors.border} strokeWidth={1.2} strokeDasharray="4 3"
          opacity={ghostOpacity} />
      )}
      <polygon points={pts}
        fill={fillColor} fillOpacity={0.18}
        stroke={fillColor} strokeWidth={2} />
      <HaloText x={panelW / 2} y={panelH + 14}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={fsz} textAnchor="middle">
        {stageName}
      </HaloText>
    </g>
  );
}

export default function CompositionStepsFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const p0 = ease.outCubic(localProgress(0.00, 0.28, progress));
  const p1 = ease.outCubic(localProgress(0.25, 0.55, progress));
  const p2 = ease.outCubic(localProgress(0.52, 0.80, progress));

  const padT  = 12;
  const padB  = 26;
  const padSH = 12;
  const arrW  = Math.max(28, width * 0.07);
  const panelW = (width - 2 * padSH - 2 * arrW) / 3;
  const panelH = height - padT - padB;

  const p1x = padSH;
  const a1x = p1x + panelW;
  const p2x = a1x + arrW;
  const a2x = p2x + panelW;
  const p3x = a2x + arrW;

  const fszSm = Math.max(8, width * 0.012);
  const fszMd = Math.max(8, width * 0.014);

  function StageArrow({ x, matLabel, opacity }: { x: number; matLabel: string; opacity: number }) {
    const cy = padT + panelH / 2;
    const x1 = x + 3;
    const x2 = x + arrW - 3;
    const sz = 6;
    return (
      <g opacity={opacity}>
        <line x1={x1} y1={cy} x2={x2} y2={cy}
          stroke={colors.textSubtle} strokeWidth={2} strokeLinecap="round" />
        {opacity > 0.5 && (
          <>
            <polygon points={`${x2},${cy} ${x2 - sz},${cy - sz * 0.45} ${x2 - sz},${cy + sz * 0.45}`}
              fill={colors.textSubtle} />
            <HaloText x={(x1 + x2) / 2} y={cy - 11}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fszMd} textAnchor="middle">
              {matLabel}
            </HaloText>
          </>
        )}
      </g>
    );
  }

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {p0 > 0 && (
        <StagePanel
          px={p1x} py={padT}
          panelW={panelW} panelH={panelH}
          corners={UNIT}
          fillColor={colors.border}
          stageName="unit square"
          opacity={p0} ghostOpacity={0}
          colors={colors} fsz={fszSm}
        />
      )}

      {p1 > 0 && (
        <>
          <StageArrow x={a1x} matLabel="B (shear)" opacity={p1} />
          <StagePanel
            px={p2x} py={padT}
            panelW={panelW} panelH={panelH}
            corners={AFTER_B}
            ghost={UNIT}
            fillColor={AMBER}
            stageName="after B"
            opacity={p1} ghostOpacity={p1 * 0.5}
            colors={colors} fsz={fszSm}
          />
        </>
      )}

      {p2 > 0 && (
        <>
          <StageArrow x={a2x} matLabel="A (scale)" opacity={p2} />
          <StagePanel
            px={p3x} py={padT}
            panelW={panelW} panelH={panelH}
            corners={AFTER_AB}
            ghost={AFTER_B}
            fillColor={BLUE}
            stageName="after AB"
            opacity={p2} ghostOpacity={p2 * 0.5}
            colors={colors} fsz={fszSm}
          />
        </>
      )}
    </svg>
  );
}
