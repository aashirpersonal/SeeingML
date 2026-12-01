// A = [[2,1],[1,2]] applied to three vectors.
// v1 = (1,0)  → (2,1)   : direction changes — not an eigenvector.
// v2 = (1,1)  → (3,3)   : same direction × 3 — eigenvector λ = 3.
// v3 = (1,−1) → (1,−1)  : direction unchanged — eigenvector λ = 1.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const AMBER = '#f5a623';
const BLUE  = '#4a9eff';

const XDOM: [number, number] = [-0.4, 3.7];
const YDOM: [number, number] = [-1.4, 3.6];

// [input, output] in data coords
const VECTORS = [
  { vin: [1, 0]  as [number, number], vout: [2, 1]  as [number, number], isEigen: false,  lambda: null, label: 'direction changes — not an eigenvector', col: null as null | string },
  { vin: [1, 1]  as [number, number], vout: [3, 3]  as [number, number], isEigen: true,   lambda: 3,    label: 'λ = 3',                                   col: BLUE  },
  { vin: [1, -1] as [number, number], vout: [1, -1] as [number, number], isEigen: true,   lambda: 1,    label: 'λ = 1',                                   col: AMBER },
] as const;

interface ArrowProps {
  x1: number; y1: number; x2: number; y2: number;
  color: string; opacity: number; strokeWidth: number; dashed?: boolean;
}

function Arrow({ x1, y1, x2, y2, color, opacity, strokeWidth, dashed }: ArrowProps) {
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.sqrt(dx * dx + dy * dy);
  if (len < 4) return null;
  const nx = dx / len, ny = dy / len;
  const HS = 7;
  const lx2 = x2 - nx * HS * 0.6;
  const ly2 = y2 - ny * HS * 0.6;
  const pts = `${x2},${y2} ${x2 - nx * HS - ny * HS * 0.45},${y2 - ny * HS + nx * HS * 0.45} ${x2 - nx * HS + ny * HS * 0.45},${y2 - ny * HS - nx * HS * 0.45}`;
  return (
    <g opacity={opacity}>
      <line x1={x1} y1={y1} x2={lx2} y2={ly2}
        stroke={color} strokeWidth={strokeWidth}
        strokeDasharray={dashed ? '5 3' : undefined} />
      <polygon points={pts} fill={color} />
    </g>
  );
}

export default function EigenvectorComparisonFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const p0 = ease.outCubic(localProgress(0.00, 0.30, progress));
  const p1 = ease.outCubic(localProgress(0.28, 0.62, progress));
  const p2 = ease.outCubic(localProgress(0.58, 0.84, progress));
  const p3 = ease.outCubic(localProgress(0.82, 1.00, progress));

  const padL = 20; const padR = 14; const padT = 14; const padB = 14;
  const cW = width - padL - padR;
  const cH = height - padT - padB;

  const xS = d3.scaleLinear(XDOM, [0, cW]);
  const yS = d3.scaleLinear(YDOM, [cH, 0]);
  const ox = xS(0); const oy = yS(0);

  const fsz = Math.max(8, width * 0.022);

  // Determine colors for v1 output: use colors.text so it contrasts
  const v1OutCol = colors.textMuted;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      <g transform={`translate(${padL},${padT})`}>
        {/* Grid lines */}
        {d3.range(-1, 4).map((n) => (
          <g key={n}>
            <line x1={xS(n)} y1={0} x2={xS(n)} y2={cH}
              stroke={colors.border} strokeWidth={0.5} opacity={0.4} />
            <line x1={0} y1={yS(n)} x2={cW} y2={yS(n)}
              stroke={colors.border} strokeWidth={0.5} opacity={0.4} />
          </g>
        ))}

        {/* Axes */}
        <line x1={0} y1={oy} x2={cW} y2={oy}
          stroke={colors.border} strokeWidth={1.5} />
        <line x1={ox} y1={0} x2={ox} y2={cH}
          stroke={colors.border} strokeWidth={1.5} />

        {/* Phase 0: input vectors (all three, muted) */}
        {p0 > 0 && VECTORS.map((v, i) => (
          <Arrow key={`in-${i}`}
            x1={ox} y1={oy} x2={xS(v.vin[0])} y2={yS(v.vin[1])}
            color={colors.textSubtle} opacity={p0} strokeWidth={1.5} dashed />
        ))}

        {/* Phase 1: output vectors */}
        {p1 > 0 && (
          <>
            {/* v1 output — direction changed */}
            <Arrow x1={ox} y1={oy}
              x2={xS(VECTORS[0].vout[0])} y2={yS(VECTORS[0].vout[1])}
              color={v1OutCol} opacity={p1} strokeWidth={2} />
            {/* v2 output — eigenvector λ=3 */}
            <Arrow x1={ox} y1={oy}
              x2={xS(VECTORS[1].vout[0])} y2={yS(VECTORS[1].vout[1])}
              color={BLUE} opacity={p1} strokeWidth={2.5} />
            {/* v3 output — eigenvector λ=1 (same as input, draw in amber) */}
            <Arrow x1={ox} y1={oy}
              x2={xS(VECTORS[2].vout[0])} y2={yS(VECTORS[2].vout[1])}
              color={AMBER} opacity={p1} strokeWidth={2.5} />
          </>
        )}

        {/* Phase 2: labels */}
        {p2 > 0 && (
          <>
            {/* v1 label */}
            <HaloText
              x={xS(2) + 8} y={yS(1) - 10}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz * 0.85} textAnchor="start" opacity={p2}>
              not an eigenvector
            </HaloText>

            {/* v2 label */}
            <HaloText
              x={xS(3) + 6} y={yS(3) - 6}
              fill={BLUE} bg={colors.bgSubtle}
              fontSize={fsz} textAnchor="start" opacity={p2}>
              λ = 3
            </HaloText>

            {/* v3 label */}
            <HaloText
              x={xS(1) + 6} y={yS(-1) + 12}
              fill={AMBER} bg={colors.bgSubtle}
              fontSize={fsz} textAnchor="start" opacity={p2}>
              λ = 1
            </HaloText>
          </>
        )}

        {/* Phase 3: matrix annotation */}
        {p3 > 0 && (
          <HaloText
            x={cW - 6} y={cH - 6}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={fsz * 0.82} textAnchor="end" opacity={p3}
            dominantBaseline="auto">
            A = [[2, 1], [1, 2]]
          </HaloText>
        )}
      </g>
    </svg>
  );
}
