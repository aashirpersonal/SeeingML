// Five panels showing the same eigenvector (0.6, 0.8) scaled by λ = 2, 0.5, 1, −1, 0.
// Each panel highlights the geometric meaning of an eigenvalue's sign and magnitude.

import { useEffect } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const AMBER = '#f5a623';
const BLUE  = '#4a9eff';
const RED   = '#e05c5c';

const VIN: [number, number] = [0.6, 0.8];

const PANELS = [
  { lambda: 2,    label: 'λ = 2',    note: 'stretches ×2', color: BLUE  },
  { lambda: 0.5,  label: 'λ = 0.5',  note: 'compresses',   color: BLUE  },
  { lambda: 1,    label: 'λ = 1',    note: 'unchanged',     color: BLUE  },
  { lambda: -1,   label: 'λ = −1',   note: 'flips',         color: AMBER },
  { lambda: 0,    label: 'λ = 0',    note: 'collapses',     color: RED   },
] as const;

// Coordinate domain for each panel
const PX_DOM: [number, number] = [-1.8, 1.8];
const PY_DOM: [number, number] = [-1.8, 2.2];

interface ArrowProps {
  x1: number; y1: number; x2: number; y2: number;
  color: string; opacity: number; strokeWidth: number; dashed?: boolean;
}
function Arrow({ x1, y1, x2, y2, color, opacity, strokeWidth, dashed }: ArrowProps) {
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.sqrt(dx * dx + dy * dy);
  if (len < 3) return null;
  const nx = dx / len, ny = dy / len;
  const HS = 7;
  const pts = `${x2},${y2} ${x2 - nx * HS - ny * HS * 0.45},${y2 - ny * HS + nx * HS * 0.45} ${x2 - nx * HS + ny * HS * 0.45},${y2 - ny * HS - nx * HS * 0.45}`;
  return (
    <g opacity={opacity}>
      <line x1={x1} y1={y1} x2={x2 - nx * HS * 0.55} y2={y2 - ny * HS * 0.55}
        stroke={color} strokeWidth={strokeWidth}
        strokeDasharray={dashed ? '5 3' : undefined} />
      <polygon points={pts} fill={color} />
    </g>
  );
}

export default function EigenvalueEffectsFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const n = PANELS.length;
  const padX = 4;
  const padTop = 10;
  const padBot = 30;
  const gutter = 6;
  const panelW = (width - 2 * padX - (n - 1) * gutter) / n;
  const panelH = height - padTop - padBot;

  const fsz = Math.max(7, panelW * 0.1);

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {PANELS.map((panel, i) => {
        // Each panel fades in staggered
        const pFade = ease.outCubic(localProgress(i * 0.14, i * 0.14 + 0.22, progress));
        if (pFade <= 0) return null;

        const px = padX + i * (panelW + gutter);
        const py = padTop;

        // Local scale for this panel
        const xRange = PX_DOM[1] - PX_DOM[0];
        const yRange = PY_DOM[1] - PY_DOM[0];
        const xS = (x: number) => (x - PX_DOM[0]) / xRange * panelW;
        const yS = (y: number) => (1 - (y - PY_DOM[0]) / yRange) * panelH;
        const oxP = xS(0);
        const oyP = yS(0);

        const vinXS = xS(VIN[0]);
        const vinYS = yS(VIN[1]);
        const vout: [number, number] = [panel.lambda * VIN[0], panel.lambda * VIN[1]];
        const voutXS = xS(vout[0]);
        const voutYS = yS(vout[1]);

        return (
          <g key={i} transform={`translate(${px},${py})`} opacity={pFade}>
            {/* Panel background */}
            <rect x={0} y={0} width={panelW} height={panelH}
              fill="none" stroke={colors.border} strokeWidth={0.8} rx={3} opacity={0.4} />

            {/* Axes */}
            <line x1={0} y1={oyP} x2={panelW} y2={oyP}
              stroke={colors.border} strokeWidth={1} opacity={0.5} />
            <line x1={oxP} y1={0} x2={oxP} y2={panelH}
              stroke={colors.border} strokeWidth={1} opacity={0.5} />

            {/* Input vector (muted) */}
            <Arrow x1={oxP} y1={oyP} x2={vinXS} y2={vinYS}
              color={colors.textSubtle} opacity={0.5} strokeWidth={1.5} dashed />

            {/* Output vector */}
            {panel.lambda === 0 ? (
              // Collapsed to origin — show a dot
              <circle cx={oxP} cy={oyP} r={5} fill={RED} opacity={0.85} />
            ) : (
              <Arrow x1={oxP} y1={oyP} x2={voutXS} y2={voutYS}
                color={panel.color} opacity={0.9} strokeWidth={2.5} />
            )}

            {/* Label row: eigenvalue */}
            <HaloText x={panelW / 2} y={panelH + 14}
              fill={panel.color} bg={colors.bgSubtle}
              fontSize={fsz * 1.1} textAnchor="middle">
              {panel.label}
            </HaloText>
            <HaloText x={panelW / 2} y={panelH + 25}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz * 0.85} textAnchor="middle">
              {panel.note}
            </HaloText>
          </g>
        );
      })}
    </svg>
  );
}
