// Two-panel before/after showing a tiny 5-house dataset projected from
// raw correlated features (sqft, rooms) to PC1/PC2 space, plus price
// colouring. Each house is labelled; the mapping between original and
// projected points is explicit.
// Animation: left panel first, then right panel, then connecting arrows
// between the same houses in both panels fade in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 820;
const VBH = 340;

const PANEL_W = 360;
const PANEL_H = 240;
const PANEL_Y = 40;

interface House {
  id: string;
  sqft_z: number;   // standardised sqft
  rooms_z: number;  // standardised rooms
  priceClass: 'low' | 'mid' | 'high';
}

// Five hand-picked houses that demonstrate the projection clearly
const HOUSES: House[] = [
  { id: 'A',  sqft_z: -1.4, rooms_z: -1.2, priceClass: 'low'  },
  { id: 'B',  sqft_z: -0.6, rooms_z: -0.3, priceClass: 'low'  },
  { id: 'C',  sqft_z:  0.2, rooms_z:  0.4, priceClass: 'mid'  },
  { id: 'D',  sqft_z:  0.9, rooms_z:  1.0, priceClass: 'high' },
  { id: 'E',  sqft_z:  1.6, rooms_z:  1.4, priceClass: 'high' },
];

// PC1, PC2 for correlation 0.85 are (1,1)/√2 and (1,-1)/√2
const SQRT2 = Math.SQRT2;
const PC1 = [1 / SQRT2, 1 / SQRT2] as const;
const PC2 = [1 / SQRT2, -1 / SQRT2] as const;

function project(h: House): { pc1: number; pc2: number } {
  return {
    pc1: h.sqft_z * PC1[0] + h.rooms_z * PC1[1],
    pc2: h.sqft_z * PC2[0] + h.rooms_z * PC2[1],
  };
}

const DATA_MIN = -2.5;
const DATA_MAX = 2.5;

function dx(v: number, px0: number): number {
  return px0 + 24 + ((v - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_W - 48);
}
function dy(v: number, py0: number): number {
  return py0 + 24 + (1 - (v - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_H - 48);
}

// Price-class colours (warm scale)
const PRICE_COLORS = {
  low:  '#4a9eff',
  mid:  '#d4904a',
  high: '#c45c5c',
} as const;

export default function PCAHousesFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const t0Ref  = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      t0Ref.current = null;
      setElapsedMs(0);
      return;
    }
    const tick = () => {
      const now = performance.now();
      if (t0Ref.current === null) t0Ref.current = now;
      const ms = now - t0Ref.current;
      setElapsedMs(Math.min(ms, DURATION_MS));
      if (ms < DURATION_MS) rafRef.current = requestAnimationFrame(tick);
      else rafRef.current = null;
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [animate]);

  const p = elapsedMs / DURATION_MS;
  const leftOp  = ease.outCubic(localProgress(0.00, 0.35, p));
  const rightOp = ease.outCubic(localProgress(0.30, 0.65, p));
  const bridgeOp = ease.outCubic(localProgress(0.70, 1.00, p));

  const leftX  = 30;
  const rightX = leftX + PANEL_W + 60;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* LEFT — original */}
      <g opacity={leftOp}>
        <HaloText x={leftX + PANEL_W / 2} y={26}
          fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
          Original space (sqft × rooms)
        </HaloText>
        <rect x={leftX} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
          fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

        {/* Centre axes */}
        <line x1={dx(0, leftX)} y1={PANEL_Y + 10} x2={dx(0, leftX)} y2={PANEL_Y + PANEL_H - 10}
          stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.4} />
        <line x1={leftX + 10} y1={dy(0, PANEL_Y)} x2={leftX + PANEL_W - 10} y2={dy(0, PANEL_Y)}
          stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.4} />

        {HOUSES.map((h) => (
          <g key={h.id}>
            <circle cx={dx(h.sqft_z, leftX)} cy={dy(h.rooms_z, PANEL_Y)} r={8}
              fill={PRICE_COLORS[h.priceClass]} opacity={0.85}
              stroke={colors.text} strokeWidth={1} />
            <text x={dx(h.sqft_z, leftX)} y={dy(h.rooms_z, PANEL_Y) + 3}
              fontSize={10} fontWeight={700} fill={colors.bgSubtle}
              textAnchor="middle">
              {h.id}
            </text>
          </g>
        ))}

        {/* Axis labels */}
        <HaloText x={leftX + PANEL_W - 14} y={dy(0, PANEL_Y) - 6}
          fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="end">
          sqft
        </HaloText>
        <HaloText x={dx(0, leftX) + 8} y={PANEL_Y + 18}
          fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="start">
          rooms
        </HaloText>
      </g>

      {/* RIGHT — projected */}
      {rightOp > 0 && (
        <g opacity={rightOp}>
          <HaloText x={rightX + PANEL_W / 2} y={26}
            fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
            PC1 × PC2 space
          </HaloText>
          <rect x={rightX} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
            fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

          {/* Centre axes */}
          <line x1={dx(0, rightX)} y1={PANEL_Y + 10} x2={dx(0, rightX)} y2={PANEL_Y + PANEL_H - 10}
            stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.4} />
          <line x1={rightX + 10} y1={dy(0, PANEL_Y)} x2={rightX + PANEL_W - 10} y2={dy(0, PANEL_Y)}
            stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.4} />

          {HOUSES.map((h) => {
            const { pc1, pc2 } = project(h);
            return (
              <g key={h.id}>
                <circle cx={dx(pc1, rightX)} cy={dy(pc2, PANEL_Y)} r={8}
                  fill={PRICE_COLORS[h.priceClass]} opacity={0.85}
                  stroke={colors.text} strokeWidth={1} />
                <text x={dx(pc1, rightX)} y={dy(pc2, PANEL_Y) + 3}
                  fontSize={10} fontWeight={700} fill={colors.bgSubtle}
                  textAnchor="middle">
                  {h.id}
                </text>
              </g>
            );
          })}

          {/* Axis labels */}
          <HaloText x={rightX + PANEL_W - 14} y={dy(0, PANEL_Y) - 6}
            fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="end">
            PC1 (92.5%)
          </HaloText>
          <HaloText x={dx(0, rightX) + 8} y={PANEL_Y + 18}
            fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="start">
            PC2 (7.5%)
          </HaloText>
        </g>
      )}

      {/* Bottom caption + price legend */}
      {bridgeOp > 0 && (
        <g opacity={bridgeOp}>
          <g transform={`translate(${VBW / 2 - 140}, ${VBH - 22})`}>
            <circle cx={0} cy={0} r={5} fill={PRICE_COLORS.low} />
            <text x={10} y={3} fontSize={10} fill={colors.textMuted}>low</text>
            <circle cx={50} cy={0} r={5} fill={PRICE_COLORS.mid} />
            <text x={60} y={3} fontSize={10} fill={colors.textMuted}>mid</text>
            <circle cx={100} cy={0} r={5} fill={PRICE_COLORS.high} />
            <text x={110} y={3} fontSize={10} fill={colors.textMuted}>high</text>
          </g>
          <HaloText x={VBW / 2 + 30} y={VBH - 18}
            fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="start">
            same houses, rotated to an axis of maximum variance
          </HaloText>
        </g>
      )}
    </svg>
  );
}
