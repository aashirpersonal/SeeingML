// Two-panel scatter figure contrasting a redundant and an independent feature
// pair. Left panel: features (sqft, rooms) with r = 0.91 — a tight diagonal
// cloud. Right panel: features (sqft, crime_rate) with r ≈ 0.08 — a broad
// scatter. Annotations below each panel report the share of variance each
// feature explains about the other.
// Animation: left panel first, then right panel, then information-overlap
// annotations fade in. One-shot on scroll-in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2600;

const VBW = 820;
const VBH = 360;

const PANEL_W = 360;
const PANEL_H = 240;
const PANEL_Y = 50;

function mulberry32(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}
function stdNorm(rand: () => number): number {
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function generatePoints(r: number, seed: number, n = 80): [number, number][] {
  const rand = mulberry32(seed);
  const sqrtOneMinusR2 = Math.sqrt(Math.max(0, 1 - r * r));
  const pts: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const z1 = stdNorm(rand);
    const z2 = stdNorm(rand);
    pts.push([z1, r * z1 + sqrtOneMinusR2 * z2]);
  }
  return pts;
}

const PTS_LEFT  = generatePoints(0.91, 13);
const PTS_RIGHT = generatePoints(0.08, 37);

const DATA_MIN = -3.0;
const DATA_MAX = 3.0;

function dataToX(x: number, px0: number): number {
  return px0 + 16 + ((x - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_W - 32);
}
function dataToY(y: number, py0: number): number {
  return py0 + 16 + (1 - (y - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_H - 32);
}

interface PanelSpec {
  label: string;
  x: string;
  y: string;
  r: number;
  shared: number;
  unique: number;
  pts: [number, number][];
  x0: number;
  seed: number;
}

const PANELS: PanelSpec[] = [
  {
    label: 'sqft vs rooms — redundant',
    x: 'sqft (standardised)',
    y: 'rooms (standardised)',
    r: 0.91,
    shared: 83,
    unique: 17,
    pts: PTS_LEFT,
    x0: 40,
    seed: 13,
  },
  {
    label: 'sqft vs crime_rate — independent',
    x: 'sqft (standardised)',
    y: 'crime_rate (standardised)',
    r: 0.08,
    shared: 1,
    unique: 99,
    pts: PTS_RIGHT,
    x0: 420,
    seed: 37,
  },
];

export default function RedundancyTwinFigure({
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
  const leftOp   = ease.outCubic(localProgress(0.00, 0.35, p));
  const rightOp  = ease.outCubic(localProgress(0.30, 0.65, p));
  const annotOp  = ease.outCubic(localProgress(0.70, 1.00, p));

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {PANELS.map((spec, idx) => {
        const panelOp = idx === 0 ? leftOp : rightOp;
        const x0 = spec.x0;
        const y0 = PANEL_Y;
        return (
          <g key={idx} opacity={panelOp}>
            <HaloText x={x0 + PANEL_W / 2} y={30}
              fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
              {spec.label}
            </HaloText>
            <rect x={x0} y={y0} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

            {/* Axis labels */}
            <HaloText x={x0 + PANEL_W / 2} y={y0 + PANEL_H + 18}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              {spec.x}
            </HaloText>
            <g transform={`rotate(-90, ${x0 - 10}, ${y0 + PANEL_H / 2})`}>
              <HaloText x={x0 - 10} y={y0 + PANEL_H / 2}
                fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
                {spec.y}
              </HaloText>
            </g>

            {/* Centre crosshairs */}
            <line x1={x0 + 16} x2={x0 + PANEL_W - 16} y1={y0 + PANEL_H / 2} y2={y0 + PANEL_H / 2}
              stroke={colors.textSubtle} strokeWidth={0.5} opacity={0.4} />
            <line x1={x0 + PANEL_W / 2} x2={x0 + PANEL_W / 2} y1={y0 + 16} y2={y0 + PANEL_H - 16}
              stroke={colors.textSubtle} strokeWidth={0.5} opacity={0.4} />

            {/* Points */}
            {spec.pts.map(([x, y], i) => (
              <circle key={i}
                cx={dataToX(x, x0)} cy={dataToY(y, y0)}
                r={2.5} fill={colors.accent} opacity={0.65} />
            ))}

            {/* Correlation readout */}
            <HaloText x={x0 + 12} y={y0 + 18}
              fill={colors.textMuted} bg={colors.bgElevated} fontSize={11} textAnchor="start">
              {`r = ${spec.r.toFixed(2)}`}
            </HaloText>
          </g>
        );
      })}

      {/* Information-overlap annotations — bottom row */}
      {annotOp > 0 && PANELS.map((spec, idx) => (
        <g key={`bar-${idx}`} opacity={annotOp}>
          {(() => {
            const x0 = spec.x0;
            const barY = PANEL_Y + PANEL_H + 30;
            const barH = 12;
            const sharedW = (PANEL_W * spec.shared) / 100;
            const uniqueW = (PANEL_W * spec.unique) / 100;
            return (
              <g>
                {/* Shared portion */}
                <rect x={x0} y={barY}
                  width={sharedW} height={barH}
                  fill={colors.accent} opacity={0.8} />
                {/* Unique portion */}
                <rect x={x0 + sharedW} y={barY}
                  width={uniqueW} height={barH}
                  fill={colors.textSubtle} opacity={0.4} />
                <HaloText x={x0 + sharedW / 2} y={barY + barH / 2 + 3}
                  fill={colors.bgSubtle} bg={colors.accent} fontSize={10} textAnchor="middle" dominantBaseline="middle">
                  {spec.shared >= 10 ? `${spec.shared}% shared` : ''}
                </HaloText>
                <HaloText x={x0 + sharedW + uniqueW / 2} y={barY + barH / 2 + 3}
                  fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle" dominantBaseline="middle">
                  {`${spec.unique}% unique`}
                </HaloText>
              </g>
            );
          })()}
        </g>
      ))}
    </svg>
  );
}
