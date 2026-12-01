// Two-panel figure comparing random vs stratified fold assignment.
// Both panels: 5 horizontal bars (folds), each representing 160 applications.
// Orange squares (14px × 14px) represent defaulters within each fold.
// Left panel: random distribution — [9, 16, 11, 14, 14] defaulters per fold.
// Right panel: stratified — [13, 13, 13, 13, 12] defaulters per fold.
// Bars animate in first; defaulter squares appear last to draw attention to the difference.
// DURATION_MS = 2000. One-shot on scroll-in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, RoundedRect, ease } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2000;
const VBW = 800;
const VBH = 300;

// Seeded defaulter positions (fraction of bar width, fraction of bar height)
// Each entry: [xFrac, yFrac] within the bar area
// Left panel (random): 9, 16, 11, 14, 14 defaulters
// Right panel (stratified): 13, 13, 13, 13, 12 defaulters

function seededRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return (s >>> 0) / 4294967295;
  };
}

function makePositions(count: number, seed: number): Array<[number, number]> {
  const r = seededRand(seed);
  const positions: Array<[number, number]> = [];
  const placed: Array<[number, number]> = [];
  const SQ = 0.07; // fraction of bar width / height that a square occupies (exclusion zone)
  let attempts = 0;
  while (positions.length < count && attempts < 5000) {
    const x = 0.04 + r() * 0.92;
    const y = 0.12 + r() * 0.76;
    // Check no overlap
    let ok = true;
    for (const [px, py] of placed) {
      if (Math.abs(px - x) < SQ && Math.abs(py - y) < SQ) { ok = false; break; }
    }
    if (ok) { positions.push([x, y]); placed.push([x, y]); }
    attempts++;
  }
  return positions;
}

// Pre-compute positions for each fold in each panel
const RANDOM_COUNTS = [9, 16, 11, 14, 14];
const STRAT_COUNTS  = [13, 13, 13, 13, 12];

const randomPositions = RANDOM_COUNTS.map((cnt, fi) => makePositions(cnt, fi * 31 + 7));
const stratPositions  = STRAT_COUNTS.map((cnt, fi) => makePositions(cnt, fi * 17 + 99));

// Layout
const PANEL_W = (VBW - 60) / 2;
const LEFT_X = 10;
const RIGHT_X = LEFT_X + PANEL_W + 40;

const FOLD_COUNT = 5;
const BAR_H = 32;
const BAR_GAP = 8;
const BARS_TOP = 60;
const BAR_W = PANEL_W - 10;

const SQ_SIZE = 12; // default square px in viewbox
const DEFAULTER_COLOR = '#e07b54';

function barY(fi: number): number {
  return BARS_TOP + fi * (BAR_H + BAR_GAP);
}

// Timing
const T_BARS    = 0;
const T_LABELS  = 300;
const T_SQUARES = 800;
const FADE_DUR  = 250;

function op(startMs: number, ms: number, durMs = FADE_DUR): number {
  return ease.outCubic(Math.max(0, Math.min((ms - startMs) / durMs, 1)));
}

interface PanelProps {
  panelX: number;
  label: string;
  subLabel: string;
  positionsByFold: Array<Array<[number, number]>>;
  counts: number[];
  colors: FigureComponentProps['colors'];
  barsOp: number;
  labelsOp: number;
  squaresOp: number;
}

function Panel({
  panelX,
  label,
  subLabel,
  positionsByFold,
  counts,
  colors,
  barsOp,
  labelsOp,
  squaresOp,
}: PanelProps) {
  return (
    <g transform={`translate(${panelX}, 0)`}>
      {/* Panel title */}
      <HaloText
        x={BAR_W / 2 + 5} y={20}
        fill={colors.text} bg={colors.bgSubtle}
        fontSize={11} textAnchor="middle" dominantBaseline="middle"
      >
        {label}
      </HaloText>
      <HaloText
        x={BAR_W / 2 + 5} y={38}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={9} textAnchor="middle" dominantBaseline="middle"
      >
        {subLabel}
      </HaloText>

      {[0, 1, 2, 3, 4].map((fi) => {
        const y = barY(fi);
        const positions = positionsByFold[fi];

        return (
          <g key={fi}>
            {/* Bar */}
            {barsOp > 0 && (
              <g opacity={barsOp}>
                <RoundedRect
                  x={5} y={y}
                  width={BAR_W} height={BAR_H}
                  fill={colors.bgElevated} stroke={colors.border}
                  strokeWidth={1} rx={4}
                />
                <HaloText
                  x={BAR_W + 8} y={y + BAR_H / 2}
                  fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={8} textAnchor="start" dominantBaseline="middle"
                >
                  {counts[fi]}
                </HaloText>
              </g>
            )}

            {/* Fold label */}
            {labelsOp > 0 && (
              <HaloText
                x={5 + 26} y={y + BAR_H / 2}
                fill={colors.textSubtle} bg={colors.bgElevated}
                fontSize={8} textAnchor="middle" dominantBaseline="middle"
                opacity={labelsOp}
              >
                F{fi + 1}
              </HaloText>
            )}

            {/* Defaulter squares */}
            {squaresOp > 0 &&
              positions.map(([xf, yf], di) => {
                const sx = 5 + xf * (BAR_W - SQ_SIZE);
                const sy = y + yf * (BAR_H - SQ_SIZE);
                return (
                  <rect
                    key={di}
                    x={sx} y={sy}
                    width={SQ_SIZE} height={SQ_SIZE}
                    fill={DEFAULTER_COLOR}
                    rx={2} ry={2}
                    opacity={squaresOp * 0.9}
                  />
                );
              })
            }
          </g>
        );
      })}

      {/* Legend */}
      {squaresOp > 0 && (
        <g opacity={squaresOp}>
          <rect
            x={5} y={barY(FOLD_COUNT) + 6}
            width={10} height={10}
            fill={DEFAULTER_COLOR} rx={2} ry={2}
          />
          <HaloText
            x={20} y={barY(FOLD_COUNT) + 11}
            fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={8} textAnchor="start" dominantBaseline="middle"
          >
            Defaulter (8% of applicants)
          </HaloText>
        </g>
      )}
    </g>
  );
}

export default function StratifiedFoldFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const t0Ref = useRef<number | null>(null);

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
      if (ms < DURATION_MS) {
        rafRef.current = requestAnimationFrame(tick);
      } else {
        rafRef.current = null;
      }
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [animate]);

  const ms = elapsedMs;
  const barsOp    = op(T_BARS,    ms);
  const labelsOp  = op(T_LABELS,  ms);
  const squaresOp = op(T_SQUARES, ms);

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Divider line */}
      <line
        x1={LEFT_X + PANEL_W + 20} y1={10}
        x2={LEFT_X + PANEL_W + 20} y2={VBH - 10}
        stroke={colors.border} strokeWidth={1}
      />

      <Panel
        panelX={LEFT_X}
        label="Random k-fold"
        subLabel="Uneven defaulter distribution"
        positionsByFold={randomPositions}
        counts={RANDOM_COUNTS}
        colors={colors}
        barsOp={barsOp}
        labelsOp={labelsOp}
        squaresOp={squaresOp}
      />

      <Panel
        panelX={RIGHT_X}
        label="Stratified k-fold"
        subLabel="8% defaulters in every fold"
        positionsByFold={stratPositions}
        counts={STRAT_COUNTS}
        colors={colors}
        barsOp={barsOp}
        labelsOp={labelsOp}
        squaresOp={squaresOp}
      />
    </svg>
  );
}
