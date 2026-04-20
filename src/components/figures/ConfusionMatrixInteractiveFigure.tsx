// Interactive confusion matrix — this is a HOVER-driven figure rather than a
// timed animation. The matrix renders four quadrants (TP, FP, TN, FN) for
// the bank loan scenario at threshold 0.50. Hovering on any cell promotes it
// visually and shows a prose explanation of what that quadrant means in
// bank-loan terms. Tapping (touch) does the same on mobile.
// This is the first figure in the project that uses local React state for
// interactivity rather than scroll-triggered animation; the introductory
// reveal is still a one-shot animation so the default (no-hover) view
// animates in when the chapter loads.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 1600; // shorter than other figures — interactive takes over

const VBW = 820;
const VBH = 380;

// Confusion-matrix layout
const CELL_W = 190;
const CELL_H = 110;
const MATRIX_LEFT = 150;
const MATRIX_TOP = 70;

interface CellSpec {
  row: 0 | 1;
  col: 0 | 1;
  label: string;
  count: number;
  color: string;
  tooltipTitle: string;
  tooltipBody: string;
  cost: string;
}

// 200 bank loan applicants at threshold 0.50 — same scenario as the chapter narrative.
const CELLS: CellSpec[] = [
  {
    row: 0, col: 0,
    label: 'TP · caught defaulters',
    count: 11,
    color: '#4aaa80',
    tooltipTitle: 'True positives — the wins',
    tooltipBody: 'Applicants the model flagged as likely to default, who actually did. Each one is a loss you avoided — roughly £8–15k per default at a mid-sized bank.',
    cost: '+£120k avoided loss',
  },
  {
    row: 0, col: 1,
    label: 'FN · missed defaulters',
    count: 5,
    color: '#c45c5c',
    tooltipTitle: 'False negatives — the expensive misses',
    tooltipBody: 'Applicants the model approved who then defaulted. For a bank, these are the cells with the highest dollar cost — each one bleeds money. The ratio of FP cost to FN cost is typically 5:1 or more.',
    cost: '−£55k realised losses',
  },
  {
    row: 1, col: 0,
    label: 'FP · false alarms',
    count: 20,
    color: '#d4a04a',
    tooltipTitle: 'False positives — the rejections',
    tooltipBody: 'Applicants the model flagged as risky who would have repaid. These represent lost business — interest revenue the bank could have earned. Individually cheaper than a missed default but they add up.',
    cost: '−£18k forgone revenue',
  },
  {
    row: 1, col: 1,
    label: 'TN · correct approvals',
    count: 164,
    color: '#8a7d72',
    tooltipTitle: 'True negatives — the routine win',
    tooltipBody: 'Applicants the model correctly classified as safe, who indeed repaid. Nothing remarkable but this is where the bulk of the profitable business sits.',
    cost: 'profitable routine',
  },
];

export default function ConfusionMatrixInteractiveFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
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
  const headerOp = ease.outCubic(localProgress(0.0, 0.3, p));
  const cellsOp = ease.outCubic(localProgress(0.3, 0.75, p));
  const hintOp = ease.outCubic(localProgress(0.75, 1.0, p));

  const hovered = hoveredIdx !== null ? CELLS[hoveredIdx] : null;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Header */}
      <g opacity={headerOp}>
        <HaloText x={VBW / 2} y={32}
          fill={colors.text} bg={colors.bgSubtle} fontSize={14} textAnchor="middle">
          Confusion matrix — 200 loan applicants at threshold 0.50
        </HaloText>

        <HaloText x={MATRIX_LEFT + CELL_W} y={MATRIX_TOP - 22}
          fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
          Actual outcome
        </HaloText>
        <HaloText x={MATRIX_LEFT + CELL_W / 2} y={MATRIX_TOP - 6}
          fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
          Defaulted
        </HaloText>
        <HaloText x={MATRIX_LEFT + CELL_W * 1.5} y={MATRIX_TOP - 6}
          fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
          Repaid
        </HaloText>

        <g transform={`translate(${MATRIX_LEFT - 30}, ${MATRIX_TOP + CELL_H}) rotate(-90)`}>
          <HaloText x={0} y={0}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            Model prediction
          </HaloText>
        </g>
        <HaloText x={MATRIX_LEFT - 8} y={MATRIX_TOP + CELL_H * 0.5 + 4}
          fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="end">
          Default
        </HaloText>
        <HaloText x={MATRIX_LEFT - 8} y={MATRIX_TOP + CELL_H * 1.5 + 4}
          fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="end">
          Repaid
        </HaloText>
      </g>

      {/* The four cells */}
      {CELLS.map((cell, i) => {
        const cx = MATRIX_LEFT + cell.col * CELL_W;
        const cy = MATRIX_TOP + cell.row * CELL_H;
        const isHovered = hoveredIdx === i;
        const scale = isHovered ? 1.03 : 1;
        const opacity = hoveredIdx !== null && !isHovered ? 0.55 : 1;
        return (
          <g key={i} opacity={cellsOp * opacity}
             onMouseEnter={() => setHoveredIdx(i)}
             onMouseLeave={() => setHoveredIdx(null)}
             onTouchStart={() => setHoveredIdx(i)}
             style={{ cursor: 'pointer' }}>
            <rect
              x={cx + (1 - scale) * CELL_W / 2}
              y={cy + (1 - scale) * CELL_H / 2}
              width={CELL_W * scale - 2}
              height={CELL_H * scale - 2}
              rx={5}
              fill={cell.color}
              fillOpacity={isHovered ? 0.28 : 0.16}
              stroke={cell.color}
              strokeWidth={isHovered ? 2.5 : 1.25}
            />
            <text x={cx + CELL_W / 2} y={cy + CELL_H / 2 - 12}
              textAnchor="middle" fontSize={32} fontWeight={700}
              fill={colors.text}>
              {cell.count}
            </text>
            <text x={cx + CELL_W / 2} y={cy + CELL_H / 2 + 12}
              textAnchor="middle" fontSize={11} fontWeight={600}
              fill={cell.color}>
              {cell.label.split(' · ')[0]}
            </text>
            <text x={cx + CELL_W / 2} y={cy + CELL_H / 2 + 26}
              textAnchor="middle" fontSize={10}
              fill={colors.textMuted}>
              {cell.label.split(' · ')[1]}
            </text>
          </g>
        );
      })}

      {/* Hint OR tooltip in the space below the matrix */}
      {hovered ? (
        <g>
          <rect x={40} y={MATRIX_TOP + 2 * CELL_H + 24}
            width={VBW - 80} height={90} rx={6}
            fill={colors.bgElevated} stroke={hovered.color} strokeWidth={1.5} />
          <HaloText x={60} y={MATRIX_TOP + 2 * CELL_H + 48}
            fill={hovered.color} bg={colors.bgElevated} fontSize={13} textAnchor="start">
            {hovered.tooltipTitle}
          </HaloText>
          <foreignObject x={60} y={MATRIX_TOP + 2 * CELL_H + 56}
            width={VBW - 220} height={48}>
            <div style={{
              fontSize: '11px',
              color: 'var(--color-text-muted)',
              lineHeight: 1.5,
              fontFamily: 'var(--font-display)',
            }}>
              {hovered.tooltipBody}
            </div>
          </foreignObject>
          <HaloText x={VBW - 60} y={MATRIX_TOP + 2 * CELL_H + 48}
            fill={hovered.color} bg={colors.bgElevated} fontSize={12} textAnchor="end" dominantBaseline="middle">
            {hovered.cost}
          </HaloText>
        </g>
      ) : (
        <g opacity={hintOp}>
          <HaloText x={VBW / 2} y={MATRIX_TOP + 2 * CELL_H + 48}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={11} textAnchor="middle">
            Hover (or tap) any cell to see what that quadrant costs the bank →
          </HaloText>
        </g>
      )}

      {/* Precision / Recall / F1 summary at bottom */}
      <g opacity={hintOp}>
        <HaloText x={VBW / 2} y={VBH - 12}
          fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
          Precision 11/(11+20) = 0.35   ·   Recall 11/(11+5) = 0.69   ·   F1 = 0.46
        </HaloText>
      </g>
    </svg>
  );
}
