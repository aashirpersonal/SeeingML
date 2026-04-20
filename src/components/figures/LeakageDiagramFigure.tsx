// Data leakage diagram — two horizontal pipelines stacked vertically.
// Top row (WRONG): Full data → Fit scaler on everything → Split. Red X badge,
//   annotation explains the test set influenced the scaler's statistics.
// Bottom row (CORRECT): Full data → Split → Fit scaler on train only →
//   Apply to val + test. Green check badge, annotation explains the test set
//   never sees the scaler during fitting.
// Animation: WRONG row builds left-to-right first, then CORRECT row.
// DURATION_MS = 2800. One-shot on scroll-in — stays at final frame after that so
// the figure never blanks while the user is still looking at it.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 820;
const VBH = 420;

const COLOR_WRONG   = '#c45c5c'; // domain-6 muted red
const COLOR_CORRECT = '#4aaa80'; // domain-4 green

// Row geometry
const ROW_H       = 100;
const ROW_GAP     = 40;
const ROW_TOP_1   = 70;
const ROW_TOP_2   = ROW_TOP_1 + ROW_H + ROW_GAP;

// Box layout inside each row (four boxes per row)
const BOX_H       = 52;
const BOX_GAP     = 50;
const BOX_COUNT   = 4;
const ROW_LEFT    = 48;
const ROW_RIGHT   = 32;
const ROW_INNER_W = VBW - ROW_LEFT - ROW_RIGHT;
const BOX_W       = (ROW_INNER_W - BOX_GAP * (BOX_COUNT - 1)) / BOX_COUNT;

function boxX(i: number): number {
  return ROW_LEFT + i * (BOX_W + BOX_GAP);
}

interface Step {
  label: string;
  detail?: string;
  colour: 'accent' | 'wrong' | 'correct' | 'muted';
}

// Pipelines — one step per box. Four steps per row.
const WRONG_STEPS: Step[] = [
  { label: '10,000 applications',  colour: 'muted'  },
  { label: 'Fit scaler',            detail: 'on ALL data',   colour: 'wrong'  },
  { label: 'Split',                 detail: 'train · val · test', colour: 'muted' },
  { label: 'Train model',           detail: 'on train set',  colour: 'wrong' },
];

const CORRECT_STEPS: Step[] = [
  { label: '10,000 applications',  colour: 'muted'  },
  { label: 'Split',                 detail: 'train · val · test', colour: 'muted' },
  { label: 'Fit scaler',            detail: 'on TRAIN only', colour: 'correct' },
  { label: 'Train model',           detail: 'on train set',  colour: 'correct' },
];

export default function LeakageDiagramFigure({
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

  const p = elapsedMs / DURATION_MS;

  // WRONG row animates 0.00–0.45 (four steps at 0.10/0.20/0.30/0.40)
  const wrongStepOps = [0.00, 0.10, 0.20, 0.30].map((t) =>
    ease.outCubic(localProgress(t, t + 0.10, p)),
  );
  const wrongBadgeOp = ease.outCubic(localProgress(0.35, 0.45, p));

  // CORRECT row animates 0.50–1.00 (four steps at 0.55/0.65/0.75/0.85)
  const correctStepOps = [0.50, 0.60, 0.70, 0.80].map((t) =>
    ease.outCubic(localProgress(t, t + 0.10, p)),
  );
  const correctBadgeOp = ease.outCubic(localProgress(0.85, 0.95, p));

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* WRONG row */}
      <PipelineRow
        rowTopY={ROW_TOP_1}
        steps={WRONG_STEPS}
        stepOps={wrongStepOps}
        badgeOp={wrongBadgeOp}
        badgeLabel="WRONG"
        badgeSymbol="✕"
        badgeColor={COLOR_WRONG}
        annotation="The scaler's mean and std were computed using every applicant — including the 1,500 in the test set. The test score is no longer honest."
        colors={colors}
      />

      {/* CORRECT row */}
      <PipelineRow
        rowTopY={ROW_TOP_2}
        steps={CORRECT_STEPS}
        stepOps={correctStepOps}
        badgeOp={correctBadgeOp}
        badgeLabel="CORRECT"
        badgeSymbol="✓"
        badgeColor={COLOR_CORRECT}
        annotation="The scaler learns only from the training set. Val and test applicants are standardised using those learned statistics but never contribute to them."
        colors={colors}
      />
    </svg>
  );
}

interface PipelineRowProps {
  rowTopY: number;
  steps: Step[];
  stepOps: number[];
  badgeOp: number;
  badgeLabel: string;
  badgeSymbol: string;
  badgeColor: string;
  annotation: string;
  colors: FigureComponentProps['colors'];
}

function PipelineRow({
  rowTopY,
  steps,
  stepOps,
  badgeOp,
  badgeLabel,
  badgeSymbol,
  badgeColor,
  annotation,
  colors,
}: PipelineRowProps) {
  const boxCY = rowTopY + BOX_H / 2;

  const resolveColor = (which: Step['colour']): string => {
    if (which === 'accent')  return colors.accent;
    if (which === 'wrong')   return COLOR_WRONG;
    if (which === 'correct') return COLOR_CORRECT;
    return colors.textSubtle;
  };

  return (
    <g>
      {/* Badge in the top-left corner of the row */}
      <g opacity={Math.max(badgeOp, stepOps[0] * 0.5)}>
        <rect
          x={ROW_LEFT - 6}
          y={rowTopY - 28}
          width={80}
          height={20}
          rx={3}
          fill={badgeColor}
          opacity={0.9}
        />
        <text
          x={ROW_LEFT + 34}
          y={rowTopY - 14}
          fill="#ffffff"
          fontSize={11}
          fontWeight={700}
          textAnchor="middle"
          dominantBaseline="middle"
          letterSpacing={1}
        >
          {badgeSymbol} {badgeLabel}
        </text>
      </g>

      {/* Steps — boxes + labels, animate left-to-right */}
      {steps.map((step, i) => {
        const op = stepOps[i];
        if (op === 0) return null;
        const x = boxX(i);
        const colour = resolveColor(step.colour);
        return (
          <g key={i} opacity={op}>
            <rect
              x={x}
              y={rowTopY}
              width={BOX_W}
              height={BOX_H}
              rx={6}
              fill={colors.bgElevated}
              stroke={colour}
              strokeWidth={1.5}
            />
            <HaloText
              x={x + BOX_W / 2}
              y={step.detail ? boxCY - 6 : boxCY}
              fill={colour}
              bg={colors.bgElevated}
              fontSize={12}
              textAnchor="middle"
              dominantBaseline="middle"
            >
              {step.label}
            </HaloText>
            {step.detail && (
              <HaloText
                x={x + BOX_W / 2}
                y={boxCY + 10}
                fill={colors.textMuted}
                bg={colors.bgElevated}
                fontSize={10}
                textAnchor="middle"
                dominantBaseline="middle"
              >
                {step.detail}
              </HaloText>
            )}
          </g>
        );
      })}

      {/* Arrows between boxes — fade in slightly after each downstream box */}
      {steps.slice(0, -1).map((_, i) => {
        const arrowOp = Math.min(stepOps[i], stepOps[i + 1]);
        if (arrowOp === 0) return null;
        const x1 = boxX(i) + BOX_W;
        const x2 = boxX(i + 1);
        const midY = boxCY;
        return (
          <g key={`arrow-${i}`} opacity={arrowOp}>
            <line
              x1={x1 + 4}
              y1={midY}
              x2={x2 - 8}
              y2={midY}
              stroke={colors.textSubtle}
              strokeWidth={1.5}
            />
            <polygon
              points={`${x2 - 8},${midY - 4} ${x2 - 2},${midY} ${x2 - 8},${midY + 4}`}
              fill={colors.textSubtle}
            />
          </g>
        );
      })}

      {/* Annotation below the row */}
      <HaloText
        x={VBW / 2}
        y={rowTopY + BOX_H + 28}
        fill={colors.textMuted}
        bg={colors.bgSubtle}
        fontSize={11}
        textAnchor="middle"
        opacity={badgeOp}
      >
        {annotation}
      </HaloText>
    </g>
  );
}
