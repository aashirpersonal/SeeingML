// 5-row fold rotation diagram for k-fold cross-validation.
// Row i shows fold i+1 as the validation fold (accent border, 30% opacity fill).
// Remaining folds in each row are training (bg-elevated fill).
// Below all rows: test set rectangle with dashed border.
// Rows animate in 300ms apart. After all rows, "Average =" arrow fades in on right.
// DURATION_MS = 2300. One-shot on scroll-in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, RoundedRect, ease } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2300;

// Viewbox dimensions
const VBW = 800;
const VBH = 360;

// Layout constants
const ROW_H = 40;
const ROW_GAP = 8;
const FOLD_GAP = 4;
const FOLD_COUNT = 5;

const LEFT_LABEL_W = 80;
const RIGHT_ARROW_W = 90;
const FOLDS_X = LEFT_LABEL_W + 8;
const FOLDS_W = VBW - LEFT_LABEL_W - RIGHT_ARROW_W - 20;
const FOLD_W = (FOLDS_W - (FOLD_COUNT - 1) * FOLD_GAP) / FOLD_COUNT;

const ROWS_TOP = 20;

// Row y-centres
function rowCY(i: number): number {
  return ROWS_TOP + ROW_H / 2 + i * (ROW_H + ROW_GAP);
}

// Test set row below all fold rows
const TEST_Y = rowCY(FOLD_COUNT) + 16;
const TEST_W = FOLDS_W;
const TEST_H = 32;

// Timing: each row appears 300ms after the previous
const T_ROW: number[] = [0, 300, 600, 900, 1200];
const T_ARROW = 1700;
const T_TEST = 1500;
const FADE_DUR = 200;

function op(startMs: number, ms: number, durMs = FADE_DUR): number {
  return ease.outCubic(Math.max(0, Math.min((ms - startMs) / durMs, 1)));
}

// Fold x position
function foldX(foldIdx: number): number {
  return FOLDS_X + foldIdx * (FOLD_W + FOLD_GAP);
}

interface FoldRectProps {
  x: number;
  cy: number;
  width: number;
  height: number;
  isValidation: boolean;
  colors: FigureComponentProps['colors'];
  label?: string;
  foldNumber: number;
}

function FoldRect({ x, cy, width, height, isValidation, colors, foldNumber }: FoldRectProps) {
  const fill = isValidation ? colors.accent : colors.bgElevated;
  const stroke = isValidation ? colors.accent : colors.border;
  const strokeWidth = isValidation ? 2 : 1;
  const opacity = isValidation ? 0.3 : 1;
  const labelColor = isValidation ? colors.accent : colors.textMuted;

  return (
    <g>
      <RoundedRect
        x={x} y={cy - height / 2}
        width={width} height={height}
        fill={fill} stroke={stroke}
        strokeWidth={strokeWidth} rx={4}
        opacity={opacity}
      />
      {!isValidation && (
        <RoundedRect
          x={x} y={cy - height / 2}
          width={width} height={height}
          fill="none" stroke={stroke}
          strokeWidth={strokeWidth} rx={4}
        />
      )}
      {isValidation && (
        <RoundedRect
          x={x} y={cy - height / 2}
          width={width} height={height}
          fill={colors.accent} stroke={colors.accent}
          strokeWidth={2} rx={4} opacity={0.3}
        />
      )}
      <HaloText
        x={x + width / 2} y={cy}
        fill={labelColor} bg={isValidation ? colors.bgSubtle : colors.bgElevated}
        fontSize={9} textAnchor="middle" dominantBaseline="middle"
      >
        {isValidation ? 'Val' : `F${foldNumber}`}
      </HaloText>
    </g>
  );
}

export default function KFoldDiagramFigure({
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

  const rowOps = T_ROW.map((t) => op(t, ms));
  const arrowOp = op(T_ARROW, ms);
  const testOp = op(T_TEST, ms);

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* ── Column header ──────────────────────────────────── */}
      {[0, 1, 2, 3, 4].map((fi) => (
        <HaloText
          key={fi}
          x={foldX(fi) + FOLD_W / 2} y={ROWS_TOP - 8}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={8} textAnchor="middle"
        >
          Fold {fi + 1}
        </HaloText>
      ))}

      {/* ── Five fold rows ─────────────────────────────────── */}
      {[0, 1, 2, 3, 4].map((rowIdx) => {
        const rowOp = rowOps[rowIdx];
        if (rowOp === 0) return null;
        const cy = rowCY(rowIdx);
        const validationFoldIdx = rowIdx;

        return (
          <g key={rowIdx} opacity={rowOp}>
            {/* Row label */}
            <HaloText
              x={LEFT_LABEL_W - 4} y={cy}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={9} textAnchor="end" dominantBaseline="middle"
            >
              Iter {rowIdx + 1}
            </HaloText>

            {/* Folds */}
            {[0, 1, 2, 3, 4].map((fi) => {
              const isVal = fi === validationFoldIdx;
              const x = foldX(fi);
              const fill = isVal ? colors.accent : colors.bgElevated;
              const stroke = isVal ? colors.accent : colors.border;
              const fillOpacity = isVal ? 0.28 : 1;

              return (
                <g key={fi}>
                  <rect
                    x={x} y={cy - ROW_H / 2}
                    width={FOLD_W} height={ROW_H}
                    fill={fill} stroke={stroke}
                    strokeWidth={isVal ? 2 : 1}
                    rx={4} ry={4}
                    fillOpacity={fillOpacity}
                  />
                  <HaloText
                    x={x + FOLD_W / 2} y={cy}
                    fill={isVal ? colors.accent : colors.textMuted}
                    bg={isVal ? colors.bgSubtle : colors.bgElevated}
                    fontSize={9} textAnchor="middle" dominantBaseline="middle"
                  >
                    {isVal ? 'Val' : 'Train'}
                  </HaloText>
                </g>
              );
            })}

            {/* Accuracy readout on the right */}
            <HaloText
              x={FOLDS_X + FOLDS_W + 8} y={cy}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={8} textAnchor="start" dominantBaseline="middle"
            >
              {['88.1%', '86.9%', '89.4%', '87.5%', '88.8%'][rowIdx]}
            </HaloText>
          </g>
        );
      })}

      {/* ── Average arrow ──────────────────────────────────── */}
      {arrowOp > 0 && (
        <g opacity={arrowOp}>
          <line
            x1={FOLDS_X + FOLDS_W + 8} y1={rowCY(0)}
            x2={FOLDS_X + FOLDS_W + 8} y2={rowCY(4)}
            stroke={colors.border} strokeWidth={1}
            strokeDasharray="2 2"
          />
          <HaloText
            x={FOLDS_X + FOLDS_W + 8} y={rowCY(2)}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={9} textAnchor="start" dominantBaseline="middle"
          >
            {'⌀ 88.1%'}
          </HaloText>
        </g>
      )}

      {/* ── Test set row ──────────────────────────────────── */}
      {testOp > 0 && (
        <g opacity={testOp}>
          <HaloText
            x={LEFT_LABEL_W - 4} y={TEST_Y + TEST_H / 2}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={9} textAnchor="end" dominantBaseline="middle"
          >
            Test set
          </HaloText>
          <rect
            x={FOLDS_X} y={TEST_Y}
            width={TEST_W} height={TEST_H}
            fill={colors.bgSubtle}
            stroke={colors.textMuted}
            strokeWidth={1.5}
            rx={4} ry={4}
            strokeDasharray="5 3"
          />
          <HaloText
            x={FOLDS_X + TEST_W / 2} y={TEST_Y + TEST_H / 2}
            fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={9} textAnchor="middle" dominantBaseline="middle"
          >
            🔒 Held out throughout — opened once at the end
          </HaloText>
        </g>
      )}
    </svg>
  );
}
