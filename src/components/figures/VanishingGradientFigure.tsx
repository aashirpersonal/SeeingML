import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// Gradient magnitude at each box (index 0 = input/leftmost, 9 = output/rightmost)
// Values: 1.0, 0.25, 0.063, ... shrinking left from output
const SIGMOID_VALS: readonly number[] = [0.000, 0.000, 0.000, 0.000, 0.001, 0.004, 0.016, 0.063, 0.250, 1.000];
const RELU_VALS:    readonly number[] = [1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000];

// Sigmoid bar colour — data visualisation red (exception to CSS-var rule)
const SIGMOID_COLOR = '#e05c5c';

const N_BOXES  = 10;
const BAR_STEP = 0.075; // progress per box step (right→left travel)

export default function VanishingGradientFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // ── Layout ──────────────────────────────────────────────────────────────────
  const rowLabelW = Math.min(104, width * 0.17);
  const rightPad  = 8;
  const boxAreaW  = width - rowLabelW - rightPad;
  const gapW      = Math.max(3, boxAreaW / 39);        // k
  const boxW      = Math.max(20, gapW * 3);            // 3k
  const topH      = Math.max(20, height * 0.09);
  const rowGapH   = Math.max(14, height * 0.07);
  const rowH      = (height - topH - rowGapH) / 2;
  const boxH      = Math.max(24, rowH * 0.60);
  const maxBarH   = Math.max(14, boxH * 0.72);

  const row1Y = topH;              // sigmoid row box top
  const row2Y = topH + rowH + rowGapH; // ReLU row box top

  const annotP  = ease.outCubic(localProgress(0.95, 1.00, progress));
  const boxFadeP = ease.outCubic(localProgress(0.00, 0.15, progress));

  // Position helpers
  const boxX  = (i: number) => rowLabelW + i * (boxW + gapW);
  const boxCX = (i: number) => boxX(i) + boxW / 2;

  // Threshold progress at which box i's bar appears (right-to-left travel)
  // fromRight = 9 - i; threshold = 0.15 + fromRight * BAR_STEP
  const barThreshold = (i: number) => 0.15 + (N_BOXES - 1 - i) * BAR_STEP;

  const fsz = {
    tiny:   Math.max(7,  width * 0.012),
    small:  Math.max(8,  width * 0.014),
    medium: Math.max(9,  width * 0.016),
    large:  Math.max(10, width * 0.018),
  };

  function renderRow(
    vals: readonly number[],
    barColor: string,
    rowY: number,
    rowLabel: string,
    rowLabelLine2: string,
  ) {
    return (
      <g>
        {/* Row label */}
        <HaloText x={rowLabelW - 6} y={rowY + boxH * 0.45}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.tiny} textAnchor="end" dominantBaseline="middle">
          {rowLabel}
        </HaloText>
        <HaloText x={rowLabelW - 6} y={rowY + boxH * 0.65}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tiny} textAnchor="end" dominantBaseline="middle">
          {rowLabelLine2}
        </HaloText>

        {/* Boxes and bars */}
        {d3.range(N_BOXES).map((i) => {
          const bx = boxX(i);
          const cx = boxCX(i);
          const val = vals[i];
          const barAppeared = progress >= barThreshold(i);
          const barH = barAppeared ? Math.max(1, maxBarH * val) : 0;
          const barY = rowY + boxH / 2 - barH / 2;

          const numLabel = val >= 0.0005
            ? val.toFixed(3)
            : '0.000';

          return (
            <g key={i}>
              {/* Box outline */}
              <rect x={bx} y={rowY} width={boxW} height={boxH}
                fill={colors.bgElevated} stroke={colors.border}
                strokeWidth={1} rx={3}
                opacity={boxFadeP}
              />
              {/* Gradient bar */}
              {barH > 0 && (
                <rect
                  x={bx + boxW * 0.2} y={barY}
                  width={boxW * 0.6} height={barH}
                  fill={barColor} rx={2}
                />
              )}
              {/* Numeric label below box */}
              {barAppeared && (
                <HaloText x={cx} y={rowY + boxH + 10}
                  fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={fsz.tiny} textAnchor="middle">
                  {numLabel}
                </HaloText>
              )}
            </g>
          );
        })}
      </g>
    );
  }

  const outputBoxCX = boxCX(N_BOXES - 1); // box 9 (rightmost = output)
  const inputBoxCX  = boxCX(0);           // box 0 (leftmost = input)

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* ── Column headers ───────────────────────────────────────────────── */}
      <HaloText x={outputBoxCX} y={topH - 6}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={fsz.small} textAnchor="middle">
        Output layer
      </HaloText>
      <HaloText x={inputBoxCX} y={topH - 6}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={fsz.small} textAnchor="middle">
        Input layer
      </HaloText>

      {/* ── Sigmoid row ──────────────────────────────────────────────────── */}
      {renderRow(SIGMOID_VALS, SIGMOID_COLOR, row1Y, 'Sigmoid', '(× 0.25 per layer)')}

      {/* ── ReLU row ─────────────────────────────────────────────────────── */}
      {renderRow(RELU_VALS, colors.accent, row2Y, 'ReLU', '(× 1.0 per layer)')}

      {/* ── Final annotations ────────────────────────────────────────────── */}
      {annotP > 0 && (
        <>
          <HaloText x={inputBoxCX} y={row1Y + boxH / 2}
            fill={SIGMOID_COLOR} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="middle" opacity={annotP}>
            ≈ 10⁻⁶ × original
          </HaloText>
          <HaloText x={inputBoxCX} y={row2Y + boxH / 2}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="middle" opacity={annotP}>
            Unchanged
          </HaloText>
        </>
      )}
    </svg>
  );
}
