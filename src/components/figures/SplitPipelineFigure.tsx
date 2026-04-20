// Train / Validation / Test split pipeline.
// Phase 1 (0–0.35): the full-dataset bar slides in with "10,000 applications" label.
// Phase 2 (0.35–0.65): the bar splits into three proportional sections — 70% train
//   (accent), 15% val (amber), 15% test (green). Gap opens between sections.
// Phase 3 (0.65–0.85): purpose labels animate in beneath each section.
// Phase 4 (0.85–1.00): lock icon fades in on the test section and "held out until
//   the end" annotation appears.
// DURATION_MS = 2600. One-shot on scroll-in — stays at final frame after that so
// the figure never blanks if the rAF has finished while the user is still looking.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2600;

const VBW = 800;
const VBH = 300;

const BAR_Y      = 80;
const BAR_H      = 60;
const BAR_LEFT   = 60;
const BAR_RIGHT  = 60;
const BAR_W      = VBW - BAR_LEFT - BAR_RIGHT;

const GAP        = 6;
const TRAIN_FRAC = 0.70;
const VAL_FRAC   = 0.15;
const TEST_FRAC  = 0.15;

// Colours for the three splits — accent (train), amber (val), green (test).
// Val and test aren't in the theme's neutral palette, so we hardcode the
// warm-shifted domain palette values used elsewhere in the codebase.
const COLOR_VAL  = '#d4904a'; // domain-5 warm amber
const COLOR_TEST = '#4aaa80'; // domain-4 green

export default function SplitPipelineFigure({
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

  const p1 = ease.outCubic(localProgress(0.00, 0.35, p)); // bar slides in
  const p2 = ease.outCubic(localProgress(0.35, 0.65, p)); // split opens
  const p3 = ease.outCubic(localProgress(0.65, 0.85, p)); // labels
  const p4 = ease.outCubic(localProgress(0.85, 1.00, p)); // lock

  // Section widths interpolate from a single full bar to three proportional
  // sections with gaps between them.
  const fullW  = BAR_W * p1;
  const trainW = (BAR_W - 2 * GAP * p2) * TRAIN_FRAC;
  const valW   = (BAR_W - 2 * GAP * p2) * VAL_FRAC;
  const testW  = (BAR_W - 2 * GAP * p2) * TEST_FRAC;

  const trainX = BAR_LEFT;
  const valX   = trainX + trainW + GAP * p2;
  const testX  = valX   + valW   + GAP * p2;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Dataset size label above the bar */}
      {p1 > 0 && (
        <HaloText
          x={VBW / 2}
          y={BAR_Y - 18}
          fill={colors.text}
          bg={colors.bgSubtle}
          fontSize={14}
          textAnchor="middle"
          opacity={p1}
        >
          {'10,000 labelled loan applications'}
        </HaloText>
      )}

      {/* Phase 1 — single full bar (fades out as phase 2 starts) */}
      {p2 < 0.05 && p1 > 0 && (
        <rect
          x={BAR_LEFT}
          y={BAR_Y}
          width={fullW}
          height={BAR_H}
          rx={6}
          fill={colors.accent}
          opacity={0.85 * (1 - p2)}
        />
      )}

      {/* Phase 2+ — three split sections */}
      {p2 > 0 && (
        <g>
          {/* Train section — accent */}
          <rect
            x={trainX}
            y={BAR_Y}
            width={trainW}
            height={BAR_H}
            rx={6}
            fill={colors.accent}
            opacity={0.85}
          />
          {/* Val section — amber */}
          <rect
            x={valX}
            y={BAR_Y}
            width={valW}
            height={BAR_H}
            rx={6}
            fill={COLOR_VAL}
            opacity={0.85}
          />
          {/* Test section — green, with dashed border once phase 4 kicks in */}
          <rect
            x={testX}
            y={BAR_Y}
            width={testW}
            height={BAR_H}
            rx={6}
            fill={COLOR_TEST}
            opacity={0.85}
          />
          {p4 > 0 && (
            <rect
              x={testX}
              y={BAR_Y}
              width={testW}
              height={BAR_H}
              rx={6}
              fill="none"
              stroke={colors.text}
              strokeWidth={1.5}
              strokeDasharray="4 3"
              opacity={p4}
            />
          )}
        </g>
      )}

      {/* Phase 2 — percent labels inside each section */}
      {p2 > 0.1 && (
        <g opacity={p2}>
          <HaloText
            x={trainX + trainW / 2}
            y={BAR_Y + BAR_H / 2}
            fill={colors.bg}
            bg={colors.accent}
            fontSize={14}
            textAnchor="middle"
            dominantBaseline="middle"
          >
            70%
          </HaloText>
          {valW > 40 && (
            <HaloText
              x={valX + valW / 2}
              y={BAR_Y + BAR_H / 2}
              fill={colors.bg}
              bg={COLOR_VAL}
              fontSize={12}
              textAnchor="middle"
              dominantBaseline="middle"
            >
              15%
            </HaloText>
          )}
          {testW > 40 && (
            <HaloText
              x={testX + testW / 2}
              y={BAR_Y + BAR_H / 2}
              fill={colors.bg}
              bg={COLOR_TEST}
              fontSize={12}
              textAnchor="middle"
              dominantBaseline="middle"
            >
              15%
            </HaloText>
          )}
        </g>
      )}

      {/* Phase 3 — purpose labels under each section */}
      {p3 > 0 && (
        <g opacity={p3}>
          <SectionLabel
            cx={trainX + trainW / 2}
            title="Train"
            detail="7,000 applications · fit the model"
            colour={colors.accent}
            textColour={colors.text}
            bg={colors.bgSubtle}
          />
          <SectionLabel
            cx={valX + valW / 2}
            title="Validation"
            detail="1,500 · tune hyperparameters"
            colour={COLOR_VAL}
            textColour={colors.text}
            bg={colors.bgSubtle}
          />
          <SectionLabel
            cx={testX + testW / 2}
            title="Test"
            detail="1,500 · one honest evaluation"
            colour={COLOR_TEST}
            textColour={colors.text}
            bg={colors.bgSubtle}
          />
        </g>
      )}

      {/* Phase 4 — lock icon + "held out until the end" annotation on test */}
      {p4 > 0 && (
        <g opacity={p4}>
          {/* simple padlock glyph drawn with primitives */}
          <g transform={`translate(${testX + testW / 2 - 7}, ${BAR_Y + BAR_H + 62})`}>
            <path
              d="M 3 5 A 4 4 0 0 1 11 5 L 11 8"
              stroke={colors.text}
              strokeWidth={1.4}
              fill="none"
            />
            <rect
              x={1}
              y={8}
              width={12}
              height={9}
              rx={1.5}
              fill={COLOR_TEST}
              stroke={colors.text}
              strokeWidth={1.2}
              opacity={0.85}
            />
            <circle cx={7} cy={12.5} r={1} fill={colors.text} />
          </g>
          <HaloText
            x={testX + testW / 2 + 12}
            y={BAR_Y + BAR_H + 76}
            fill={colors.textMuted}
            bg={colors.bgSubtle}
            fontSize={11}
            textAnchor="start"
            dominantBaseline="middle"
          >
            held out until the very end
          </HaloText>
        </g>
      )}
    </svg>
  );
}

interface SectionLabelProps {
  cx: number;
  title: string;
  detail: string;
  colour: string;
  textColour: string;
  bg: string;
}

function SectionLabel({ cx, title, detail, colour, textColour, bg }: SectionLabelProps) {
  return (
    <g>
      {/* Connector line from bar to label */}
      <line
        x1={cx}
        y1={BAR_Y + BAR_H + 4}
        x2={cx}
        y2={BAR_Y + BAR_H + 20}
        stroke={colour}
        strokeWidth={1.2}
      />
      <HaloText
        x={cx}
        y={BAR_Y + BAR_H + 32}
        fill={colour}
        bg={bg}
        fontSize={12}
        textAnchor="middle"
      >
        {title}
      </HaloText>
      <HaloText
        x={cx}
        y={BAR_Y + BAR_H + 48}
        fill={textColour}
        bg={bg}
        fontSize={10}
        textAnchor="middle"
      >
        {detail}
      </HaloText>
    </g>
  );
}
