// Learning-curve diagram — training error vs validation error as the training
// set grows from 500 to 7,500 applications.
// Phase 1 (0–0.30): axes, tick labels, y-label draw in.
// Phase 2 (0.30–0.60): training error curve reveals left-to-right via clip-path.
// Phase 3 (0.60–0.90): validation error curve reveals left-to-right.
// Phase 4 (0.90–1.00): two annotations fade in — the "large gap → overfitting"
//   marker at small n and the "errors converge" marker at large n.
// Reveal via an animated clipPath rectangle that grows left-to-right; no DOM
// measurement needed.
// DURATION_MS = 3000. One-shot on scroll-in — stays at final frame after that so
// the figure never blanks while the user is still looking at it.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 3000;

const VBW = 800;
const VBH = 340;

// Plot margins
const M = { top: 40, right: 40, bottom: 60, left: 70 };
const INNER_W = VBW - M.left - M.right; // 690
const INNER_H = VBH - M.top - M.bottom; // 240

// Data: training set size vs error rate. Shape is typical of a learning curve —
// training error rises as n grows (the model can't memorise as easily), validation
// error falls as n grows (the model generalises better). They converge by the
// dataset's full size at 7,500 applications.
const POINTS: { n: number; train: number; val: number }[] = [
  { n: 500,  train: 0.04, val: 0.28 },
  { n: 1000, train: 0.06, val: 0.22 },
  { n: 2000, train: 0.08, val: 0.18 },
  { n: 3500, train: 0.10, val: 0.15 },
  { n: 5000, train: 0.11, val: 0.14 },
  { n: 7500, train: 0.12, val: 0.13 },
];

const N_DOMAIN:  [number, number] = [0, 8000];
const E_DOMAIN:  [number, number] = [0, 0.32];

const N_TICKS = [0, 2000, 4000, 6000, 8000];
const E_TICKS = [0, 0.10, 0.20, 0.30];

// Bank dataset size reference line (at 5,000)
const CURRENT_N = 5000;

const COLOR_TRAIN = '#7c6fcd'; // accent — training error
const COLOR_VAL   = '#d4904a'; // domain-5 amber — validation error

// Scale helpers
function xScale(n: number): number {
  return M.left + INNER_W * ((n - N_DOMAIN[0]) / (N_DOMAIN[1] - N_DOMAIN[0]));
}
function yScale(e: number): number {
  return M.top + INNER_H * (1 - (e - E_DOMAIN[0]) / (E_DOMAIN[1] - E_DOMAIN[0]));
}

// Build an SVG path through a series of points with a smooth Catmull-Rom-ish
// approximation using quadratic Béziers between midpoints.
function smoothPath(points: { x: number; y: number }[]): string {
  if (points.length === 0) return '';
  if (points.length === 1) return `M ${points[0].x} ${points[0].y}`;
  let d = `M ${points[0].x} ${points[0].y}`;
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    const cur  = points[i];
    const midX = (prev.x + cur.x) / 2;
    const midY = (prev.y + cur.y) / 2;
    d += ` Q ${prev.x} ${prev.y} ${midX} ${midY}`;
    if (i === points.length - 1) {
      d += ` T ${cur.x} ${cur.y}`;
    }
  }
  return d;
}

export default function LearningCurveFigure({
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

  const axesOp     = ease.outCubic(localProgress(0.00, 0.30, p));
  const trainReveal = ease.outCubic(localProgress(0.30, 0.60, p));
  const valReveal   = ease.outCubic(localProgress(0.60, 0.90, p));
  const annotOp    = ease.outCubic(localProgress(0.90, 1.00, p));

  const trainPoints = POINTS.map((d) => ({ x: xScale(d.n), y: yScale(d.train) }));
  const valPoints   = POINTS.map((d) => ({ x: xScale(d.n), y: yScale(d.val)   }));

  // Unique clip ids so multiple instances on the same page never collide.
  const uid = useRef(Math.random().toString(36).slice(2, 9)).current;
  const clipTrainId = `lcf-clip-train-${uid}`;
  const clipValId   = `lcf-clip-val-${uid}`;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <defs>
        <clipPath id={clipTrainId}>
          <rect
            x={M.left}
            y={0}
            width={INNER_W * trainReveal}
            height={VBH}
          />
        </clipPath>
        <clipPath id={clipValId}>
          <rect
            x={M.left}
            y={0}
            width={INNER_W * valReveal}
            height={VBH}
          />
        </clipPath>
      </defs>

      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Axes + ticks */}
      <g opacity={axesOp}>
        {/* X axis */}
        <line
          x1={M.left}
          x2={M.left + INNER_W}
          y1={M.top + INNER_H}
          y2={M.top + INNER_H}
          stroke={colors.border}
          strokeWidth={1}
        />
        {/* Y axis */}
        <line
          x1={M.left}
          x2={M.left}
          y1={M.top}
          y2={M.top + INNER_H}
          stroke={colors.border}
          strokeWidth={1}
        />

        {/* X ticks */}
        {N_TICKS.map((t) => (
          <g key={`xt-${t}`}>
            <line
              x1={xScale(t)}
              x2={xScale(t)}
              y1={M.top + INNER_H}
              y2={M.top + INNER_H + 4}
              stroke={colors.textSubtle}
              strokeWidth={1}
            />
            <HaloText
              x={xScale(t)}
              y={M.top + INNER_H + 18}
              fill={colors.textSubtle}
              bg={colors.bgSubtle}
              fontSize={10}
              textAnchor="middle"
            >
              {t === 0 ? '0' : `${(t / 1000).toFixed(0)}k`}
            </HaloText>
          </g>
        ))}

        {/* Y ticks */}
        {E_TICKS.map((t) => (
          <g key={`yt-${t}`}>
            <line
              x1={M.left - 4}
              x2={M.left}
              y1={yScale(t)}
              y2={yScale(t)}
              stroke={colors.textSubtle}
              strokeWidth={1}
            />
            <HaloText
              x={M.left - 8}
              y={yScale(t)}
              fill={colors.textSubtle}
              bg={colors.bgSubtle}
              fontSize={10}
              textAnchor="end"
              dominantBaseline="middle"
            >
              {`${(t * 100).toFixed(0)}%`}
            </HaloText>
          </g>
        ))}

        {/* Axis labels */}
        <HaloText
          x={M.left + INNER_W / 2}
          y={VBH - 14}
          fill={colors.textMuted}
          bg={colors.bgSubtle}
          fontSize={11}
          textAnchor="middle"
        >
          Training set size
        </HaloText>
        <g transform={`rotate(-90, 18, ${M.top + INNER_H / 2})`}>
          <HaloText
            x={18}
            y={M.top + INNER_H / 2}
            fill={colors.textMuted}
            bg={colors.bgSubtle}
            fontSize={11}
            textAnchor="middle"
          >
            Error rate
          </HaloText>
        </g>

        {/* Current dataset marker */}
        <line
          x1={xScale(CURRENT_N)}
          x2={xScale(CURRENT_N)}
          y1={M.top}
          y2={M.top + INNER_H}
          stroke={colors.textSubtle}
          strokeWidth={1}
          strokeDasharray="3 3"
        />
        <HaloText
          x={xScale(CURRENT_N)}
          y={M.top - 10}
          fill={colors.textMuted}
          bg={colors.bgSubtle}
          fontSize={10}
          textAnchor="middle"
        >
          bank dataset (n ≈ 5,000)
        </HaloText>
      </g>

      {/* Training error curve — revealed left-to-right via clip */}
      {trainReveal > 0 && (
        <g clipPath={`url(#${clipTrainId})`}>
          <path
            d={smoothPath(trainPoints)}
            stroke={COLOR_TRAIN}
            strokeWidth={2.5}
            fill="none"
          />
          {trainPoints.map((pt, i) => (
            <circle key={`tp-${i}`} cx={pt.x} cy={pt.y} r={3} fill={COLOR_TRAIN} />
          ))}
        </g>
      )}

      {/* Validation error curve — revealed after training curve */}
      {valReveal > 0 && (
        <g clipPath={`url(#${clipValId})`}>
          <path
            d={smoothPath(valPoints)}
            stroke={COLOR_VAL}
            strokeWidth={2.5}
            fill="none"
          />
          {valPoints.map((pt, i) => (
            <circle key={`vp-${i}`} cx={pt.x} cy={pt.y} r={3} fill={COLOR_VAL} />
          ))}
        </g>
      )}

      {/* Curve labels placed at the right end once both curves are fully drawn */}
      {valReveal > 0.9 && (
        <g opacity={valReveal}>
          <HaloText
            x={trainPoints[trainPoints.length - 1].x + 6}
            y={trainPoints[trainPoints.length - 1].y + 4}
            fill={COLOR_TRAIN}
            bg={colors.bgSubtle}
            fontSize={11}
            textAnchor="start"
          >
            training error
          </HaloText>
          <HaloText
            x={valPoints[valPoints.length - 1].x + 6}
            y={valPoints[valPoints.length - 1].y + 4}
            fill={COLOR_VAL}
            bg={colors.bgSubtle}
            fontSize={11}
            textAnchor="start"
          >
            validation error
          </HaloText>
        </g>
      )}

      {/* Annotations — gap at small n, convergence at large n */}
      {annotOp > 0 && (
        <g opacity={annotOp}>
          {/* Gap bracket at small n */}
          <line
            x1={xScale(500) + 16}
            x2={xScale(500) + 16}
            y1={yScale(0.04)}
            y2={yScale(0.28)}
            stroke={colors.textSubtle}
            strokeWidth={1}
          />
          <line
            x1={xScale(500) + 12}
            x2={xScale(500) + 20}
            y1={yScale(0.04)}
            y2={yScale(0.04)}
            stroke={colors.textSubtle}
            strokeWidth={1}
          />
          <line
            x1={xScale(500) + 12}
            x2={xScale(500) + 20}
            y1={yScale(0.28)}
            y2={yScale(0.28)}
            stroke={colors.textSubtle}
            strokeWidth={1}
          />
          <HaloText
            x={xScale(500) + 26}
            y={yScale(0.16)}
            fill={colors.textMuted}
            bg={colors.bgSubtle}
            fontSize={10}
            textAnchor="start"
            dominantBaseline="middle"
          >
            large gap → overfits small train set
          </HaloText>

          {/* Convergence callout at large n */}
          <HaloText
            x={xScale(6000) - 24}
            y={yScale(0.235)}
            fill={colors.textMuted}
            bg={colors.bgSubtle}
            fontSize={10}
            textAnchor="end"
          >
            errors converge → generalises
          </HaloText>
        </g>
      )}
    </svg>
  );
}
