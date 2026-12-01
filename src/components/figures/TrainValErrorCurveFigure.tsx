// Classic train/val error curves as model complexity (polynomial degree) grows.
// Training error falls monotonically — the model can always fit the training
// data better with more capacity. Validation error is U-shaped: it falls as the
// model captures real structure, then rises as the model starts memorising noise.
// The sweet spot — minimum val error — is the "right" model complexity.
// Pre-computed curves from the same dataset the playground uses.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';
import { polyfit, polyval, mse } from '@lib/engines/browser-math';

const DURATION_MS = 2800;

const VBW = 800;
const VBH = 340;
const M = { top: 40, right: 120, bottom: 60, left: 70 };
const INNER_W = VBW - M.left - M.right;
const INNER_H = VBH - M.top - M.bottom;

// Generate the same training / validation data as the playground uses, then
// fit polynomials of each degree and store the resulting MSEs.
function mulberry32(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rand: () => number): number {
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const trueFn = (x: number) => 0.55 * Math.sin(1.8 * x) + 0.18 * x;
const NOISE = 0.2;
const N_TRAIN = 24;

function buildTrainingSet(): [number[], number[]] {
  const rand = mulberry32(42);
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < N_TRAIN; i++) {
    const x = -2.2 + (i + 0.5) / N_TRAIN * 4.4;
    xs.push(x);
    ys.push(trueFn(x) + gauss(rand) * NOISE);
  }
  return [xs, ys];
}

function buildValSet(): [number[], number[]] {
  const rand = mulberry32(7);
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < 30; i++) {
    const x = -2.2 + (i + 0.5) / 30 * 4.4;
    xs.push(x);
    ys.push(trueFn(x) + gauss(rand) * NOISE);
  }
  return [xs, ys];
}

const [TRAIN_X, TRAIN_Y] = buildTrainingSet();
const [VAL_X, VAL_Y] = buildValSet();

const DEGREES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14];
const CURVES = DEGREES.map((d) => {
  const coefs = polyfit(TRAIN_X, TRAIN_Y, d);
  const trainPred = TRAIN_X.map((x) => polyval(coefs, x));
  const valPred = VAL_X.map((x) => polyval(coefs, x));
  return {
    d,
    trainMSE: mse(trainPred, TRAIN_Y),
    valMSE: mse(valPred, VAL_Y),
  };
});

// Find the sweet spot — minimum validation MSE
const BEST_IDX = CURVES.reduce((best, c, i) => c.valMSE < CURVES[best].valMSE ? i : best, 0);
const BEST_DEGREE = CURVES[BEST_IDX].d;

const D_DOMAIN: [number, number] = [1, 14];
// Clamp validation errors to keep the chart readable — at degree 14 the MSE can
// explode off-scale. We cap at 1.0 and label that segment "extrapolating".
const Y_DOMAIN: [number, number] = [0, 0.5];

function xScale(d: number): number {
  return M.left + INNER_W * ((d - D_DOMAIN[0]) / (D_DOMAIN[1] - D_DOMAIN[0]));
}
function yScale(v: number): number {
  return M.top + INNER_H * (1 - Math.max(0, Math.min(1, v / Y_DOMAIN[1])));
}

function buildPath(points: { d: number; v: number }[]): string {
  if (points.length === 0) return '';
  let d = `M ${xScale(points[0].d)} ${yScale(points[0].v)}`;
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    const cur  = points[i];
    const midX = (xScale(prev.d) + xScale(cur.d)) / 2;
    const midY = (yScale(prev.v) + yScale(cur.v)) / 2;
    d += ` Q ${xScale(prev.d)} ${yScale(prev.v)} ${midX} ${midY}`;
    if (i === points.length - 1) d += ` T ${xScale(cur.d)} ${yScale(cur.v)}`;
  }
  return d;
}

export default function TrainValErrorCurveFigure({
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
  const axesOp = ease.outCubic(localProgress(0.00, 0.25, p));
  const trainReveal = ease.outCubic(localProgress(0.25, 0.60, p));
  const valReveal = ease.outCubic(localProgress(0.55, 0.88, p));
  const annotOp = ease.outCubic(localProgress(0.88, 1.00, p));

  const uid = useRef(Math.random().toString(36).slice(2, 9)).current;
  const trainPoints = CURVES.map(({ d, trainMSE }) => ({ d, v: trainMSE }));
  const valPoints = CURVES.map(({ d, valMSE }) => ({ d, v: valMSE }));

  const COLOR_TRAIN = colors.accent;
  const COLOR_VAL   = '#d4904a';

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <defs>
        <clipPath id={`tvec-clip-train-${uid}`}>
          <rect x={M.left} y={0} width={INNER_W * trainReveal + 4} height={VBH} />
        </clipPath>
        <clipPath id={`tvec-clip-val-${uid}`}>
          <rect x={M.left} y={0} width={INNER_W * valReveal + 4} height={VBH} />
        </clipPath>
      </defs>

      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      <g opacity={axesOp}>
        <line x1={M.left} x2={M.left + INNER_W} y1={M.top + INNER_H} y2={M.top + INNER_H}
          stroke={colors.border} strokeWidth={1} />
        <line x1={M.left} x2={M.left} y1={M.top} y2={M.top + INNER_H}
          stroke={colors.border} strokeWidth={1} />

        {[1, 3, 5, 7, 9, 11, 14].map((d) => (
          <g key={d}>
            <line x1={xScale(d)} x2={xScale(d)} y1={M.top + INNER_H} y2={M.top + INNER_H + 4}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(d)} y={M.top + INNER_H + 18}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              {String(d)}
            </HaloText>
          </g>
        ))}
        {[0, 0.1, 0.2, 0.3, 0.4, 0.5].map((t) => (
          <g key={t}>
            <line x1={M.left - 4} x2={M.left} y1={yScale(t)} y2={yScale(t)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={M.left - 8} y={yScale(t)}
              fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="end" dominantBaseline="middle">
              {t.toFixed(2)}
            </HaloText>
          </g>
        ))}

        <HaloText x={M.left + INNER_W / 2} y={VBH - 14}
          fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
          Model complexity (polynomial degree)
        </HaloText>
        <g transform={`rotate(-90, 18, ${M.top + INNER_H / 2})`}>
          <HaloText x={18} y={M.top + INNER_H / 2}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            Mean squared error
          </HaloText>
        </g>
      </g>

      {/* Training-error curve */}
      {trainReveal > 0 && (
        <g clipPath={`url(#tvec-clip-train-${uid})`}>
          <path d={buildPath(trainPoints)} stroke={COLOR_TRAIN} strokeWidth={2.5} fill="none" />
          {trainPoints.map((pt) => (
            <circle key={`tr-${pt.d}`} cx={xScale(pt.d)} cy={yScale(pt.v)} r={3} fill={COLOR_TRAIN} />
          ))}
        </g>
      )}

      {/* Validation-error curve */}
      {valReveal > 0 && (
        <g clipPath={`url(#tvec-clip-val-${uid})`}>
          <path d={buildPath(valPoints)} stroke={COLOR_VAL} strokeWidth={2.5} fill="none" />
          {valPoints.map((pt) => (
            <circle key={`va-${pt.d}`} cx={xScale(pt.d)} cy={yScale(pt.v)} r={3} fill={COLOR_VAL} />
          ))}
        </g>
      )}

      {/* Legend (right of plot) */}
      {annotOp > 0 && (
        <g opacity={annotOp}>
          <circle cx={M.left + INNER_W + 14} cy={M.top + 10} r={5} fill={COLOR_TRAIN} />
          <HaloText x={M.left + INNER_W + 24} y={M.top + 14}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="start">
            Training error
          </HaloText>
          <circle cx={M.left + INNER_W + 14} cy={M.top + 34} r={5} fill={COLOR_VAL} />
          <HaloText x={M.left + INNER_W + 24} y={M.top + 38}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="start">
            Validation error
          </HaloText>

          {/* Sweet-spot marker */}
          <line
            x1={xScale(BEST_DEGREE)} x2={xScale(BEST_DEGREE)}
            y1={M.top} y2={M.top + INNER_H}
            stroke={colors.text} strokeWidth={1.25} strokeDasharray="4 3" opacity={0.75}
          />
          <HaloText x={xScale(BEST_DEGREE)} y={M.top - 10}
            fill={colors.text} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            {`sweet spot — degree ${BEST_DEGREE}`}
          </HaloText>

          {/* Underfit region */}
          <HaloText x={xScale(2)} y={M.top + INNER_H * 0.35}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
            underfit
          </HaloText>
          {/* Overfit region */}
          <HaloText x={xScale(12)} y={M.top + INNER_H * 0.20}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
            overfit
          </HaloText>
        </g>
      )}
    </svg>
  );
}
