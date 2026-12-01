// Two-panel comparison: precision-recall curve (left) and ROC curve (right)
// for the same imbalanced loan-default scenario (8% default rate on 200
// applicants). Both curves sweep threshold from 0 to 1. The PR curve is
// informative — it drops toward the base rate (0.08) as recall rises, so
// the operating trade-offs are visible. The ROC curve looks deceptively
// good because the true-negative count is enormous (184) — any classifier
// that correctly identifies most non-defaulters gets a high AUC regardless
// of how it handles the rare positive class.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2600;

const VBW = 820;
const VBH = 360;

const PANEL_W = 360;
const PANEL_H = 260;
const PANEL_Y = 50;
const PANEL_GAP = 30;
const M_IN = { top: 30, right: 20, bottom: 40, left: 48 };

// Pre-computed curve sweeping threshold from 0 to 1 on a realistic imbalanced
// classifier output. Each entry: { t, p, r, fpr } — threshold, precision,
// recall, false-positive rate. Recall (= TPR) is plotted on ROC y-axis too.
interface CurvePt { t: number; p: number; r: number; fpr: number }
const CURVE: CurvePt[] = [
  { t: 0.05, p: 0.085, r: 1.000, fpr: 0.935 },
  { t: 0.15, p: 0.114, r: 1.000, fpr: 0.677 },
  { t: 0.25, p: 0.167, r: 0.938, fpr: 0.407 },
  { t: 0.35, p: 0.242, r: 0.875, fpr: 0.239 },
  { t: 0.45, p: 0.318, r: 0.750, fpr: 0.141 },
  { t: 0.55, p: 0.440, r: 0.688, fpr: 0.076 },
  { t: 0.65, p: 0.556, r: 0.625, fpr: 0.043 },
  { t: 0.75, p: 0.667, r: 0.500, fpr: 0.022 },
  { t: 0.85, p: 0.778, r: 0.438, fpr: 0.011 },
  { t: 0.95, p: 0.875, r: 0.438, fpr: 0.005 },
];

interface PanelSpec {
  title: string;
  xLabel: string;
  yLabel: string;
  xVals: number[];
  yVals: number[];
  xDomain: [number, number];
  yDomain: [number, number];
  x0: number;
  baseline?: { y: number; label: string };
  diag?: boolean;
  auc: string;
  auclabel: string;
  footnote: string;
}

const PANELS: PanelSpec[] = [
  {
    title: 'Precision-Recall curve',
    xLabel: 'Recall',
    yLabel: 'Precision',
    xVals: CURVE.map((c) => c.r),
    yVals: CURVE.map((c) => c.p),
    xDomain: [0, 1],
    yDomain: [0, 1],
    x0: 30,
    baseline: { y: 0.08, label: 'base rate 0.08 — random guess' },
    auc: '0.42',
    auclabel: 'PR-AUC',
    footnote: 'drops toward the 8% base rate — honest picture',
  },
  {
    title: 'ROC curve',
    xLabel: 'False positive rate',
    yLabel: 'True positive rate (recall)',
    xVals: CURVE.map((c) => c.fpr),
    yVals: CURVE.map((c) => c.r),
    xDomain: [0, 1],
    yDomain: [0, 1],
    x0: 30 + PANEL_W + PANEL_GAP,
    diag: true,
    auc: '0.91',
    auclabel: 'ROC-AUC',
    footnote: 'looks great — but dominated by easy TNs',
  },
];

export default function PRROCCurveFigure({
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
  const uid = useRef(Math.random().toString(36).slice(2, 9)).current;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <defs>
        {PANELS.map((_s, i) => (
          <clipPath key={i} id={`prroc-clip-${uid}-${i}`}>
            <rect x={0} y={0} width={1000 * ease.outCubic(localProgress(i * 0.18 + 0.15, i * 0.18 + 0.7, p))} height={1000} />
          </clipPath>
        ))}
      </defs>

      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {PANELS.map((spec, i) => {
        const panelOp = ease.outCubic(localProgress(i * 0.18, i * 0.18 + 0.30, p));
        const annotOp = ease.outCubic(localProgress(i * 0.18 + 0.70, i * 0.18 + 1.0, p));

        const plotX = spec.x0 + M_IN.left;
        const plotY = PANEL_Y + M_IN.top;
        const plotW = PANEL_W - M_IN.left - M_IN.right;
        const plotH = PANEL_H - M_IN.top - M_IN.bottom;

        const toPx = (v: number, domain: [number, number], px: number, wd: number) =>
          px + ((v - domain[0]) / (domain[1] - domain[0])) * wd;

        const toXY = (xv: number, yv: number) => [
          toPx(xv, spec.xDomain, plotX, plotW),
          toPx(yv, spec.yDomain, plotY + plotH, -plotH),
        ];

        // Curve path
        const d = spec.xVals.map((xv, k) => {
          const [px, py] = toXY(xv, spec.yVals[k]);
          return `${k === 0 ? 'M' : 'L'} ${px} ${py}`;
        }).join(' ');

        return (
          <g key={i} opacity={panelOp}>
            <HaloText x={spec.x0 + PANEL_W / 2} y={32}
              fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
              {spec.title}
            </HaloText>

            <rect x={spec.x0} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

            {/* Axes */}
            <line x1={plotX} x2={plotX + plotW} y1={plotY + plotH} y2={plotY + plotH}
              stroke={colors.border} strokeWidth={1} />
            <line x1={plotX} x2={plotX} y1={plotY} y2={plotY + plotH}
              stroke={colors.border} strokeWidth={1} />

            {/* Ticks */}
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}>
                <line x1={toXY(t, 0)[0]} x2={toXY(t, 0)[0]}
                  y1={plotY + plotH} y2={plotY + plotH + 4}
                  stroke={colors.textSubtle} />
                <HaloText x={toXY(t, 0)[0]} y={plotY + plotH + 16}
                  fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="middle">
                  {t.toFixed(2)}
                </HaloText>
                <line x1={plotX - 4} x2={plotX} y1={toXY(0, t)[1]} y2={toXY(0, t)[1]}
                  stroke={colors.textSubtle} />
                <HaloText x={plotX - 8} y={toXY(0, t)[1]}
                  fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="end" dominantBaseline="middle">
                  {t.toFixed(2)}
                </HaloText>
              </g>
            ))}

            {/* Diagonal reference for ROC */}
            {spec.diag && (
              <line
                x1={toXY(0, 0)[0]} y1={toXY(0, 0)[1]}
                x2={toXY(1, 1)[0]} y2={toXY(1, 1)[1]}
                stroke={colors.textSubtle} strokeWidth={1} strokeDasharray="3 3" opacity={0.5} />
            )}

            {/* Baseline for PR */}
            {spec.baseline && (
              <line
                x1={toXY(0, spec.baseline.y)[0]} y1={toXY(0, spec.baseline.y)[1]}
                x2={toXY(1, spec.baseline.y)[0]} y2={toXY(1, spec.baseline.y)[1]}
                stroke={colors.textSubtle} strokeWidth={1} strokeDasharray="3 3" opacity={0.55} />
            )}

            {/* Curve */}
            <g clipPath={`url(#prroc-clip-${uid}-${i})`}>
              <path d={d} fill="none" stroke={colors.accent} strokeWidth={2.5} />
              {spec.xVals.map((xv, k) => {
                const [px, py] = toXY(xv, spec.yVals[k]);
                return <circle key={k} cx={px} cy={py} r={2.5} fill={colors.accent} />;
              })}
            </g>

            {/* Axis labels */}
            <HaloText x={plotX + plotW / 2} y={plotY + plotH + 32}
              fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="middle">
              {spec.xLabel}
            </HaloText>
            <g transform={`translate(${plotX - 34}, ${plotY + plotH / 2}) rotate(-90)`}>
              <HaloText x={0} y={0}
                fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="middle">
                {spec.yLabel}
              </HaloText>
            </g>

            {/* AUC badge */}
            <g opacity={annotOp}>
              <rect x={spec.x0 + PANEL_W - 95} y={PANEL_Y + 6}
                width={85} height={22} rx={3}
                fill={colors.bgSubtle} stroke={colors.accent} strokeWidth={1} />
              <text x={spec.x0 + PANEL_W - 88} y={PANEL_Y + 21}
                fontSize={10} fill={colors.textSubtle}>
                {spec.auclabel}
              </text>
              <text x={spec.x0 + PANEL_W - 40} y={PANEL_Y + 21}
                fontSize={12} fontWeight={700} fill={colors.accent}>
                {spec.auc}
              </text>
            </g>

            {/* Footnote */}
            <HaloText x={spec.x0 + PANEL_W / 2} y={PANEL_Y + PANEL_H + 22}
              fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
              {spec.footnote}
            </HaloText>
          </g>
        );
      })}
    </svg>
  );
}
