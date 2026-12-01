// Two-panel "accuracy paradox" demonstration on 200 loan applicants with an
// 8% default rate. Left: a trivial "predict everyone repays" classifier
// achieves 92% accuracy — but it caught zero defaulters. Right: a real
// model reports 87% accuracy but correctly flags 11 of 16 defaulters.
// On headline accuracy, the trivial model wins. On every metric that
// matters, the real model wins. This is why accuracy is the wrong default
// metric for imbalanced problems.
// Animation: left panel fades in, then its bar chart pulses; right panel
// fades in after, with comparison arrows drawing last.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 820;
const VBH = 360;

const PANEL_W = 360;
const PANEL_H = 240;
const PANEL_Y = 40;

const COLOR_CAUGHT  = '#4aaa80'; // caught defaulters (true positives)
const COLOR_MISSED  = '#c45c5c'; // missed defaulters (false negatives)
const COLOR_REPAID  = '#d4904a'; // correctly classified repaid (true negatives)

interface PanelSpec {
  title: string;
  verdict: string;
  accuracy: string;
  // Breakdown of 200 applicants: correct-repaid, false-alarm, missed-default, caught-default
  tn: number; // predicted repaid, actually repaid
  fp: number; // predicted default, actually repaid
  fn: number; // predicted repaid, actually default
  tp: number; // predicted default, actually default
  color: string;
  x0: number;
}

const PANELS: PanelSpec[] = [
  {
    title: 'Model A: predicts everyone repays',
    verdict: '92% accuracy — but caught 0 of 16 defaulters',
    accuracy: '92.0%',
    tn: 184, fp: 0, fn: 16, tp: 0,
    color: '#c45c5c',
    x0: 30,
  },
  {
    title: 'Model B: real classifier',
    verdict: '87% accuracy — but caught 11 of 16 defaulters',
    accuracy: '87.5%',
    tn: 164, fp: 20, fn: 5, tp: 11,
    color: '#4aaa80',
    x0: 430,
  },
];

export default function AccuracyParadoxFigure({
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
  const panelOps = PANELS.map((_s, i) => ease.outCubic(localProgress(i * 0.22, i * 0.22 + 0.35, p)));
  const annotOp = ease.outCubic(localProgress(0.75, 1.00, p));

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {PANELS.map((spec, i) => {
        const op = panelOps[i];
        const revealBar = ease.outCubic(localProgress(i * 0.22 + 0.2, i * 0.22 + 0.55, p));
        const cx = spec.x0 + 20;
        const cy = PANEL_Y + 50;
        const barW = PANEL_W - 40;
        const barH = 42;

        const total = spec.tn + spec.fp + spec.fn + spec.tp;
        const tnW = (spec.tn / total) * barW * revealBar;
        const fpW = (spec.fp / total) * barW * revealBar;
        const fnW = (spec.fn / total) * barW * revealBar;
        const tpW = (spec.tp / total) * barW * revealBar;

        return (
          <g key={i} opacity={op}>
            <HaloText x={spec.x0 + PANEL_W / 2} y={26}
              fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
              {spec.title}
            </HaloText>

            <rect x={spec.x0} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

            {/* Accuracy readout */}
            <HaloText x={cx} y={cy - 12}
              fill={colors.text} bg={colors.bgElevated}
              fontSize={32} textAnchor="start">
              {spec.accuracy}
            </HaloText>
            <HaloText x={cx + 120} y={cy - 4}
              fill={colors.textSubtle} bg={colors.bgElevated}
              fontSize={11} textAnchor="start">
              accuracy
            </HaloText>

            {/* Stacked bar — breakdown of 200 applicants */}
            <rect x={cx} y={cy + 20} width={barW} height={barH}
              fill={colors.bgSubtle} stroke={colors.border} strokeWidth={0.75} rx={2} />
            <rect x={cx} y={cy + 20} width={tnW} height={barH}
              fill={COLOR_REPAID} opacity={0.75} />
            <rect x={cx + tnW} y={cy + 20} width={fpW} height={barH}
              fill="#d4a04a" opacity={0.5} />
            <rect x={cx + tnW + fpW} y={cy + 20} width={fnW} height={barH}
              fill={COLOR_MISSED} opacity={0.8} />
            <rect x={cx + tnW + fpW + fnW} y={cy + 20} width={tpW} height={barH}
              fill={COLOR_CAUGHT} opacity={0.8} />

            {/* Count labels inside segments — fixed dark ink on tan bar keeps >7:1 contrast in both themes */}
            {spec.tn > 20 && (
              <text x={cx + tnW / 2} y={cy + 20 + barH / 2 + 4}
                textAnchor="middle" fontSize={11} fontWeight={700} fill="#1c1714">
                {spec.tn}
              </text>
            )}
            {spec.fp > 10 && (
              <text x={cx + tnW + fpW / 2} y={cy + 20 + barH / 2 + 4}
                textAnchor="middle" fontSize={11} fontWeight={600} fill={colors.text}>
                {spec.fp}
              </text>
            )}
            {spec.fn > 4 && (
              <text x={cx + tnW + fpW + fnW / 2} y={cy + 20 + barH / 2 + 4}
                textAnchor="middle" fontSize={11} fontWeight={700} fill={colors.text}>
                {spec.fn}
              </text>
            )}
            {spec.tp > 4 && (
              <text x={cx + tnW + fpW + fnW + tpW / 2} y={cy + 20 + barH / 2 + 4}
                textAnchor="middle" fontSize={11} fontWeight={700} fill={colors.text}>
                {spec.tp}
              </text>
            )}

            {/* Breakdown key below bar */}
            <g transform={`translate(${cx}, ${cy + 80})`}>
              <circle cx={0} cy={0} r={4} fill={COLOR_REPAID} />
              <text x={8} y={3} fontSize={9} fill={colors.textMuted}>correct approve</text>
              <circle cx={95} cy={0} r={4} fill="#d4a04a" />
              <text x={103} y={3} fontSize={9} fill={colors.textMuted}>false alarm</text>
              <circle cx={180} cy={0} r={4} fill={COLOR_MISSED} />
              <text x={188} y={3} fontSize={9} fill={colors.textMuted}>missed default</text>
              <circle cx={280} cy={0} r={4} fill={COLOR_CAUGHT} />
              <text x={288} y={3} fontSize={9} fill={colors.textMuted}>caught default</text>
            </g>

            {/* Verdict below panel */}
            <HaloText x={spec.x0 + PANEL_W / 2} y={PANEL_Y + PANEL_H + 22}
              fill={spec.color} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
              {spec.verdict}
            </HaloText>
          </g>
        );
      })}

      {/* Bottom annotation */}
      {annotOp > 0 && (
        <g opacity={annotOp}>
          <HaloText x={VBW / 2} y={VBH - 8}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            Headline accuracy rewards predicting the majority. For 8%-default loans, 92% is trivial and useless.
          </HaloText>
        </g>
      )}
    </svg>
  );
}
