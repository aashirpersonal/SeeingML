// Two-panel comparison: top = continuous bell curve (age), bottom = categorical bars (blood type).
// Phase 1 (0→0.27): bell curve traces left to right.
// Pause (0.27→0.40).
// Phase 2 (0.40→0.60): four bars grow from baseline.
// Phase 3 (0.60→0.82): labels fade in.
// Duration: 3000ms. One-shot on scroll-in. Local rAF.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 3000;

const VBW = 560;
const VBH = 340;

// Top panel — continuous bell curve
const TOP_PAD_L    = 50;
const TOP_PAD_R    = 30;
const TOP_BASELINE = 155;
const TOP_PEAK_H   = 105; // max height of curve above baseline

const TOP_PLOT_W = VBW - TOP_PAD_L - TOP_PAD_R;
const topXScale  = (v: number) => TOP_PAD_L + ((v - 20) / 70) * TOP_PLOT_W;

function bellY(x: number): number {
  const z = (x - 55) / 12;
  return TOP_BASELINE - Math.exp(-0.5 * z * z) * TOP_PEAK_H;
}

const BELL_XS  = Array.from({ length: 60 }, (_, i) => 20 + (i / 59) * 70);
const BELL_PTS = BELL_XS.map(x => ({ sx: topXScale(x), sy: bellY(x) }));

function buildBellPath(pts: { sx: number; sy: number }[], frac: number): string {
  const count = Math.max(2, Math.floor(pts.length * frac));
  let d = `M ${pts[0].sx.toFixed(1)},${pts[0].sy.toFixed(1)}`;
  for (let i = 1; i < count; i++) {
    const cpx = ((pts[i - 1].sx + pts[i].sx) / 2).toFixed(1);
    const cpy = pts[i - 1].sy.toFixed(1);
    d += ` Q ${cpx},${cpy} ${pts[i].sx.toFixed(1)},${pts[i].sy.toFixed(1)}`;
  }
  return d;
}

// Bottom panel — categorical bars
const BOT_BASELINE = 305;
const BAR_W        = 60;
const BAR_H        = 90;
const BAR_LABELS   = ['A', 'B', 'AB', 'O'];
// 4 bars × 60px + 3 gaps × 30px = 330px; left margin = (560 − 330) / 2 = 115
const BAR_CX = [145, 235, 325, 415];

const FSZ = 9;

export default function CategoricalVsContinuousFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const [elapsed, setElapsed] = useState(0);
  const rafRef = useRef<number | null>(null);
  const t0Ref  = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      t0Ref.current  = null;
      setElapsed(0);
      return;
    }
    const tick = (now: number) => {
      if (t0Ref.current === null) t0Ref.current = now;
      const ms = now - t0Ref.current;
      if (ms >= DURATION_MS) { setElapsed(DURATION_MS); return; }
      setElapsed(ms);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => { if (rafRef.current !== null) cancelAnimationFrame(rafRef.current); };
  }, [animate]);

  const p = elapsed / DURATION_MS;

  const bellFrac = ease.inOutCubic(localProgress(0, 0.27, p));
  const barGrow  = ease.outCubic(localProgress(0.40, 0.60, p));
  const labelOp  = ease.outCubic(localProgress(0.60, 0.82, p));

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* ── Top panel ── */}
      <line
        x1={TOP_PAD_L} y1={TOP_BASELINE}
        x2={VBW - TOP_PAD_R} y2={TOP_BASELINE}
        stroke={colors.border} strokeWidth={1}
      />
      {bellFrac > 0 && (
        <path
          d={buildBellPath(BELL_PTS, bellFrac)}
          fill="none"
          stroke={colors.accent}
          strokeWidth={2.5}
          opacity={0.85}
        />
      )}
      {labelOp > 0 && (
        <HaloText
          x={VBW / 2} y={22}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="middle" opacity={labelOp}
        >
          Continuous: Age — smooth, any value valid
        </HaloText>
      )}

      {/* Panel divider */}
      <line
        x1={20} y1={172} x2={VBW - 20} y2={172}
        stroke={colors.border} strokeWidth={0.5} opacity={0.3}
      />

      {/* ── Bottom panel ── */}
      <line
        x1={60} y1={BOT_BASELINE} x2={VBW - 60} y2={BOT_BASELINE}
        stroke={colors.border} strokeWidth={1}
      />
      {BAR_CX.map((cx, i) => {
        const bh = BAR_H * barGrow;
        return (
          <g key={i}>
            {barGrow > 0 && (
              <rect
                x={cx - BAR_W / 2}
                y={BOT_BASELINE - bh}
                width={BAR_W}
                height={bh}
                fill={colors.accent}
                opacity={0.75}
              />
            )}
            {barGrow > 0.1 && (
              <HaloText
                x={cx} y={BOT_BASELINE + 14}
                fill={colors.text} bg={colors.bgSubtle}
                fontSize={FSZ + 1} textAnchor="middle"
                opacity={barGrow}
              >
                {BAR_LABELS[i]}
              </HaloText>
            )}
          </g>
        );
      })}
      {labelOp > 0 && (
        <HaloText
          x={VBW / 2} y={VBH - 8}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="middle" opacity={labelOp}
        >
          Categorical: Blood Type — discrete, no ordering, no values in between
        </HaloText>
      )}
    </svg>
  );
}
