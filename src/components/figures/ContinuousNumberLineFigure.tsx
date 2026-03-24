// Patient ages on a continuous number line.
// Phase 1 (0→0.10): axis + ticks fade in.
// Phase 2 (0.10→0.55): 60 dots fall one by one from above onto the line.
// Phase 3 (0.55→0.80): KDE curve traces left to right.
// Phase 4 (0.80→0.95): label fades in.
// Duration: 4500ms. One-shot on scroll-in. Local rAF.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 4500;
const N_DOTS = 60;

// mulberry32 PRNG (seed 5)
function mulberry32(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Box-Muller normal samples, bounded [lo, hi]
function normalSamples(
  rand: () => number, n: number,
  mean: number, std: number,
  lo: number, hi: number,
): number[] {
  const result: number[] = [];
  while (result.length < n) {
    const u1 = Math.max(rand(), 1e-10);
    const u2 = rand();
    const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const v = mean + std * z;
    if (v >= lo && v <= hi) result.push(v);
  }
  return result;
}

const AGES = normalSamples(mulberry32(5), N_DOTS, 60, 15, 18, 95);

// Layout
const VBW    = 560;
const VBH    = 200;
const PAD_L  = 44;
const PAD_R  = 22;
const LINE_Y = 148;
const DOT_START_Y = 28;
const PLOT_W = VBW - PAD_L - PAD_R;

const xScale = (v: number) => PAD_L + (v / 100) * PLOT_W;

// Gaussian KDE
function gaussianKDE(data: number[], bw: number, xs: number[]): number[] {
  const inv = 1 / (data.length * bw * Math.sqrt(2 * Math.PI));
  return xs.map(x =>
    inv * data.reduce((s, xi) => {
      const z = (x - xi) / bw;
      return s + Math.exp(-0.5 * z * z);
    }, 0),
  );
}

const KDE_XS  = Array.from({ length: 80 }, (_, i) => (i / 79) * 100);
const KDE_YS  = gaussianKDE(AGES, 8, KDE_XS);
const KDE_MAX = Math.max(...KDE_YS);
const KDE_H   = 100; // max px above LINE_Y

const KDE_PTS = KDE_XS.map((x, i) => ({
  sx: xScale(x),
  sy: LINE_Y - (KDE_YS[i] / KDE_MAX) * KDE_H,
}));

function buildKDEPath(pts: { sx: number; sy: number }[], frac: number): string {
  const count = Math.max(2, Math.floor(pts.length * frac));
  let d = `M ${pts[0].sx.toFixed(1)},${pts[0].sy.toFixed(1)}`;
  for (let i = 1; i < count; i++) {
    const cpx = ((pts[i - 1].sx + pts[i].sx) / 2).toFixed(1);
    const cpy = pts[i - 1].sy.toFixed(1);
    d += ` Q ${cpx},${cpy} ${pts[i].sx.toFixed(1)},${pts[i].sy.toFixed(1)}`;
  }
  return d;
}

// Dot phase timing
const DOT_P_START  = 0.10;
const DOT_SLOT     = 0.45 / N_DOTS;
const DOT_FALL_FRAC = 0.70;

const TICKS = [0, 20, 40, 60, 80, 100];
const FSZ   = 9;

export default function ContinuousNumberLineFigure({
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

  const axisOp  = ease.outCubic(localProgress(0, 0.10, p));
  const kdeFrac = ease.inOutCubic(localProgress(0.55, 0.80, p));
  const labelOp = ease.outCubic(localProgress(0.80, 0.95, p));

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Axis */}
      <g opacity={axisOp}>
        <line x1={PAD_L} y1={LINE_Y} x2={VBW - PAD_R} y2={LINE_Y}
          stroke={colors.border} strokeWidth={1.5} />
        {TICKS.map(v => (
          <g key={v}>
            <line
              x1={xScale(v)} y1={LINE_Y - 4}
              x2={xScale(v)} y2={LINE_Y + 4}
              stroke={colors.textSubtle} strokeWidth={1}
            />
            <HaloText
              x={xScale(v)} y={LINE_Y + 14}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={FSZ} textAnchor="middle"
            >
              {v}
            </HaloText>
          </g>
        ))}
        <HaloText
          x={(PAD_L + VBW - PAD_R) / 2} y={VBH - 6}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={FSZ} textAnchor="middle"
        >
          Age (years)
        </HaloText>
      </g>

      {/* Dots falling */}
      {AGES.map((age, i) => {
        const dotStart   = DOT_P_START + i * DOT_SLOT;
        const dotFallEnd = dotStart + DOT_SLOT * DOT_FALL_FRAC;
        if (p < dotStart) return null;
        const fallP = ease.outCubic(localProgress(dotStart, dotFallEnd, p));
        const dotX  = xScale(age);
        const dotY  = DOT_START_Y + (LINE_Y - DOT_START_Y) * fallP;
        return (
          <circle key={i} cx={dotX} cy={dotY} r={4}
            fill={colors.accent} opacity={0.7} />
        );
      })}

      {/* KDE curve */}
      {kdeFrac > 0 && (
        <path
          d={buildKDEPath(KDE_PTS, kdeFrac)}
          fill="none"
          stroke={colors.accent}
          strokeWidth={2}
          opacity={0.85}
        />
      )}

      {/* Label */}
      {labelOp > 0 && (
        <HaloText
          x={(PAD_L + VBW - PAD_R) / 2} y={DOT_START_Y - 4}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="middle" opacity={labelOp}
        >
          Continuous: smooth, no gaps
        </HaloText>
      )}
    </svg>
  );
}
