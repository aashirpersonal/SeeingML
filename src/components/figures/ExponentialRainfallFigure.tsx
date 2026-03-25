// Exponential distribution — falling dots build a histogram with PDF overlay.
// mulberry32 seed 11. 80 samples. λ = 0.35 (mean ≈ 2.9 mm). Clamped to [0, 20].
// Phase 1 (0–0.125): axis draws.
// Phase 2 (0.125–0.625): 80 dots fall one by one into bins; bars grow.
// Phase 3 (0.625–0.875): dashed exponential PDF curve traces left-to-right.
// Phase 4 (0.875–1.0): label fades in.
// DURATION_MS = 3200. One-shot on scroll-in. Local rAF.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 3200;
const N_DOTS      = 80;
const N_BINS      = 10;
const BIN_WIDTH   = 2;   // mm
const MAX_VAL     = 20;  // mm
const LAMBDA      = 0.35;

// ── mulberry32 PRNG ───────────────────────────────────────────────────────────
function mulberry32(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6D2B79F5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ── Static pre-computed data ──────────────────────────────────────────────────
const rand11 = mulberry32(11);
const SAMPLES = Array.from({ length: N_DOTS }, () =>
  Math.min(-Math.log(Math.max(rand11(), 1e-10)) / LAMBDA, MAX_VAL),
);

const DOT_BINS = SAMPLES.map(v => Math.min(Math.floor(v / BIN_WIDTH), N_BINS - 1));

// Random x-jitter fraction [0,1) within each bin
const rand12 = mulberry32(12);
const DOT_X_FRAC = Array.from({ length: N_DOTS }, () => rand12());

// Order within bin (for landing-y stacking)
const _binOrderState = new Array(N_BINS).fill(0);
const DOT_ORDER_IN_BIN = DOT_BINS.map(bin => {
  const idx = _binOrderState[bin];
  _binOrderState[bin]++;
  return idx;
});

// Final bin counts — used to determine max bar height
const FINAL_BIN_COUNTS = new Array(N_BINS).fill(0);
DOT_BINS.forEach(bin => FINAL_BIN_COUNTS[bin]++);

// ── Layout ────────────────────────────────────────────────────────────────────
const VBW         = 560;
const VBH         = 300;
const PAD_L       = 50;
const PAD_R       = 20;
const BASELINE_Y  = 255;
const PLOT_H      = 200; // pixel height corresponding to density = LAMBDA (peak PDF)
const DOT_START_Y = 25;
const DOT_RADIUS  = 3;

const PLOT_W = VBW - PAD_L - PAD_R; // 490

// Scale PDF density to pixels: peak PDF = LAMBDA → PLOT_H pixels
const PDF_SCALE = PLOT_H / LAMBDA;

function xScaleVal(v: number): number {
  return PAD_L + (v / MAX_VAL) * PLOT_W;
}

function barLeft(bin: number): number {
  return PAD_L + (bin / N_BINS) * PLOT_W;
}

const BAR_W = PLOT_W / N_BINS - 1;

// Dot landing positions (pre-computed)
const DOT_LANDING_Y = DOT_BINS.map((_, i) => {
  const order = DOT_ORDER_IN_BIN[i];
  const barH  = (order / (N_DOTS * BIN_WIDTH)) * PDF_SCALE;
  return BASELINE_Y - DOT_RADIUS - barH;
});

const DOT_X = DOT_BINS.map((bin, i) =>
  barLeft(bin) + DOT_X_FRAC[i] * (PLOT_W / N_BINS),
);

// Dot phase timing
const DOT_P_START  = 0.125;
const DOT_SLOT     = (0.625 - 0.125) / N_DOTS;
const DOT_FALL_FRAC = 0.70;

// Pre-computed landing progress values
const P_LANDS = Array.from({ length: N_DOTS }, (_, i) =>
  DOT_P_START + i * DOT_SLOT + DOT_SLOT * DOT_FALL_FRAC,
);

// ── Exponential PDF path ──────────────────────────────────────────────────────
const N_PDF_PTS = 100;
const PDF_XS = Array.from({ length: N_PDF_PTS }, (_, i) => (i / (N_PDF_PTS - 1)) * MAX_VAL);

function buildPDFPath(frac: number): string {
  const count = Math.max(2, Math.floor(N_PDF_PTS * frac));
  let d = '';
  for (let i = 0; i < count; i++) {
    const x  = PDF_XS[i];
    const sx = xScaleVal(x).toFixed(1);
    const sy = (BASELINE_Y - LAMBDA * Math.exp(-LAMBDA * x) * PDF_SCALE).toFixed(1);
    if (i === 0) {
      d = `M ${sx},${sy}`;
    } else {
      const px  = PDF_XS[i - 1];
      const cpx = ((xScaleVal(px) + xScaleVal(x)) / 2).toFixed(1);
      const cpy = (BASELINE_Y - LAMBDA * Math.exp(-LAMBDA * px) * PDF_SCALE).toFixed(1);
      d += ` Q ${cpx},${cpy} ${sx},${sy}`;
    }
  }
  return d;
}

const TICKS_X = [0, 4, 8, 12, 16, 20];
const FSZ = 9;

// ── Component ─────────────────────────────────────────────────────────────────
export default function ExponentialRainfallFigure({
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

  const axisOp  = ease.outCubic(localProgress(0, 0.125, p));
  const pdfFrac = ease.outCubic(localProgress(0.625, 0.875, p));
  const labelOp = ease.outCubic(localProgress(0.875, 1.0,   p));

  // Current bin counts: count dots that have landed
  const currentBinCounts = new Array(N_BINS).fill(0);
  for (let i = 0; i < N_DOTS; i++) {
    if (p >= P_LANDS[i]) currentBinCounts[DOT_BINS[i]]++;
  }

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Bars — grow as dots land */}
      {FINAL_BIN_COUNTS.map((_, bin) => {
        const count = currentBinCounts[bin];
        if (count === 0) return null;
        const bh = (count / (N_DOTS * BIN_WIDTH)) * PDF_SCALE;
        return (
          <rect
            key={bin}
            x={barLeft(bin)}
            y={BASELINE_Y - bh}
            width={BAR_W}
            height={bh}
            fill={colors.accent}
            fillOpacity={0.6}
            stroke={colors.accent}
            strokeOpacity={0.9}
            strokeWidth={0.5}
          />
        );
      })}

      {/* X axis */}
      <g opacity={axisOp}>
        <line
          x1={PAD_L} y1={BASELINE_Y} x2={VBW - PAD_R} y2={BASELINE_Y}
          stroke={colors.border} strokeWidth={1.5}
        />
        {TICKS_X.map(v => (
          <g key={v}>
            <line
              x1={xScaleVal(v)} y1={BASELINE_Y - 4}
              x2={xScaleVal(v)} y2={BASELINE_Y + 4}
              stroke={colors.textSubtle} strokeWidth={1}
            />
            <HaloText
              x={xScaleVal(v)} y={BASELINE_Y + 14}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={FSZ} textAnchor="middle"
            >
              {v}
            </HaloText>
          </g>
        ))}
        <HaloText
          x={(PAD_L + VBW - PAD_R) / 2} y={VBH - 5}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={FSZ} textAnchor="middle"
        >
          Daily rainfall (mm)
        </HaloText>
      </g>

      {/* Falling dots */}
      {SAMPLES.map((_, i) => {
        const dotStart   = DOT_P_START + i * DOT_SLOT;
        const dotFallEnd = dotStart + DOT_SLOT * DOT_FALL_FRAC;
        if (p < dotStart) return null;
        const fallP = Math.min(ease.outCubic(localProgress(dotStart, dotFallEnd, p)), 1);
        const dotY  = DOT_START_Y + (DOT_LANDING_Y[i] - DOT_START_Y) * fallP;
        return (
          <circle
            key={i}
            cx={DOT_X[i]}
            cy={dotY}
            r={DOT_RADIUS}
            fill={colors.accent}
            opacity={0.7}
          />
        );
      })}

      {/* Dashed exponential PDF curve */}
      {pdfFrac > 0 && (
        <path
          d={buildPDFPath(pdfFrac)}
          fill="none"
          stroke={colors.text}
          strokeWidth={2}
          strokeDasharray="5 3"
          opacity={0.7}
        />
      )}

      {/* Label */}
      {labelOp > 0 && (
        <HaloText
          x={VBW - PAD_R - 10} y={BASELINE_Y - Math.round(PLOT_H * 0.45)}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="end"
          opacity={labelOp}
        >
          Exponential distribution
        </HaloText>
      )}
    </svg>
  );
}
