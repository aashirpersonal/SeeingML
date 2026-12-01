// Looping animation: bell curve morphs through σ = 2, 5, 9, then returns to 2.
// Phase 1 (0–0.16): σ = 2 curve draws left-to-right. Label and Area annotation appear.
// Phase 2 (0.16–0.40): Morphs smoothly to σ = 5.
// Phase 3 (0.40–0.64): Morphs smoothly to σ = 9.
// Hold (0.64–0.84): σ = 9 held for 1 s.
// Return (0.84–1.00): σ morphs back to 2.
// CYCLE_MS = 5000. Looping. Local rAF.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const CYCLE_MS = 5000;

// ── Layout ────────────────────────────────────────────────────────────────────
const VBW       = 560;
const VBH       = 280;
const PAD_L     = 50;
const PAD_R     = 30;
const BASELINE_Y = 240;
const PLOT_H    = 200; // vertical pixel range for density [0, 0.22]
const PLOT_W    = VBW - PAD_L - PAD_R; // 480

function xScale(v: number): number {
  return PAD_L + ((v + 20) / 40) * PLOT_W;
}
function yScale(d: number): number {
  return BASELINE_Y - (d / 0.22) * PLOT_H;
}

const TICKS = [-15, -10, -5, 0, 5, 10, 15];
const N_PTS = 200;
const X_PTS = Array.from({ length: N_PTS }, (_, i) => -20 + (i / (N_PTS - 1)) * 40);
const FSZ = 9;

function normalPDF(x: number, sigma: number): number {
  return Math.exp(-0.5 * (x / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
}

function computeSigma(p: number): number {
  if (p <= 0.16) return 2;
  if (p <= 0.40) return 2 + 3 * ease.inOutCubic(localProgress(0.16, 0.40, p));
  if (p <= 0.64) return 5 + 4 * ease.inOutCubic(localProgress(0.40, 0.64, p));
  if (p <= 0.84) return 9;
  return 9 - 7 * ease.inOutCubic(localProgress(0.84, 1.0, p));
}

function buildBellStroke(sigma: number, frac: number): string {
  const count = Math.max(2, Math.floor(N_PTS * frac));
  let d = '';
  for (let i = 0; i < count; i++) {
    const sx = xScale(X_PTS[i]).toFixed(1);
    const sy = yScale(normalPDF(X_PTS[i], sigma)).toFixed(1);
    if (i === 0) {
      d = `M ${sx},${sy}`;
    } else {
      const cpx = ((xScale(X_PTS[i - 1]) + xScale(X_PTS[i])) / 2).toFixed(1);
      const cpy = yScale(normalPDF(X_PTS[i - 1], sigma)).toFixed(1);
      d += ` Q ${cpx},${cpy} ${sx},${sy}`;
    }
  }
  return d;
}

function buildBellFill(sigma: number): string {
  let d = `M ${xScale(X_PTS[0]).toFixed(1)},${BASELINE_Y}`;
  d += ` L ${xScale(X_PTS[0]).toFixed(1)},${yScale(normalPDF(X_PTS[0], sigma)).toFixed(1)}`;
  for (let i = 1; i < N_PTS; i++) {
    const cpx = ((xScale(X_PTS[i - 1]) + xScale(X_PTS[i])) / 2).toFixed(1);
    const cpy = yScale(normalPDF(X_PTS[i - 1], sigma)).toFixed(1);
    const sx  = xScale(X_PTS[i]).toFixed(1);
    const sy  = yScale(normalPDF(X_PTS[i], sigma)).toFixed(1);
    d += ` Q ${cpx},${cpy} ${sx},${sy}`;
  }
  d += ` L ${xScale(X_PTS[N_PTS - 1]).toFixed(1)},${BASELINE_Y} Z`;
  return d;
}

export default function NormalSigmaComparisonFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef  = useRef<number | null>(null);
  const startRef = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current  = null;
      startRef.current = null;
      setElapsedMs(0);
      return;
    }
    function tick() {
      const now = performance.now();
      if (startRef.current === null) startRef.current = now;
      setElapsedMs((now - startRef.current) % CYCLE_MS);
      rafRef.current = requestAnimationFrame(tick);
    }
    rafRef.current = requestAnimationFrame(tick);
    return () => { if (rafRef.current !== null) cancelAnimationFrame(rafRef.current); };
  }, [animate]);

  const p      = elapsedMs / CYCLE_MS;
  const sigma  = computeSigma(p);

  // Draw-in stroke fraction: grows 0→1 during phase 1, stays 1 thereafter
  const curveFrac = p <= 0.16 ? ease.outCubic(localProgress(0, 0.16, p)) : 1;
  // Fill revealed only after draw-in completes (avoids partial-fill oddity)
  const showFill  = p > 0.16;
  const labelOp   = ease.outCubic(localProgress(0.10, 0.16, p));
  const sigLabel  = Math.round(sigma);

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* X axis */}
      <line
        x1={PAD_L} y1={BASELINE_Y} x2={VBW - PAD_R} y2={BASELINE_Y}
        stroke={colors.border} strokeWidth={1.5}
      />
      {TICKS.map(v => (
        <g key={v}>
          <line
            x1={xScale(v)} y1={BASELINE_Y - 4}
            x2={xScale(v)} y2={BASELINE_Y + 4}
            stroke={colors.textSubtle} strokeWidth={1}
          />
          <HaloText
            x={xScale(v)} y={BASELINE_Y + 14}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={FSZ} textAnchor="middle"
          >
            {v}
          </HaloText>
        </g>
      ))}

      {/* Bell fill — revealed after initial draw-in */}
      {showFill && (
        <path
          d={buildBellFill(sigma)}
          fill={colors.accent}
          fillOpacity={0.08}
          stroke="none"
        />
      )}

      {/* Bell stroke */}
      {curveFrac > 0 && (
        <path
          d={buildBellStroke(sigma, curveFrac)}
          fill="none"
          stroke={colors.accent}
          strokeWidth={2.5}
        />
      )}

      {/* σ label — top-left */}
      {labelOp > 0 && (
        <HaloText
          x={PAD_L + 10} y={38}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={FSZ + 3} textAnchor="start"
          opacity={labelOp}
        >
          {`σ = ${sigLabel}`}
        </HaloText>
      )}

      {/* Area = 1 annotation — top-right, never changes */}
      {labelOp > 0 && (
        <HaloText
          x={VBW - PAD_R - 8} y={38}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="end"
          opacity={labelOp}
        >
          Area = 1
        </HaloText>
      )}
    </svg>
  );
}
