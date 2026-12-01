// Two-panel: left = normal (temperature, μ=12, σ=5), right = exponential (rainfall, λ=0.35).
// Left panel highlights the x<0 region in data-vis red — negative values the model assigns
// probability to, even though the model is appropriate for temperature.
// Phase 1 (0–0.1875): both panels fade in.
// Phase 2 (0.1875–0.4375): left bell curve traces.
// Phase 3 (0.4375–0.6875): right exponential curve traces.
// Phase 4 (0.6875–0.8125): panel labels appear.
// Phase 5 (0.8125–1.0): red region, dashed zero-line, and annotation highlight.
// DURATION_MS = 3200. One-shot on scroll-in. Local rAF.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 3200;
const RED = '#e05c5c'; // data-vis red — only hardcoded hex permitted in figures

// ── Layout ────────────────────────────────────────────────────────────────────
// ViewBox: 780 × 300. Two panels each 360px wide, 60px gap.
const VBW = 780;
const VBH = 300;

// Left panel [0, 360]
const L_PAD_L  = 48;
const L_PAD_R  = 12;
const L_LEFT   = 0;
const L_RIGHT  = 360;
const L_PLOT_L = L_LEFT + L_PAD_L;       // 48
const L_PLOT_R = L_RIGHT - L_PAD_R;      // 348
const L_PLOT_W = L_PLOT_R - L_PLOT_L;    // 300

// Right panel [420, 780]
const R_LEFT   = 420;
const R_RIGHT  = VBW;
const R_PAD_L  = 20;
const R_PAD_R  = 20;
const R_PLOT_L = R_LEFT + R_PAD_L;       // 440
const R_PLOT_R = R_RIGHT - R_PAD_R;      // 760
const R_PLOT_W = R_PLOT_R - R_PLOT_L;    // 320

const BASELINE_Y = 255;
const PLOT_H     = 200; // shared vertical pixel range

// Divider x
const DIVIDER_X = (L_RIGHT + R_LEFT) / 2; // 390

// ── Left panel (normal, temperature) ─────────────────────────────────────────
// x domain: [-10, 35]  y domain: [0, 0.09]
const L_X_MIN = -10;
const L_X_MAX = 35;
const L_Y_MAX = 0.09;

function lxScale(v: number): number {
  return L_PLOT_L + ((v - L_X_MIN) / (L_X_MAX - L_X_MIN)) * L_PLOT_W;
}
function lyScale(d: number): number {
  return BASELINE_Y - (d / L_Y_MAX) * PLOT_H;
}

const TEMP_MU    = 12;
const TEMP_SIGMA = 5;
const L_N_PTS    = 200;
const L_X_PTS    = Array.from({ length: L_N_PTS }, (_, i) =>
  L_X_MIN + (i / (L_N_PTS - 1)) * (L_X_MAX - L_X_MIN),
);

function normalPDF(x: number, mu: number, sigma: number): number {
  return Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
}

function buildLeftBellStroke(frac: number): string {
  const count = Math.max(2, Math.floor(L_N_PTS * frac));
  let d = '';
  for (let i = 0; i < count; i++) {
    const sx = lxScale(L_X_PTS[i]).toFixed(1);
    const sy = lyScale(normalPDF(L_X_PTS[i], TEMP_MU, TEMP_SIGMA)).toFixed(1);
    if (i === 0) {
      d = `M ${sx},${sy}`;
    } else {
      const cpx = ((lxScale(L_X_PTS[i - 1]) + lxScale(L_X_PTS[i])) / 2).toFixed(1);
      const cpy = lyScale(normalPDF(L_X_PTS[i - 1], TEMP_MU, TEMP_SIGMA)).toFixed(1);
      d += ` Q ${cpx},${cpy} ${sx},${sy}`;
    }
  }
  return d;
}

function buildLeftBellFill(): string {
  let d = `M ${lxScale(L_X_PTS[0]).toFixed(1)},${BASELINE_Y}`;
  d += ` L ${lxScale(L_X_PTS[0]).toFixed(1)},${lyScale(normalPDF(L_X_PTS[0], TEMP_MU, TEMP_SIGMA)).toFixed(1)}`;
  for (let i = 1; i < L_N_PTS; i++) {
    const cpx = ((lxScale(L_X_PTS[i - 1]) + lxScale(L_X_PTS[i])) / 2).toFixed(1);
    const cpy = lyScale(normalPDF(L_X_PTS[i - 1], TEMP_MU, TEMP_SIGMA)).toFixed(1);
    const sx  = lxScale(L_X_PTS[i]).toFixed(1);
    const sy  = lyScale(normalPDF(L_X_PTS[i], TEMP_MU, TEMP_SIGMA)).toFixed(1);
    d += ` Q ${cpx},${cpy} ${sx},${sy}`;
  }
  d += ` L ${lxScale(L_X_PTS[L_N_PTS - 1]).toFixed(1)},${BASELINE_Y} Z`;
  return d;
}

// Red region: bell curve area for x < 0 (temperature below zero)
// x points from L_X_MIN (-10) up to 0
const L_RED_X_MAX = 0;
const L_RED_PTS   = L_X_PTS.filter(x => x <= L_RED_X_MAX);

function buildRedRegionPath(): string {
  if (L_RED_PTS.length < 2) return '';
  let d = `M ${lxScale(L_RED_PTS[0]).toFixed(1)},${BASELINE_Y}`;
  d += ` L ${lxScale(L_RED_PTS[0]).toFixed(1)},${lyScale(normalPDF(L_RED_PTS[0], TEMP_MU, TEMP_SIGMA)).toFixed(1)}`;
  for (let i = 1; i < L_RED_PTS.length; i++) {
    const cpx = ((lxScale(L_RED_PTS[i - 1]) + lxScale(L_RED_PTS[i])) / 2).toFixed(1);
    const cpy = lyScale(normalPDF(L_RED_PTS[i - 1], TEMP_MU, TEMP_SIGMA)).toFixed(1);
    const sx  = lxScale(L_RED_PTS[i]).toFixed(1);
    const sy  = lyScale(normalPDF(L_RED_PTS[i], TEMP_MU, TEMP_SIGMA)).toFixed(1);
    d += ` Q ${cpx},${cpy} ${sx},${sy}`;
  }
  const lastX = L_RED_PTS[L_RED_PTS.length - 1];
  d += ` L ${lxScale(lastX).toFixed(1)},${BASELINE_Y} Z`;
  return d;
}

const X_ZERO_L = lxScale(0); // x-pixel position of temperature = 0°C

// ── Right panel (exponential, rainfall) ──────────────────────────────────────
// x domain: [0, 20]  y domain: [0, 0.40]
const R_X_MAX = 20;
const R_Y_MAX = 0.40;
const RAIN_LAMBDA = 0.35;

function rxScale(v: number): number {
  return R_PLOT_L + (v / R_X_MAX) * R_PLOT_W;
}
function ryScale(d: number): number {
  return BASELINE_Y - (d / R_Y_MAX) * PLOT_H;
}

const R_N_PTS = 200;
const R_X_PTS = Array.from({ length: R_N_PTS }, (_, i) => (i / (R_N_PTS - 1)) * R_X_MAX);

function buildRightExpStroke(frac: number): string {
  const count = Math.max(2, Math.floor(R_N_PTS * frac));
  let d = '';
  for (let i = 0; i < count; i++) {
    const x  = R_X_PTS[i];
    const sx = rxScale(x).toFixed(1);
    const sy = ryScale(RAIN_LAMBDA * Math.exp(-RAIN_LAMBDA * x)).toFixed(1);
    if (i === 0) {
      d = `M ${sx},${sy}`;
    } else {
      const px  = R_X_PTS[i - 1];
      const cpx = ((rxScale(px) + rxScale(x)) / 2).toFixed(1);
      const cpy = ryScale(RAIN_LAMBDA * Math.exp(-RAIN_LAMBDA * px)).toFixed(1);
      d += ` Q ${cpx},${cpy} ${sx},${sy}`;
    }
  }
  return d;
}

function buildRightExpFill(): string {
  let d = `M ${rxScale(R_X_PTS[0]).toFixed(1)},${BASELINE_Y}`;
  d += ` L ${rxScale(R_X_PTS[0]).toFixed(1)},${ryScale(RAIN_LAMBDA).toFixed(1)}`;
  for (let i = 1; i < R_N_PTS; i++) {
    const x   = R_X_PTS[i];
    const px  = R_X_PTS[i - 1];
    const cpx = ((rxScale(px) + rxScale(x)) / 2).toFixed(1);
    const cpy = ryScale(RAIN_LAMBDA * Math.exp(-RAIN_LAMBDA * px)).toFixed(1);
    const sx  = rxScale(x).toFixed(1);
    const sy  = ryScale(RAIN_LAMBDA * Math.exp(-RAIN_LAMBDA * x)).toFixed(1);
    d += ` Q ${cpx},${cpy} ${sx},${sy}`;
  }
  d += ` L ${rxScale(R_X_PTS[R_N_PTS - 1]).toFixed(1)},${BASELINE_Y} Z`;
  return d;
}

const RED_FILL_PATH   = buildRedRegionPath();
const LEFT_FILL_PATH  = buildLeftBellFill();
const RIGHT_FILL_PATH = buildRightExpFill();

const FSZ = 9;

// ── Component ─────────────────────────────────────────────────────────────────
export default function NormalVsExponentialFigure({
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

  const panelOp      = ease.outCubic(localProgress(0,      0.1875, p));
  const leftFrac     = ease.inOutCubic(localProgress(0.1875, 0.4375, p));
  const rightFrac    = ease.inOutCubic(localProgress(0.4375, 0.6875, p));
  const labelOp      = ease.outCubic(localProgress(0.6875, 0.8125, p));
  const redOp        = ease.outCubic(localProgress(0.8125, 1.0,    p));
  // Dashed zero line grows from baseline upward
  const zeroDashOp   = ease.outCubic(localProgress(0.8125, 1.0,    p));

  const showLeftFill  = leftFrac  >= 1;
  const showRightFill = rightFrac >= 1;

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* ── Panel backgrounds ── */}
      <rect
        x={L_LEFT} y={0} width={L_RIGHT - L_LEFT} height={VBH}
        fill={colors.bg} opacity={panelOp * 0.5}
      />
      <rect
        x={R_LEFT} y={0} width={R_RIGHT - R_LEFT} height={VBH}
        fill={colors.bg} opacity={panelOp * 0.5}
      />

      {/* ── Divider ── */}
      <line
        x1={DIVIDER_X} y1={20} x2={DIVIDER_X} y2={VBH - 20}
        stroke={colors.border} strokeWidth={1} opacity={0.4 * panelOp}
      />

      {/* ══════════════════════════════════════════
          LEFT PANEL — Temperature (Normal)
          ══════════════════════════════════════════ */}

      {/* X axis */}
      <g opacity={panelOp}>
        <line
          x1={L_PLOT_L} y1={BASELINE_Y} x2={L_PLOT_R} y2={BASELINE_Y}
          stroke={colors.border} strokeWidth={1.5}
        />
        {[-10, 0, 10, 20, 30].map(v => (
          <g key={v}>
            <line
              x1={lxScale(v)} y1={BASELINE_Y - 4}
              x2={lxScale(v)} y2={BASELINE_Y + 4}
              stroke={colors.textSubtle} strokeWidth={1}
            />
            <HaloText
              x={lxScale(v)} y={BASELINE_Y + 14}
              fill={colors.textSubtle} bg={colors.bg}
              fontSize={FSZ} textAnchor="middle"
            >
              {v}°
            </HaloText>
          </g>
        ))}
      </g>

      {/* Left bell fill */}
      {showLeftFill && (
        <path
          d={LEFT_FILL_PATH}
          fill={colors.accent}
          fillOpacity={0.12}
          stroke="none"
          opacity={panelOp}
        />
      )}

      {/* Left bell stroke */}
      {leftFrac > 0 && (
        <path
          d={buildLeftBellStroke(leftFrac)}
          fill="none"
          stroke={colors.accent}
          strokeWidth={2.5}
          opacity={panelOp}
        />
      )}

      {/* ── Red region: x < 0 (negative temperatures) ── */}
      {redOp > 0 && RED_FILL_PATH && (
        <path
          d={RED_FILL_PATH}
          fill={RED}
          fillOpacity={0.25 * redOp}
          stroke="none"
        />
      )}

      {/* Dashed vertical line at x = 0 */}
      {zeroDashOp > 0 && (
        <line
          x1={X_ZERO_L} y1={BASELINE_Y}
          x2={X_ZERO_L} y2={BASELINE_Y - PLOT_H * 0.7}
          stroke={colors.textMuted}
          strokeWidth={1.5}
          strokeDasharray="4 3"
          opacity={zeroDashOp}
        />
      )}

      {/* Red label */}
      {redOp > 0 && (
        <HaloText
          x={X_ZERO_L - 6} y={BASELINE_Y - PLOT_H * 0.25}
          fill={RED} bg={colors.bgSubtle}
          fontSize={FSZ - 1} textAnchor="end"
          opacity={redOp}
        >
          assigns probability
        </HaloText>
      )}
      {redOp > 0 && (
        <HaloText
          x={X_ZERO_L - 6} y={BASELINE_Y - PLOT_H * 0.25 + 11}
          fill={RED} bg={colors.bgSubtle}
          fontSize={FSZ - 1} textAnchor="end"
          opacity={redOp}
        >
          to negative values
        </HaloText>
      )}

      {/* Left panel label */}
      {labelOp > 0 && (
        <HaloText
          x={(L_PLOT_L + L_PLOT_R) / 2} y={24}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="middle"
          opacity={labelOp}
        >
          Temperature — symmetric
        </HaloText>
      )}
      {labelOp > 0 && (
        <HaloText
          x={(L_PLOT_L + L_PLOT_R) / 2} y={VBH - 10}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={FSZ - 1} textAnchor="middle"
          opacity={labelOp}
        >
          Days above and below average equally common
        </HaloText>
      )}

      {/* ══════════════════════════════════════════
          RIGHT PANEL — Rainfall (Exponential)
          ══════════════════════════════════════════ */}

      {/* X axis */}
      <g opacity={panelOp}>
        <line
          x1={R_PLOT_L} y1={BASELINE_Y} x2={R_PLOT_R} y2={BASELINE_Y}
          stroke={colors.border} strokeWidth={1.5}
        />
        {[0, 5, 10, 15, 20].map(v => (
          <g key={v}>
            <line
              x1={rxScale(v)} y1={BASELINE_Y - 4}
              x2={rxScale(v)} y2={BASELINE_Y + 4}
              stroke={colors.textSubtle} strokeWidth={1}
            />
            <HaloText
              x={rxScale(v)} y={BASELINE_Y + 14}
              fill={colors.textSubtle} bg={colors.bg}
              fontSize={FSZ} textAnchor="middle"
            >
              {v}
            </HaloText>
          </g>
        ))}
      </g>

      {/* Right exponential fill */}
      {showRightFill && (
        <path
          d={RIGHT_FILL_PATH}
          fill={colors.textMuted}
          fillOpacity={0.12}
          stroke="none"
          opacity={panelOp}
        />
      )}

      {/* Right exponential stroke */}
      {rightFrac > 0 && (
        <path
          d={buildRightExpStroke(rightFrac)}
          fill="none"
          stroke={colors.textMuted}
          strokeWidth={2.5}
          opacity={panelOp}
        />
      )}

      {/* Right panel label */}
      {labelOp > 0 && (
        <HaloText
          x={(R_PLOT_L + R_PLOT_R) / 2} y={24}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="middle"
          opacity={labelOp}
        >
          Rainfall — right-skewed
        </HaloText>
      )}
      {labelOp > 0 && (
        <HaloText
          x={(R_PLOT_L + R_PLOT_R) / 2} y={VBH - 10}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={FSZ - 1} textAnchor="middle"
          opacity={labelOp}
        >
          Most days near zero, rare heavy events
        </HaloText>
      )}
    </svg>
  );
}
