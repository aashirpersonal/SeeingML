// Two-panel comparison: the same degree-12 polynomial fit to the same noisy
// training data, with and without L2 (ridge) regularisation. Without
// regularisation the fit wiggles wildly through every noise spike. With a
// modest ridge penalty (λ = 0.4), the coefficients shrink and the curve
// recovers a smoother shape that tracks the true underlying function closely.
// This is the operational answer to "my model is overfitting" — before
// reducing degree, try regularisation.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';
import { polyfit, polyval } from '@lib/engines/browser-math';

const DURATION_MS = 2600;

const VBW = 820;
const VBH = 360;

const PANEL_W = 360;
const PANEL_H = 260;
const PANEL_Y = 50;
const PANEL_GAP = 20;

const X_DOMAIN: [number, number] = [-2.2, 2.2];
const Y_DOMAIN: [number, number] = [-1.5, 1.5];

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
const NOISE = 0.22;
const N_POINTS = 20;

const POINTS: [number, number][] = (() => {
  const rand = mulberry32(42);
  const pts: [number, number][] = [];
  for (let i = 0; i < N_POINTS; i++) {
    const x = X_DOMAIN[0] + (i + 0.5) / N_POINTS * (X_DOMAIN[1] - X_DOMAIN[0]);
    pts.push([x, trueFn(x) + gauss(rand) * NOISE]);
  }
  return pts;
})();
const xs = POINTS.map(([x]) => x);
const ys = POINTS.map(([, y]) => y);

const DEGREE = 12;
const COEFS_UNREG = polyfit(xs, ys, DEGREE, 0);
const COEFS_REG   = polyfit(xs, ys, DEGREE, 0.4);

function panelX(i: number): number {
  return 30 + i * (PANEL_W + PANEL_GAP);
}
function dx(x: number, px0: number): number {
  return px0 + 16 + ((x - X_DOMAIN[0]) / (X_DOMAIN[1] - X_DOMAIN[0])) * (PANEL_W - 32);
}
function dy(y: number, py0: number): number {
  return py0 + 16 + (1 - (y - Y_DOMAIN[0]) / (Y_DOMAIN[1] - Y_DOMAIN[0])) * (PANEL_H - 32);
}
const clampY = (y: number) => Math.max(Y_DOMAIN[0], Math.min(Y_DOMAIN[1], y));

function curvePath(coefs: number[], x0: number): string {
  const N_STEPS = 200;
  const pts: string[] = [];
  for (let k = 0; k <= N_STEPS; k++) {
    const x = X_DOMAIN[0] + (k / N_STEPS) * (X_DOMAIN[1] - X_DOMAIN[0]);
    const yHat = clampY(polyval(coefs, x));
    pts.push(`${k === 0 ? 'M' : 'L'} ${dx(x, x0)} ${dy(yHat, PANEL_Y)}`);
  }
  return pts.join(' ');
}

interface PanelSpec {
  title: string;
  caption: string;
  coefs: number[];
  color: string;
}

const PANELS: PanelSpec[] = [
  { title: 'Degree 12, no regularisation', caption: 'coefficients run wild → overfit', coefs: COEFS_UNREG, color: '#d4904a' },
  { title: 'Degree 12, ridge λ = 0.4',     caption: 'coefficients shrunk → smooth fit', coefs: COEFS_REG,   color: '#7c6fcd' },
];

export default function RegularizationEffectFigure({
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
  const panelOps = PANELS.map((_s, i) => ease.outCubic(localProgress(i * 0.2, i * 0.2 + 0.35, p)));
  const annotOp = ease.outCubic(localProgress(0.78, 1.00, p));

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
        const x0 = panelX(i);
        return (
          <g key={i} opacity={op}>
            <HaloText x={x0 + PANEL_W / 2} y={32}
              fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
              {spec.title}
            </HaloText>

            <rect x={x0} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

            {/* Zero lines */}
            <line x1={dx(0, x0)} y1={PANEL_Y + 10} x2={dx(0, x0)} y2={PANEL_Y + PANEL_H - 10}
              stroke={colors.textSubtle} strokeWidth={0.5} opacity={0.3} />
            <line x1={x0 + 10} y1={dy(0, PANEL_Y)} x2={x0 + PANEL_W - 10} y2={dy(0, PANEL_Y)}
              stroke={colors.textSubtle} strokeWidth={0.5} opacity={0.3} />

            {/* True function */}
            <path
              d={(() => {
                const steps = 120;
                const pts: string[] = [];
                for (let k = 0; k <= steps; k++) {
                  const x = X_DOMAIN[0] + (k / steps) * (X_DOMAIN[1] - X_DOMAIN[0]);
                  pts.push(`${k === 0 ? 'M' : 'L'} ${dx(x, x0)} ${dy(trueFn(x), PANEL_Y)}`);
                }
                return pts.join(' ');
              })()}
              fill="none" stroke={colors.textSubtle} strokeWidth={1.25} strokeDasharray="4 3" opacity={0.65}
            />

            {/* Fitted curve */}
            <path d={curvePath(spec.coefs, x0)}
              fill="none" stroke={spec.color} strokeWidth={2.25} />

            {/* Points */}
            {POINTS.map(([x, y], k) => (
              <circle key={k} cx={dx(x, x0)} cy={dy(y, PANEL_Y)}
                r={3} fill={colors.accent} opacity={0.8} />
            ))}

            {/* Caption */}
            <HaloText x={x0 + PANEL_W / 2} y={PANEL_Y + PANEL_H + 22}
              fill={spec.color} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
              {spec.caption}
            </HaloText>
          </g>
        );
      })}

      {/* Coefficient-magnitude annotation — the mechanism in one line */}
      {annotOp > 0 && (
        <g opacity={annotOp}>
          <HaloText x={VBW / 2} y={VBH - 10}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
            {`Ridge adds λ·Σcᵢ² to the loss — large coefficients get penalised, so the optimiser picks smoother fits.`}
          </HaloText>
        </g>
      )}
    </svg>
  );
}
