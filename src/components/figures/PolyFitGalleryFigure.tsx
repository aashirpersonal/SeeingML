// Three-panel gallery showing the same 24 noisy data points fitted by
// polynomials of degrees 1, 3, and 12. The data is generated from a smooth
// nonlinear "true" curve y = 0.55·sin(1.8x) + 0.18x plus seeded Gaussian noise.
// Degree 1 (linear) underfits — misses all the wiggles. Degree 3 captures the
// true shape cleanly. Degree 12 overfits — the curve weaves through every
// noise spike and looks dramatically different outside the training points.
// Animation: panels reveal left-to-right with the curve drawing last in each.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';
import { polyfit, polyval } from '@lib/engines/browser-math';

const DURATION_MS = 2800;

const VBW = 840;
const VBH = 340;

const PANEL_W = 260;
const PANEL_H = 240;
const PANEL_Y = 40;
const PANEL_GAP = 14;

const X_DOMAIN: [number, number] = [-2.2, 2.2];
const Y_DOMAIN: [number, number] = [-1.5, 1.5];

// Deterministic data — same scatter in every panel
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
const N_POINTS = 24;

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

// Pre-compute the three fits so we do not refit on every render
const FIT_D1 = polyfit(xs, ys, 1);
const FIT_D3 = polyfit(xs, ys, 3);
const FIT_D12 = polyfit(xs, ys, 12);

interface PanelSpec {
  title: string;
  caption: string;
  coefs: number[];
  highlight: 'bad' | 'good';
}

const PANELS: PanelSpec[] = [
  { title: 'Degree 1 — underfit',  caption: 'line misses the curvature',           coefs: FIT_D1,  highlight: 'bad'  },
  { title: 'Degree 3 — good fit',  caption: 'captures the true shape',             coefs: FIT_D3,  highlight: 'good' },
  { title: 'Degree 12 — overfit',  caption: 'wiggles through every noise spike',   coefs: FIT_D12, highlight: 'bad'  },
];

function panelX(i: number): number {
  return 30 + i * (PANEL_W + PANEL_GAP);
}

function dx(x: number, px0: number): number {
  return px0 + 14 + ((x - X_DOMAIN[0]) / (X_DOMAIN[1] - X_DOMAIN[0])) * (PANEL_W - 28);
}
function dy(y: number, py0: number): number {
  return py0 + 14 + (1 - (y - Y_DOMAIN[0]) / (Y_DOMAIN[1] - Y_DOMAIN[0])) * (PANEL_H - 28);
}

// Clamp y to the display window so a wild fit does not paint outside.
const clampY = (y: number) => Math.max(Y_DOMAIN[0], Math.min(Y_DOMAIN[1], y));

export default function PolyFitGalleryFigure({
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
        {PANELS.map((_spec, i) => (
          <clipPath key={i} id={`pfg-clip-${uid}-${i}`}>
            <rect x={panelX(i)} y={PANEL_Y} width={PANEL_W} height={PANEL_H} />
          </clipPath>
        ))}
      </defs>

      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {PANELS.map((spec, i) => {
        const baseT = i * 0.12;
        const panelOp   = ease.outCubic(localProgress(baseT, baseT + 0.18, p));
        const pointsOp  = ease.outCubic(localProgress(baseT + 0.12, baseT + 0.30, p));
        const curveReveal = ease.outCubic(localProgress(baseT + 0.28, baseT + 0.55, p));
        const x0 = panelX(i);

        // Build the curve path, revealing left-to-right via a clipPath so the
        // draw matches the sweeping motion of the panel reveal.
        const curvePts: string[] = [];
        const N_STEPS = 160;
        for (let k = 0; k <= N_STEPS; k++) {
          const x = X_DOMAIN[0] + (k / N_STEPS) * (X_DOMAIN[1] - X_DOMAIN[0]);
          const yHat = clampY(polyval(spec.coefs, x));
          curvePts.push(`${k === 0 ? 'M' : 'L'} ${dx(x, x0)} ${dy(yHat, PANEL_Y)}`);
        }
        const curveD = curvePts.join(' ');
        const curveColor = spec.highlight === 'good' ? colors.accent : '#d4904a';

        return (
          <g key={i} opacity={panelOp}>
            <HaloText
              x={x0 + PANEL_W / 2} y={26}
              fill={spec.highlight === 'good' ? colors.accent : colors.text}
              bg={colors.bgSubtle}
              fontSize={13} textAnchor="middle"
            >
              {spec.title}
            </HaloText>

            <rect x={x0} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated}
              stroke={spec.highlight === 'good' ? colors.accent : colors.border}
              strokeWidth={spec.highlight === 'good' ? 1.75 : 1}
              rx={4} />

            {/* Axis zero lines */}
            <line x1={dx(0, x0)} y1={PANEL_Y + 10} x2={dx(0, x0)} y2={PANEL_Y + PANEL_H - 10}
              stroke={colors.textSubtle} strokeWidth={0.5} opacity={0.3} />
            <line x1={x0 + 10} y1={dy(0, PANEL_Y)} x2={x0 + PANEL_W - 10} y2={dy(0, PANEL_Y)}
              stroke={colors.textSubtle} strokeWidth={0.5} opacity={0.3} />

            {/* True function (dashed) */}
            <path
              d={(() => {
                const steps = 100;
                const pts = [];
                for (let k = 0; k <= steps; k++) {
                  const x = X_DOMAIN[0] + (k / steps) * (X_DOMAIN[1] - X_DOMAIN[0]);
                  pts.push(`${k === 0 ? 'M' : 'L'} ${dx(x, x0)} ${dy(trueFn(x), PANEL_Y)}`);
                }
                return pts.join(' ');
              })()}
              fill="none" stroke={colors.textSubtle} strokeWidth={1.2}
              strokeDasharray="4 3" opacity={pointsOp * 0.55}
            />

            {/* Fitted polynomial — revealed via clipPath growing left-to-right */}
            <g clipPath={`url(#pfg-clip-${uid}-${i})`}>
              <rect x={x0} y={PANEL_Y} width={PANEL_W * curveReveal} height={PANEL_H}
                fill="none" pointerEvents="none" />
            </g>
            {curveReveal > 0 && (
              <g>
                <defs>
                  <clipPath id={`pfg-curve-${uid}-${i}`}>
                    <rect x={x0} y={PANEL_Y} width={PANEL_W * curveReveal} height={PANEL_H} />
                  </clipPath>
                </defs>
                <path d={curveD} fill="none" stroke={curveColor} strokeWidth={2.25}
                  clipPath={`url(#pfg-curve-${uid}-${i})`} />
              </g>
            )}

            {/* Data points */}
            <g opacity={pointsOp}>
              {POINTS.map(([x, y], k) => (
                <circle key={k} cx={dx(x, x0)} cy={dy(y, PANEL_Y)}
                  r={2.8} fill={colors.accent} opacity={0.75} />
              ))}
            </g>

            {/* Caption under panel */}
            <HaloText x={x0 + PANEL_W / 2} y={PANEL_Y + PANEL_H + 22}
              fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle">
              {spec.caption}
            </HaloText>
          </g>
        );
      })}

      <HaloText x={VBW / 2} y={VBH - 6}
        fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
        dashed grey = true underlying function   ·   dots = training data with added noise
      </HaloText>
    </svg>
  );
}
