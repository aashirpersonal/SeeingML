// Two-panel PCA projection: original feature space on the left, principal
// component space on the right. The same 60 data points are shown in both.
// Left: sqft × rooms scatter with strong correlation, PC1 arrow pointing along
// the long axis, PC2 perpendicular, a demo point projected onto PC1 via a
// dashed line. Right: the same points rotated so PC1 is horizontal — the
// cloud is now aligned with the axes.
// Animation: points fade in, then PC1 arrow draws, then PC2 arrow, then a
// demo point slides to its projection, then the right panel rotates into view.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 3200;

const VBW = 820;
const VBH = 340;

const PANEL_W = 360;
const PANEL_H = 260;
const PANEL_Y = 40;

function mulberry32(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}
function stdNorm(rand: () => number): number {
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// 60 points with covariance [[1, 0.85], [0.85, 1]] via Cholesky
const ORIGINAL_POINTS: [number, number][] = (() => {
  const rand = mulberry32(23);
  const pts: [number, number][] = [];
  const r = 0.85;
  const sqrtOneMinusR2 = Math.sqrt(1 - r * r);
  for (let i = 0; i < 60; i++) {
    const z1 = stdNorm(rand);
    const z2 = stdNorm(rand);
    pts.push([z1, r * z1 + sqrtOneMinusR2 * z2]);
  }
  return pts;
})();

// Principal components: with covariance [[1, 0.85], [0.85, 1]],
// eigenvectors are (1, 1)/√2 and (1, -1)/√2 (symmetric matrix).
// Eigenvalues: λ1 = 1.85, λ2 = 0.15 → PC1 captures 92.5% of variance.
const SQRT2 = Math.SQRT2;
const PC1: [number, number] = [1 / SQRT2, 1 / SQRT2];
const PC2: [number, number] = [1 / SQRT2, -1 / SQRT2];

// Project 2D data onto PC axes — rotated coordinates
function rotated(x: number, y: number): [number, number] {
  const u = x * PC1[0] + y * PC1[1];
  const v = x * PC2[0] + y * PC2[1];
  return [u, v];
}

const DATA_MIN = -3;
const DATA_MAX = 3;

function dx(x: number, px0: number): number {
  return px0 + 20 + ((x - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_W - 40);
}
function dy(y: number, py0: number): number {
  return py0 + 20 + (1 - (y - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_H - 40);
}

// The demo point we project onto PC1
const DEMO_POINT: [number, number] = [1.8, 1.4];
// Projection onto PC1: (x·PC1, 0) in rotated coords, then rotated back
const DEMO_SCALAR_PC1 = DEMO_POINT[0] * PC1[0] + DEMO_POINT[1] * PC1[1];
const DEMO_PROJECTED: [number, number] = [DEMO_SCALAR_PC1 * PC1[0], DEMO_SCALAR_PC1 * PC1[1]];

export default function PCAVarianceDirectionFigure({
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
  const pointsOp  = ease.outCubic(localProgress(0.00, 0.20, p));
  const pc1Op     = ease.outCubic(localProgress(0.20, 0.40, p));
  const pc2Op     = ease.outCubic(localProgress(0.35, 0.50, p));
  const demoOp    = ease.outCubic(localProgress(0.45, 0.65, p));
  const rightOp   = ease.outCubic(localProgress(0.60, 0.90, p));
  const labelsOp  = ease.outCubic(localProgress(0.85, 1.00, p));

  // Arrow length: extend to ±2.5 in data units along PC direction
  const ARROW_LEN = 2.5;
  const pc1End: [number, number] = [PC1[0] * ARROW_LEN, PC1[1] * ARROW_LEN];
  const pc2End: [number, number] = [PC2[0] * 1.2, PC2[1] * 1.2];

  const leftX = 20;
  const rightX = leftX + PANEL_W + 60;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Left panel — original feature space */}
      <g>
        <HaloText x={leftX + PANEL_W / 2} y={26}
          fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
          Original: sqft × rooms
        </HaloText>
        <rect x={leftX} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
          fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

        {/* Axes */}
        <line x1={dx(0, leftX)} y1={PANEL_Y + 10} x2={dx(0, leftX)} y2={PANEL_Y + PANEL_H - 10}
          stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.5} />
        <line x1={leftX + 10} y1={dy(0, PANEL_Y)} x2={leftX + PANEL_W - 10} y2={dy(0, PANEL_Y)}
          stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.5} />

        {/* Points */}
        <g opacity={pointsOp}>
          {ORIGINAL_POINTS.map(([x, y], i) => (
            <circle key={i} cx={dx(x, leftX)} cy={dy(y, PANEL_Y)} r={2.5}
              fill={colors.accent} opacity={0.7} />
          ))}
        </g>

        {/* PC1 arrow */}
        {pc1Op > 0 && (
          <g opacity={pc1Op}>
            <line x1={dx(0, leftX)} y1={dy(0, PANEL_Y)}
              x2={dx(pc1End[0], leftX)} y2={dy(pc1End[1], PANEL_Y)}
              stroke={colors.text} strokeWidth={2.5} />
            <polygon
              points={`${dx(pc1End[0], leftX)},${dy(pc1End[1], PANEL_Y)} ${dx(pc1End[0] - PC1[0] * 0.3, leftX) + PC1[1] * 6},${dy(pc1End[1] - PC1[1] * 0.3, PANEL_Y) - PC1[0] * 6} ${dx(pc1End[0] - PC1[0] * 0.3, leftX) - PC1[1] * 6},${dy(pc1End[1] - PC1[1] * 0.3, PANEL_Y) + PC1[0] * 6}`}
              fill={colors.text} />
            <HaloText x={dx(pc1End[0] + 0.2, leftX)} y={dy(pc1End[1] + 0.2, PANEL_Y)}
              fill={colors.text} bg={colors.bgElevated} fontSize={11} textAnchor="start">
              PC1 (92.5%)
            </HaloText>
          </g>
        )}

        {/* PC2 arrow */}
        {pc2Op > 0 && (
          <g opacity={pc2Op}>
            <line x1={dx(0, leftX)} y1={dy(0, PANEL_Y)}
              x2={dx(pc2End[0], leftX)} y2={dy(pc2End[1], PANEL_Y)}
              stroke={colors.textMuted} strokeWidth={2} strokeDasharray="4 3" />
            <HaloText x={dx(pc2End[0] * 1.4, leftX)} y={dy(pc2End[1] * 1.4, PANEL_Y)}
              fill={colors.textMuted} bg={colors.bgElevated} fontSize={11} textAnchor="middle">
              PC2 (7.5%)
            </HaloText>
          </g>
        )}

        {/* Demo point projection */}
        {demoOp > 0 && (
          <g opacity={demoOp}>
            <circle cx={dx(DEMO_POINT[0], leftX)} cy={dy(DEMO_POINT[1], PANEL_Y)} r={4.5}
              fill="none" stroke={colors.text} strokeWidth={2} />
            <line x1={dx(DEMO_POINT[0], leftX)} y1={dy(DEMO_POINT[1], PANEL_Y)}
              x2={dx(DEMO_PROJECTED[0], leftX)} y2={dy(DEMO_PROJECTED[1], PANEL_Y)}
              stroke={colors.text} strokeWidth={1.5} strokeDasharray="3 2" opacity={0.7} />
            <circle cx={dx(DEMO_PROJECTED[0], leftX)} cy={dy(DEMO_PROJECTED[1], PANEL_Y)} r={3.5}
              fill={colors.text} />
          </g>
        )}
      </g>

      {/* Right panel — rotated coordinates */}
      {rightOp > 0 && (
        <g opacity={rightOp}>
          <HaloText x={rightX + PANEL_W / 2} y={26}
            fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
            Rotated: PC1 × PC2
          </HaloText>
          <rect x={rightX} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
            fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

          {/* Axes */}
          <line x1={dx(0, rightX)} y1={PANEL_Y + 10} x2={dx(0, rightX)} y2={PANEL_Y + PANEL_H - 10}
            stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.5} />
          <line x1={rightX + 10} y1={dy(0, PANEL_Y)} x2={rightX + PANEL_W - 10} y2={dy(0, PANEL_Y)}
            stroke={colors.textSubtle} strokeWidth={0.75} opacity={0.5} />

          {/* Points in rotated coords */}
          {ORIGINAL_POINTS.map(([x, y], i) => {
            const [u, v] = rotated(x, y);
            return (
              <circle key={i} cx={dx(u, rightX)} cy={dy(v, PANEL_Y)} r={2.5}
                fill={colors.accent} opacity={0.7} />
            );
          })}

          {/* Axis labels */}
          <HaloText x={rightX + PANEL_W - 14} y={dy(0, PANEL_Y) - 6}
            fill={colors.text} bg={colors.bgElevated} fontSize={11} textAnchor="end">
            PC1
          </HaloText>
          <HaloText x={dx(0, rightX) + 8} y={PANEL_Y + 18}
            fill={colors.textMuted} bg={colors.bgElevated} fontSize={11} textAnchor="start">
            PC2
          </HaloText>
        </g>
      )}

      {/* Bottom caption */}
      {labelsOp > 0 && (
        <HaloText x={VBW / 2} y={VBH - 6}
          fill={colors.textMuted} bg={colors.bgSubtle} fontSize={11} textAnchor="middle" opacity={labelsOp}>
          PC1 captures the direction of maximum variance — 92.5% of the dataset's spread lives along it.
        </HaloText>
      )}
    </svg>
  );
}
