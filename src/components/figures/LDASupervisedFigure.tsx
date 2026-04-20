// Two-panel comparison between PCA and LDA on the same three-class dataset.
// Left (PCA, unsupervised): classes overlap because PCA follows variance,
// which is dominated here by within-class spread rather than between-class
// separation.
// Right (LDA, supervised): classes separate cleanly because LDA maximises
// the ratio of between-class to within-class variance, i.e. it uses the
// label information PCA ignores.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 820;
const VBH = 340;

const PANEL_W = 370;
const PANEL_H = 240;
const PANEL_Y = 50;
const PANEL_GAP = 30;

type Klass = 'A' | 'B' | 'C';
const CLASS_COLORS: Record<Klass, string> = {
  A: '#4a9eff',
  B: '#d4904a',
  C: '#c45c5c',
};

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

interface Point { x: number; y: number; cls: Klass }

// PCA view: classes stretched along one axis (high within-class variance in
// that direction) so they overlap after projection. Class means differ mostly
// along a direction PCA does NOT select.
// Centres and standard deviations are tuned so 3σ-tails still fall inside the
// DATA_MIN/DATA_MAX window [-3, 3]; any points that do drift past the bounds
// are clamped at render time so no dot ever escapes the panel.
function genPCA(): Point[] {
  const rand = mulberry32(17);
  const pts: Point[] = [];
  const centres: Record<Klass, [number, number]> = {
    A: [-1.4,  0.35],
    B: [ 0.1,  0.00],
    C: [ 1.6, -0.35],
  };
  const sx = 0.85;
  const sy = 0.35;
  (['A', 'B', 'C'] as Klass[]).forEach((c) => {
    const [cx, cy] = centres[c];
    for (let i = 0; i < 30; i++) {
      pts.push({
        x: cx + stdNorm(rand) * sx,
        y: cy + stdNorm(rand) * sy,
        cls: c,
      });
    }
  });
  return pts;
}

// LDA view: same three classes projected onto a supervised direction.
// Class separation is clean along the horizontal axis because LDA explicitly
// maximises between-class to within-class variance ratio.
function genLDA(): Point[] {
  const rand = mulberry32(29);
  const pts: Point[] = [];
  const centres: Record<Klass, [number, number]> = {
    A: [-1.8,  0.00],
    B: [ 0.0,  0.05],
    C: [ 1.8,  0.00],
  };
  (['A', 'B', 'C'] as Klass[]).forEach((c) => {
    const [cx, cy] = centres[c];
    for (let i = 0; i < 30; i++) {
      pts.push({
        x: cx + stdNorm(rand) * 0.35,
        y: cy + stdNorm(rand) * 0.25,
        cls: c,
      });
    }
  });
  return pts;
}

const PCA_POINTS = genPCA();
const LDA_POINTS = genLDA();

const DATA_MIN = -3;
const DATA_MAX = 3;

// Hard-clamp incoming data to the panel window so Gaussian tails that exceed
// ±3σ never paint outside the inner drawing area. Both figures in this chapter
// use the same drawing coordinates, so the clamp is centralised here.
function clamp(v: number): number {
  return v < DATA_MIN ? DATA_MIN : v > DATA_MAX ? DATA_MAX : v;
}

function dx(x: number, px0: number): number {
  return px0 + 18 + ((clamp(x) - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_W - 36);
}
function dy(y: number, py0: number): number {
  return py0 + 18 + (1 - (clamp(y) - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_H - 36);
}

export default function LDASupervisedFigure({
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
  const leftOp  = ease.outCubic(localProgress(0.00, 0.35, p));
  const rightOp = ease.outCubic(localProgress(0.30, 0.65, p));
  const annotOp = ease.outCubic(localProgress(0.70, 1.00, p));

  const LEFT_X  = 30;
  const RIGHT_X = LEFT_X + PANEL_W + PANEL_GAP;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* LEFT — PCA */}
      <g opacity={leftOp}>
        <HaloText x={LEFT_X + PANEL_W / 2} y={30}
          fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
          PCA — unsupervised
        </HaloText>
        <rect x={LEFT_X} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
          fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

        {PCA_POINTS.map((pt, i) => (
          <circle key={i}
            cx={dx(pt.x, LEFT_X)} cy={dy(pt.y, PANEL_Y)}
            r={3.5} fill={CLASS_COLORS[pt.cls]} opacity={0.75} />
        ))}

        <HaloText x={LEFT_X + PANEL_W / 2} y={PANEL_Y + PANEL_H + 20}
          fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
          PC1 captures within-class spread; classes overlap
        </HaloText>
      </g>

      {/* RIGHT — LDA */}
      {rightOp > 0 && (
        <g opacity={rightOp}>
          <HaloText x={RIGHT_X + PANEL_W / 2} y={30}
            fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
            LDA — supervised
          </HaloText>
          <rect x={RIGHT_X} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
            fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

          {LDA_POINTS.map((pt, i) => (
            <circle key={i}
              cx={dx(pt.x, RIGHT_X)} cy={dy(pt.y, PANEL_Y)}
              r={3.5} fill={CLASS_COLORS[pt.cls]} opacity={0.8} />
          ))}

          <HaloText x={RIGHT_X + PANEL_W / 2} y={PANEL_Y + PANEL_H + 20}
            fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
            LD1 maximises class separation; three clean bands
          </HaloText>
        </g>
      )}

      {/* Class legend centred under both */}
      {annotOp > 0 && (
        <g opacity={annotOp} transform={`translate(${VBW / 2 - 80}, ${VBH - 12})`}>
          {(['A', 'B', 'C'] as Klass[]).map((c, i) => (
            <g key={c} transform={`translate(${i * 60}, 0)`}>
              <circle cx={0} cy={0} r={5} fill={CLASS_COLORS[c]} />
              <text x={10} y={3} fontSize={10} fill={colors.textMuted}>Class {c}</text>
            </g>
          ))}
        </g>
      )}
    </svg>
  );
}
