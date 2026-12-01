// Three-panel comparison of PCA vs t-SNE vs UMAP on the same 120-song dataset.
// Each panel shows the songs coloured by genre (jazz, pop, classical, rock) in
// the 2D projection produced by the respective method.
// PCA: tilted elongated cloud with genres overlapping (linear method — cannot
// separate non-linear structure).
// t-SNE: four tight clusters with preserved local structure but unreliable
// global distances.
// UMAP: four clusters arranged in a ring with some preservation of global
// structure between them.
// Animation: panels appear left-to-right with staggered point reveal.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2800;

const VBW = 820;
const VBH = 340;

const PANEL_W = 250;
const PANEL_H = 240;
const PANEL_Y = 50;
const PANEL_GAP = 16;

const GENRES = ['jazz', 'pop', 'classical', 'rock'] as const;
type Genre = (typeof GENRES)[number];
const GENRE_COLORS: Record<Genre, string> = {
  jazz:      '#4a9eff',
  pop:       '#d4904a',
  classical: '#7c6fcd',
  rock:      '#c45c5c',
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

interface Point { x: number; y: number; genre: Genre }

// Each method has its own genre cluster centres to express its characteristic geometry
const PCA_CENTRES: Record<Genre, [number, number]> = {
  jazz:      [-0.8,  0.2],
  pop:       [ 0.3,  0.8],
  classical: [-1.2, -0.6],
  rock:      [ 0.9, -0.5],
};
const TSNE_CENTRES: Record<Genre, [number, number]> = {
  jazz:      [-1.6,  1.4],
  pop:       [ 1.4,  1.4],
  classical: [-1.6, -1.4],
  rock:      [ 1.4, -1.4],
};
const UMAP_CENTRES: Record<Genre, [number, number]> = {
  jazz:      [-1.8,  0.0],
  pop:       [ 0.0,  1.8],
  classical: [ 0.0, -1.8],
  rock:      [ 1.8,  0.0],
};

function generate(centres: Record<Genre, [number, number]>, clusterStd: number, seed: number): Point[] {
  const rand = mulberry32(seed);
  const pts: Point[] = [];
  GENRES.forEach((g, gi) => {
    const [cx, cy] = centres[g];
    const perGenre = 30;
    for (let i = 0; i < perGenre; i++) {
      pts.push({
        x: cx + stdNorm(rand) * clusterStd,
        y: cy + stdNorm(rand) * clusterStd,
        genre: g,
      });
    }
  });
  return pts;
}

// PCA: wider clusters that overlap (linear method fails)
const PCA_POINTS  = generate(PCA_CENTRES,  0.75, 11);
// t-SNE: tight clusters with no inter-cluster structure
const TSNE_POINTS = generate(TSNE_CENTRES, 0.30, 23);
// UMAP: tight clusters arranged in a ring
const UMAP_POINTS = generate(UMAP_CENTRES, 0.35, 37);

const DATA_MIN = -2.8;
const DATA_MAX = 2.8;

function dx(x: number, px0: number): number {
  return px0 + 16 + ((x - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_W - 32);
}
function dy(y: number, py0: number): number {
  return py0 + 16 + (1 - (y - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_H - 32);
}

interface PanelSpec {
  label: string;
  caption: string;
  pts: Point[];
  x0: number;
}

const PANELS: PanelSpec[] = [
  {
    label: 'PCA',
    caption: 'Linear — clusters overlap',
    pts: PCA_POINTS,
    x0: 30,
  },
  {
    label: 't-SNE',
    caption: 'Non-linear — tight local clusters',
    pts: TSNE_POINTS,
    x0: 30 + PANEL_W + PANEL_GAP,
  },
  {
    label: 'UMAP',
    caption: 'Non-linear — clusters + global layout',
    pts: UMAP_POINTS,
    x0: 30 + 2 * (PANEL_W + PANEL_GAP),
  },
];

export default function MethodsComparisonFigure({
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
  const panelOps = PANELS.map((_s, i) => ease.outCubic(localProgress(i * 0.18, i * 0.18 + 0.35, p)));

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {PANELS.map((spec, idx) => {
        const op = panelOps[idx];
        const x0 = spec.x0;
        return (
          <g key={idx} opacity={op}>
            <HaloText x={x0 + PANEL_W / 2} y={30}
              fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
              {spec.label}
            </HaloText>
            <rect x={x0} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

            {/* Points */}
            {spec.pts.map((pt, i) => (
              <circle key={i}
                cx={dx(pt.x, x0)} cy={dy(pt.y, PANEL_Y)}
                r={3} fill={GENRE_COLORS[pt.genre]} opacity={0.8} />
            ))}

            {/* Caption */}
            <HaloText x={x0 + PANEL_W / 2} y={PANEL_Y + PANEL_H + 20}
              fill={colors.textMuted} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              {spec.caption}
            </HaloText>
          </g>
        );
      })}

      {/* Genre legend across the bottom */}
      <g transform={`translate(${VBW / 2 - 180}, ${VBH - 14})`}>
        {GENRES.map((g, i) => (
          <g key={g} transform={`translate(${i * 95}, 0)`}>
            <circle cx={0} cy={0} r={4} fill={GENRE_COLORS[g]} />
            <text x={8} y={3} fontSize={10} fill={colors.textMuted}>{g}</text>
          </g>
        ))}
      </g>
    </svg>
  );
}
