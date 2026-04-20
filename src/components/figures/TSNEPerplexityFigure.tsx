// Three-panel t-SNE comparison at perplexity 5, 30, and 80 on the same
// four-genre song catalogue. Low perplexity: clusters fragment into many
// tiny groups. Mid perplexity (30, the recommended default): clean four
// clusters. High perplexity: clusters merge and the layout becomes blob-like.
// The middle panel is highlighted to flag the default.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2600;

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

// Different cluster layouts per perplexity to express the method's behaviour
// p=5: many tiny sub-clusters per genre (over-fragmentation)
// p=30: clean four clusters (well-tuned)
// p=80: merged blob with class colours mixed (over-smoothing)

function genP5(): Point[] {
  const rand = mulberry32(13);
  const pts: Point[] = [];
  GENRES.forEach((g, gi) => {
    // 3 sub-cluster centres per genre within a region
    const baseX = (gi % 2 === 0 ? -1.5 : 1.5);
    const baseY = (gi < 2 ? 1.2 : -1.2);
    for (let sub = 0; sub < 3; sub++) {
      const subX = baseX + (sub - 1) * 0.6;
      const subY = baseY + (sub === 1 ? 0.3 : -0.3);
      for (let i = 0; i < 10; i++) {
        pts.push({
          x: subX + stdNorm(rand) * 0.12,
          y: subY + stdNorm(rand) * 0.12,
          genre: g,
        });
      }
    }
  });
  return pts;
}

function genP30(): Point[] {
  const rand = mulberry32(23);
  const pts: Point[] = [];
  const centres: Record<Genre, [number, number]> = {
    jazz:      [-1.6,  1.4],
    pop:       [ 1.4,  1.4],
    classical: [-1.6, -1.4],
    rock:      [ 1.4, -1.4],
  };
  GENRES.forEach((g) => {
    const [cx, cy] = centres[g];
    for (let i = 0; i < 30; i++) {
      pts.push({
        x: cx + stdNorm(rand) * 0.28,
        y: cy + stdNorm(rand) * 0.28,
        genre: g,
      });
    }
  });
  return pts;
}

function genP80(): Point[] {
  const rand = mulberry32(37);
  const pts: Point[] = [];
  GENRES.forEach((g) => {
    // Everyone converges to near-origin with only faint colour regions
    for (let i = 0; i < 30; i++) {
      pts.push({
        x: stdNorm(rand) * 0.9,
        y: stdNorm(rand) * 0.9,
        genre: g,
      });
    }
  });
  return pts;
}

const DATA_MIN = -2.5;
const DATA_MAX = 2.5;

function dx(x: number, px0: number): number {
  return px0 + 16 + ((x - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_W - 32);
}
function dy(y: number, py0: number): number {
  return py0 + 16 + (1 - (y - DATA_MIN) / (DATA_MAX - DATA_MIN)) * (PANEL_H - 32);
}

interface PanelSpec {
  perplexity: number;
  label: string;
  caption: string;
  pts: Point[];
  x0: number;
  highlight: boolean;
}

const PANELS: PanelSpec[] = [
  {
    perplexity: 5,
    label: 'perplexity = 5',
    caption: 'Over-fragmented — many sub-clusters',
    pts: genP5(),
    x0: 30,
    highlight: false,
  },
  {
    perplexity: 30,
    label: 'perplexity = 30 (default)',
    caption: 'Four clean genre clusters',
    pts: genP30(),
    x0: 30 + PANEL_W + PANEL_GAP,
    highlight: true,
  },
  {
    perplexity: 80,
    label: 'perplexity = 80',
    caption: 'Over-smoothed — clusters merged',
    pts: genP80(),
    x0: 30 + 2 * (PANEL_W + PANEL_GAP),
    highlight: false,
  },
];

export default function TSNEPerplexityFigure({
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
  const panelOps = PANELS.map((_s, i) => ease.outCubic(localProgress(i * 0.15, i * 0.15 + 0.35, p)));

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
              fill={spec.highlight ? colors.accent : colors.text}
              bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
              {spec.label}
            </HaloText>
            <rect x={x0} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated}
              stroke={spec.highlight ? colors.accent : colors.border}
              strokeWidth={spec.highlight ? 2 : 1} rx={4} />

            {spec.pts.map((pt, i) => (
              <circle key={i}
                cx={dx(pt.x, x0)} cy={dy(pt.y, PANEL_Y)}
                r={3} fill={GENRE_COLORS[pt.genre]} opacity={0.8} />
            ))}

            <HaloText x={x0 + PANEL_W / 2} y={PANEL_Y + PANEL_H + 20}
              fill={spec.highlight ? colors.accent : colors.textMuted}
              bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
              {spec.caption}
            </HaloText>
          </g>
        );
      })}

      {/* Bottom explainer */}
      <HaloText x={VBW / 2} y={VBH - 8}
        fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={10} textAnchor="middle">
        Perplexity controls how many neighbours each point tries to preserve — tune between 5 and 50.
      </HaloText>
    </svg>
  );
}
