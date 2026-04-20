// Three side-by-side panels showing 10 points placed uniformly in 1D, 2D, 3D.
// As d grows, the same 10 points get exponentially more spread out — to match
// the 1D density at d=3 you would need 1000 points, at d=5 you would need
// 100,000, and so on. This is the exponential-sparsity face of the curse.
// Animation: panel 1 appears, then panel 2, then panel 3 with its count callout.
// One-shot on scroll-in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2600;

const VBW = 800;
const VBH = 360;

const PANEL_W = (VBW - 80) / 3;
const PANEL_H = 220;
const PANEL_Y = 50;
const PANEL_GAP = 20;

// Pre-computed pseudo-random point positions for each panel
const rand01 = (seed: number): number => {
  const v = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return v - Math.floor(v);
};

// 10 points, 1D — values along a line
const PTS_1D: number[] = Array.from({ length: 10 }, (_v, i) => rand01(i + 1));

// 10 points, 2D — (x, y) in [0,1]²
const PTS_2D: [number, number][] = Array.from(
  { length: 10 },
  (_v, i) => [rand01(i + 1), rand01(i + 100)] as [number, number],
);

// 10 points, 3D — (x, y, z) in [0,1]³; project to 2D via oblique projection
const PTS_3D: [number, number, number][] = Array.from(
  { length: 10 },
  (_v, i) => [rand01(i + 1), rand01(i + 100), rand01(i + 200)] as [number, number, number],
);

// Oblique projection for the 3D panel.
// Returns coordinates in the unit square [0, 1] × [0, 1] regardless of input
// corner — raw projection bounds are ([0, 1 + cos30·depth] × [-sin30·depth, 1]),
// which we normalise here so the whole cube (and every dot in it) stays inside
// the panel's inner drawing area.
function project3D(x: number, y: number, z: number): [number, number] {
  const cos30 = 0.866;
  const sin30 = 0.5;
  const depth = 0.22;
  const dx = cos30 * depth;
  const dy = sin30 * depth;
  const rawX = x + z * dx;        // ∈ [0, 1 + dx]
  const rawY = 1 - y - z * dy;    // ∈ [-dy, 1]
  return [rawX / (1 + dx), (rawY + dy) / (1 + dy)];
}

interface PanelSpec {
  title: string;
  detailTop: string;
  detailBottom: string;
  index: number; // 0, 1, or 2
}

const PANELS: PanelSpec[] = [
  { title: '1D',  detailTop: '10 points on a line', detailBottom: 'dense enough', index: 0 },
  { title: '2D',  detailTop: '10 points in a plane', detailBottom: '100× sparser for the same coverage', index: 1 },
  { title: '3D',  detailTop: '10 points in a cube', detailBottom: '1,000× sparser again', index: 2 },
];

function panelX(i: number): number {
  return 40 + i * (PANEL_W + PANEL_GAP);
}

export default function DimSparsityGridFigure({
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
  // Each panel fades in over 0.35s, with 0.1s stagger
  const panelOps = PANELS.map((_spec, i) => ease.outCubic(localProgress(i * 0.18, i * 0.18 + 0.35, p)));
  const bridgeOp = ease.outCubic(localProgress(0.75, 1.00, p));

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Panel titles across the top */}
      {PANELS.map((spec) => {
        const x = panelX(spec.index);
        const op = panelOps[spec.index];
        return (
          <HaloText key={`title-${spec.index}`}
            x={x + PANEL_W / 2} y={30}
            fill={colors.text} bg={colors.bgSubtle}
            fontSize={14} textAnchor="middle" opacity={op}
          >
            {spec.title}
          </HaloText>
        );
      })}

      {/* Panels */}
      {PANELS.map((spec) => {
        const x0 = panelX(spec.index);
        const y0 = PANEL_Y;
        const op = panelOps[spec.index];
        const pointColor = colors.accent;

        return (
          <g key={`panel-${spec.index}`} opacity={op}>
            <rect x={x0} y={y0} width={PANEL_W} height={PANEL_H}
              fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

            {/* Panel-specific content */}
            {spec.index === 0 && (
              <g>
                {/* Horizontal axis */}
                <line x1={x0 + 20} x2={x0 + PANEL_W - 20} y1={y0 + PANEL_H / 2} y2={y0 + PANEL_H / 2}
                  stroke={colors.textMuted} strokeWidth={1} />
                {PTS_1D.map((v, i) => (
                  <circle key={i}
                    cx={x0 + 20 + v * (PANEL_W - 40)}
                    cy={y0 + PANEL_H / 2}
                    r={5} fill={pointColor} opacity={0.9} />
                ))}
              </g>
            )}

            {spec.index === 1 && (
              <g>
                {/* Grid box */}
                <rect x={x0 + 20} y={y0 + 20}
                  width={PANEL_W - 40} height={PANEL_H - 40}
                  fill="none" stroke={colors.textMuted} strokeWidth={1} />
                {PTS_2D.map(([px, py], i) => (
                  <circle key={i}
                    cx={x0 + 20 + px * (PANEL_W - 40)}
                    cy={y0 + 20 + py * (PANEL_H - 40)}
                    r={5} fill={pointColor} opacity={0.9} />
                ))}
              </g>
            )}

            {spec.index === 2 && (
              <g>
                {/* Cube outline via 12 edges using oblique projection */}
                {(() => {
                  const corners: [number, number, number][] = [
                    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
                  ];
                  const edges: [number, number][] = [
                    [0, 1], [1, 2], [2, 3], [3, 0],
                    [4, 5], [5, 6], [6, 7], [7, 4],
                    [0, 4], [1, 5], [2, 6], [3, 7],
                  ];
                  const projected = corners.map(([cx, cy, cz]) => {
                    const [px, py] = project3D(cx, cy, cz);
                    return [
                      x0 + 20 + px * (PANEL_W - 40),
                      y0 + 20 + py * (PANEL_H - 40),
                    ] as [number, number];
                  });
                  return edges.map(([a, b], i) => (
                    <line key={i}
                      x1={projected[a][0]} y1={projected[a][1]}
                      x2={projected[b][0]} y2={projected[b][1]}
                      stroke={colors.textMuted} strokeWidth={1} opacity={0.55} />
                  ));
                })()}
                {PTS_3D.map(([px, py, pz], i) => {
                  const [projX, projY] = project3D(px, py, pz);
                  return (
                    <circle key={i}
                      cx={x0 + 20 + projX * (PANEL_W - 40)}
                      cy={y0 + 20 + projY * (PANEL_H - 40)}
                      r={5} fill={pointColor} opacity={0.9} />
                  );
                })}
              </g>
            )}

            {/* Subtitles under the panel */}
            <HaloText
              x={x0 + PANEL_W / 2} y={y0 + PANEL_H + 22}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={11} textAnchor="middle"
            >
              {spec.detailTop}
            </HaloText>
            <HaloText
              x={x0 + PANEL_W / 2} y={y0 + PANEL_H + 38}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={10} textAnchor="middle"
            >
              {spec.detailBottom}
            </HaloText>
          </g>
        );
      })}

      {/* Bridge annotation at bottom */}
      {bridgeOp > 0 && (
        <HaloText
          x={VBW / 2} y={VBH - 8}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={10} textAnchor="middle" opacity={bridgeOp}
        >
          To match 1D density at d=10 you would need 10¹⁰ points — a ten-thousand-kilometre leap.
        </HaloText>
      )}
    </svg>
  );
}
