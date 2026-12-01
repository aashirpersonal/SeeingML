// Implementation note: uses 2-panel side-by-side fallback design (pedagogically
// equivalent to isometric 3D). Left panel: L vs w₁ with w₂=2 fixed.
// Right panel: L vs w₂ with w₁=1 fixed. Each panel shows a tangent at the
// current point (1, 2), with slope labelled as the partial derivative.

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// Current point: w₁=1, w₂=2 → L = 1² + 2² = 5
const CUR_W1 = 1;
const CUR_W2 = 2;
const CUR_L  = 5;

// Left slice: L(w₁) = w₁² + 4 (w₂=2 fixed). Tangent at w₁=1: slope = 2w₁ = 2
// Right slice: L(w₂) = 1 + w₂² (w₁=1 fixed). Tangent at w₂=2: slope = 2w₂ = 4

function leftL(w1: number)  { return w1 * w1 + 4; }
function rightL(w2: number) { return 1 + w2 * w2; }

function leftTangent(w1: number)  { return CUR_L + 2 * (w1 - CUR_W1); }
function rightTangent(w2: number) { return CUR_L + 4 * (w2 - CUR_W2); }

export default function PartialDerivativeSliceFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // ── Animation phases ────────────────────────────────────────────────────────
  const curveP   = ease.outCubic(localProgress(0.00, 0.30, progress));
  const tan1P    = ease.outCubic(localProgress(0.35, 0.60, progress));
  const label1P  = ease.outCubic(localProgress(0.58, 0.68, progress));
  const tan2P    = ease.outCubic(localProgress(0.68, 0.88, progress));
  const label2P  = ease.outCubic(localProgress(0.86, 0.95, progress));
  const gradLblP = ease.outCubic(localProgress(0.93, 1.00, progress));

  // ── Layout ──────────────────────────────────────────────────────────────────
  const gapOuter = Math.max(12, width * 0.04);
  const gapInner = Math.max(16, width * 0.05);
  const panelW   = (width - 2 * gapOuter - gapInner) / 2;
  const padTop   = Math.max(24, height * 0.08);
  const padBot   = Math.max(28, height * 0.10);
  const padLeft  = Math.max(28, width * 0.06);
  const padRight = Math.max(10, width * 0.025);
  const plotW    = panelW - padLeft - padRight;
  const plotH    = height - padTop - padBot;

  const fsz = {
    tiny:   Math.max(8,  width * 0.013),
    small:  Math.max(9,  width * 0.015),
    medium: Math.max(10, width * 0.017),
    large:  Math.max(11, width * 0.020),
  };

  // ── D3 scales ───────────────────────────────────────────────────────────────
  // Left panel: w₁ ∈ [-2, 2], L ∈ [2, 10]
  const xL = d3.scaleLinear([-2, 2], [0, plotW]);
  const yL = d3.scaleLinear([2, 10], [plotH, 0]);

  // Right panel: w₂ ∈ [-0.5, 3.5], L ∈ [0, 14]
  const xR = d3.scaleLinear([-0.5, 3.5], [0, plotW]);
  const yR = d3.scaleLinear([0, 14],     [plotH, 0]);

  // ── Curve point arrays ───────────────────────────────────────────────────────
  const nPts = 60;

  const leftCurve = d3.range(nPts).map((i) => {
    const w1 = -2 + i * (4 / (nPts - 1));
    return [xL(w1), yL(leftL(w1))] as [number, number];
  });

  const rightCurve = d3.range(nPts).map((i) => {
    const w2 = -0.5 + i * (4 / (nPts - 1));
    return [xR(w2), yR(rightL(w2))] as [number, number];
  });

  // Tangent lines — extend ±0.8 units from current point
  const leftTanPts: [number, number][] = [
    [xL(CUR_W1 - 0.8), yL(leftTangent(CUR_W1 - 0.8))],
    [xL(CUR_W1 + 0.8), yL(leftTangent(CUR_W1 + 0.8))],
  ];
  const rightTanPts: [number, number][] = [
    [xR(CUR_W2 - 0.8), yR(rightTangent(CUR_W2 - 0.8))],
    [xR(CUR_W2 + 0.8), yR(rightTangent(CUR_W2 + 0.8))],
  ];

  const lineGen = d3.line<[number, number]>().x((d) => d[0]).y((d) => d[1]);

  // Clip curve path to plotH range
  const curvePath = (pts: [number, number][]) =>
    lineGen(pts.filter(([, y]) => y >= 0 && y <= plotH)) ?? '';

  // ── Left panel origin ───────────────────────────────────────────────────────
  const lPanelX = gapOuter;
  // ── Right panel origin ──────────────────────────────────────────────────────
  const rPanelX = gapOuter + panelW + gapInner;

  function renderPanel(
    panelX: number,
    xScale: d3.ScaleLinear<number, number>,
    yScale: d3.ScaleLinear<number, number>,
    curvePts: [number, number][],
    tanPts: [number, number][],
    curPx: number, // current point x in plot coords
    curPy: number, // current point y in plot coords
    tanPhase: number,
    labelPhase: number,
    tanColor: string,
    slopeLabel: string,
    xLabel: string,
    title: string,
    xTicks: number[],
    yTicks: number[],
  ) {
    const tx = panelX + padLeft;
    const ty = padTop;

    return (
      <g transform={`translate(${tx},${ty})`}>
        {/* Title */}
        <HaloText x={plotW / 2} y={-12}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="middle">
          {title}
        </HaloText>

        {/* Axes */}
        <line x1={0} y1={plotH} x2={plotW} y2={plotH}
          stroke={colors.border} strokeWidth={1} opacity={0.7} />
        <line x1={0} y1={0} x2={0} y2={plotH}
          stroke={colors.border} strokeWidth={1} opacity={0.7} />

        {/* x-axis label */}
        <HaloText x={plotW / 2} y={plotH + padBot - 4}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="middle">
          {xLabel}
        </HaloText>

        {/* L axis label */}
        <HaloText x={-padLeft + 8} y={plotH / 2}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="middle"
          dominantBaseline="middle">
          L
        </HaloText>

        {/* x ticks */}
        {xTicks.map((t) => (
          <g key={`xt${t}`}>
            <line x1={xScale(t)} y1={plotH - 3} x2={xScale(t)} y2={plotH + 3}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(t)} y={plotH + 12}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.tiny} textAnchor="middle">
              {t}
            </HaloText>
          </g>
        ))}

        {/* y ticks */}
        {yTicks.map((t) => (
          <g key={`yt${t}`}>
            <line x1={-3} y1={yScale(t)} x2={3} y2={yScale(t)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={-6} y={yScale(t)}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz.tiny} textAnchor="end" dominantBaseline="middle">
              {t}
            </HaloText>
          </g>
        ))}

        {/* Parabolic curve */}
        {curveP > 0 && (
          <path
            d={curvePath(curvePts)}
            fill="none"
            stroke={colors.textMuted}
            strokeWidth={2}
            opacity={curveP}
            strokeLinecap="round"
          />
        )}

        {/* Current point marker */}
        {curveP > 0 && (
          <circle cx={curPx} cy={curPy} r={4}
            fill={colors.accent} opacity={curveP}
            stroke={colors.bgSubtle} strokeWidth={1} />
        )}

        {/* Tangent line */}
        {tanPhase > 0 && (
          <line
            x1={tanPts[0]![0]} y1={tanPts[0]![1]}
            x2={tanPts[1]![0]} y2={tanPts[1]![1]}
            stroke={tanColor} strokeWidth={2} opacity={tanPhase}
            strokeLinecap="round"
          />
        )}

        {/* Slope label */}
        {labelPhase > 0 && (
          <HaloText
            x={tanPts[1]![0] + 4} y={tanPts[1]![1] - 4}
            fill={tanColor} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="start" opacity={labelPhase}>
            {slopeLabel}
          </HaloText>
        )}
      </g>
    );
  }

  // Current point screen coords
  const lCurX = xL(CUR_W1);
  const lCurY = yL(CUR_L);
  const rCurX = xR(CUR_W2);
  const rCurY = yR(CUR_L);

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Divider line between panels */}
      <line
        x1={gapOuter + panelW + gapInner / 2}
        y1={padTop}
        x2={gapOuter + panelW + gapInner / 2}
        y2={height - padBot}
        stroke={colors.border} strokeWidth={1} opacity={0.4}
      />

      {/* Left panel: L vs w₁ (w₂ = 2 fixed) */}
      {renderPanel(
        lPanelX,
        xL, yL,
        leftCurve,
        leftTanPts,
        lCurX, lCurY,
        tan1P,
        label1P,
        colors.accent,
        '∂L/∂w₁ = 2',
        'w₁',
        'Slice along w₁ direction (w₂ = 2)',
        [-2, -1, 0, 1, 2],
        [4, 6, 8],
      )}

      {/* Right panel: L vs w₂ (w₁ = 1 fixed) */}
      {renderPanel(
        rPanelX,
        xR, yR,
        rightCurve,
        rightTanPts,
        rCurX, rCurY,
        tan2P,
        label2P,
        colors.textMuted,
        '∂L/∂w₂ = 4',
        'w₂',
        'Slice along w₂ direction (w₁ = 1)',
        [0, 1, 2, 3],
        [0, 4, 8, 12],
      )}

      {/* Gradient assembly label */}
      {gradLblP > 0 && (
        <HaloText
          x={width / 2}
          y={height - 6}
          fill={colors.accent}
          bg={colors.bgSubtle}
          fontSize={fsz.large}
          textAnchor="middle"
          opacity={gradLblP}>
          gradient = (∂L/∂w₁, ∂L/∂w₂) = (2, 4)
        </HaloText>
      )}
    </svg>
  );
}
