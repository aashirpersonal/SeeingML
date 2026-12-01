import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// Amber for descent arrow — data-vis colour (exception to CSS-var rule)
const AMBER = '#f5a623';

// Contour circles for L(w1,w2) = w1² + w2²
const CONTOUR_RADII = [Math.sqrt(0.5), 1, Math.sqrt(2), Math.sqrt(3), Math.sqrt(5), Math.sqrt(8)];

// Current position: w = (2, 1.5)
const W1 = 2;
const W2 = 1.5;
// Gradient = (2*W1, 2*W2) = (4, 3), |grad| = 5
const GRAD_X = 4;
const GRAD_Y = 3;
const GRAD_MAG = Math.sqrt(GRAD_X ** 2 + GRAD_Y ** 2); // 5
const NORM_X = GRAD_X / GRAD_MAG; // 0.8
const NORM_Y = GRAD_Y / GRAD_MAG; // 0.6
// Arrow length in math coords
const ARROW_LEN = 0.7;

export default function GradientDescentStep2DFigure({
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

  // ── Square plot area centred in canvas ──────────────────────────────────────
  const pad  = Math.max(28, Math.min(width, height) * 0.08);
  const size = Math.min(width - 2 * pad, height - 2 * pad);
  const offX = (width  - size) / 2;
  const offY = (height - size) / 2;

  const xScale = d3.scaleLinear([-3, 3], [0, size]);
  const yScale = d3.scaleLinear([-3, 3], [size, 0]);

  const fsz = {
    small:  Math.max(9,  width * 0.016),
    medium: Math.max(10, width * 0.018),
  };

  // ── Animation phases ────────────────────────────────────────────────────────
  const mapFade   = ease.outCubic(localProgress(0.00, 0.20, progress));
  const gradDraw  = ease.outCubic(localProgress(0.20, 0.45, progress));
  const gradLabel = ease.outCubic(localProgress(0.45, 0.58, progress));
  // pause 0.58–0.65
  const stepDraw  = ease.outCubic(localProgress(0.65, 0.88, progress));
  const stepLabel = ease.outCubic(localProgress(0.88, 1.00, progress));

  // Screen coords for all arrow endpoints
  const ptX  = xScale(W1);
  const ptY  = yScale(W2);
  const gaX2 = xScale(W1 + NORM_X * ARROW_LEN);
  const gaY2 = yScale(W2 + NORM_Y * ARROW_LEN);
  const daX2 = xScale(W1 - NORM_X * ARROW_LEN);
  const daY2 = yScale(W2 - NORM_Y * ARROW_LEN);

  // ── Arrow renderer (shaft + triangle arrowhead) ─────────────────────────────
  function drawArrow(
    x1: number, y1: number,
    x2: number, y2: number,
    color: string,
  ) {
    const dx  = x2 - x1;
    const dy  = y2 - y1;
    const len = Math.sqrt(dx * dx + dy * dy);
    const ux  = len > 0 ? dx / len : 0;
    const uy  = len > 0 ? dy / len : 0;
    const hs  = 10;
    const hx  = x2 - ux * hs;
    const hy  = y2 - uy * hs;
    return (
      <>
        <line x1={x1} y1={y1} x2={hx} y2={hy}
          stroke={color} strokeWidth={2.5} strokeLinecap="round" />
        <polygon
          points={`${x2},${y2} ${hx - uy * hs * 0.5},${hy + ux * hs * 0.5} ${hx + uy * hs * 0.5},${hy - ux * hs * 0.5}`}
          fill={color}
        />
      </>
    );
  }

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* ── Base map layer (fades in first) ──────────────────────────────────── */}
      <g transform={`translate(${offX},${offY})`} opacity={mapFade}>

        {/* Axes */}
        <line x1={0} y1={yScale(0)} x2={size} y2={yScale(0)}
          stroke={colors.border} strokeWidth={1} opacity={0.5} />
        <line x1={xScale(0)} y1={0} x2={xScale(0)} y2={size}
          stroke={colors.border} strokeWidth={1} opacity={0.5} />

        {/* Axis labels */}
        <HaloText x={size + 4} y={yScale(0) + 4}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="start">
          w₁
        </HaloText>
        <HaloText x={xScale(0) + 4} y={-8}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="start">
          w₂
        </HaloText>

        {/* Contour circles */}
        {CONTOUR_RADII.map((r, i) => (
          <ellipse key={i}
            cx={xScale(0)} cy={yScale(0)}
            rx={xScale(r) - xScale(0)} ry={yScale(0) - yScale(r)}
            fill="none" stroke={colors.border} strokeWidth={1} />
        ))}

        {/* Current position marker */}
        <circle cx={ptX} cy={ptY} r={6}
          fill={colors.text} stroke={colors.bgSubtle} strokeWidth={1.5} />
        <HaloText x={ptX + 10} y={ptY - 12}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={fsz.small} textAnchor="start">
          current w
        </HaloText>
      </g>

      {/* ── Gradient arrow (uphill — accent) ─────────────────────────────────── */}
      {gradDraw > 0 && (
        <g transform={`translate(${offX},${offY})`} opacity={gradDraw}>
          {drawArrow(ptX, ptY, gaX2, gaY2, colors.accent)}
        </g>
      )}
      {gradLabel > 0 && (
        <g transform={`translate(${offX},${offY})`}>
          <HaloText
            x={gaX2 + 8} y={gaY2 - 8}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.small} textAnchor="start" opacity={gradLabel}>
            ∇L (uphill)
          </HaloText>
        </g>
      )}

      {/* ── Descent arrow (downhill — amber) ─────────────────────────────────── */}
      {stepDraw > 0 && (
        <g transform={`translate(${offX},${offY})`} opacity={stepDraw}>
          {drawArrow(ptX, ptY, daX2, daY2, AMBER)}
        </g>
      )}
      {stepLabel > 0 && (
        <g transform={`translate(${offX},${offY})`}>
          <HaloText
            x={daX2 - 8} y={daY2 + 16}
            fill={AMBER} bg={colors.bgSubtle}
            fontSize={fsz.small} textAnchor="end" opacity={stepLabel}>
            −η∇L (downhill)
          </HaloText>
        </g>
      )}
    </svg>
  );
}
