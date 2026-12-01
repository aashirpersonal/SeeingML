import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const L = (epoch: number) => 0.18 + 2.32 * Math.exp(-0.07 * epoch);
const dL = (epoch: number) => (L(epoch + 0.5) - L(epoch - 0.5)) / 1;

const POINTS = [
  { epoch: 8,  label: 'Epoch 8 — loss falling fast' },
  { epoch: 35, label: 'Epoch 35 — slowing down' },
  { epoch: 80, label: 'Epoch 80 — nearly converged, slope \u2248 0' },
] as const;

export default function LossCurveDerivativeFigure({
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
  const curveP = ease.outCubic(localProgress(0.00, 0.45, progress));
  const ptAP   = ease.outCubic(localProgress(0.50, 0.60, progress));
  const ptBP   = ease.outCubic(localProgress(0.65, 0.75, progress));
  const ptCP   = ease.outCubic(localProgress(0.80, 0.90, progress));
  const ptPs   = [ptAP, ptBP, ptCP] as const;

  // ── Layout ──────────────────────────────────────────────────────────────────
  const pad = {
    top:    Math.max(20, height * 0.06),
    bottom: Math.max(44, height * 0.13),
    left:   Math.max(48, width  * 0.10),
    right:  Math.max(20, width  * 0.05),
  };
  const cW = width  - pad.left - pad.right;
  const cH = height - pad.top  - pad.bottom;

  const xDom: [number, number] = [0, 100];
  const yDom: [number, number] = [0, 2.8];
  const xSc = d3.scaleLinear().domain(xDom).range([pad.left, pad.left + cW]);
  const ySc = d3.scaleLinear().domain(yDom).range([pad.top + cH, pad.top]);

  // ── Loss curve (200 points, 0→100 in 0.5 steps) ─────────────────────────
  const allPts: [number, number][] = d3.range(201).map((i) => {
    const ep = i * 0.5;
    return [xSc(ep), ySc(L(ep))];
  });
  const nCurve = Math.max(2, Math.round(201 * curveP));
  const curveLineGen = d3.line<[number, number]>()
    .x((d) => d[0]).y((d) => d[1])
    .curve(d3.curveCatmullRom);
  const curveD = curveLineGen(allPts.slice(0, nCurve)) ?? '';

  // ── Tick config ────────────────────────────────────────────────────────────
  const xTicks = [0, 20, 40, 60, 80, 100];
  const yTicks = [0, 0.5, 1.0, 1.5, 2.0, 2.5];
  const fsz = {
    tick:  Math.max(9,  width * 0.018),
    label: Math.max(10, width * 0.019),
    axis:  Math.max(10, width * 0.020),
  };

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Grid */}
      {xTicks.map((t) => (
        <line key={`xg${t}`}
          x1={xSc(t)} y1={pad.top} x2={xSc(t)} y2={pad.top + cH}
          stroke={colors.border} strokeWidth={0.5} opacity={0.5} />
      ))}
      {yTicks.map((t) => (
        <line key={`yg${t}`}
          x1={pad.left} y1={ySc(t)} x2={pad.left + cW} y2={ySc(t)}
          stroke={colors.border} strokeWidth={0.5} opacity={0.5} />
      ))}

      {/* Axes */}
      <line x1={pad.left} y1={pad.top + cH} x2={pad.left + cW} y2={pad.top + cH}
        stroke={colors.border} strokeWidth={1.5} />
      <line x1={pad.left} y1={pad.top} x2={pad.left} y2={pad.top + cH}
        stroke={colors.border} strokeWidth={1.5} />

      {/* X tick labels */}
      {xTicks.map((t) => (
        <HaloText key={`xl${t}`}
          x={xSc(t)} y={pad.top + cH + 16}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="middle">{t}</HaloText>
      ))}

      {/* Y tick labels */}
      {yTicks.map((t) => (
        <HaloText key={`yl${t}`}
          x={pad.left - 8} y={ySc(t)}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="end" dominantBaseline="middle">
          {t.toFixed(1)}
        </HaloText>
      ))}

      {/* Axis labels */}
      <HaloText x={pad.left + cW / 2} y={height - 6}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={fsz.axis} textAnchor="middle">Training epoch</HaloText>
      <g transform={`translate(${Math.max(12, width * 0.025)}, ${pad.top + cH / 2}) rotate(-90)`}>
        <HaloText x={0} y={0}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.axis} textAnchor="middle" dominantBaseline="middle">Loss</HaloText>
      </g>

      {/* Loss curve */}
      {curveP > 0 && (
        <path d={curveD} stroke={colors.text} strokeWidth={2.5}
          fill="none" strokeLinecap="round" />
      )}

      {/* Annotated points with tangent lines and labels */}
      {POINTS.map((pt, i) => {
        const p = ptPs[i];
        if (p <= 0) return null;

        const ep = pt.epoch;
        const ly = L(ep);
        const slope = dL(ep);
        const px = xSc(ep), py = ySc(ly);

        // Tangent endpoints: extend ±12 epochs, clipped to domain
        const epL = Math.max(0, ep - 12);
        const epR = Math.min(100, ep + 12);
        const tyL = ly + slope * (epL - ep);
        const tyR = ly + slope * (epR - ep);

        // Label positioning
        const labelX = i === 2 ? px - 8  : px + 8;
        const labelY = i === 1 ? py - 18 : py - 22;
        const anchor = i === 2 ? 'end' : 'start';

        return (
          <g key={ep} opacity={p}>
            {/* Tangent line */}
            <line
              x1={xSc(epL)} y1={ySc(tyL)}
              x2={xSc(epR)} y2={ySc(tyR)}
              stroke={colors.accent} strokeWidth={2} opacity={0.9}
              strokeLinecap="round"
            />
            {/* Point marker */}
            <circle cx={px} cy={py} r={5}
              fill={colors.accent} stroke={colors.bgSubtle} strokeWidth={2} />
            {/* Label */}
            <HaloText
              x={labelX} y={labelY}
              fill={colors.text} bg={colors.bgSubtle}
              fontSize={fsz.label} textAnchor={anchor}>
              {pt.label}
            </HaloText>
          </g>
        );
      })}
    </svg>
  );
}
