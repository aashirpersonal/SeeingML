import { useEffect, useRef, useState } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText } from './figureUtils';
import type { FigureComponentProps } from './types';

// Module-level store (pattern requirement — animate prop drives local loop).
const _useStore = createFigureStore();

// Clip a line through (px, py) with slope m to the data bounding box.
// Returns [x1, y1, x2, y2] data coords, or null if not computable.
function clipLine(
  px: number, py: number, m: number,
  xMin: number, xMax: number, yMin: number, yMax: number,
): [number, number, number, number] | null {
  const pts: [number, number][] = [];

  if (Math.abs(m) > 0.0001) {
    const xYmin = px + (yMin - py) / m;
    if (xYmin >= xMin && xYmin <= xMax) pts.push([xYmin, yMin]);
    const xYmax = px + (yMax - py) / m;
    if (xYmax >= xMin && xYmax <= xMax) pts.push([xYmax, yMax]);
  }

  const yXmin = py + m * (xMin - px);
  if (yXmin > yMin && yXmin < yMax) pts.push([xMin, yXmin]);
  const yXmax = py + m * (xMax - px);
  if (yXmax > yMin && yXmax < yMax) pts.push([xMax, yXmax]);

  if (pts.length < 2) return null;
  pts.sort((a, b) => a[0] - b[0]);
  return [pts[0][0], pts[0][1], pts[pts.length - 1][0], pts[pts.length - 1][1]];
}

export default function SecantToTangentFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [localProgress, setLocalProgress] = useState(0);
  const rafRef = useRef<number | null>(null);
  const startTimeRef = useRef<number | null>(null);

  // Looping animation: 3s move + 1s hold = 4s cycle.
  useEffect(() => {
    if (!animate) return;
    const CYCLE = 4000;
    const loop = (now: number) => {
      if (startTimeRef.current === null) startTimeRef.current = now;
      const elapsed = (now - startTimeRef.current) % CYCLE;
      setLocalProgress(elapsed / CYCLE);
      rafRef.current = requestAnimationFrame(loop);
    };
    rafRef.current = requestAnimationFrame(loop);
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
        startTimeRef.current = null;
      }
    };
  }, [animate]);

  // Q position: 0→0.75 cycle moves x=3→1.05 (ease-out cubic); 0.75→1.0 holds.
  const MOVE_END = 0.75;
  const rawMove = Math.min(localProgress / MOVE_END, 1);
  const easedMove = 1 - Math.pow(1 - rawMove, 3);
  const qX = 3 - easedMove * (3 - 1.05);
  const isHolding = localProgress >= MOVE_END;

  const xDom: [number, number] = [-0.5, 3.5];
  const yDom: [number, number] = [-0.5, 10];

  const pad = {
    top:    Math.max(32, height * 0.09),
    bottom: Math.max(36, height * 0.10),
    left:   Math.max(40, width  * 0.10),
    right:  Math.max(24, width  * 0.06),
  };
  const cW = width  - pad.left - pad.right;
  const cH = height - pad.top  - pad.bottom;

  const xSc = d3.scaleLinear().domain(xDom).range([pad.left, pad.left + cW]);
  const ySc = d3.scaleLinear().domain(yDom).range([pad.top + cH, pad.top]);

  // Parabola path
  const lineGen = d3.line<[number, number]>()
    .x((d) => d[0]).y((d) => d[1])
    .defined((d) => d[1] >= pad.top - 4 && d[1] <= pad.top + cH + 4)
    .curve(d3.curveCatmullRom);
  const parabPts: [number, number][] = d3.range(200).map((i) => {
    const x = xDom[0] + i * (xDom[1] - xDom[0]) / 199;
    return [xSc(x), ySc(x * x)];
  });
  const parabolaD = lineGen(parabPts) ?? '';

  // Fixed point P at (1, 1)
  const Px = xSc(1), Py = ySc(1);
  // Animated point Q
  const Qx = xSc(qX), Qy = ySc(qX * qX);

  // Secant slope and line
  const h = qX - 1;
  const slope = Math.abs(h) > 0.0001 ? (qX * qX - 1) / h : 2;
  const line = clipLine(1, 1, slope, xDom[0], xDom[1], yDom[0], yDom[1]);

  const fsz = {
    tick:  Math.max(9,  width * 0.018),
    label: Math.max(10, width * 0.020),
    info:  Math.max(11, width * 0.022),
  };

  const xTicks = [0, 1, 2, 3];
  const yTicks = [0, 2, 4, 6, 8];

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
      <line x1={pad.left} y1={ySc(0)} x2={pad.left + cW} y2={ySc(0)}
        stroke={colors.border} strokeWidth={1.5} />
      <line x1={xSc(0)} y1={pad.top} x2={xSc(0)} y2={pad.top + cH}
        stroke={colors.border} strokeWidth={1.5} />

      {/* Tick labels */}
      {xTicks.map((t) => (
        <HaloText key={`xl${t}`}
          x={xSc(t)} y={pad.top + cH + 16}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="middle">{t}</HaloText>
      ))}
      {yTicks.map((t) => (
        <HaloText key={`yl${t}`}
          x={pad.left - 8} y={ySc(t)}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="end" dominantBaseline="middle">{t}</HaloText>
      ))}

      {/* Axis labels */}
      <HaloText x={pad.left + cW} y={ySc(0) + 18}
        fill={colors.textSubtle} bg={colors.bgSubtle}
        fontSize={fsz.tick} textAnchor="middle">x</HaloText>
      <HaloText x={xSc(0) + 10} y={pad.top - 6}
        fill={colors.textSubtle} bg={colors.bgSubtle}
        fontSize={fsz.tick} textAnchor="start">y = x²</HaloText>

      {/* Parabola */}
      <path d={parabolaD} stroke={colors.textMuted} strokeWidth={2}
        fill="none" strokeLinecap="round" />

      {/* Secant / tangent line */}
      {line && (
        <line
          x1={xSc(line[0])} y1={ySc(line[1])}
          x2={xSc(line[2])} y2={ySc(line[3])}
          stroke={colors.accent}
          strokeWidth={isHolding ? 2.5 : 2}
          opacity={0.85}
          strokeLinecap="round"
        />
      )}

      {/* Point P */}
      <circle cx={Px} cy={Py} r={5} fill={colors.accent}
        stroke={colors.bgSubtle} strokeWidth={2} />
      <HaloText x={Px - 12} y={Py - 10}
        fill={colors.accent} bg={colors.bgSubtle}
        fontSize={fsz.label} textAnchor="end">P (1, 1)</HaloText>

      {/* Point Q (hidden during hold) */}
      {!isHolding && (
        <>
          <circle cx={Qx} cy={Qy} r={4} fill={colors.text}
            stroke={colors.bgSubtle} strokeWidth={2} />
          <HaloText x={Qx + 8} y={Qy - 8}
            fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={fsz.label} textAnchor="start">Q</HaloText>
        </>
      )}

      {/* Info label */}
      <HaloText x={pad.left + 8} y={pad.top + 18}
        fill={colors.text} bg={colors.bgSubtle}
        fontSize={fsz.info} textAnchor="start">
        {isHolding
          ? 'h \u2192 0,  slope \u2192 2'
          : `h = ${h.toFixed(3)},  slope = ${slope.toFixed(3)}`}
      </HaloText>

      {/* Tangent label at convergence */}
      {isHolding && line && (
        <HaloText
          x={xSc((line[0] + line[2]) / 2) + 8}
          y={ySc((line[1] + line[3]) / 2) - 12}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fsz.label} textAnchor="start">
          tangent line
        </HaloText>
      )}
    </svg>
  );
}
