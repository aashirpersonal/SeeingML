import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const VX = 4;
const VY = 2;

function arrowHeadPoints(x1: number, y1: number, x2: number, y2: number, size: number): string {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const pts: [number, number][] = [
    [x2, y2],
    [x2 - size * Math.cos(angle - 0.4), y2 - size * Math.sin(angle - 0.4)],
    [x2 - size * Math.cos(angle + 0.4), y2 - size * Math.sin(angle + 0.4)],
  ];
  return pts.map((p) => p.join(',')).join(' ');
}

export default function VectorAsArrowFigure({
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

  const axesP  = ease.outCubic(localProgress(0.00, 0.20, progress));
  const arrowP = ease.outCubic(localProgress(0.20, 0.55, progress));
  const compP  = ease.outCubic(localProgress(0.55, 0.80, progress));
  const labelP = ease.outCubic(localProgress(0.80, 1.00, progress));

  const pad = {
    top:    Math.max(20, height * 0.07),
    right:  Math.max(28, width * 0.07),
    bottom: Math.max(32, height * 0.11),
    left:   Math.max(36, width * 0.09),
  };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const fsz = {
    small:  Math.max(9,  width * 0.016),
    medium: Math.max(10, width * 0.018),
    large:  Math.max(11, width * 0.021),
  };

  const xScale = d3.scaleLinear([-0.6, 5.2], [0, plotW]);
  const yScale = d3.scaleLinear([-0.4, 3.0], [plotH, 0]);

  const ox  = xScale(0);
  const oy  = yScale(0);
  const tx  = xScale(VX);
  const ty  = yScale(VY);

  // Animated arrow tip
  const atx = ox + (tx - ox) * arrowP;
  const aty = oy + (ty - oy) * arrowP;

  const xTicks = [0, 1, 2, 3, 4];
  const yTicks = [0, 1, 2];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />
      <g transform={`translate(${pad.left},${pad.top})`}>

        {/* Axes */}
        {axesP > 0 && (
          <>
            <line x1={0} y1={oy} x2={plotW} y2={oy}
              stroke={colors.border} strokeWidth={1.5} opacity={axesP} />
            <line x1={ox} y1={0} x2={ox} y2={plotH}
              stroke={colors.border} strokeWidth={1.5} opacity={axesP} />

            {xTicks.map((t) => (
              <g key={`x${t}`} opacity={axesP}>
                <line x1={xScale(t)} y1={oy - 3} x2={xScale(t)} y2={oy + 3}
                  stroke={colors.textSubtle} strokeWidth={1} />
                <HaloText x={xScale(t)} y={oy + 13} fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={fsz.small} textAnchor="middle">{t}</HaloText>
              </g>
            ))}
            {yTicks.map((t) => (
              <g key={`y${t}`} opacity={axesP}>
                <line x1={ox - 3} y1={yScale(t)} x2={ox + 3} y2={yScale(t)}
                  stroke={colors.textSubtle} strokeWidth={1} />
                <HaloText x={ox - 7} y={yScale(t)} fill={colors.textSubtle} bg={colors.bgSubtle}
                  fontSize={fsz.small} textAnchor="end" dominantBaseline="middle">{t}</HaloText>
              </g>
            ))}

            <HaloText x={plotW - 2} y={oy - 6} fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="end" opacity={axesP}>x</HaloText>
            <HaloText x={ox + 5} y={6} fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="start" opacity={axesP}>y</HaloText>
          </>
        )}

        {/* Origin dot */}
        {axesP > 0 && (
          <circle cx={ox} cy={oy} r={3} fill={colors.textSubtle} opacity={axesP} />
        )}

        {/* Vector arrow */}
        {arrowP > 0 && (
          <>
            <line x1={ox} y1={oy} x2={atx} y2={aty}
              stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
            {arrowP >= 0.85 && (
              <polygon points={arrowHeadPoints(ox, oy, atx, aty, 10)}
                fill={colors.accent} />
            )}
          </>
        )}

        {/* Component dashed lines */}
        {compP > 0 && (
          <>
            <line x1={ox} y1={oy} x2={tx} y2={oy}
              stroke={colors.textMuted} strokeWidth={1.5}
              strokeDasharray="5,4" opacity={compP} />
            <line x1={tx} y1={oy} x2={tx} y2={ty}
              stroke={colors.textMuted} strokeWidth={1.5}
              strokeDasharray="5,4" opacity={compP} />
            <rect x={tx - 7} y={oy - 7} width={7} height={7}
              fill="none" stroke={colors.textSubtle} strokeWidth={1}
              opacity={compP * 0.7} />
          </>
        )}

        {/* Tip dot */}
        {arrowP > 0.9 && (
          <circle cx={tx} cy={ty} r={4}
            fill={colors.accent} stroke={colors.bgSubtle} strokeWidth={1.5}
            opacity={labelP} />
        )}

        {/* Labels */}
        {labelP > 0 && (
          <>
            <HaloText x={tx + 8} y={ty - 6}
              fill={colors.accent} bg={colors.bgSubtle}
              fontSize={fsz.large} textAnchor="start" opacity={labelP}>
              v = (4, 2)
            </HaloText>
            <HaloText x={(ox + tx) / 2} y={oy + 15}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle" opacity={labelP}>
              vₓ = 4
            </HaloText>
            <HaloText x={tx + 8} y={(oy + ty) / 2}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="start" dominantBaseline="middle"
              opacity={labelP}>
              vᵧ = 2
            </HaloText>
          </>
        )}
      </g>
    </svg>
  );
}
