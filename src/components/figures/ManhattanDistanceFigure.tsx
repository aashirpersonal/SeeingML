import { useEffect, useMemo } from 'react';
import { scaleLinear } from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

export default function ManhattanDistanceFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start = useStore((s) => s.start);
  const reset = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) {
      reset();
      start();
    }
  }, [animate, reset, start]);

  const pad = {
    top: Math.max(28, height * 0.09),
    bottom: Math.max(44, height * 0.14),
    left: Math.max(52, width * 0.14),
    right: Math.max(20, width * 0.06),
  };
  const chartW = width - pad.left - pad.right;
  const chartH = height - pad.top - pad.bottom;

  // Zoomed domain: just the region containing both songs
  const xScale = scaleLinear().domain([0.10, 0.50]).range([pad.left, pad.left + chartW]);
  const yScale = scaleLinear().domain([0.70, 1.00]).range([pad.top + chartH, pad.top]);

  // Song positions
  const songA = { x: xScale(0.31), y: yScale(0.88) };
  const songB = { x: xScale(0.28), y: yScale(0.82) };

  // Euclidean line length in screen space
  const euclLen = useMemo(
    () => Math.hypot(songB.x - songA.x, songB.y - songA.y),
    [songA.x, songA.y, songB.x, songB.y],
  );

  // Manhattan corner point
  const corner = { x: songB.x, y: songA.y };

  // Animation phases
  const dotsP    = ease.outCubic(localProgress(0,    0.20, progress));
  const euclP    = ease.outCubic(localProgress(0.20, 0.45, progress));
  const manhHorP = ease.outCubic(localProgress(0.45, 0.65, progress));
  const manhVerP = ease.outCubic(localProgress(0.65, 0.82, progress));
  const labelsP  = ease.outCubic(localProgress(0.82, 1.00, progress));

  // X-axis ticks for zoomed domain
  const xTicks = [0.10, 0.20, 0.30, 0.40, 0.50];
  const yTicks = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00];

  const tickFsz  = Math.max(8,  width * 0.017);
  const labelFsz = Math.max(10, width * 0.022);
  const stepFsz  = Math.max(10, width * 0.022);
  const dotR     = Math.max(7,  width * 0.016);
  const cornerSz = Math.max(6,  width * 0.014);

  // Midpoints for step labels
  const horMid = { x: (songA.x + corner.x) / 2, y: corner.y - 14 };
  const verMid = { x: corner.x + 14,             y: (corner.y + songB.y) / 2 };

  // Summary label positions
  const euclMid = {
    x: (songA.x + songB.x) / 2 + 14,
    y: (songA.y + songB.y) / 2 - 10,
  };
  const manhLblPt = { x: corner.x + 14, y: corner.y + 18 };

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Axes */}
      <line
        x1={pad.left} y1={pad.top + chartH}
        x2={pad.left + chartW} y2={pad.top + chartH}
        stroke={colors.border} strokeWidth={1.5}
      />
      <line
        x1={pad.left} y1={pad.top}
        x2={pad.left} y2={pad.top + chartH}
        stroke={colors.border} strokeWidth={1.5}
      />

      {/* X-axis ticks */}
      {xTicks.map((t) => (
        <g key={t}>
          <line
            x1={xScale(t)} y1={pad.top + chartH}
            x2={xScale(t)} y2={pad.top + chartH + 4}
            stroke={colors.border} strokeWidth={1}
          />
          <HaloText
            x={xScale(t)} y={pad.top + chartH + 16}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={tickFsz} textAnchor="middle"
          >
            {t.toFixed(2)}
          </HaloText>
        </g>
      ))}

      {/* Y-axis ticks */}
      {yTicks.map((t) => (
        <g key={t}>
          <line
            x1={pad.left - 4} y1={yScale(t)}
            x2={pad.left} y2={yScale(t)}
            stroke={colors.border} strokeWidth={1}
          />
          <HaloText
            x={pad.left - 8} y={yScale(t)}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={tickFsz} textAnchor="end" dominantBaseline="middle"
          >
            {t.toFixed(2)}
          </HaloText>
        </g>
      ))}

      {/* Axis labels */}
      <HaloText
        x={pad.left + chartW / 2} y={height - Math.max(4, height * 0.02)}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={labelFsz} textAnchor="middle"
      >
        Energy →
      </HaloText>
      <g transform={`translate(${Math.max(12, width * 0.035)}, ${pad.top + chartH / 2}) rotate(-90)`}>
        <HaloText
          x={0} y={0}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={labelFsz} textAnchor="middle" dominantBaseline="middle"
        >
          ↑ Acousticness
        </HaloText>
      </g>

      {/* Euclidean dashed line — draws on using strokeDashoffset */}
      {euclP > 0 && (
        <line
          x1={songA.x} y1={songA.y}
          x2={songB.x} y2={songB.y}
          stroke={colors.textSubtle}
          strokeWidth={2}
          strokeDasharray={`${euclLen}`}
          strokeDashoffset={euclLen * (1 - euclP)}
          strokeLinecap="round"
          opacity={0.75}
        />
      )}

      {/* Manhattan horizontal segment */}
      {manhHorP > 0 && (
        <line
          x1={songA.x} y1={corner.y}
          x2={songA.x + (corner.x - songA.x) * manhHorP} y2={corner.y}
          stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round"
        />
      )}

      {/* Manhattan vertical segment */}
      {manhVerP > 0 && (
        <line
          x1={corner.x} y1={corner.y}
          x2={corner.x} y2={corner.y + (songB.y - corner.y) * manhVerP}
          stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round"
        />
      )}

      {/* Right-angle marker at corner — appears when vertical starts */}
      {manhVerP > 0 && (
        <path
          d={`M ${corner.x - cornerSz} ${corner.y} L ${corner.x - cornerSz} ${corner.y + cornerSz} L ${corner.x} ${corner.y + cornerSz}`}
          fill="none"
          stroke={colors.accent}
          strokeWidth={1.5}
          opacity={Math.min(1, manhVerP * 2)}
        />
      )}

      {/* Step labels */}
      {labelsP > 0 && (
        <>
          {/* Δenergy above horizontal segment */}
          <HaloText
            x={horMid.x} y={horMid.y}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={stepFsz} textAnchor="middle" opacity={labelsP}
          >
            Δenergy = 0.03
          </HaloText>

          {/* Δacousticness right of vertical segment */}
          <HaloText
            x={verMid.x} y={verMid.y}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={stepFsz} textAnchor="start" dominantBaseline="middle" opacity={labelsP}
          >
            Δacousticness = 0.06
          </HaloText>

          {/* Euclidean summary */}
          <HaloText
            x={euclMid.x} y={euclMid.y}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={stepFsz} textAnchor="start" opacity={labelsP}
          >
            Euclidean = 0.07
          </HaloText>

          {/* Manhattan summary */}
          <HaloText
            x={manhLblPt.x} y={manhLblPt.y}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={stepFsz} textAnchor="start" opacity={labelsP}
          >
            Manhattan = 0.09
          </HaloText>
        </>
      )}

      {/* Song dots */}
      <circle
        cx={songA.x} cy={songA.y} r={dotR}
        fill={colors.accent} fillOpacity={0.90}
        stroke={colors.bgSubtle} strokeWidth={2}
        opacity={dotsP}
      />
      <circle
        cx={songB.x} cy={songB.y} r={dotR}
        fill={colors.accent} fillOpacity={0.70}
        stroke={colors.bgSubtle} strokeWidth={2}
        opacity={dotsP}
      />

      {/* Dot labels */}
      <HaloText
        x={songA.x} y={songA.y - dotR - 10}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={Math.max(10, width * 0.020)} textAnchor="middle"
        opacity={dotsP}
      >
        Song A
      </HaloText>
      <HaloText
        x={songB.x} y={songB.y + dotR + 14}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={Math.max(10, width * 0.020)} textAnchor="middle"
        opacity={dotsP}
      >
        Song B
      </HaloText>
    </svg>
  );
}
