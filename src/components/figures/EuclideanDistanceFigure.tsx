import { useEffect } from 'react';
import { scaleLinear } from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

export default function EuclideanDistanceFigure({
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
    top: Math.max(28, height * 0.08),
    bottom: Math.max(40, height * 0.12),
    left: Math.max(44, width * 0.12),
    right: Math.max(20, width * 0.06),
  };
  const chartW = width - pad.left - pad.right;
  const chartH = height - pad.top - pad.bottom;

  const xScale = scaleLinear().domain([0, 1]).range([pad.left, pad.left + chartW]);
  const yScale = scaleLinear().domain([0, 1]).range([pad.top + chartH, pad.top]);

  const songs = [
    { id: 'A', label: 'Song A (jazz)',       energy: 0.31, acousticness: 0.88 },
    { id: 'B', label: 'Song B (folk)',        energy: 0.28, acousticness: 0.82 },
    { id: 'C', label: 'Song C (pop)',         energy: 0.91, acousticness: 0.05 },
  ] as const;

  const pts = songs.map((s) => ({
    ...s,
    x: xScale(s.energy),
    y: yScale(s.acousticness),
  }));

  const A = pts[0], B = pts[1], C = pts[2];

  // Animation phases
  const dotsP   = ease.outCubic(localProgress(0,    0.30, progress));
  const lineABP = ease.outCubic(localProgress(0.30, 0.60, progress));
  const lineACP = ease.outCubic(localProgress(0.60, 0.85, progress));
  const labelsP = ease.outCubic(localProgress(0.85, 1.00, progress));

  // Animated line tip helper
  const animTip = (
    x1: number, y1: number,
    x2: number, y2: number,
    p: number,
  ) => ({
    x1, y1,
    x2: x1 + (x2 - x1) * p,
    y2: y1 + (y2 - y1) * p,
  });

  const abLine = animTip(A.x, A.y, B.x, B.y, lineABP);
  const acLine = animTip(A.x, A.y, C.x, C.y, lineACP);

  const abMid = { x: (A.x + B.x) / 2, y: (A.y + B.y) / 2 - 12 };
  const acMid = { x: (A.x + C.x) / 2, y: (A.y + C.y) / 2 - 12 };

  const ticks = [0, 0.25, 0.5, 0.75, 1.0];
  const tickFsz  = Math.max(9,  width * 0.018);
  const labelFsz = Math.max(11, width * 0.022);
  const distFsz  = Math.max(12, width * 0.026);
  const dotR     = Math.max(7,  width * 0.016);

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Grid lines */}
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={xScale(t)} y1={pad.top}
            x2={xScale(t)} y2={pad.top + chartH}
            stroke={colors.border} strokeWidth={0.5} opacity={0.5}
          />
          <line
            x1={pad.left} y1={yScale(t)}
            x2={pad.left + chartW} y2={yScale(t)}
            stroke={colors.border} strokeWidth={0.5} opacity={0.5}
          />
        </g>
      ))}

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

      {/* Tick labels */}
      {ticks.map((t) => (
        <g key={t}>
          <HaloText
            x={xScale(t)} y={pad.top + chartH + 16}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={tickFsz} textAnchor="middle"
          >
            {t.toFixed(2)}
          </HaloText>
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
      <g transform={`translate(${Math.max(12, width * 0.03)}, ${pad.top + chartH / 2}) rotate(-90)`}>
        <HaloText
          x={0} y={0}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={labelFsz} textAnchor="middle" dominantBaseline="middle"
        >
          ↑ Acousticness
        </HaloText>
      </g>

      {/* Distance line A→B */}
      {lineABP > 0 && (
        <line
          {...abLine}
          stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round"
        />
      )}

      {/* Distance line A→C */}
      {lineACP > 0 && (
        <line
          {...acLine}
          stroke={colors.textMuted} strokeWidth={2.5} strokeLinecap="round"
        />
      )}

      {/* Distance labels */}
      {labelsP > 0 && (
        <>
          <HaloText
            x={abMid.x} y={abMid.y}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={distFsz} textAnchor="middle" opacity={labelsP}
          >
            d = 0.07
          </HaloText>
          <HaloText
            x={acMid.x} y={acMid.y}
            fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={distFsz} textAnchor="middle" opacity={labelsP}
          >
            d = 1.02
          </HaloText>
        </>
      )}

      {/* Song dots — drawn on top of lines */}
      {pts.map((s, i) => {
        const dotP = ease.outCubic(localProgress(i * 0.08, i * 0.08 + 0.22, progress));
        const isA = s.id === 'A';
        const isB = s.id === 'B';
        return (
          <g key={s.id} opacity={dotP * dotsP}>
            <circle
              cx={s.x} cy={s.y} r={dotR}
              fill={isA || isB ? colors.accent : colors.textMuted}
              fillOpacity={isB ? 0.70 : 0.90}
              stroke={colors.bgSubtle} strokeWidth={2}
            />
            <HaloText
              x={s.x + (s.id === 'C' ? dotR + 6 : 0)}
              y={s.y + (s.id === 'A' ? -(dotR + 10) : s.id === 'B' ? dotR + 14 : 0)}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={Math.max(10, width * 0.020)}
              textAnchor={s.id === 'C' ? 'start' : 'middle'}
              dominantBaseline={s.id === 'C' ? 'middle' : 'auto'}
            >
              {s.label}
            </HaloText>
          </g>
        );
      })}

      {/* Legend */}
      {labelsP > 0 && (
        <HaloText
          x={pad.left + chartW - 4} y={pad.top + 16}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={Math.max(9, width * 0.018)} textAnchor="end" opacity={labelsP}
        >
          Closer = more similar
        </HaloText>
      )}
    </svg>
  );
}
