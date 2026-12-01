import { useEffect, useMemo } from 'react';
import { scaleLinear } from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

// Seeded mulberry32 PRNG
function mulberry32(seed: number) {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Dot {
  year: number;
  yFrac: number; // 0→1, fraction within dot scatter area
}

function generateDots(n: number, seed = 77): Dot[] {
  const rand = mulberry32(seed);
  const dots: Dot[] = [];
  while (dots.length < n) {
    const year = Math.floor(rand() * (2023 - 1840) + 1840);
    if (year >= 1940 && year <= 1944) continue; // skip WWII gap
    dots.push({ year, yFrac: rand() });
  }
  return dots;
}

const ERAS = [
  { name: 'Victorian', start: 1840, end: 1913, opacity: 0.90, window: [0.10, 0.25] as const },
  { name: 'Interwar',  start: 1914, end: 1939, opacity: 0.70, window: [0.25, 0.38] as const },
  { name: 'Post-war',  start: 1945, end: 1979, opacity: 0.52, window: [0.38, 0.52] as const },
  { name: 'Modern',    start: 1980, end: 1999, opacity: 0.36, window: [0.52, 0.65] as const },
  { name: 'New-build', start: 2000, end: 2023, opacity: 0.22, window: [0.65, 0.78] as const },
] as const;

function getEraIndex(year: number): number {
  for (let i = 0; i < ERAS.length; i++) {
    if (year >= ERAS[i].start && year <= ERAS[i].end) return i;
  }
  return -1;
}

const useStore = createFigureStore();

export default function PropertyEraBinningFigure({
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

  const dots = useMemo(() => generateDots(80), []);

  // Layout — all positions as fractions of width/height
  const padT = Math.max(18, height * 0.05);
  const padB = Math.max(18, height * 0.05);
  const padL = Math.max(8, width * 0.02);
  const padR = Math.max(8, width * 0.02);
  const usableH = height - padT - padB;

  const dotAreaH    = usableH * 0.36;
  const bracketAreaH = usableH * 0.11;
  const gapH        = usableH * 0.04;
  const barAreaH    = usableH * 0.36;
  const labelAreaH  = usableH * 0.13;

  const timelineY   = padT + dotAreaH;
  const bracketTop  = timelineY + 3;
  const barTop      = bracketTop + bracketAreaH + gapH;
  const barBottom   = barTop + barAreaH;

  const chartLeft  = padL + Math.max(8, width * 0.03);
  const chartRight = width - padR - Math.max(8, width * 0.03);
  const chartW     = chartRight - chartLeft;

  const xScale = useMemo(
    () => scaleLinear().domain([1840, 2024]).range([chartLeft, chartRight]),
    [chartLeft, chartRight],
  );

  const dotR       = Math.max(2.5, width * 0.006);
  const tickFsz    = Math.max(8, width * 0.017);
  const labelFsz   = Math.max(9, width * 0.020);

  // Era animation progress
  const eraProgress = ERAS.map((era) =>
    ease.outCubic(localProgress(era.window[0], era.window[1], progress)),
  );

  // Dot recolor progress
  const recolorP = ease.outCubic(localProgress(0.78, 0.88, progress));

  // Bar chart grow progress
  const barGrowP = ease.outCubic(localProgress(0.88, 1.0, progress));

  // Era counts for bar chart
  const eraCounts = ERAS.map((era) =>
    dots.filter((d) => d.year >= era.start && d.year <= era.end).length,
  );
  const maxCount = Math.max(...eraCounts, 1);
  const barW = Math.max(chartW / ERAS.length * 0.55, 8);
  const barSpacing = chartW / ERAS.length;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      {/* Background */}
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Timeline baseline */}
      <line
        x1={chartLeft} y1={timelineY}
        x2={chartRight} y2={timelineY}
        stroke={colors.border} strokeWidth={1.5}
      />

      {/* Year ticks on timeline */}
      {([1860, 1900, 1950, 2000] as const).map((year) => (
        <g key={year}>
          <line
            x1={xScale(year)} y1={timelineY - 3}
            x2={xScale(year)} y2={timelineY + 3}
            stroke={colors.border} strokeWidth={1}
          />
          <HaloText
            x={xScale(year)} y={timelineY + 13}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={tickFsz} textAnchor="middle"
          >
            {year}
          </HaloText>
        </g>
      ))}

      {/* Property dots — scattered in dot area above timeline */}
      {dots.map((dot, i) => {
        const eraIdx = getEraIndex(dot.year);
        const dotX = xScale(dot.year);
        // All dots sit above the timeline line within dotAreaH
        const dotY = padT + 4 + dot.yFrac * (dotAreaH - 8);

        const isRecolored = recolorP > 0 && eraIdx >= 0;
        const eraOp = eraIdx >= 0 ? ERAS[eraIdx].opacity : 0.4;

        return (
          <circle
            key={i}
            cx={dotX}
            cy={dotY}
            r={dotR}
            fill={isRecolored ? colors.accent : colors.textMuted}
            opacity={
              isRecolored
                ? 0.35 + recolorP * (eraOp - 0.35)
                : 0.45
            }
          />
        );
      })}

      {/* Era brackets */}
      {ERAS.map((era, i) => {
        const ep = eraProgress[i];
        if (ep === 0) return null;
        const x0 = xScale(era.start);
        const x1 = xScale(Math.min(era.end, 2023));
        const bW = x1 - x0;
        const bH = bracketAreaH * ep;
        const labelFits = bW > labelFsz * era.name.length * 0.55;

        return (
          <g key={era.name}>
            <rect
              x={x0} y={bracketTop}
              width={bW} height={bH}
              fill={colors.accent}
              opacity={era.opacity * ep}
              rx={2}
            />
            {labelFits && ep > 0.5 && (
              <HaloText
                x={x0 + bW / 2}
                y={bracketTop + bH / 2}
                fill={colors.text}
                bg={colors.bgSubtle}
                fontSize={labelFsz}
                textAnchor="middle"
                dominantBaseline="middle"
                opacity={Math.min(1, (ep - 0.5) * 2)}
              >
                {era.name}
              </HaloText>
            )}
          </g>
        );
      })}

      {/* Bar chart axis */}
      <line
        x1={chartLeft} y1={barBottom}
        x2={chartRight} y2={barBottom}
        stroke={colors.border} strokeWidth={1}
        opacity={barGrowP}
      />

      {/* Bar chart */}
      {ERAS.map((era, i) => {
        const count = eraCounts[i];
        const bH = barAreaH * (count / maxCount) * barGrowP;
        const bx = chartLeft + i * barSpacing + (barSpacing - barW) / 2;
        const by = barBottom - bH;

        return (
          <g key={era.name}>
            <rect
              x={bx} y={by}
              width={barW} height={bH}
              fill={colors.accent}
              opacity={era.opacity}
              rx={2}
            />
            {barGrowP > 0.15 && (
              <HaloText
                x={bx + barW / 2}
                y={by - 4}
                fill={colors.textSubtle}
                bg={colors.bgSubtle}
                fontSize={tickFsz}
                textAnchor="middle"
                dominantBaseline="auto"
                opacity={Math.min(1, (barGrowP - 0.15) / 0.4)}
              >
                {count}
              </HaloText>
            )}
            <HaloText
              x={bx + barW / 2}
              y={barBottom + labelAreaH * 0.55}
              fill={colors.textSubtle}
              bg={colors.bgSubtle}
              fontSize={labelFsz}
              textAnchor="middle"
              opacity={barGrowP}
            >
              {era.name}
            </HaloText>
          </g>
        );
      })}
    </svg>
  );
}
