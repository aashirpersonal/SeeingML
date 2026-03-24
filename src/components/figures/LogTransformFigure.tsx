import { useEffect, useMemo } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

// Seeded XORshift PRNG — deterministic data generation
function seededRand(seed: number) {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

// Generate log-normal price data (realistic right-skewed London property distribution)
function generatePrices(n: number, seed = 42): number[] {
  const rand = seededRand(seed);
  return Array.from({ length: n }, () => {
    const u = Math.max(1e-10, rand());
    const v = Math.max(1e-10, rand());
    // Box-Muller normal sample
    const normal = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    // Log-normal: median ≈ £300k, sigma=0.65 → long right tail to £2M+
    return Math.exp(12.6 + 0.65 * normal);
  });
}

const NUM_BINS = 22;
const useStore = createFigureStore();

export default function LogTransformFigure({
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

  const prices = useMemo(() => generatePrices(300), []);
  const logPrices = useMemo(() => prices.map((price) => Math.log(price)), [prices]);

  // Layout
  const pad = {
    top: Math.max(22, height * 0.07),
    bottom: Math.max(32, height * 0.10),
    left: Math.max(10, width * 0.03),
    right: Math.max(10, width * 0.03),
  };
  const panelW = width / 2;
  const chartW = panelW - pad.left - pad.right;
  const chartH = height - pad.top - pad.bottom;

  // Histogram bins — raw prices (£50k–£2.5M)
  const rawMin = 50_000, rawMax = 2_500_000;
  const rawBinW = (rawMax - rawMin) / NUM_BINS;
  const rawBins = Array.from({ length: NUM_BINS }, (_, i) => {
    const lo = rawMin + i * rawBinW;
    const hi = lo + rawBinW;
    return prices.filter((p) => p >= lo && p < hi).length;
  });
  const rawMaxCount = Math.max(...rawBins);

  // Histogram bins — log prices
  const logMin = Math.log(rawMin);
  const logMax = Math.log(rawMax);
  const logBinW = (logMax - logMin) / NUM_BINS;
  const logBins = Array.from({ length: NUM_BINS }, (_, i) => {
    const lo = logMin + i * logBinW;
    const hi = lo + logBinW;
    return logPrices.filter((lp) => lp >= lo && lp < hi).length;
  });
  const logMaxCount = Math.max(...logBins);

  // Animation phases
  const leftP  = ease.outCubic(localProgress(0,    0.45, progress));
  const sweepP = ease.outCubic(localProgress(0.40, 0.65, progress));
  const rightP = ease.outCubic(localProgress(0.55, 1.0,  progress));
  const labelP = ease.outCubic(localProgress(0.82, 1.0,  progress));

  const sweepX = sweepP * width;

  const barFill   = colors.accent;
  const barStroke = colors.accent;

  const renderBars = (
    bins: number[],
    maxCount: number,
    offsetX: number,
    animP: number,
  ) =>
    bins.map((count, i) => {
      if (count === 0) return null;
      const barH = chartH * (count / maxCount) * animP;
      const x = offsetX + pad.left + (i / NUM_BINS) * chartW;
      const w = Math.max((chartW / NUM_BINS) - 1, 1);
      return (
        <rect
          key={i}
          x={x}
          y={pad.top + chartH - barH}
          width={w}
          height={barH}
          fill={barFill}
          fillOpacity={0.35}
          stroke={barStroke}
          strokeWidth={0.5}
          strokeOpacity={0.75}
          rx={1}
        />
      );
    });

  const labelFontSize = Math.max(10, width * 0.022);
  const tickFontSize  = Math.max(8,  width * 0.016);

  // X-axis tick labels for raw panel (£200k, £600k, £1M, £1.8M)
  const rawTicks: Array<[number, string]> = [
    [200_000, '£200k'],
    [600_000, '£600k'],
    [1_000_000, '£1M'],
    [1_800_000, '£1.8M'],
  ];

  // X-axis tick labels for log panel
  const logTicks: Array<[number, string]> = [
    [Math.log(200_000), '12.2'],
    [Math.log(600_000), '13.3'],
    [Math.log(1_000_000), '13.8'],
    [Math.log(1_800_000), '14.4'],
  ];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      {/* Background */}
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Axes — left panel */}
      <line
        x1={pad.left} y1={pad.top}
        x2={pad.left} y2={pad.top + chartH}
        stroke={colors.border} strokeWidth={1}
      />
      <line
        x1={pad.left} y1={pad.top + chartH}
        x2={pad.left + chartW} y2={pad.top + chartH}
        stroke={colors.border} strokeWidth={1}
      />

      {/* Axes — right panel */}
      <line
        x1={panelW + pad.left} y1={pad.top}
        x2={panelW + pad.left} y2={pad.top + chartH}
        stroke={colors.border} strokeWidth={1}
      />
      <line
        x1={panelW + pad.left} y1={pad.top + chartH}
        x2={panelW + pad.left + chartW} y2={pad.top + chartH}
        stroke={colors.border} strokeWidth={1}
      />

      {/* Panel divider */}
      <line
        x1={panelW} y1={pad.top * 0.4} x2={panelW} y2={height - pad.bottom * 0.4}
        stroke={colors.border} strokeWidth={1} strokeDasharray="4 3"
      />

      {/* LEFT bars */}
      {renderBars(rawBins, rawMaxCount, 0, leftP)}

      {/* LEFT x-axis ticks */}
      {rawTicks.map(([val, lbl]) => {
        const tx = pad.left + ((val - rawMin) / (rawMax - rawMin)) * chartW;
        return (
          <HaloText
            key={lbl}
            x={tx}
            y={pad.top + chartH + 14}
            fill={colors.textSubtle}
            bg={colors.bgSubtle}
            fontSize={tickFontSize}
            textAnchor="middle"
          >
            {lbl}
          </HaloText>
        );
      })}

      {/* RIGHT bars */}
      {renderBars(logBins, logMaxCount, panelW, rightP)}

      {/* RIGHT x-axis ticks */}
      {logTicks.map(([val, lbl]) => {
        const tx = panelW + pad.left + ((val - logMin) / (logMax - logMin)) * chartW;
        return (
          <HaloText
            key={lbl}
            x={tx}
            y={pad.top + chartH + 14}
            fill={colors.textSubtle}
            bg={colors.bgSubtle}
            fontSize={tickFontSize}
            textAnchor="middle"
          >
            {lbl}
          </HaloText>
        );
      })}

      {/* Axis unit labels */}
      <HaloText
        x={pad.left + chartW / 2}
        y={height - pad.bottom * 0.15}
        fill={colors.textMuted}
        bg={colors.bgSubtle}
        fontSize={tickFontSize}
        textAnchor="middle"
      >
        Price (£)
      </HaloText>
      <HaloText
        x={panelW + pad.left + chartW / 2}
        y={height - pad.bottom * 0.15}
        fill={colors.textMuted}
        bg={colors.bgSubtle}
        fontSize={tickFontSize}
        textAnchor="middle"
      >
        log(Price)
      </HaloText>

      {/* Sweep line */}
      {sweepP > 0 && sweepP < 1 && (
        <line
          x1={sweepX} y1={pad.top}
          x2={sweepX} y2={pad.top + chartH}
          stroke={colors.accent} strokeWidth={1.5} opacity={0.5}
        />
      )}

      {/* Phase labels */}
      <HaloText
        x={pad.left + chartW / 2}
        y={pad.top + 16}
        fill={colors.textMuted}
        bg={colors.bgSubtle}
        fontSize={labelFontSize}
        textAnchor="middle"
        opacity={labelP}
      >
        Skewed — large values dominate
      </HaloText>
      <HaloText
        x={panelW + pad.left + chartW / 2}
        y={pad.top + 16}
        fill={colors.accent}
        bg={colors.bgSubtle}
        fontSize={labelFontSize}
        textAnchor="middle"
        opacity={labelP}
      >
        Symmetric — all ranges treated fairly
      </HaloText>
    </svg>
  );
}
