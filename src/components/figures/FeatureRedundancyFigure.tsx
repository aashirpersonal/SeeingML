import { useEffect } from 'react';
import { scaleLinear } from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

// ── Seeded PRNG and data generation ──────────────────────────────────────────
function mulberry32(seed: number): () => number {
  let s = seed;
  return function () {
    s |= 0;
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function stdNorm(rand: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

interface Dot { x: number; y: number; cls: 0 | 1 }

function generatePanel(
  rand: () => number,
  c0: [number, number],
  c1: [number, number],
  sx: number,
  sy: number,
  n: number,
): Dot[] {
  const pts: Dot[] = [];
  for (let i = 0; i < n; i++) {
    const cls: 0 | 1 = i < n / 2 ? 0 : 1;
    const [cx, cy] = cls === 0 ? c0 : c1;
    const x = Math.max(0.03, Math.min(0.97, cx + stdNorm(rand) * sx));
    const y = Math.max(0.03, Math.min(0.97, cy + stdNorm(rand) * sy));
    pts.push({ x, y, cls });
  }
  return pts;
}

const rand7 = mulberry32(7);
const LEFT_DOTS = generatePanel(rand7, [0.25, 0.25], [0.75, 0.75], 0.15, 0.15, 60);
const RIGHT_DOTS = generatePanel(rand7, [0.25, 0.35], [0.75, 0.65], 0.12, 0.25, 60);

// ── Module-level store ────────────────────────────────────────────────────────
const useStore = createFigureStore();

export default function FeatureRedundancyFigure({ width, height, colors, animate }: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start = useStore((s) => s.start);
  const reset = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // ── Layout ──────────────────────────────────────────────────────────────────
  // Two panels side by side: panelW each, gapX between.
  const gapX = Math.max(30, width * 0.05);
  const panelW = (width - gapX) / 2;
  const padT = Math.max(36, height * 0.10);
  const padB = Math.max(48, height * 0.14);
  const padL = Math.max(28, panelW * 0.09);
  const padR = Math.max(16, panelW * 0.06);
  const chartW = panelW - padL - padR;
  const chartH = height - padT - padB;

  // D3 scales are used only for math (fractions → pixel coords within a panel)
  function makeScales(offsetX: number) {
    const x = scaleLinear().domain([0, 1]).range([offsetX + padL, offsetX + padL + chartW]);
    const y = scaleLinear().domain([0, 1]).range([padT + chartH, padT]);
    return { x, y };
  }

  const leftSc = makeScales(0);
  const rightSc = makeScales(panelW + gapX);

  // ── Animation phases ────────────────────────────────────────────────────────
  const dotsP   = ease.outCubic(localProgress(0.00, 0.50, progress));
  const axesP   = ease.outCubic(localProgress(0.45, 0.72, progress));
  const labelsP = ease.outCubic(localProgress(0.70, 1.00, progress));

  const dotR = Math.max(4, width * 0.009);
  const fszTick  = Math.max(9,  width * 0.016);
  const fszLabel = Math.max(11, width * 0.022);
  const fszTitle = Math.max(12, width * 0.024);
  const fszSub   = Math.max(9,  width * 0.018);

  // ── Helpers ─────────────────────────────────────────────────────────────────
  const ticks = [0, 0.5, 1];

  function renderDots(dots: Dot[], sc: ReturnType<typeof makeScales>) {
    return dots.map((d, i) => {
      const dp = ease.outCubic(localProgress(i * 0.006, i * 0.006 + 0.35, progress));
      return (
        <circle
          key={i}
          cx={sc.x(d.x)}
          cy={sc.y(d.y)}
          r={dotR}
          fill={d.cls === 1 ? colors.accent : colors.textMuted}
          fillOpacity={(d.cls === 1 ? 0.85 : 0.65) * dp * dotsP}
          stroke={colors.bg}
          strokeWidth={1}
        />
      );
    });
  }

  function renderAxes(sc: ReturnType<typeof makeScales>, xLabel: string, yLabel: string) {
    const cx = sc.x(0.5);
    const baseY = padT + chartH;
    const leftX = sc.x(0);
    return (
      <g opacity={axesP}>
        {/* Grid lines */}
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={sc.x(t)} y1={padT} x2={sc.x(t)} y2={padT + chartH}
              stroke={colors.border} strokeWidth={0.5} opacity={0.5}
            />
            <line
              x1={leftX} y1={sc.y(t)} x2={sc.x(1)} y2={sc.y(t)}
              stroke={colors.border} strokeWidth={0.5} opacity={0.5}
            />
          </g>
        ))}
        {/* Axis lines */}
        <line x1={leftX} y1={baseY} x2={sc.x(1)} y2={baseY} stroke={colors.border} strokeWidth={1.2} />
        <line x1={leftX} y1={padT} x2={leftX} y2={baseY} stroke={colors.border} strokeWidth={1.2} />
        {/* Tick labels */}
        {ticks.map((t) => (
          <g key={t}>
            <HaloText x={sc.x(t)} y={baseY + 14} fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={fszTick} textAnchor="middle">
              {t.toFixed(1)}
            </HaloText>
            <HaloText x={leftX - 6} y={sc.y(t)} fill={colors.textSubtle} bg={colors.bgSubtle} fontSize={fszTick} textAnchor="end" dominantBaseline="middle">
              {t.toFixed(1)}
            </HaloText>
          </g>
        ))}
        {/* Axis labels */}
        <HaloText x={cx} y={baseY + 30} fill={colors.textMuted} bg={colors.bgSubtle} fontSize={fszLabel} textAnchor="middle">
          {xLabel}
        </HaloText>
        <g transform={`translate(${leftX - 22},${padT + chartH / 2}) rotate(-90)`}>
          <HaloText x={0} y={0} fill={colors.textMuted} bg={colors.bgSubtle} fontSize={fszLabel} textAnchor="middle" dominantBaseline="middle">
            {yLabel}
          </HaloText>
        </g>
      </g>
    );
  }

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* ── Left panel ─────────────────────────────────────────────────────── */}
      <rect
        x={0} y={padT - 8}
        width={panelW} height={chartH + 16}
        fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4}
        opacity={Math.min(1, axesP * 1.5)}
      />
      {renderAxes(leftSc, 'Feature A', 'Feature B')}
      {renderDots(LEFT_DOTS, leftSc)}

      {/* Left panel labels */}
      {labelsP > 0 && (
        <>
          <HaloText
            x={panelW / 2} y={padT - 16}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fszTitle} textAnchor="middle"
            opacity={labelsP}
          >
            Two independent informative features
          </HaloText>
          <HaloText
            x={panelW / 2} y={padT + chartH + padB - 8}
            fill={colors.text} bg={colors.bgSubtle}
            fontSize={fszSub} textAnchor="middle"
            opacity={labelsP}
          >
            Second feature adds visible independent separation
          </HaloText>
        </>
      )}

      {/* ── Right panel ────────────────────────────────────────────────────── */}
      <rect
        x={panelW + gapX} y={padT - 8}
        width={panelW} height={chartH + 16}
        fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4}
        opacity={Math.min(1, axesP * 1.5)}
      />
      {renderAxes(rightSc, 'Feature C', 'Feature D')}
      {renderDots(RIGHT_DOTS, rightSc)}

      {/* Right panel labels */}
      {labelsP > 0 && (
        <>
          <HaloText
            x={panelW + gapX + panelW / 2} y={padT - 16}
            fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={fszTitle} textAnchor="middle"
            opacity={labelsP}
          >
            Two correlated informative features
          </HaloText>
          <HaloText
            x={panelW + gapX + panelW / 2} y={padT + chartH + padB - 8}
            fill={colors.text} bg={colors.bgSubtle}
            fontSize={fszSub} textAnchor="middle"
            opacity={labelsP}
          >
            Second feature adds little beyond what the first captures
          </HaloText>
        </>
      )}

      {/* ── Legend ───────────────────────────────────────────────────────────── */}
      {labelsP > 0 && (
        <g opacity={labelsP}>
          <circle cx={8} cy={height - 10} r={4} fill={colors.textMuted} fillOpacity={0.7} />
          <HaloText x={16} y={height - 10} fill={colors.textMuted} bg={colors.bgSubtle} fontSize={fszSub} textAnchor="start" dominantBaseline="middle">
            Class 0
          </HaloText>
          <circle cx={66} cy={height - 10} r={4} fill={colors.accent} fillOpacity={0.85} />
          <HaloText x={74} y={height - 10} fill={colors.textMuted} bg={colors.bgSubtle} fontSize={fszSub} textAnchor="start" dominantBaseline="middle">
            Class 1
          </HaloText>
        </g>
      )}
    </svg>
  );
}
