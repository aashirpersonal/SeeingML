// Two-panel scree plot for a 10-feature housing dataset.
// Left: bar chart of per-PC variance (eigenvalues sorted descending).
// Right: cumulative variance curve with horizontal reference lines at 80%
// and 95%, and a vertical line at k=3 where cumulative reaches 87%.
// Animation: left bars rise left-to-right, right curve reveals, then the
// k=3 "elbow" annotation fades in.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 2600;

const VBW = 820;
const VBH = 340;

const PANEL_W = 360;
const PANEL_H = 240;
const PANEL_Y = 50;

// Eigenvalues for 10-feature housing dataset — PC1 captures 57%, PC1+PC2 = 79%,
// PC1+PC2+PC3 = 87%, top 5 = 96%. Classic exponential decay scree plot.
const EIGENVALUES = [5.70, 2.20, 0.80, 0.55, 0.35, 0.18, 0.12, 0.06, 0.03, 0.01];
const TOTAL = EIGENVALUES.reduce((s, v) => s + v, 0);
const VARIANCE_SHARES = EIGENVALUES.map((v) => v / TOTAL);
const CUMULATIVE = VARIANCE_SHARES.reduce<number[]>((acc, v, i) => {
  acc.push((acc[i - 1] ?? 0) + v);
  return acc;
}, []);

const N_PCS = 10;
const BAR_BODY_W = (PANEL_W - 60) / N_PCS;

export default function PCAScreePlotFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const [elapsedMs, setElapsedMs] = useState(0);
  const rafRef = useRef<number | null>(null);
  const t0Ref  = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      t0Ref.current = null;
      setElapsedMs(0);
      return;
    }
    const tick = () => {
      const now = performance.now();
      if (t0Ref.current === null) t0Ref.current = now;
      const ms = now - t0Ref.current;
      setElapsedMs(Math.min(ms, DURATION_MS));
      if (ms < DURATION_MS) rafRef.current = requestAnimationFrame(tick);
      else rafRef.current = null;
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [animate]);

  const p = elapsedMs / DURATION_MS;
  const leftOp  = ease.outCubic(localProgress(0.00, 0.20, p));
  // Bars reveal sequentially across 0.20-0.55
  const rightAxesOp = ease.outCubic(localProgress(0.50, 0.70, p));
  const curveReveal = ease.outCubic(localProgress(0.60, 0.85, p));
  const annotOp     = ease.outCubic(localProgress(0.85, 1.00, p));

  const LEFT_X = 30;
  const RIGHT_X = LEFT_X + PANEL_W + 60;

  // Left panel scales
  const leftPlotX = LEFT_X + 42;
  const leftPlotY = PANEL_Y + 16;
  const leftPlotW = PANEL_W - 60;
  const leftPlotH = PANEL_H - 52;

  const maxShare = VARIANCE_SHARES[0];
  const leftYScale = (v: number) => leftPlotY + leftPlotH * (1 - v / maxShare);

  // Right panel scales
  const rightPlotX = RIGHT_X + 42;
  const rightPlotY = PANEL_Y + 16;
  const rightPlotW = PANEL_W - 60;
  const rightPlotH = PANEL_H - 52;

  const rightXScale = (k: number) => rightPlotX + rightPlotW * ((k - 1) / (N_PCS - 1));
  const rightYScale = (v: number) => rightPlotY + rightPlotH * (1 - v);

  // Build curve path for cumulative variance
  const cumulativePath = (() => {
    let d = `M ${rightXScale(1)} ${rightYScale(CUMULATIVE[0])}`;
    for (let i = 1; i < N_PCS; i++) {
      d += ` L ${rightXScale(i + 1)} ${rightYScale(CUMULATIVE[i])}`;
    }
    return d;
  })();

  const uid = useRef(Math.random().toString(36).slice(2, 9)).current;
  const clipId = `scree-clip-${uid}`;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <defs>
        <clipPath id={clipId}>
          <rect x={rightPlotX} y={rightPlotY - 5}
            width={rightPlotW * curveReveal + 5} height={rightPlotH + 10} />
        </clipPath>
      </defs>

      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* LEFT PANEL — Scree bars */}
      <g opacity={leftOp}>
        <HaloText x={LEFT_X + PANEL_W / 2} y={28}
          fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
          Variance per principal component
        </HaloText>
        <rect x={LEFT_X} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
          fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

        {/* Y axis */}
        <line x1={leftPlotX} y1={leftPlotY} x2={leftPlotX} y2={leftPlotY + leftPlotH}
          stroke={colors.border} strokeWidth={1} />
        {/* X axis */}
        <line x1={leftPlotX} y1={leftPlotY + leftPlotH} x2={leftPlotX + leftPlotW} y2={leftPlotY + leftPlotH}
          stroke={colors.border} strokeWidth={1} />

        {/* Y ticks */}
        {[0, 0.2, 0.4, 0.6].map((t) => (
          <g key={t}>
            <line x1={leftPlotX - 4} x2={leftPlotX} y1={leftYScale(t)} y2={leftYScale(t)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={leftPlotX - 8} y={leftYScale(t)}
              fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="end" dominantBaseline="middle">
              {`${(t * 100).toFixed(0)}%`}
            </HaloText>
          </g>
        ))}

        {/* Bars — sequential reveal */}
        {VARIANCE_SHARES.map((share, i) => {
          const k = i + 1;
          const t0 = 0.20 + i * (0.35 / N_PCS);
          const t1 = t0 + 0.05;
          const op = ease.outCubic(localProgress(t0, t1, p));
          if (op === 0) return null;
          const x0 = leftPlotX + (i / N_PCS) * leftPlotW + (leftPlotW / N_PCS - BAR_BODY_W) / 2;
          const yBar = leftYScale(share);
          const barH = leftPlotY + leftPlotH - yBar;
          const fillColor = k <= 3 ? colors.accent : colors.textSubtle;
          return (
            <g key={i} opacity={op}>
              <rect x={x0} y={yBar} width={BAR_BODY_W} height={barH}
                fill={fillColor} opacity={0.85} rx={1.5} />
              <HaloText x={x0 + BAR_BODY_W / 2} y={leftPlotY + leftPlotH + 14}
                fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="middle">
                {`PC${k}`}
              </HaloText>
            </g>
          );
        })}

        {/* X axis label */}
        <HaloText x={leftPlotX + leftPlotW / 2} y={leftPlotY + leftPlotH + 32}
          fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="middle">
          Principal component rank
        </HaloText>
      </g>

      {/* RIGHT PANEL — Cumulative variance */}
      <g opacity={rightAxesOp}>
        <HaloText x={RIGHT_X + PANEL_W / 2} y={28}
          fill={colors.text} bg={colors.bgSubtle} fontSize={13} textAnchor="middle">
          Cumulative variance explained
        </HaloText>
        <rect x={RIGHT_X} y={PANEL_Y} width={PANEL_W} height={PANEL_H}
          fill={colors.bgElevated} stroke={colors.border} strokeWidth={1} rx={4} />

        {/* Axes */}
        <line x1={rightPlotX} y1={rightPlotY} x2={rightPlotX} y2={rightPlotY + rightPlotH}
          stroke={colors.border} strokeWidth={1} />
        <line x1={rightPlotX} y1={rightPlotY + rightPlotH} x2={rightPlotX + rightPlotW} y2={rightPlotY + rightPlotH}
          stroke={colors.border} strokeWidth={1} />

        {/* Y ticks */}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={rightPlotX - 4} x2={rightPlotX} y1={rightYScale(t)} y2={rightYScale(t)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={rightPlotX - 8} y={rightYScale(t)}
              fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="end" dominantBaseline="middle">
              {`${(t * 100).toFixed(0)}%`}
            </HaloText>
          </g>
        ))}

        {/* X ticks */}
        {[1, 3, 5, 7, 10].map((k) => (
          <g key={k}>
            <line x1={rightXScale(k)} y1={rightPlotY + rightPlotH} x2={rightXScale(k)} y2={rightPlotY + rightPlotH + 4}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={rightXScale(k)} y={rightPlotY + rightPlotH + 14}
              fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="middle">
              {String(k)}
            </HaloText>
          </g>
        ))}

        {/* 80% and 95% reference lines */}
        <line x1={rightPlotX} x2={rightPlotX + rightPlotW} y1={rightYScale(0.80)} y2={rightYScale(0.80)}
          stroke={colors.textSubtle} strokeWidth={0.75} strokeDasharray="3 3" opacity={0.4} />
        <line x1={rightPlotX} x2={rightPlotX + rightPlotW} y1={rightYScale(0.95)} y2={rightYScale(0.95)}
          stroke={colors.textSubtle} strokeWidth={0.75} strokeDasharray="3 3" opacity={0.4} />

        {/* X axis label */}
        <HaloText x={rightPlotX + rightPlotW / 2} y={rightPlotY + rightPlotH + 32}
          fill={colors.textMuted} bg={colors.bgElevated} fontSize={10} textAnchor="middle">
          Number of components kept (k)
        </HaloText>
      </g>

      {/* Cumulative curve — revealed left-to-right */}
      {curveReveal > 0 && (
        <g clipPath={`url(#${clipId})`}>
          <path d={cumulativePath}
            stroke={colors.accent} strokeWidth={2.5} fill="none" />
          {CUMULATIVE.map((v, i) => (
            <circle key={i} cx={rightXScale(i + 1)} cy={rightYScale(v)}
              r={3} fill={colors.accent} />
          ))}
        </g>
      )}

      {/* k=3 annotation */}
      {annotOp > 0 && (
        <g opacity={annotOp}>
          <line x1={rightXScale(3)} x2={rightXScale(3)}
            y1={rightPlotY} y2={rightYScale(CUMULATIVE[2])}
            stroke={colors.accent} strokeWidth={1.5} strokeDasharray="3 2" />
          <HaloText x={rightXScale(3) + 6} y={rightYScale(CUMULATIVE[2]) - 8}
            fill={colors.text} bg={colors.bgElevated} fontSize={11} textAnchor="start">
            k=3: 87% of variance
          </HaloText>
          <HaloText x={rightXScale(1)} y={rightYScale(0.80) - 4}
            fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="start">
            80%
          </HaloText>
          <HaloText x={rightXScale(1)} y={rightYScale(0.95) - 4}
            fill={colors.textSubtle} bg={colors.bgElevated} fontSize={9} textAnchor="start">
            95%
          </HaloText>
        </g>
      )}
    </svg>
  );
}
