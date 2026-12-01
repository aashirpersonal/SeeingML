// Three-panel figure: (1) a scalar — temperature 22°C, (2) a velocity vector — 20 km/h NE,
// (3) a word embedding — simplified bar chart representing 768-dimensional space.
// Panels animate in sequentially.

import { useEffect } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// Representative embedding bar heights (8 bars, normalised 0–1)
const EMBED_BARS = [0.72, 0.18, 0.55, 0.90, 0.34, 0.80, 0.47, 0.63];

export default function ScalarVectorEmbeddingFigure({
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

  const panel1P = ease.outCubic(localProgress(0.00, 0.30, progress));
  const panel2P = ease.outCubic(localProgress(0.30, 0.60, progress));
  const panel3P = ease.outCubic(localProgress(0.60, 1.00, progress));

  const gapOuter = Math.max(10, width * 0.03);
  const gapInner = Math.max(8, width * 0.02);
  const panelW   = (width - 2 * gapOuter - 2 * gapInner) / 3;
  const padTop   = Math.max(16, height * 0.06);
  const padBot   = Math.max(20, height * 0.08);
  const panelH   = height - padTop - padBot;

  const fsz = {
    tiny:   Math.max(8,  width * 0.012),
    small:  Math.max(9,  width * 0.014),
    medium: Math.max(10, width * 0.017),
    large:  Math.max(12, width * 0.022),
  };

  const p1x = gapOuter;
  const p2x = gapOuter + panelW + gapInner;
  const p3x = gapOuter + 2 * (panelW + gapInner);

  const panelBg   = colors.bgSubtle;
  const borderCol = colors.border;

  function PanelBox({ x, opacity }: { x: number; opacity: number }) {
    return (
      <rect x={x} y={padTop} width={panelW} height={panelH}
        rx={4} fill="none"
        stroke={borderCol} strokeWidth={1} opacity={opacity * 0.6} />
    );
  }

  // ── Panel 1: Scalar (temperature) ────────────────────────────────────────
  const p1cx = p1x + panelW / 2;
  const p1cy = padTop + panelH / 2;
  const thermR = Math.min(panelW * 0.12, panelH * 0.12);

  // ── Panel 2: Vector (wind) ────────────────────────────────────────────────
  const p2cx = p2x + panelW / 2;
  const p2cy = padTop + panelH / 2;
  // Arrow pointing NE (45°): tip is upper-right
  const arrowLen = Math.min(panelW * 0.30, panelH * 0.30);
  const arrowAngle = -Math.PI / 4; // NE in screen coords (y flipped)
  const ax1 = p2cx - Math.cos(arrowAngle) * arrowLen;
  const ay1 = p2cy - Math.sin(arrowAngle) * arrowLen;
  const ax2 = p2cx + Math.cos(arrowAngle) * arrowLen;
  const ay2 = p2cy + Math.sin(arrowAngle) * arrowLen;

  function arrowHeadPts(x1: number, y1: number, x2: number, y2: number, sz: number): string {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    return [
      [x2, y2],
      [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
      [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
    ].map((p) => p.join(',')).join(' ');
  }

  // ── Panel 3: Embedding bar chart ─────────────────────────────────────────
  const barAreaLeft  = p3x + Math.max(6, panelW * 0.06);
  const barAreaRight = p3x + panelW - Math.max(6, panelW * 0.06);
  const barAreaTop   = padTop + Math.max(20, panelH * 0.10);
  const barAreaBot   = padTop + panelH - Math.max(14, panelH * 0.08);
  const barAreaH     = barAreaBot - barAreaTop;
  const barAreaW     = barAreaRight - barAreaLeft;
  const nBars = EMBED_BARS.length;
  const barGap = barAreaW * 0.08 / nBars;
  const barW   = (barAreaW - barGap * (nBars - 1)) / nBars;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={panelBg} />

      {/* Dividers between panels */}
      <line x1={p2x - gapInner / 2} y1={padTop + 4}
        x2={p2x - gapInner / 2} y2={padTop + panelH - 4}
        stroke={borderCol} strokeWidth={1} opacity={0.3} />
      <line x1={p3x - gapInner / 2} y1={padTop + 4}
        x2={p3x - gapInner / 2} y2={padTop + panelH - 4}
        stroke={borderCol} strokeWidth={1} opacity={0.3} />

      {/* ── Panel 1: Scalar ─────────────────────────────────────────────── */}
      {panel1P > 0 && (
        <g opacity={panel1P}>
          <PanelBox x={p1x} opacity={1} />
          {/* Panel title */}
          <HaloText x={p1cx} y={padTop + 12} fill={colors.textMuted} bg={panelBg}
            fontSize={fsz.small} textAnchor="middle">
            Scalar
          </HaloText>
          {/* Thermometer circle */}
          <circle cx={p1cx} cy={p1cy - thermR * 0.5} r={thermR}
            fill={colors.accent} opacity={0.2} />
          <circle cx={p1cx} cy={p1cy - thermR * 0.5} r={thermR * 0.55}
            fill={colors.accent} opacity={0.7} />
          {/* Temperature value */}
          <HaloText x={p1cx} y={p1cy + thermR + 10}
            fill={colors.textMuted} bg={panelBg}
            fontSize={fsz.large} textAnchor="middle">
            22°C
          </HaloText>
          {/* "magnitude only" label */}
          <HaloText x={p1cx} y={padTop + panelH - 6}
            fill={colors.textSubtle} bg={panelBg}
            fontSize={fsz.tiny} textAnchor="middle">
            magnitude only
          </HaloText>
        </g>
      )}

      {/* ── Panel 2: Vector (wind) ───────────────────────────────────────── */}
      {panel2P > 0 && (
        <g opacity={panel2P}>
          <PanelBox x={p2x} opacity={1} />
          <HaloText x={p2cx} y={padTop + 12} fill={colors.textMuted} bg={panelBg}
            fontSize={fsz.small} textAnchor="middle">
            Vector
          </HaloText>
          {/* Wind arrow */}
          <line x1={ax1} y1={ay1} x2={ax2} y2={ay2}
            stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round" />
          <polygon points={arrowHeadPts(ax1, ay1, ax2, ay2, 9)}
            fill={colors.accent} />
          {/* Direction + magnitude label */}
          <HaloText x={p2cx} y={p2cy + arrowLen + 14}
            fill={colors.textMuted} bg={panelBg}
            fontSize={fsz.medium} textAnchor="middle">
            20 km/h NE
          </HaloText>
          <HaloText x={p2cx} y={padTop + panelH - 6}
            fill={colors.textSubtle} bg={panelBg}
            fontSize={fsz.tiny} textAnchor="middle">
            magnitude + direction
          </HaloText>
        </g>
      )}

      {/* ── Panel 3: Embedding ───────────────────────────────────────────── */}
      {panel3P > 0 && (
        <g>
          <PanelBox x={p3x} opacity={panel3P} />
          <HaloText x={barAreaLeft + barAreaW / 2} y={padTop + 12}
            fill={colors.textMuted} bg={panelBg}
            fontSize={fsz.small} textAnchor="middle" opacity={panel3P}>
            Embedding (768D)
          </HaloText>
          {EMBED_BARS.map((h, i) => {
            const barPhase = ease.outCubic(localProgress(
              0.60 + i * 0.04,
              0.60 + i * 0.04 + 0.10,
              progress,
            ));
            const bx = barAreaLeft + i * (barW + barGap);
            const bh = barAreaH * h * barPhase;
            return (
              <rect key={i}
                x={bx} y={barAreaBot - bh}
                width={barW} height={bh}
                fill={colors.accent} opacity={0.75 * panel3P}
                rx={1} />
            );
          })}
          <HaloText x={barAreaLeft + barAreaW / 2} y={padTop + panelH - 6}
            fill={colors.textSubtle} bg={panelBg}
            fontSize={fsz.tiny} textAnchor="middle" opacity={panel3P}>
            magnitude + direction (×768)
          </HaloText>
        </g>
      )}
    </svg>
  );
}
