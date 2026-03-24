import { useEffect } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

const INNER_SCALE = 3;
const OUTER_SCALE = 2;
const BASE_H = 20; // baseline nudge height in px at width=600

export default function ChainRuleNudgeFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const progress    = useStore((s) => s.progress);
  const hasCompleted = useStore((s) => s.hasCompleted);
  const start       = useStore((s) => s.start);
  const reset       = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  // Loop: after 2s hold on completion, restart
  useEffect(() => {
    if (!animate || !hasCompleted) return;
    const timer = setTimeout(() => { reset(); start(); }, 2000);
    return () => clearTimeout(timer);
  }, [animate, hasCompleted, reset, start]);

  // ── Animation phases ────────────────────────────────────────────────────────
  const p1      = ease.outCubic(localProgress(0.00, 0.22, progress)); // entry arrow grows
  const p1Label = ease.outCubic(localProgress(0.22, 0.30, progress)); // entry label fades in
  const p2      = ease.outCubic(localProgress(0.34, 0.56, progress)); // middle arrow grows
  const p2Label = ease.outCubic(localProgress(0.56, 0.65, progress)); // middle label fades in
  const p3      = ease.outCubic(localProgress(0.68, 0.88, progress)); // output arrow grows
  const p3Label = ease.outCubic(localProgress(0.90, 1.00, progress)); // readout fades in

  // ── Layout ──────────────────────────────────────────────────────────────────
  const cy   = height / 2;
  const boxW = Math.min(170, width * 0.22);
  const boxH = 70;

  // Equal-zone layout: arrow–box–arrow–box–arrow
  const padX = Math.max(8, width * 0.025);
  const plotW = width - 2 * padX;
  // 3 arrow zones (each 0.15) + 2 boxes (each 0.22) = 0.89 of plotW
  const zoneW = plotW * 0.167; // arrow zone width
  const bxW   = plotW * 0.248; // box zone width (slightly larger)

  const a1x1 = padX;
  const a1x2 = padX + zoneW;
  const box1x = a1x2;
  const a2x1 = box1x + bxW;
  const a2x2 = a2x1 + zoneW;
  const box2x = a2x2;
  const a3x1 = box2x + bxW;
  const a3x2 = Math.min(a3x1 + zoneW, width - padX);

  const scale = Math.max(0.5, width / 600);
  const h1 = BASE_H * scale;
  const h2 = h1 * INNER_SCALE;
  const h3 = h2 * OUTER_SCALE;

  const fsz = {
    small:  Math.max(9,  width * 0.016),
    medium: Math.max(10, width * 0.018),
    large:  Math.max(12, width * 0.022),
  };

  // ── Arrow path helper ─────────────────────────────────────────────────────
  // Horizontal arrow: rectangle body + right triangle arrowhead
  function arrowPath(x1: number, x2: number, h: number): string {
    const headW = Math.max(8, Math.min(16, (x2 - x1) * 0.18));
    const half  = h / 2;
    const shaftX2 = x2 - headW;
    return [
      `M ${x1} ${cy - half}`,
      `L ${shaftX2} ${cy - half}`,
      `L ${x2} ${cy}`,
      `L ${shaftX2} ${cy + half}`,
      `L ${x1} ${cy + half}`,
      'Z',
    ].join(' ');
  }

  const box1cx = box1x + bxW / 2;
  const box2cx = box2x + bxW / 2;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* ── Box 1 — Inner stage ──────────────────────────────────────────── */}
      <rect x={box1x} y={cy - boxH / 2} width={bxW} height={boxH}
        fill={colors.bgElevated} stroke={colors.border} strokeWidth={1.5} rx={8} />
      <HaloText x={box1cx} y={cy - 14}
        fill={colors.textMuted} bg={colors.bgElevated}
        fontSize={fsz.small} textAnchor="middle">
        Inner stage
      </HaloText>
      <HaloText x={box1cx} y={cy + 4}
        fill={colors.accent} bg={colors.bgElevated}
        fontSize={fsz.large} textAnchor="middle">
        × {INNER_SCALE}
      </HaloText>
      <HaloText x={box1cx} y={cy + 20}
        fill={colors.textSubtle} bg={colors.bgElevated}
        fontSize={fsz.small} textAnchor="middle">
        g′(x)
      </HaloText>

      {/* ── Box 2 — Outer stage ──────────────────────────────────────────── */}
      <rect x={box2x} y={cy - boxH / 2} width={bxW} height={boxH}
        fill={colors.bgElevated} stroke={colors.border} strokeWidth={1.5} rx={8} />
      <HaloText x={box2cx} y={cy - 14}
        fill={colors.textMuted} bg={colors.bgElevated}
        fontSize={fsz.small} textAnchor="middle">
        Outer stage
      </HaloText>
      <HaloText x={box2cx} y={cy + 4}
        fill={colors.accent} bg={colors.bgElevated}
        fontSize={fsz.large} textAnchor="middle">
        × {OUTER_SCALE}
      </HaloText>
      <HaloText x={box2cx} y={cy + 20}
        fill={colors.textSubtle} bg={colors.bgElevated}
        fontSize={fsz.small} textAnchor="middle">
        f′(g(x))
      </HaloText>

      {/* ── Arrow 1 — entry nudge ─────────────────────────────────────────── */}
      {p1 > 0 && (
        <path d={arrowPath(a1x1, a1x2, h1 * p1)}
          fill={colors.accent} opacity={0.85} />
      )}
      {p1Label > 0 && (
        <HaloText
          x={(a1x1 + a1x2) / 2} y={cy - h1 / 2 - 10}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="middle" opacity={p1Label}>
          nudge: Δx = 1
        </HaloText>
      )}

      {/* ── Arrow 2 — scaled after inner stage ───────────────────────────── */}
      {p2 > 0 && (
        <path d={arrowPath(a2x1, a2x2, h2 * p2)}
          fill={colors.accent} opacity={0.85} />
      )}
      {p2Label > 0 && (
        <HaloText
          x={(a2x1 + a2x2) / 2} y={cy - h2 / 2 - 10}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="middle" opacity={p2Label}>
          scaled: {INNER_SCALE} · Δx
        </HaloText>
      )}

      {/* ── Arrow 3 — scaled after outer stage ───────────────────────────── */}
      {p3 > 0 && (
        <path d={arrowPath(a3x1, a3x2, h3 * p3)}
          fill={colors.accent} opacity={0.85} />
      )}
      {p3 > 0 && (
        <HaloText
          x={(a3x1 + a3x2) / 2} y={cy - h3 / 2 - 10}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={fsz.medium} textAnchor="middle" opacity={p3}>
          total: {INNER_SCALE} × {OUTER_SCALE} = {INNER_SCALE * OUTER_SCALE} · Δx
        </HaloText>
      )}

      {/* ── Final readout ────────────────────────────────────────────────── */}
      {p3Label > 0 && (
        <HaloText
          x={width / 2} y={height - 10}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fsz.large} textAnchor="middle" opacity={p3Label}>
          dy/dx = f′(g(x)) · g′(x) = {OUTER_SCALE} × {INNER_SCALE} = {INNER_SCALE * OUTER_SCALE}
        </HaloText>
      )}
    </svg>
  );
}
