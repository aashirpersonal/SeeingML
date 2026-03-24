import { useEffect } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

// Pre-computed values: x=2, W1=0.5, W2=1.2, target=1.0
const NODES = [
  { label: 'W₁',  value: 'W₁x = 1.0',     fwd: 1.0   },
  { label: 'σ',   value: 'h = 0.731',       fwd: 0.731 },
  { label: 'W₂',  value: 'ŷ = 0.877',       fwd: 0.877 },
  { label: 'L',   value: 'L ≈ 0.015',       fwd: 0.015 },
] as const;

const BACK_EDGES = [
  { label: '∂L/∂ŷ = −0.246',              from: 3, to: 2 },
  { label: '× 1.2 → −0.295',              from: 2, to: 1 },
  { label: '× 0.197 → −0.058',            from: 1, to: 0 },
] as const;

export default function BackpropFlowFigure({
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

  // Loop: 2s hold after completion
  useEffect(() => {
    if (!animate || !hasCompleted) return;
    const timer = setTimeout(() => { reset(); start(); }, 2000);
    return () => clearTimeout(timer);
  }, [animate, hasCompleted, reset, start]);

  // ── Animation phases ────────────────────────────────────────────────────────
  const fwdPhases = [
    ease.outCubic(localProgress(0.00, 0.10, progress)),
    ease.outCubic(localProgress(0.10, 0.20, progress)),
    ease.outCubic(localProgress(0.20, 0.30, progress)),
    ease.outCubic(localProgress(0.30, 0.40, progress)),
  ] as const;

  const bkPhases = [
    ease.outCubic(localProgress(0.48, 0.60, progress)), // L → W₂
    ease.outCubic(localProgress(0.60, 0.72, progress)), // W₂ → σ
    ease.outCubic(localProgress(0.72, 0.84, progress)), // σ → W₁
  ] as const;

  const finalGradP = ease.outCubic(localProgress(0.88, 1.00, progress));
  const headerP    = ease.outCubic(localProgress(0.00, 0.08, progress));

  // ── Layout ──────────────────────────────────────────────────────────────────
  const r      = Math.max(20, Math.min(30, width * 0.045));
  const padL   = Math.max(44, width * 0.07);
  const padR   = Math.max(16, width * 0.03);
  const plotW  = width - padL - padR;
  const cy     = height / 2;
  const arcH   = Math.min(44, height * 0.16); // arc height above node centre for backward arrows
  const topY   = Math.max(18, height * 0.07); // header label y

  const nodeXs = NODES.map((_, i) => padL + i * (plotW / 3));

  const fsz = {
    small:  Math.max(8,  width * 0.014),
    medium: Math.max(9,  width * 0.016),
    large:  Math.max(10, width * 0.018),
    bold:   Math.max(11, width * 0.020),
  };

  // ── Backward arc path helper ────────────────────────────────────────────────
  // Quadratic Bezier arc from x2 to x1 curving upward (above cy)
  function backArcPath(x1: number, x2: number): string {
    const mx = (x1 + x2) / 2;
    return `M ${x2} ${cy} Q ${mx} ${cy - arcH} ${x1} ${cy}`;
  }

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* ── Header labels ────────────────────────────────────────────────── */}
      {headerP > 0 && (
        <>
          <HaloText x={padL} y={topY}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="start" opacity={headerP}>
            Forward pass →
          </HaloText>
          <HaloText x={width - padR} y={topY}
            fill={colors.accent} bg={colors.bgSubtle}
            fontSize={fsz.medium} textAnchor="end" opacity={headerP}>
            ← Backward pass
          </HaloText>
        </>
      )}

      {/* ── Input label ─────────────────────────────────────────────────── */}
      {fwdPhases[0] > 0 && (
        <>
          <HaloText x={padL - r - 8} y={cy}
            fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={fsz.bold} textAnchor="end" dominantBaseline="middle"
            opacity={fwdPhases[0]}>
            x = 2
          </HaloText>
          {/* Forward arrow from input to node 0 */}
          <line
            x1={padL - r - 4} y1={cy} x2={nodeXs[0] - r} y2={cy}
            stroke={colors.textMuted} strokeWidth={1.5}
            opacity={fwdPhases[0]}
            markerEnd="url(#bpf-fwd)"
          />
        </>
      )}

      {/* ── Forward arrows between nodes ────────────────────────────────── */}
      {([0, 1, 2] as const).map((i) => (
        fwdPhases[i + 1] > 0 && (
          <line key={`fa${i}`}
            x1={nodeXs[i] + r} y1={cy}
            x2={nodeXs[i + 1] - r} y2={cy}
            stroke={colors.textMuted} strokeWidth={1.5}
            opacity={fwdPhases[i + 1]}
            markerEnd="url(#bpf-fwd)"
          />
        )
      ))}

      {/* ── Nodes ───────────────────────────────────────────────────────── */}
      {NODES.map((node, i) => {
        const op = fwdPhases[i];
        if (op <= 0) return null;
        const isBacklit = i === 0 && finalGradP > 0;
        return (
          <g key={node.label} opacity={op}>
            <circle cx={nodeXs[i]} cy={cy} r={r}
              fill={isBacklit ? colors.accent : colors.bgElevated}
              stroke={isBacklit ? colors.accent : colors.border}
              strokeWidth={isBacklit ? 2.5 : 1.5}
              style={{ transition: 'fill 0.3s, stroke 0.3s' }}
            />
            <HaloText x={nodeXs[i]} y={cy}
              fill={isBacklit ? colors.bgSubtle : colors.text}
              bg={isBacklit ? colors.accent : colors.bgElevated}
              fontSize={fsz.bold} textAnchor="middle" dominantBaseline="middle">
              {node.label}
            </HaloText>
            <HaloText x={nodeXs[i]} y={cy + r + 14}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={fsz.small} textAnchor="middle">
              {node.value}
            </HaloText>
          </g>
        );
      })}

      {/* ── Backward curved arrows ──────────────────────────────────────── */}
      {BACK_EDGES.map((edge, i) => {
        const op = bkPhases[i];
        if (op <= 0) return null;
        const x1 = nodeXs[edge.to];
        const x2 = nodeXs[edge.from];
        const mx = (x1 + x2) / 2;
        const labelY = cy - arcH - 10;
        return (
          <g key={`bk${i}`} opacity={op}>
            {/* Arc shaft */}
            <path d={backArcPath(x1, x2)}
              stroke={colors.accent} strokeWidth={2}
              fill="none" strokeLinecap="round" />
            {/* Arrowhead pointing left at x1, cy */}
            <polygon
              points={`${x1},${cy} ${x1 + 9},${cy - 5} ${x1 + 9},${cy + 5}`}
              fill={colors.accent}
            />
            {/* Label at arc midpoint */}
            <HaloText x={mx} y={labelY}
              fill={colors.accent} bg={colors.bgSubtle}
              fontSize={fsz.medium} textAnchor="middle">
              {edge.label}
            </HaloText>
          </g>
        );
      })}

      {/* ── Final gradient label at W₁ ──────────────────────────────────── */}
      {finalGradP > 0 && (
        <HaloText x={nodeXs[0]} y={cy - r - 12}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fsz.bold} textAnchor="middle" opacity={finalGradP}>
          ∂L/∂W₁ ≈ −0.116
        </HaloText>
      )}

      {/* ── Arrowhead marker definition ──────────────────────────────────── */}
      <defs>
        <marker id="bpf-fwd" viewBox="0 -4 8 8" refX={7} refY={0}
          markerWidth={5} markerHeight={5} orient="auto">
          <path d="M0,-4L8,0L0,4" fill={colors.textMuted} />
        </marker>
      </defs>
    </svg>
  );
}
