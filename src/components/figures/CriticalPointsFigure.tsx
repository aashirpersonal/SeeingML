import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();

export default function CriticalPointsFigure({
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

  // ── Animation phases ────────────────────────────────────────────────────────
  const drawP    = ease.outCubic(localProgress(0.00, 0.45, progress)); // curves draw
  const tangentP = ease.outCubic(localProgress(0.55, 0.70, progress)); // tangents appear
  const armsP    = ease.outCubic(localProgress(0.78, 0.88, progress)); // arm fill fades in
  const labelsP  = ease.outCubic(localProgress(0.88, 1.00, progress)); // labels

  // ── Layout ──────────────────────────────────────────────────────────────────
  const gap    = Math.max(16, width * 0.04);
  const panelW = (width - gap) / 2;
  const padTop    = Math.max(32, height * 0.09);
  const padBottom = Math.max(36, height * 0.10);
  const padLeft   = Math.max(36, panelW * 0.12);
  const padRight  = Math.max(12, panelW * 0.05);
  const cH = height - padTop - padBottom;
  const cW = panelW - padLeft - padRight;

  // ── Left panel: x² ─────────────────────────────────────────────────────────
  const x2Dom: [number, number] = [-2.5, 2.5];
  const y2Dom: [number, number] = [-0.5, 6.5];
  const x2Sc = d3.scaleLinear().domain(x2Dom).range([padLeft, padLeft + cW]);
  const y2Sc = d3.scaleLinear().domain(y2Dom).range([padTop + cH, padTop]);

  // x² curve points
  const lineGen2 = d3.line<[number, number]>()
    .x((d) => d[0]).y((d) => d[1])
    .defined((d) => isFinite(d[1]) && d[1] >= padTop - 4 && d[1] <= padTop + cH + 4)
    .curve(d3.curveCatmullRom);
  const pts2All: [number, number][] = d3.range(200).map((i) => {
    const x = x2Dom[0] + i * (x2Dom[1] - x2Dom[0]) / 199;
    return [x2Sc(x), y2Sc(x * x)];
  });
  const nPts2 = Math.max(2, Math.round(200 * drawP));
  const curve2D = lineGen2(pts2All.slice(0, nPts2)) ?? '';

  // Arm fill path: parabola from left to right, then close along y=0
  const armPts: [number, number][] = d3.range(100).map((i) => {
    const x = x2Dom[0] + i * (x2Dom[1] - x2Dom[0]) / 99;
    return [x2Sc(x), y2Sc(x * x)];
  });
  const armD = armPts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p[0]} ${p[1]}`).join(' ')
    + ` L ${x2Sc(x2Dom[1])} ${y2Sc(0)} L ${x2Sc(x2Dom[0])} ${y2Sc(0)} Z`;

  // Tangent at x=0 for x² (slope=0, horizontal dashed)
  const tang2x1 = x2Sc(-1.4), tang2x2 = x2Sc(1.4), tang2y = y2Sc(0);

  // ── Right panel: x³ ────────────────────────────────────────────────────────
  const x3Dom: [number, number] = [-2.0, 2.0];
  const y3Dom: [number, number] = [-8.5, 8.5];
  const x3OffX = panelW + gap;  // horizontal offset for right panel
  const x3Sc = d3.scaleLinear().domain(x3Dom).range([x3OffX + padLeft, x3OffX + padLeft + cW]);
  const y3Sc = d3.scaleLinear().domain(y3Dom).range([padTop + cH, padTop]);

  const lineGen3 = d3.line<[number, number]>()
    .x((d) => d[0]).y((d) => d[1])
    .defined((d) => isFinite(d[1]) && d[1] >= padTop - 4 && d[1] <= padTop + cH + 4)
    .curve(d3.curveCatmullRom);
  const pts3All: [number, number][] = d3.range(200).map((i) => {
    const x = x3Dom[0] + i * (x3Dom[1] - x3Dom[0]) / 199;
    return [x3Sc(x), y3Sc(x * x * x)];
  });
  const nPts3 = Math.max(2, Math.round(200 * drawP));
  const curve3D = lineGen3(pts3All.slice(0, nPts3)) ?? '';

  // Tangent at x=0 for x³ (slope=0, horizontal dashed)
  const tang3x1 = x3Sc(-1.2), tang3x2 = x3Sc(1.2), tang3y = y3Sc(0);

  // ── Tick helpers ────────────────────────────────────────────────────────────
  const fsz = {
    tick:  Math.max(9,  width * 0.018),
    label: Math.max(10, width * 0.019),
    head:  Math.max(11, width * 0.022),
  };
  const x2Ticks = [-2, -1, 0, 1, 2];
  const y2Ticks = [0, 2, 4, 6];
  const x3Ticks = [-2, -1, 0, 1, 2];
  const y3Ticks = [-8, -4, 0, 4, 8];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* ── LEFT PANEL: x² ────────────────────────────────────────────────── */}

      {/* Panel heading */}
      <HaloText x={padLeft + cW / 2} y={padTop - 14}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={fsz.head} textAnchor="middle">x²</HaloText>

      {/* Grid */}
      {x2Ticks.map((t) => (
        <line key={`x2g${t}`}
          x1={x2Sc(t)} y1={padTop} x2={x2Sc(t)} y2={padTop + cH}
          stroke={colors.border} strokeWidth={0.5} opacity={0.4} />
      ))}
      {y2Ticks.map((t) => (
        <line key={`y2g${t}`}
          x1={padLeft} y1={y2Sc(t)} x2={padLeft + cW} y2={y2Sc(t)}
          stroke={colors.border} strokeWidth={0.5} opacity={0.4} />
      ))}

      {/* Axes */}
      <line x1={padLeft} y1={y2Sc(0)} x2={padLeft + cW} y2={y2Sc(0)}
        stroke={colors.border} strokeWidth={1.5} />
      <line x1={x2Sc(0)} y1={padTop} x2={x2Sc(0)} y2={padTop + cH}
        stroke={colors.border} strokeWidth={1.5} />

      {/* Tick labels */}
      {x2Ticks.map((t) => (
        <HaloText key={`x2l${t}`}
          x={x2Sc(t)} y={padTop + cH + 15}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="middle">{t}</HaloText>
      ))}
      {y2Ticks.map((t) => (
        <HaloText key={`y2l${t}`}
          x={padLeft - 6} y={y2Sc(t)}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="end" dominantBaseline="middle">{t}</HaloText>
      ))}

      {/* Arm fill (left panel only) */}
      {armsP > 0 && (
        <path d={armD} fill={colors.accent} opacity={0.15 * armsP} />
      )}

      {/* Curve */}
      {drawP > 0 && (
        <path d={curve2D} stroke={colors.text} strokeWidth={2}
          fill="none" strokeLinecap="round" />
      )}

      {/* Tangent line */}
      {tangentP > 0 && (
        <line x1={tang2x1} y1={tang2y} x2={tang2x2} y2={tang2y}
          stroke={colors.accent} strokeWidth={2}
          strokeDasharray="6 3" opacity={tangentP} />
      )}

      {/* Critical point marker */}
      {tangentP > 0 && (
        <circle cx={x2Sc(0)} cy={y2Sc(0)} r={4}
          fill={colors.accent} opacity={tangentP} />
      )}

      {/* Label */}
      {labelsP > 0 && (
        <HaloText x={padLeft + cW / 2} y={padTop + cH - 8}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fsz.label} textAnchor="middle" opacity={labelsP}>
          minimum — f′(0) = 0
        </HaloText>
      )}

      {/* ── RIGHT PANEL: x³ ───────────────────────────────────────────────── */}

      {/* Panel heading */}
      <HaloText x={x3OffX + padLeft + cW / 2} y={padTop - 14}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={fsz.head} textAnchor="middle">x³</HaloText>

      {/* Grid */}
      {x3Ticks.map((t) => (
        <line key={`x3g${t}`}
          x1={x3Sc(t)} y1={padTop} x2={x3Sc(t)} y2={padTop + cH}
          stroke={colors.border} strokeWidth={0.5} opacity={0.4} />
      ))}
      {y3Ticks.map((t) => (
        <line key={`y3g${t}`}
          x1={x3OffX + padLeft} y1={y3Sc(t)} x2={x3OffX + padLeft + cW} y2={y3Sc(t)}
          stroke={colors.border} strokeWidth={0.5} opacity={0.4} />
      ))}

      {/* Axes */}
      <line x1={x3OffX + padLeft} y1={y3Sc(0)} x2={x3OffX + padLeft + cW} y2={y3Sc(0)}
        stroke={colors.border} strokeWidth={1.5} />
      <line x1={x3Sc(0)} y1={padTop} x2={x3Sc(0)} y2={padTop + cH}
        stroke={colors.border} strokeWidth={1.5} />

      {/* Tick labels */}
      {x3Ticks.map((t) => (
        <HaloText key={`x3l${t}`}
          x={x3Sc(t)} y={padTop + cH + 15}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="middle">{t}</HaloText>
      ))}
      {y3Ticks.map((t) => (
        <HaloText key={`y3l${t}`}
          x={x3OffX + padLeft - 6} y={y3Sc(t)}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz.tick} textAnchor="end" dominantBaseline="middle">{t}</HaloText>
      ))}

      {/* Curve */}
      {drawP > 0 && (
        <path d={curve3D} stroke={colors.text} strokeWidth={2}
          fill="none" strokeLinecap="round" />
      )}

      {/* Tangent line */}
      {tangentP > 0 && (
        <line x1={tang3x1} y1={tang3y} x2={tang3x2} y2={tang3y}
          stroke={colors.accent} strokeWidth={2}
          strokeDasharray="6 3" opacity={tangentP} />
      )}

      {/* Critical point marker */}
      {tangentP > 0 && (
        <circle cx={x3Sc(0)} cy={y3Sc(0)} r={4}
          fill={colors.accent} opacity={tangentP} />
      )}

      {/* Label */}
      {labelsP > 0 && (
        <HaloText x={x3OffX + padLeft + cW / 2} y={padTop + cH - 8}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz.label} textAnchor="middle" opacity={labelsP}>
          saddle point — f′(0) = 0, not a minimum
        </HaloText>
      )}

      {/* Panel divider */}
      <line
        x1={panelW + gap / 2} y1={padTop - 4}
        x2={panelW + gap / 2} y2={padTop + cH + 4}
        stroke={colors.border} strokeWidth={1} opacity={0.6}
      />
    </svg>
  );
}
