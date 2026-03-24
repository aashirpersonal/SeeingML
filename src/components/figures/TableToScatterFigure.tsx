// Split-screen: left = loan data table, right = 2D scatter plot.
// Each table row animates into a point on the scatter plot one by one.
// Dashed bezier arrow connects the highlighted row to its target position.
// One-shot animation on scroll-in, 4.5 s total.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 4500;

const DATA = [
  { income: 45, credit: 720, approved: true  },
  { income: 28, credit: 580, approved: false },
  { income: 62, credit: 810, approved: true  },
  { income: 35, credit: 640, approved: false },
  { income: 51, credit: 755, approved: true  },
];

// ViewBox
const VBW = 780;
const VBH = 320;

// Left panel — table
const TL      = 10;
const TT      = 30;
const TCOL    = [105, 120, 95]; // Income, Credit Score, Outcome — total 320
const TROW    = 28;
const TCUM    = TCOL.reduce<number[]>((acc, _, i) => {
  acc.push(i === 0 ? 0 : acc[i - 1] + TCOL[i - 1]);
  return acc;
}, []);
const T_HDRS  = ['Income (£k)', 'Credit Score', 'Outcome'];
const T_WIDTH = TCOL.reduce((a, b) => a + b, 0); // 320
const T_RIGHT = TL + T_WIDTH;                     // 330 — arrow source x

// Divider
const DIV_X = 370;

// Right panel — scatter
const SP_X0   = 385;
const SP_PAD  = { left: 52, right: 14, top: 22, bottom: 42 };
const PLOT_X0 = SP_X0 + SP_PAD.left;
const PLOT_X1 = VBW   - SP_PAD.right;
const PLOT_Y0 = SP_PAD.top;
const PLOT_Y1 = VBH   - SP_PAD.bottom;
const PLOT_W  = PLOT_X1 - PLOT_X0; // ~329
const PLOT_H  = PLOT_Y1 - PLOT_Y0; // ~256

// D3-equivalent linear scale helpers
const xScale = (v: number) => PLOT_X0 + ((v - 20) / 50) * PLOT_W;
const yScale = (v: number) => PLOT_Y1 - ((v - 550) / 300) * PLOT_H; // inverted

// Precomputed scatter positions
const POINTS = DATA.map(d => ({ x: xScale(d.income), y: yScale(d.credit) }));

// Table row midpoints (y), used as arrow source y
const rowMidY = (i: number) => TT + TROW + i * TROW + TROW / 2;

// Per-row animation timing (global progress 0→1)
const ROW_SETUP_END = 0.11;   // axes appear
const ROW_DUR       = 0.132;  // time slice per row (5 rows × 0.132 = 0.66)
const ROW_END       = ROW_SETUP_END + 5 * ROW_DUR; // 0.77

const rowLocalP = (i: number, p: number) =>
  localProgress(ROW_SETUP_END + i * ROW_DUR, ROW_SETUP_END + (i + 1) * ROW_DUR, p);

// Quadratic bezier helpers
function qbx(x1: number, cx: number, x2: number, t: number) {
  return (1 - t) * (1 - t) * x1 + 2 * (1 - t) * t * cx + t * t * x2;
}
function qby(y1: number, cy: number, y2: number, t: number) {
  return (1 - t) * (1 - t) * y1 + 2 * (1 - t) * t * cy + t * t * y2;
}

// Arrow tip polygon
function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map(pt => pt.join(',')).join(' ');
}

export default function TableToScatterFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const [elapsed, setElapsed] = useState(0);
  const rafRef = useRef<number | null>(null);
  const t0Ref  = useRef<number | null>(null);

  useEffect(() => {
    if (!animate) {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
      t0Ref.current  = null;
      setElapsed(0);
      return;
    }
    const tick = (now: number) => {
      if (t0Ref.current === null) t0Ref.current = now;
      const ms = now - t0Ref.current;
      if (ms >= DURATION_MS) { setElapsed(DURATION_MS); return; }
      setElapsed(ms);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => { if (rafRef.current !== null) cancelAnimationFrame(rafRef.current); };
  }, [animate]);

  const p = elapsed / DURATION_MS;

  const axesFadeIn   = ease.outCubic(localProgress(0.03, ROW_SETUP_END, p));
  const finalLabelOp = ease.outCubic(localProgress(ROW_END + 0.08, ROW_END + 0.20, p));

  const fsz = 9;

  const tcx = (col: number) => TL + TCUM[col];
  const tmx = (col: number) => tcx(col) + TCOL[col] / 2;

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* ── Left panel: table ── */}
      {/* Header */}
      <rect x={TL} y={TT} width={T_WIDTH} height={TROW} fill={colors.bgElevated} />
      {T_HDRS.map((h, i) => (
        <g key={`th${i}`}>
          {i > 0 && (
            <line
              x1={tcx(i)} y1={TT}
              x2={tcx(i)} y2={TT + TROW * (DATA.length + 1)}
              stroke={colors.border} strokeWidth={0.5}
            />
          )}
          <HaloText
            x={tmx(i)} y={TT + TROW / 2}
            fill={colors.text} bg={colors.bgElevated}
            fontSize={fsz} textAnchor="middle" dominantBaseline="middle"
          >
            {h}
          </HaloText>
        </g>
      ))}
      {/* Data rows */}
      {DATA.map((row, i) => {
        const ry  = TT + TROW * (i + 1);
        const rbg = i % 2 === 0 ? colors.bg : colors.bgSubtle;
        const cells = [String(row.income), String(row.credit), row.approved ? '✓ Yes' : '✗ No'];
        return (
          <g key={`tr${i}`}>
            <rect x={TL} y={ry} width={T_WIDTH} height={TROW} fill={rbg} />
            {cells.map((c, ci) => (
              <HaloText key={`tc${ci}`}
                x={tmx(ci)} y={ry + TROW / 2}
                fill={ci === 2 ? (row.approved ? colors.accent : colors.textMuted) : colors.textMuted}
                bg={rbg} fontSize={fsz} textAnchor="middle" dominantBaseline="middle"
              >
                {c}
              </HaloText>
            ))}
          </g>
        );
      })}
      {/* Table border + row dividers */}
      <rect
        x={TL} y={TT} width={T_WIDTH} height={TROW * (DATA.length + 1)}
        fill="none" stroke={colors.border} strokeWidth={1}
      />
      {DATA.map((_, i) => (
        <line key={`tdiv${i}`}
          x1={TL} y1={TT + TROW * (i + 1)} x2={TL + T_WIDTH} y2={TT + TROW * (i + 1)}
          stroke={colors.border} strokeWidth={0.5}
        />
      ))}

      {/* Divider line */}
      <line x1={DIV_X} y1={12} x2={DIV_X} y2={VBH - 12}
        stroke={colors.border} strokeWidth={1} opacity={0.4} />

      {/* ── Right panel: scatter axes ── */}
      <g opacity={axesFadeIn}>
        <line x1={PLOT_X0} y1={PLOT_Y1} x2={PLOT_X1} y2={PLOT_Y1}
          stroke={colors.border} strokeWidth={1.5} />
        <line x1={PLOT_X0} y1={PLOT_Y0} x2={PLOT_X0} y2={PLOT_Y1}
          stroke={colors.border} strokeWidth={1.5} />
        {/* X ticks */}
        {[30, 40, 50, 60].map(v => (
          <g key={`xt${v}`}>
            <line x1={xScale(v)} y1={PLOT_Y1 - 3} x2={xScale(v)} y2={PLOT_Y1 + 3}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(v)} y={PLOT_Y1 + 11}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz - 1} textAnchor="middle">
              {v}
            </HaloText>
          </g>
        ))}
        {/* Y ticks */}
        {[600, 680, 760, 840].map(v => (
          <g key={`yt${v}`}>
            <line x1={PLOT_X0 - 3} y1={yScale(v)} x2={PLOT_X0 + 3} y2={yScale(v)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={PLOT_X0 - 6} y={yScale(v)}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fsz - 1} textAnchor="end" dominantBaseline="middle">
              {v}
            </HaloText>
          </g>
        ))}
        {/* Axis labels */}
        <HaloText
          x={(PLOT_X0 + PLOT_X1) / 2} y={VBH - 8}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz} textAnchor="middle"
        >
          Income (£k)
        </HaloText>
        <HaloText
          x={SP_X0 + 10} y={(PLOT_Y0 + PLOT_Y1) / 2}
          fill={colors.textSubtle} bg={colors.bgSubtle}
          fontSize={fsz} textAnchor="middle"
        >
          Credit
        </HaloText>
      </g>

      {/* ── Per-row animations ── */}
      {DATA.map((row, i) => {
        const rp = rowLocalP(i, p);
        if (rp <= 0) return null;

        const pt  = POINTS[i];
        const srcX = T_RIGHT;
        const srcY = rowMidY(i);

        // Row highlight in table
        const rowHlOp = (() => {
          const fi = ease.outCubic(localProgress(0, 0.20, rp));
          const fo = 1 - ease.outCubic(localProgress(0.80, 1.0, rp));
          if (rp < 0.20) return fi;
          if (rp < 0.80) return 1;
          return Math.max(0, fo);
        })();

        // Animated bezier arrow (partial draw)
        const arrowT = ease.outCubic(localProgress(0.15, 0.75, rp));

        // Point appears
        const ptOp  = ease.outCubic(localProgress(0.65, 0.92, rp));
        const ptR   = 6 * ptOp;

        // Bezier control: 30% of the way horizontally, same y as source
        const bCx = srcX + (pt.x - srcX) * 0.30;
        const bCy = srcY;

        // Partial bezier endpoint at parameter arrowT
        const endX = qbx(srcX, bCx, pt.x, arrowT);
        const endY = qby(srcY, bCy, pt.y, arrowT);

        // Split control for de Casteljau at arrowT
        const sCtrlX = srcX + (bCx - srcX) * arrowT;
        const sCtrlY = srcY + (bCy - srcY) * arrowT;

        const arrowPath = arrowT > 0
          ? `M ${srcX.toFixed(1)},${srcY.toFixed(1)} Q ${sCtrlX.toFixed(1)},${sCtrlY.toFixed(1)} ${endX.toFixed(1)},${endY.toFixed(1)}`
          : null;

        const ahPts = arrowT > 0.10
          ? arrowHead(sCtrlX, sCtrlY, endX, endY, 7)
          : null;

        const ptColor = row.approved ? colors.accent : colors.textMuted;

        return (
          <g key={`ri${i}`}>
            {/* Table row highlight */}
            {rowHlOp > 0 && (
              <rect
                x={TL} y={TT + TROW * (i + 1)}
                width={T_WIDTH} height={TROW}
                fill={colors.accent} opacity={rowHlOp * 0.12}
              />
            )}
            {/* Animated dashed bezier arrow */}
            {arrowPath && (
              <path
                d={arrowPath}
                fill="none"
                stroke={colors.textMuted}
                strokeWidth={1.5}
                strokeDasharray="5 3"
                opacity={0.75}
              />
            )}
            {ahPts && (
              <polygon points={ahPts} fill={colors.textMuted} opacity={0.75} />
            )}
            {/* Scatter point */}
            {ptOp > 0 && (
              <circle cx={pt.x} cy={pt.y} r={ptR} fill={ptColor} opacity={0.88} />
            )}
          </g>
        );
      })}

      {/* Final label */}
      {finalLabelOp > 0 && (
        <HaloText
          x={VBW / 2} y={VBH - 9}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={fsz} textAnchor="middle" opacity={finalLabelOp}
        >
          Same data — two representations
        </HaloText>
      )}
    </svg>
  );
}
