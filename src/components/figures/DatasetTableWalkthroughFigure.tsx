// Dataset table walkthrough: loan applicant data with three-phase highlighting.
// Phase 1: rows highlight one by one → "Each row = one instance".
// Phase 2: feature columns highlighted → "Feature columns — model input".
// Phase 3: label column highlighted → "Label — model output".
// One-shot animation on scroll-in, 5 s total.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 5000;

const DATA = [
  { income: 45, credit: 720, employment: 3, approved: true  },
  { income: 28, credit: 580, employment: 1, approved: false },
  { income: 62, credit: 810, employment: 8, approved: true  },
  { income: 35, credit: 640, employment: 2, approved: false },
  { income: 51, credit: 755, employment: 5, approved: true  },
];

const HEADERS = ['Income (£k)', 'Credit Score', 'Emp. Years', 'Loan Approved'];
const COL_W   = [110, 110, 120, 130]; // total 470

// Cumulative x offsets relative to table left edge
const CUM_X = COL_W.reduce<number[]>((acc, _, i) => {
  acc.push(i === 0 ? 0 : acc[i - 1] + COL_W[i - 1]);
  return acc;
}, []);

const VBW   = 620;
const VBH   = 330;
const T_LEFT = 20;
const T_TOP  = 60;
const ROW_H  = 36;

export default function DatasetTableWalkthroughFigure({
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

  const p  = elapsed / DURATION_MS;
  const tW = COL_W.reduce((a, b) => a + b, 0); // 470

  const cellX  = (col: number) => T_LEFT + CUM_X[col];
  const midX   = (col: number) => cellX(col) + COL_W[col] / 2;
  const rowTopY = (row: number) => T_TOP + ROW_H + row * ROW_H;

  const fsz = 10;

  // --- Phase 1: row highlights ---
  // Row i fades in at [0.04 + i*0.05, 0.08 + i*0.05], stays until 0.32, fades 0.32→0.40
  const rowOp = (i: number) => {
    const start = 0.04 + i * 0.05;
    const end   = start + 0.04;
    if (p < start) return 0;
    if (p < end)   return ease.outCubic(localProgress(start, end, p));
    if (p < 0.32)  return 1;
    return 1 - ease.outCubic(localProgress(0.32, 0.40, p));
  };

  const ph1LabelOp = (() => {
    if (p < 0.22) return 0;
    if (p < 0.28) return ease.outCubic(localProgress(0.22, 0.28, p));
    if (p < 0.36) return 1;
    return 1 - ease.outCubic(localProgress(0.36, 0.42, p));
  })();

  // --- Phase 2: feature columns (cols 0–2) ---
  const feat2Op = (() => {
    if (p < 0.42) return 0;
    if (p < 0.52) return ease.outCubic(localProgress(0.42, 0.52, p));
    if (p < 0.68) return 1;
    return 1 - ease.outCubic(localProgress(0.68, 0.73, p));
  })();

  const ph2LabelOp = (() => {
    if (p < 0.50) return 0;
    if (p < 0.57) return ease.outCubic(localProgress(0.50, 0.57, p));
    if (p < 0.65) return 1;
    return 1 - ease.outCubic(localProgress(0.65, 0.72, p));
  })();

  // --- Phase 3: label column (col 3) ---
  const lbl3Op     = ease.outCubic(localProgress(0.73, 0.83, p));
  const ph3LabelOp = ease.outCubic(localProgress(0.80, 0.92, p));

  const featW = CUM_X[2] + COL_W[2]; // 340 — width of feature cols 0–2
  const nRows = DATA.length;

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* Header row */}
      <rect x={T_LEFT} y={T_TOP} width={tW} height={ROW_H} fill={colors.bgElevated} />
      {HEADERS.map((h, i) => (
        <g key={`hdr${i}`}>
          {i > 0 && (
            <line
              x1={cellX(i)} y1={T_TOP}
              x2={cellX(i)} y2={T_TOP + ROW_H * (nRows + 1)}
              stroke={colors.border} strokeWidth={0.5}
            />
          )}
          <HaloText
            x={midX(i)} y={T_TOP + ROW_H / 2}
            fill={colors.text} bg={colors.bgElevated}
            fontSize={fsz} textAnchor="middle" dominantBaseline="middle"
          >
            {h}
          </HaloText>
        </g>
      ))}

      {/* Data rows */}
      {DATA.map((row, i) => {
        const rowBg = i % 2 === 0 ? colors.bg : colors.bgSubtle;
        const ry    = rowTopY(i);
        const cells = [
          String(row.income),
          String(row.credit),
          String(row.employment),
          row.approved ? '✓ Approved' : '✗ Rejected',
        ];
        return (
          <g key={`row${i}`}>
            <rect x={T_LEFT} y={ry} width={tW} height={ROW_H} fill={rowBg} />
            {cells.map((cell, ci) => (
              <HaloText key={`c${ci}`}
                x={midX(ci)} y={ry + ROW_H / 2}
                fill={ci === 3 ? (row.approved ? colors.accent : colors.textMuted) : colors.textMuted}
                bg={rowBg}
                fontSize={fsz} textAnchor="middle" dominantBaseline="middle"
              >
                {cell}
              </HaloText>
            ))}
          </g>
        );
      })}

      {/* Table border */}
      <rect
        x={T_LEFT} y={T_TOP} width={tW} height={ROW_H * (nRows + 1)}
        fill="none" stroke={colors.border} strokeWidth={1}
      />
      {/* Horizontal dividers */}
      {Array.from({ length: nRows }, (_, i) => (
        <line key={`hl${i}`}
          x1={T_LEFT} y1={T_TOP + ROW_H * (i + 1)}
          x2={T_LEFT + tW} y2={T_TOP + ROW_H * (i + 1)}
          stroke={colors.border} strokeWidth={0.5}
        />
      ))}

      {/* Phase 1 — row highlight overlays */}
      {DATA.map((_, i) => {
        const op = rowOp(i);
        return op > 0 ? (
          <rect key={`rh${i}`}
            x={T_LEFT} y={rowTopY(i)} width={tW} height={ROW_H}
            fill={colors.accent} opacity={op * 0.10}
          />
        ) : null;
      })}

      {/* Phase 2 — feature column overlay (cols 0–2) */}
      {feat2Op > 0 && (
        <rect
          x={cellX(0)} y={T_TOP} width={featW} height={ROW_H * (nRows + 1)}
          fill={colors.textMuted} opacity={feat2Op * 0.13}
        />
      )}

      {/* Phase 3 — label column overlay (col 3) */}
      {lbl3Op > 0 && (
        <rect
          x={cellX(3)} y={T_TOP} width={COL_W[3]} height={ROW_H * (nRows + 1)}
          fill={colors.accent} opacity={lbl3Op * 0.22}
        />
      )}

      {/* Phase 1 label — bottom centre */}
      {ph1LabelOp > 0 && (
        <HaloText
          x={VBW / 2} y={VBH - 14}
          fill={colors.text} bg={colors.bgSubtle}
          fontSize={fsz} textAnchor="middle" opacity={ph1LabelOp}
        >
          Each row = one instance (one applicant)
        </HaloText>
      )}

      {/* Phase 2 label — above feature columns */}
      {ph2LabelOp > 0 && (
        <HaloText
          x={T_LEFT + featW / 2} y={T_TOP - 14}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={fsz} textAnchor="middle" opacity={ph2LabelOp}
        >
          Feature columns — model input
        </HaloText>
      )}

      {/* Phase 3 label — above label column */}
      {ph3LabelOp > 0 && (
        <HaloText
          x={cellX(3) + COL_W[3] / 2} y={T_TOP - 14}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={fsz} textAnchor="middle" opacity={ph3LabelOp}
        >
          Label — model output
        </HaloText>
      )}
    </svg>
  );
}
