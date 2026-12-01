// Split-panel: wrong integer encoding (left) vs correct one-hot encoding (right).
// Left: number line A=1 B=2 AB=3 O=4 with distance arrows; A↔O highlighted in red.
// Right: one-hot table with four binary columns, rows fade in.
// Duration: 4000ms. One-shot on scroll-in. Local rAF.

import { useState, useEffect, useRef } from 'react';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const DURATION_MS = 4000;
const RED = '#e05c5c'; // data-vis red for false-distance highlight

const VBW = 740;
const VBH = 300;

// ── Left panel number line ──
// Domain [0.5, 4.5] → x range [55, 315]
const LL_X0 = 55;
const LL_X1 = 315;
const LINE_Y = 160;

function lxScale(v: number): number {
  return LL_X0 + ((v - 0.5) / 4) * (LL_X1 - LL_X0);
}

// Points: A=1, B=2, AB=3, O=4
const POINTS = [
  { label: 'A',  v: 1 },
  { label: 'B',  v: 2 },
  { label: 'AB', v: 3 },
  { label: 'O',  v: 4 },
];

const xA  = lxScale(1);
const xB  = lxScale(2);
const xAB = lxScale(3);
const xO  = lxScale(4);

// Arrows — positions above the line
const ARROW_AB_Y  = 135; // A↔B
const ARROW_BAB_Y = 150; // B↔AB
const ARROW_AO_Y  = 113; // A↔O (red, prominent)
const ARROWHEAD_SZ = 6;

// Arrowhead polygon at endpoint; dir 1=right, -1=left
function arrowhead(x: number, y: number, dir: 1 | -1, fill: string): React.ReactElement {
  const tip  = x;
  const back = x - dir * ARROWHEAD_SZ;
  return (
    <polygon
      key={`ah-${x}-${dir}`}
      points={`${tip},${y} ${back},${y - 4} ${back},${y + 4}`}
      fill={fill}
    />
  );
}

// ── Right panel one-hot table ──
const TBL_LEFT = 415;
const COL_W    = [75, 42, 42, 42, 42]; // Blood Type | is_A | is_B | is_AB | is_O
const COL_HEADERS = ['Blood Type', 'is_A', 'is_B', 'is_AB', 'is_O'];
const ROW_H    = 28;
const HDR_Y    = 55;
const TBL_W    = COL_W.reduce((a, b) => a + b, 0); // 243

// Data rows: [label, is_A, is_B, is_AB, is_O]
const DATA_ROWS = [
  ['A',  '1', '0', '0', '0'],
  ['B',  '0', '1', '0', '0'],
  ['AB', '0', '0', '1', '0'],
  ['O',  '0', '0', '0', '1'],
];

const FSZ = 9;

// Precompute cumulative x for table columns from left edge
function colLeft(i: number): number {
  let x = TBL_LEFT;
  for (let j = 0; j < i; j++) x += COL_W[j];
  return x;
}

export default function EncodingBugVisualFigure({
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

  // Phase timings
  const axisOp    = ease.outCubic(localProgress(0, 0.08, p));
  const leftTitleOp = ease.outCubic(localProgress(0, 0.08, p));

  // Points appear staggered: 0.08, 0.12, 0.16, 0.20
  const ptOp = (i: number) => ease.outCubic(localProgress(0.08 + i * 0.04, 0.12 + i * 0.04, p));

  // Arrow A↔B: 0.24→0.36
  const arrowABp  = ease.outCubic(localProgress(0.24, 0.36, p));
  // Arrow B↔AB: 0.36→0.48
  const arrowBABp = ease.outCubic(localProgress(0.36, 0.48, p));
  // Arrow A↔O: 0.48→0.62
  const arrowAOp  = ease.outCubic(localProgress(0.48, 0.62, p));
  // A↔O label pulse: 0.62→0.70 (opacity dips then recovers)
  const aoLabelPulse = (() => {
    if (p < 0.62) return 0;
    if (p < 0.66) return ease.outCubic(localProgress(0.62, 0.66, p));
    if (p < 0.70) return 1 - 0.3 * ease.inOutCubic(localProgress(0.66, 0.70, p));
    return 0.7 + 0.3 * ease.outCubic(localProgress(0.70, 0.74, p));
  })();

  // Right panel: table rows staggered 0.73→0.95
  const rowOp = (i: number) => ease.outCubic(localProgress(0.73 + i * 0.05, 0.80 + i * 0.05, p));
  const hdrOp  = ease.outCubic(localProgress(0.71, 0.80, p));
  const rightTitleOp = ease.outCubic(localProgress(0.95, 1.0, p));

  // Partial arrow line: grow from left endpoint toward right
  const arrowLine = (x1: number, x2: number, progress: number) => ({
    x1,
    x2: x1 + (x2 - x1) * Math.min(progress, 1),
  });

  const abLine  = arrowLine(xA,  xB,  arrowABp);
  const babLine = arrowLine(xB,  xAB, arrowBABp);
  const aoLine  = arrowLine(xA,  xO,  arrowAOp);

  return (
    <svg
      width={width} height={height}
      viewBox={`0 0 ${VBW} ${VBH}`}
      preserveAspectRatio="xMidYMid meet"
      style={{ display: 'block' }}
    >
      <rect width={VBW} height={VBH} fill={colors.bgSubtle} />

      {/* ── Left panel ── */}

      {/* Panel title */}
      {leftTitleOp > 0 && (
        <HaloText
          x={185} y={22}
          fill={RED} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="middle" opacity={leftTitleOp}
        >
          Integer encoding — false distances
        </HaloText>
      )}

      {/* Number line */}
      <g opacity={axisOp}>
        <line x1={LL_X0 - 10} y1={LINE_Y} x2={LL_X1 + 10} y2={LINE_Y}
          stroke={colors.border} strokeWidth={1.5} />
        {POINTS.map(({ v }) => (
          <line key={v}
            x1={lxScale(v)} y1={LINE_Y - 4}
            x2={lxScale(v)} y2={LINE_Y + 4}
            stroke={colors.textSubtle} strokeWidth={1}
          />
        ))}
      </g>

      {/* Points */}
      {POINTS.map(({ label, v }, i) => {
        const op = ptOp(i);
        if (op <= 0) return null;
        const cx = lxScale(v);
        return (
          <g key={label} opacity={op}>
            <circle cx={cx} cy={LINE_Y} r={5} fill={colors.accent} />
            <HaloText x={cx} y={LINE_Y + 16}
              fill={colors.text} bg={colors.bgSubtle}
              fontSize={FSZ} textAnchor="middle">
              {label}
            </HaloText>
            <HaloText x={cx} y={LINE_Y + 26}
              fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={FSZ - 1} textAnchor="middle">
              ={v}
            </HaloText>
          </g>
        );
      })}

      {/* Arrow A↔B */}
      {arrowABp > 0 && (
        <g>
          <line x1={abLine.x1} y1={ARROW_AB_Y} x2={abLine.x2} y2={ARROW_AB_Y}
            stroke={colors.textMuted} strokeWidth={1.5} />
          {arrowABp > 0.1 && arrowhead(abLine.x1, ARROW_AB_Y, -1, colors.textMuted)}
          {arrowABp > 0.9 && arrowhead(abLine.x2, ARROW_AB_Y, 1, colors.textMuted)}
          {arrowABp > 0.9 && (
            <HaloText
              x={(xA + xB) / 2} y={ARROW_AB_Y - 8}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={FSZ - 1} textAnchor="middle"
            >
              distance = 1
            </HaloText>
          )}
        </g>
      )}

      {/* Arrow B↔AB */}
      {arrowBABp > 0 && (
        <g>
          <line x1={babLine.x1} y1={ARROW_BAB_Y} x2={babLine.x2} y2={ARROW_BAB_Y}
            stroke={colors.textMuted} strokeWidth={1.5} />
          {arrowBABp > 0.1 && arrowhead(babLine.x1, ARROW_BAB_Y, -1, colors.textMuted)}
          {arrowBABp > 0.9 && arrowhead(babLine.x2, ARROW_BAB_Y, 1, colors.textMuted)}
          {arrowBABp > 0.9 && (
            <HaloText
              x={(xB + xAB) / 2} y={ARROW_BAB_Y - 8}
              fill={colors.textMuted} bg={colors.bgSubtle}
              fontSize={FSZ - 1} textAnchor="middle"
            >
              distance = 1
            </HaloText>
          )}
        </g>
      )}

      {/* Arrow A↔O (red, highlighted) */}
      {arrowAOp > 0 && (
        <g>
          <line x1={aoLine.x1} y1={ARROW_AO_Y} x2={aoLine.x2} y2={ARROW_AO_Y}
            stroke={RED} strokeWidth={2} />
          {arrowAOp > 0.1 && arrowhead(aoLine.x1, ARROW_AO_Y, -1, RED)}
          {arrowAOp > 0.9 && arrowhead(aoLine.x2, ARROW_AO_Y, 1, RED)}
          {arrowAOp > 0.9 && (
            <HaloText
              x={(xA + xO) / 2} y={ARROW_AO_Y - 8}
              fill={RED} bg={colors.bgSubtle}
              fontSize={FSZ} textAnchor="middle"
              opacity={aoLabelPulse}
            >
              distance = 3 ← false!
            </HaloText>
          )}
        </g>
      )}

      {/* Divider */}
      <line x1={370} y1={20} x2={370} y2={VBH - 20}
        stroke={colors.border} strokeWidth={1} opacity={0.4} />

      {/* ── Right panel ── */}

      {/* Panel title */}
      {rightTitleOp > 0 && (
        <HaloText
          x={570} y={22}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={FSZ + 1} textAnchor="middle" opacity={rightTitleOp}
        >
          One-hot encoding — no false relationships
        </HaloText>
      )}

      {/* Table header */}
      {hdrOp > 0 && (
        <g opacity={hdrOp}>
          <rect
            x={TBL_LEFT} y={HDR_Y}
            width={TBL_W} height={ROW_H}
            fill={colors.bgElevated}
          />
          {COL_HEADERS.map((h, ci) => (
            <g key={`th${ci}`}>
              {ci > 0 && (
                <line
                  x1={colLeft(ci)} y1={HDR_Y}
                  x2={colLeft(ci)} y2={HDR_Y + ROW_H * (DATA_ROWS.length + 1)}
                  stroke={colors.border} strokeWidth={0.5}
                />
              )}
              <HaloText
                x={colLeft(ci) + COL_W[ci] / 2}
                y={HDR_Y + ROW_H / 2}
                fill={colors.text} bg={colors.bgElevated}
                fontSize={FSZ} textAnchor="middle" dominantBaseline="middle"
              >
                {h}
              </HaloText>
            </g>
          ))}
          <rect
            x={TBL_LEFT} y={HDR_Y}
            width={TBL_W} height={ROW_H}
            fill="none" stroke={colors.border} strokeWidth={1}
          />
        </g>
      )}

      {/* Table data rows */}
      {DATA_ROWS.map((row, ri) => {
        const op = rowOp(ri);
        if (op <= 0) return null;
        const rowY = HDR_Y + ROW_H * (ri + 1);
        const rowBg = ri % 2 === 0 ? colors.bg : colors.bgSubtle;
        return (
          <g key={`row${ri}`} opacity={op}>
            <rect x={TBL_LEFT} y={rowY} width={TBL_W} height={ROW_H} fill={rowBg} />
            {row.map((cell, ci) => {
              const isOne = cell === '1';
              return (
                <HaloText key={`c${ci}`}
                  x={colLeft(ci) + COL_W[ci] / 2}
                  y={rowY + ROW_H / 2}
                  fill={isOne ? colors.accent : colors.textSubtle}
                  bg={rowBg}
                  fontSize={FSZ} textAnchor="middle" dominantBaseline="middle"
                >
                  {cell}
                </HaloText>
              );
            })}
            <rect
              x={TBL_LEFT} y={rowY} width={TBL_W} height={ROW_H}
              fill="none" stroke={colors.border} strokeWidth={0.5}
            />
          </g>
        );
      })}
    </svg>
  );
}
