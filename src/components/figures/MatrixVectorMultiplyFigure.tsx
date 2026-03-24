// Matrix [[2,1],[0,3]] × (1,2) = (4,6).
// Left panel: step-by-step row computation with highlight boxes.
// Right panel: coordinate plane — input arrow origin→(1,2), output arrow (1,2)→(4,6).

import { useEffect } from 'react';
import * as d3 from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const RESULT_BLUE = '#4a9eff';
const BRACKET_W = 8;

// ── Natural design space for left panel content (300 × 230) ──
// All positions in natural coords; a scale+translate maps them to actual SVG space.
const NW = 300;
const NH = 230;

// Equation layout in natural coords
const LCX = 98;        // matrix column center x
const LCY = 105;       // equation vertical center
const ESP_X = 24;      // column half-spacing (entries at LCX ± ESP_X)
const ESP_Y = 52;      // row half-spacing
const R1Y = LCY - ESP_Y;   // 53   — top row y
const R2Y = LCY + ESP_Y;   // 157  — bottom row y
const BRK_OFF = 42;    // bracket stroke x-offset from LCX
const BRK_TOP = R1Y - 10;  // 43
const BRK_BOT = R2Y + 10;  // 167
const VEC_BRK = 22;    // vector bracket half-width
const MUL_X = 155;     // × center x
const MUL_SZ = 5;      // × arm half-length
const VEC_X = 184;     // input vector center x
const EQ_X = 225;      // = center x
const OUT_X = 254;     // result vector center x
const HL_W = ESP_X * 2 + 18;   // 66  — highlight box width
const HL_H = ESP_Y * 0.85;      // ~44 — highlight box height
const FSZ_LG = 17;     // large font size in natural coords
const FSZ_MD = 12;     // medium font size in natural coords

function arrowHead(x1: number, y1: number, x2: number, y2: number, sz: number): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  return [
    [x2, y2],
    [x2 - sz * Math.cos(ang - 0.4), y2 - sz * Math.sin(ang - 0.4)],
    [x2 - sz * Math.cos(ang + 0.4), y2 - sz * Math.sin(ang + 0.4)],
  ].map((p) => p.join(',')).join(' ');
}

function Bracket({
  x, yTop, yBot, facing, color, opacity = 1,
}: {
  x: number; yTop: number; yBot: number;
  facing: 'left' | 'right'; color: string; opacity?: number;
}) {
  const d = facing === 'left'
    ? `M ${x + BRACKET_W} ${yTop} L ${x} ${yTop} L ${x} ${yBot} L ${x + BRACKET_W} ${yBot}`
    : `M ${x - BRACKET_W} ${yTop} L ${x} ${yTop} L ${x} ${yBot} L ${x - BRACKET_W} ${yBot}`;
  return (
    <path d={d} stroke={color} strokeWidth={2} fill="none"
      strokeLinecap="square" opacity={opacity} />
  );
}

export default function MatrixVectorMultiplyFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const initP   = ease.outCubic(localProgress(0.00, 0.22, progress));
  const row1P   = ease.outCubic(localProgress(0.22, 0.50, progress));
  const row2P   = ease.outCubic(localProgress(0.50, 0.75, progress));
  const outVecP = ease.outCubic(localProgress(0.75, 0.88, progress));
  const outArrP = ease.outCubic(localProgress(0.88, 1.00, progress));

  // ── Panel split: left gets 53%, right gets the rest ──
  const divX   = width * 0.53;
  const gapW   = 8;
  const rightX = divX + gapW;

  // ── Left panel: scale natural content to fit within [0, divX] ──
  const leftAvailW = divX - 30;       // 15px padding each side
  const leftAvailH = height - 40;     // 20px padding each side
  const sf = Math.min(leftAvailW / NW, leftAvailH / NH, 1.0);
  const lTX = 15 + (leftAvailW - NW * sf) / 2;
  const lTY = (height - NH * sf) / 2;

  // ── Right panel ──
  const rPadL = Math.max(18, (width - rightX) * 0.07);
  const rPadR = 10;
  const rPadT = 14;
  const rPadB = 22;
  const plotW = width - rightX - rPadL - rPadR;
  const plotH = height - rPadT - rPadB;

  const fszSm = Math.max(8, width * 0.013);

  // D3 scales: x[-0.5,5.5], y[-0.5,7]
  const xScale = d3.scaleLinear([-0.5, 5.5], [0, plotW]);
  const yScale = d3.scaleLinear([-0.5, 7],   [plotH, 0]);
  const ox  = xScale(0);  const oy  = yScale(0);
  const inPx  = xScale(1); const inPy  = yScale(2);
  const outPx = xScale(4); const outPy = yScale(6);

  const xTicks = [0, 1, 2, 3, 4, 5];
  const yTicks = [0, 1, 2, 3, 4, 5, 6];

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Divider */}
      <line x1={divX + gapW / 2} y1={8} x2={divX + gapW / 2} y2={height - 8}
        stroke={colors.border} strokeWidth={1} opacity={0.35} />

      {/* ── Left panel: all content inside one scaled group ── */}
      <g transform={`translate(${lTX},${lTY}) scale(${sf})`}>

        {/* Phase 0: equation fades in */}
        <g opacity={initP}>
          {/* Matrix row 1 entries */}
          <HaloText x={LCX - ESP_X} y={R1Y} fill={colors.text} bg={colors.bgSubtle}
            fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle">2</HaloText>
          <HaloText x={LCX + ESP_X} y={R1Y} fill={colors.text} bg={colors.bgSubtle}
            fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle">1</HaloText>
          {/* Matrix row 2 entries */}
          <HaloText x={LCX - ESP_X} y={R2Y} fill={colors.text} bg={colors.bgSubtle}
            fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle">0</HaloText>
          <HaloText x={LCX + ESP_X} y={R2Y} fill={colors.text} bg={colors.bgSubtle}
            fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle">3</HaloText>
          {/* Matrix brackets */}
          <Bracket x={LCX - BRK_OFF} yTop={BRK_TOP} yBot={BRK_BOT} facing="left"  color={colors.textMuted} />
          <Bracket x={LCX + BRK_OFF} yTop={BRK_TOP} yBot={BRK_BOT} facing="right" color={colors.textMuted} />

          {/* × symbol — two crossing lines */}
          <line x1={MUL_X - MUL_SZ} y1={LCY - MUL_SZ} x2={MUL_X + MUL_SZ} y2={LCY + MUL_SZ}
            stroke={colors.textSubtle} strokeWidth={1.5} strokeLinecap="round" />
          <line x1={MUL_X + MUL_SZ} y1={LCY - MUL_SZ} x2={MUL_X - MUL_SZ} y2={LCY + MUL_SZ}
            stroke={colors.textSubtle} strokeWidth={1.5} strokeLinecap="round" />

          {/* Input vector entries */}
          <HaloText x={VEC_X} y={R1Y} fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle">1</HaloText>
          <HaloText x={VEC_X} y={R2Y} fill={colors.textMuted} bg={colors.bgSubtle}
            fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle">2</HaloText>
          {/* Input vector brackets */}
          <Bracket x={VEC_X - VEC_BRK} yTop={BRK_TOP} yBot={BRK_BOT} facing="left"  color={colors.textMuted} />
          <Bracket x={VEC_X + VEC_BRK} yTop={BRK_TOP} yBot={BRK_BOT} facing="right" color={colors.textMuted} />

          {/* = symbol */}
          <HaloText x={EQ_X} y={LCY} fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle">=</HaloText>
        </g>

        {/* Phase 1: row 1 highlight + computation */}
        {row1P > 0 && (
          <>
            <rect x={LCX - ESP_X - 9} y={R1Y - HL_H / 2}
              width={HL_W} height={HL_H} rx={3}
              fill="none" stroke={colors.accent} strokeWidth={1.5}
              opacity={Math.min(1, row1P * 3.5)} />
            <HaloText x={LCX} y={R1Y + ESP_Y * 0.88} fill={colors.accent} bg={colors.bgSubtle}
              fontSize={FSZ_MD} textAnchor="middle" opacity={row1P}>
              2·1 + 1·2 = 4
            </HaloText>
          </>
        )}

        {/* Phase 2: row 2 highlight + computation */}
        {row2P > 0 && (
          <>
            <rect x={LCX - ESP_X - 9} y={R2Y - HL_H / 2}
              width={HL_W} height={HL_H} rx={3}
              fill="none" stroke={colors.accent} strokeWidth={1.5}
              opacity={Math.min(1, row2P * 3.5)} />
            <HaloText x={LCX} y={R2Y + ESP_Y * 0.88} fill={colors.accent} bg={colors.bgSubtle}
              fontSize={FSZ_MD} textAnchor="middle" opacity={row2P}>
              0·1 + 3·2 = 6
            </HaloText>
          </>
        )}

        {/* Phase 3: result vector */}
        {outVecP > 0 && (
          <>
            <HaloText x={OUT_X} y={R1Y} fill={RESULT_BLUE} bg={colors.bgSubtle}
              fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle" opacity={outVecP}>4</HaloText>
            <HaloText x={OUT_X} y={R2Y} fill={RESULT_BLUE} bg={colors.bgSubtle}
              fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle" opacity={outVecP}>6</HaloText>
            <Bracket x={OUT_X - VEC_BRK} yTop={BRK_TOP} yBot={BRK_BOT} facing="left"
              color={RESULT_BLUE} opacity={outVecP} />
            <Bracket x={OUT_X + VEC_BRK} yTop={BRK_TOP} yBot={BRK_BOT} facing="right"
              color={RESULT_BLUE} opacity={outVecP} />
          </>
        )}
      </g>

      {/* ── Right panel: coordinate plane only ── */}
      <g transform={`translate(${rightX + rPadL},${rPadT})`}>
        {/* Axes */}
        <line x1={0} y1={oy} x2={plotW} y2={oy} stroke={colors.border} strokeWidth={1.5} />
        <line x1={ox} y1={0} x2={ox}   y2={plotH} stroke={colors.border} strokeWidth={1.5} />
        {/* X ticks */}
        {xTicks.map((tick) => (
          <g key={`x${tick}`}>
            <line x1={xScale(tick)} y1={oy - 3} x2={xScale(tick)} y2={oy + 3}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={xScale(tick)} y={oy + 13} fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fszSm} textAnchor="middle">{tick}</HaloText>
          </g>
        ))}
        {/* Y ticks */}
        {yTicks.map((tick) => (
          <g key={`y${tick}`}>
            <line x1={ox - 3} y1={yScale(tick)} x2={ox + 3} y2={yScale(tick)}
              stroke={colors.textSubtle} strokeWidth={1} />
            <HaloText x={ox - 7} y={yScale(tick)} fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={fszSm} textAnchor="end" dominantBaseline="middle">{tick}</HaloText>
          </g>
        ))}
        <circle cx={ox} cy={oy} r={3} fill={colors.textSubtle} />

        {/* Input arrow: origin → (1, 2) — dashed, textMuted */}
        {initP > 0 && (
          <>
            <line x1={ox} y1={oy}
              x2={ox + (inPx - ox) * initP} y2={oy + (inPy - oy) * initP}
              stroke={colors.textMuted} strokeWidth={2.5}
              strokeDasharray="5 3" strokeLinecap="round" opacity={initP} />
            {initP >= 0.88 && (
              <>
                <polygon points={arrowHead(ox, oy, inPx, inPy, 9)}
                  fill={colors.textMuted} opacity={initP} />
                <HaloText x={inPx + 7} y={inPy - 6} fill={colors.textMuted} bg={colors.bgSubtle}
                  fontSize={fszSm} textAnchor="start" opacity={initP}>(1, 2)</HaloText>
              </>
            )}
          </>
        )}

        {/* Output arrow: (1, 2) → (4, 6) — solid, RESULT_BLUE */}
        {outArrP > 0 && (
          <>
            <line x1={inPx} y1={inPy}
              x2={inPx + (outPx - inPx) * outArrP} y2={inPy + (outPy - inPy) * outArrP}
              stroke={RESULT_BLUE} strokeWidth={3} strokeLinecap="round" opacity={outArrP} />
            {outArrP >= 0.85 && (
              <>
                <polygon points={arrowHead(inPx, inPy, outPx, outPy, 10)}
                  fill={RESULT_BLUE} opacity={outArrP} />
                <HaloText x={outPx + 7} y={outPy - 6} fill={RESULT_BLUE} bg={colors.bgSubtle}
                  fontSize={fszSm} textAnchor="start" opacity={outArrP}>
                  (4, 6)
                </HaloText>
                <HaloText x={outPx + 7} y={outPy + 9} fill={RESULT_BLUE} bg={colors.bgSubtle}
                  fontSize={fszSm} textAnchor="start" opacity={outArrP}>
                  transformed
                </HaloText>
              </>
            )}
          </>
        )}
      </g>
    </svg>
  );
}
