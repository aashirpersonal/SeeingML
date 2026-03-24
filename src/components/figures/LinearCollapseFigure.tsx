// Network diagram: two linear layers collapse to one.
// Top row:    x —W₁→ h —W₂→ y  (two-layer linear network)
// "≡"
// Bottom row: x ——W₂W₁——→ y  (single collapsed layer)

import { useEffect } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const BLUE = '#4a9eff';

// Natural design space
const NW = 550;
const NH = 140;

// Node positions in natural coords
const ROW1_Y = 38;
const ROW2_Y = 104;
const NODE_R = 13;

// Node centers
const N_X1 = 60;   // x (top)
const N_H  = 275;  // h (top middle)
const N_Y1 = 490;  // y (top)
const N_X2 = 60;   // x (bottom)
const N_Y2 = 490;  // y (bottom)

const MID_Y = (ROW1_Y + ROW2_Y) / 2; // 71

function arrowHead(x2: number, y2: number, sz: number): string {
  return `${x2},${y2} ${x2 - sz},${y2 - sz * 0.45} ${x2 - sz},${y2 + sz * 0.45}`;
}

export default function LinearCollapseFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const topP   = ease.outCubic(localProgress(0.00, 0.38, progress));
  const eqP    = ease.outCubic(localProgress(0.35, 0.58, progress));
  const botP   = ease.outCubic(localProgress(0.55, 0.88, progress));
  const highlP = ease.outCubic(localProgress(0.85, 1.00, progress));

  const sf = Math.min(width / NW, height / NH, 1.0);
  const tX = (width - NW * sf) / 2;
  const tY = (height - NH * sf) / 2;

  // Natural-space font sizes (scaled by sf transform)
  const FSZ_SM = 11;
  const FSZ_MD = 13;
  const FSZ_LG = 22;

  // Arrow endpoints (natural, using NODE_R gap)
  const g = NODE_R + 3;
  const arr1 = { x1: N_X1 + g, x2: N_H  - g, y: ROW1_Y };
  const arr2 = { x1: N_H  + g, x2: N_Y1 - g, y: ROW1_Y };
  const arrB = { x1: N_X2 + g, x2: N_Y2 - g, y: ROW2_Y };

  const topColor  = colors.textMuted;
  const botColor  = highlP > 0 ? BLUE : colors.textMuted;

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      <g transform={`translate(${tX},${tY}) scale(${sf})`}>

        {/* ── Top row: two-layer network ── */}
        <g opacity={topP}>
          {/* Arrows */}
          <line x1={arr1.x1} y1={arr1.y} x2={arr1.x2} y2={arr1.y}
            stroke={topColor} strokeWidth={1.5} />
          <polygon points={arrowHead(arr1.x2, arr1.y, 7)} fill={topColor} />
          <HaloText x={(arr1.x1 + arr1.x2) / 2} y={arr1.y - 14}
            fill={topColor} bg={colors.bgSubtle} fontSize={FSZ_MD} textAnchor="middle">
            W₁
          </HaloText>

          <line x1={arr2.x1} y1={arr2.y} x2={arr2.x2} y2={arr2.y}
            stroke={topColor} strokeWidth={1.5} />
          <polygon points={arrowHead(arr2.x2, arr2.y, 7)} fill={topColor} />
          <HaloText x={(arr2.x1 + arr2.x2) / 2} y={arr2.y - 14}
            fill={topColor} bg={colors.bgSubtle} fontSize={FSZ_MD} textAnchor="middle">
            W₂
          </HaloText>

          {/* Nodes */}
          {([
            { cx: N_X1, label: 'x' },
            { cx: N_H,  label: 'h' },
            { cx: N_Y1, label: 'y' },
          ] as { cx: number; label: string }[]).map(({ cx, label }) => (
            <g key={`top-${label}-${cx}`}>
              <circle cx={cx} cy={ROW1_Y} r={NODE_R}
                fill={colors.bgSubtle} stroke={colors.border} strokeWidth={1.5} />
              <HaloText x={cx} y={ROW1_Y} fill={colors.text} bg={colors.bgSubtle}
                fontSize={FSZ_SM} textAnchor="middle" dominantBaseline="middle">
                {label}
              </HaloText>
            </g>
          ))}
        </g>

        {/* ── Divider + equivalence symbol ── */}
        {eqP > 0 && (
          <>
            <line x1={20} y1={MID_Y} x2={NW - 20} y2={MID_Y}
              stroke={colors.border} strokeWidth={0.8} strokeDasharray="3 3"
              opacity={eqP * 0.4} />
            <HaloText x={NW / 2} y={MID_Y} fill={colors.textSubtle} bg={colors.bgSubtle}
              fontSize={FSZ_LG} textAnchor="middle" dominantBaseline="middle"
              opacity={eqP}>
              ≡
            </HaloText>
          </>
        )}

        {/* ── Bottom row: single collapsed layer ── */}
        {botP > 0 && (
          <g opacity={botP}>
            {/* Arrow */}
            <line x1={arrB.x1} y1={arrB.y} x2={arrB.x2} y2={arrB.y}
              stroke={botColor} strokeWidth={2} />
            <polygon points={arrowHead(arrB.x2, arrB.y, 8)} fill={botColor} />
            <HaloText x={(arrB.x1 + arrB.x2) / 2} y={arrB.y - 14}
              fill={botColor} bg={colors.bgSubtle} fontSize={FSZ_MD} textAnchor="middle">
              W₂W₁
            </HaloText>

            {/* Nodes */}
            {([
              { cx: N_X2, label: 'x' },
              { cx: N_Y2, label: 'y' },
            ] as { cx: number; label: string }[]).map(({ cx, label }) => (
              <g key={`bot-${label}-${cx}`}>
                <circle cx={cx} cy={ROW2_Y} r={NODE_R}
                  fill={colors.bgSubtle} stroke={colors.border} strokeWidth={1.5} />
                <HaloText x={cx} y={ROW2_Y} fill={colors.text} bg={colors.bgSubtle}
                  fontSize={FSZ_SM} textAnchor="middle" dominantBaseline="middle">
                  {label}
                </HaloText>
              </g>
            ))}

            {/* "one matrix" callout */}
            {highlP > 0 && (
              <HaloText x={(arrB.x1 + arrB.x2) / 2} y={arrB.y + 18}
                fill={BLUE} bg={colors.bgSubtle} fontSize={FSZ_SM}
                textAnchor="middle" opacity={highlP}>
                one matrix — same expressive power
              </HaloText>
            )}
          </g>
        )}

      </g>
    </svg>
  );
}
