import { useEffect, useRef } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, RoundedRect, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

// Arrowhead polygon points — tip at (x2, y2)
function arrowPoints(
  x1: number, y1: number,
  x2: number, y2: number,
  size: number,
): string {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const spread = 0.42;
  const p1x = x2 - size * Math.cos(angle - spread);
  const p1y = y2 - size * Math.sin(angle - spread);
  const p2x = x2 - size * Math.cos(angle + spread);
  const p2y = y2 - size * Math.sin(angle + spread);
  return [
    `${x2.toFixed(2)},${y2.toFixed(2)}`,
    `${p1x.toFixed(2)},${p1y.toFixed(2)}`,
    `${p2x.toFixed(2)},${p2y.toFixed(2)}`,
  ].join(' ');
}

// Vector tip in SVG coords for angle (math convention, CCW from +x)
function tip(ox: number, oy: number, len: number, theta: number) {
  return {
    x: ox + len * Math.cos(theta),
    y: oy - len * Math.sin(theta),
  };
}

// SVG arc path between two math-convention angles
function arcPath(
  ox: number, oy: number,
  r: number,
  theta1: number, theta2: number,
): string {
  const x1 = ox + r * Math.cos(theta1);
  const y1 = oy - r * Math.sin(theta1);
  const x2 = ox + r * Math.cos(theta2);
  const y2 = oy - r * Math.sin(theta2);
  const large = Math.abs(theta2 - theta1) > Math.PI ? 1 : 0;
  // CCW in SVG (sweep=0) traces the short arc for increasing theta
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${large} 0 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

interface VecParams {
  oLx: number; oLy: number;
  oRx: number; oRy: number;
  L1len: number; L1theta: number;
  L2len: number; L2theta: number;
  R1len: number; R1theta: number;
  R2len: number; R2theta: number;
  arrowSize: number;
}

const useStore = createFigureStore();

export default function CosineSimilarityFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const progress     = useStore((s) => s.progress);
  const start        = useStore((s) => s.start);
  const reset        = useStore((s) => s.reset);
  const hasCompleted = useStore((s) => s.hasCompleted);

  // DOM refs for idle pulse — bypasses React re-render cycle
  const lineL1Ref  = useRef<SVGLineElement>(null);
  const lineL2Ref  = useRef<SVGLineElement>(null);
  const lineR1Ref  = useRef<SVGLineElement>(null);
  const lineR2Ref  = useRef<SVGLineElement>(null);
  const polyL1Ref  = useRef<SVGPolygonElement>(null);
  const polyL2Ref  = useRef<SVGPolygonElement>(null);
  const polyR1Ref  = useRef<SVGPolygonElement>(null);
  const polyR2Ref  = useRef<SVGPolygonElement>(null);
  const pulseRafRef  = useRef<number | null>(null);
  const paramsRef    = useRef<VecParams | null>(null);

  useEffect(() => {
    if (animate) {
      reset();
      start();
    }
  }, [animate, reset, start]);

  // Idle pulse — starts after main animation completes
  useEffect(() => {
    if (!hasCompleted) return;

    const pulse = () => {
      const params = paramsRef.current;
      if (!params) return;

      const t = Date.now() * 0.002;

      const updateVec = (
        lineRef: React.RefObject<SVGLineElement | null>,
        polyRef: React.RefObject<SVGPolygonElement | null>,
        ox: number, oy: number,
        baseLen: number, theta: number,
        phaseOffset: number,
      ) => {
        const scale = 1 + Math.sin(t + phaseOffset) * 0.05;
        const len = baseLen * scale;
        const { x, y } = tip(ox, oy, len, theta);
        lineRef.current?.setAttribute('x2', String(x));
        lineRef.current?.setAttribute('y2', String(y));
        polyRef.current?.setAttribute(
          'points',
          arrowPoints(ox, oy, x, y, params.arrowSize),
        );
      };

      updateVec(lineL1Ref, polyL1Ref, params.oLx, params.oLy, params.L1len, params.L1theta, 0.0);
      updateVec(lineL2Ref, polyL2Ref, params.oLx, params.oLy, params.L2len, params.L2theta, 1.2);
      updateVec(lineR1Ref, polyR1Ref, params.oRx, params.oRy, params.R1len, params.R1theta, 0.6);
      updateVec(lineR2Ref, polyR2Ref, params.oRx, params.oRy, params.R2len, params.R2theta, 1.8);

      pulseRafRef.current = requestAnimationFrame(pulse);
    };

    pulseRafRef.current = requestAnimationFrame(pulse);
    return () => {
      if (pulseRafRef.current !== null) cancelAnimationFrame(pulseRafRef.current);
    };
  }, [hasCompleted]);

  // Layout
  const panelW   = width / 2;
  const oLx      = width * 0.22;
  const oLy      = height * 0.68;
  const oRx      = width * 0.72;
  const oRy      = height * 0.68;
  const arrowSize = Math.max(6, width * 0.013);

  // Left panel: nearly same direction (10° apart → cos ≈ 1.0)
  const L1theta   = (40 * Math.PI) / 180;
  const L2theta   = (50 * Math.PI) / 180;
  const L1len     = height * 0.42;
  const L2len     = height * 0.24;

  // Right panel: different directions (45° apart → cos ≈ 0.71)
  const R1theta   = (25 * Math.PI) / 180;
  const R2theta   = (70 * Math.PI) / 180;
  const R1len     = height * 0.38;
  const R2len     = height * 0.38;

  // Update params ref every render so pulse RAF reads fresh geometry
  paramsRef.current = {
    oLx, oLy, oRx, oRy,
    L1len, L1theta, L2len, L2theta,
    R1len, R1theta, R2len, R2theta,
    arrowSize,
  };

  // Animated vector tips (at progress = 1 → full length)
  const vecP    = ease.outCubic(localProgress(0,    0.40, progress));
  const arcP    = ease.outCubic(localProgress(0.40, 0.65, progress));
  const lblP    = ease.outCubic(localProgress(0.65, 0.82, progress));
  const euclP   = ease.outCubic(localProgress(0.82, 1.00, progress));

  // Vector tips (full length × animation progress)
  const tL1 = tip(oLx, oLy, L1len * vecP, L1theta);
  const tL2 = tip(oLx, oLy, L2len * vecP, L2theta);
  const tR1 = tip(oRx, oRy, R1len * vecP, R1theta);
  const tR2 = tip(oRx, oRy, R2len * vecP, R2theta);

  // Arc radius and lengths
  const arcR    = Math.min(height * 0.16, 56);
  const arcLenL = arcR * Math.abs(L2theta - L1theta);
  const arcLenR = arcR * Math.abs(R2theta - R1theta);

  const titleFsz = Math.max(11, width * 0.024);
  const labelFsz = Math.max(10, width * 0.020);
  const pillFsz  = Math.max(12, width * 0.026);

  // Euclidean distance endpoints (for comparison indicator)
  const euclL = { x: (tL1.x + tL2.x) / 2, y: (tL1.y + tL2.y) / 2 };
  const euclR = { x: (tR1.x + tR2.x) / 2, y: (tR1.y + tR2.y) / 2 };

  // Pill badge dimensions
  const pillW = Math.max(80, width * 0.16);
  const pillH = Math.max(22, height * 0.07);

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Panel divider */}
      <line
        x1={panelW} y1={height * 0.06}
        x2={panelW} y2={height * 0.94}
        stroke={colors.border} strokeWidth={1} strokeDasharray="4 3"
      />

      {/* Panel titles */}
      <HaloText
        x={panelW * 0.5} y={height * 0.08}
        fill={colors.textSubtle} bg={colors.bgSubtle}
        fontSize={titleFsz} textAnchor="middle"
      >
        Same direction
      </HaloText>
      <HaloText
        x={panelW + panelW * 0.5} y={height * 0.08}
        fill={colors.textSubtle} bg={colors.bgSubtle}
        fontSize={titleFsz} textAnchor="middle"
      >
        Different directions
      </HaloText>

      {/* Left panel — origin marker */}
      <circle cx={oLx} cy={oLy} r={3} fill={colors.border} />

      {/* Left vector 1 */}
      {vecP > 0 && (
        <>
          <line
            ref={lineL1Ref}
            x1={oLx} y1={oLy}
            x2={tL1.x} y2={tL1.y}
            stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round"
          />
          <polygon
            ref={polyL1Ref}
            points={arrowPoints(oLx, oLy, tL1.x, tL1.y, arrowSize)}
            fill={colors.accent}
          />
        </>
      )}

      {/* Left vector 2 (same direction, shorter) */}
      {vecP > 0 && (
        <>
          <line
            ref={lineL2Ref}
            x1={oLx} y1={oLy}
            x2={tL2.x} y2={tL2.y}
            stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round"
            opacity={0.55}
          />
          <polygon
            ref={polyL2Ref}
            points={arrowPoints(oLx, oLy, tL2.x, tL2.y, arrowSize)}
            fill={colors.accent}
            opacity={0.55}
          />
        </>
      )}

      {/* Left arc (tiny — vectors nearly coincident) */}
      {arcP > 0 && (
        <path
          d={arcPath(oLx, oLy, arcR, L1theta, L2theta)}
          fill="none"
          stroke={colors.accent}
          strokeWidth={1.5}
          strokeDasharray={`${arcLenL}`}
          strokeDashoffset={arcLenL * (1 - arcP)}
          opacity={0.7}
        />
      )}

      {/* Left angle label */}
      {arcP > 0.4 && (
        <HaloText
          x={oLx + (arcR + 10) * Math.cos((L1theta + L2theta) / 2)}
          y={oLy - (arcR + 10) * Math.sin((L1theta + L2theta) / 2)}
          fill={colors.accent} bg={colors.bgSubtle}
          fontSize={labelFsz} textAnchor="start"
          opacity={ease.outCubic(localProgress(0.4, 0.65, arcP))}
        >
          θ ≈ 0°
        </HaloText>
      )}

      {/* Right panel — origin marker */}
      <circle cx={oRx} cy={oRy} r={3} fill={colors.border} />

      {/* Right vector 1 */}
      {vecP > 0 && (
        <>
          <line
            ref={lineR1Ref}
            x1={oRx} y1={oRy}
            x2={tR1.x} y2={tR1.y}
            stroke={colors.accent} strokeWidth={2.5} strokeLinecap="round"
          />
          <polygon
            ref={polyR1Ref}
            points={arrowPoints(oRx, oRy, tR1.x, tR1.y, arrowSize)}
            fill={colors.accent}
          />
        </>
      )}

      {/* Right vector 2 (different direction) */}
      {vecP > 0 && (
        <>
          <line
            ref={lineR2Ref}
            x1={oRx} y1={oRy}
            x2={tR2.x} y2={tR2.y}
            stroke={colors.textMuted} strokeWidth={2.5} strokeLinecap="round"
          />
          <polygon
            ref={polyR2Ref}
            points={arrowPoints(oRx, oRy, tR2.x, tR2.y, arrowSize)}
            fill={colors.textMuted}
          />
        </>
      )}

      {/* Right arc */}
      {arcP > 0 && (
        <path
          d={arcPath(oRx, oRy, arcR, R1theta, R2theta)}
          fill="none"
          stroke={colors.textMuted}
          strokeWidth={1.5}
          strokeDasharray={`${arcLenR}`}
          strokeDashoffset={arcLenR * (1 - arcP)}
          opacity={0.7}
        />
      )}

      {/* Right angle label */}
      {arcP > 0.4 && (
        <HaloText
          x={oRx + (arcR + 10) * Math.cos((R1theta + R2theta) / 2)}
          y={oRy - (arcR + 10) * Math.sin((R1theta + R2theta) / 2)}
          fill={colors.textMuted} bg={colors.bgSubtle}
          fontSize={labelFsz} textAnchor="start"
          opacity={ease.outCubic(localProgress(0.4, 0.65, arcP))}
        >
          θ = 45°
        </HaloText>
      )}

      {/* Cosine similarity pills */}
      {lblP > 0 && (
        <>
          {/* Left pill — cos ≈ 1.0 */}
          <RoundedRect
            x={oLx - pillW / 2} y={oLy + height * 0.12}
            width={pillW} height={pillH}
            fill={colors.bgElevated}
            stroke={colors.border} strokeWidth={1}
            rx={pillH / 2} ry={pillH / 2}
            opacity={lblP}
          />
          <HaloText
            x={oLx} y={oLy + height * 0.12 + pillH / 2}
            fill={colors.accent} bg={colors.bgElevated}
            fontSize={pillFsz} textAnchor="middle" dominantBaseline="middle"
            opacity={lblP}
          >
            cos = 1.0
          </HaloText>

          {/* Right pill — cos ≈ 0.71 */}
          <RoundedRect
            x={oRx - pillW / 2} y={oRy + height * 0.12}
            width={pillW} height={pillH}
            fill={colors.bgElevated}
            stroke={colors.border} strokeWidth={1}
            rx={pillH / 2} ry={pillH / 2}
            opacity={lblP}
          />
          <HaloText
            x={oRx} y={oRy + height * 0.12 + pillH / 2}
            fill={colors.textMuted} bg={colors.bgElevated}
            fontSize={pillFsz} textAnchor="middle" dominantBaseline="middle"
            opacity={lblP}
          >
            cos = 0.71
          </HaloText>
        </>
      )}

      {/* Euclidean distance indicators (small dashed circles at midpoints) */}
      {euclP > 0 && (
        <>
          <circle
            cx={euclL.x} cy={euclL.y} r={Math.max(3, width * 0.007)}
            fill="none" stroke={colors.border} strokeWidth={1}
            strokeDasharray="3 2" opacity={euclP * 0.6}
          />
          <HaloText
            x={euclL.x + Math.max(8, width * 0.018)}
            y={euclL.y}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={labelFsz} textAnchor="start" dominantBaseline="middle"
            opacity={euclP}
          >
            length ignored
          </HaloText>

          <circle
            cx={euclR.x} cy={euclR.y} r={Math.max(3, width * 0.007)}
            fill="none" stroke={colors.border} strokeWidth={1}
            strokeDasharray="3 2" opacity={euclP * 0.6}
          />
          <HaloText
            x={euclR.x + Math.max(8, width * 0.018)}
            y={euclR.y}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={labelFsz} textAnchor="start" dominantBaseline="middle"
            opacity={euclP}
          >
            direction only
          </HaloText>
        </>
      )}
    </svg>
  );
}
