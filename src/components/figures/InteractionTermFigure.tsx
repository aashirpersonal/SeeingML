import { useEffect, useMemo, useState } from 'react';
import { scaleLinear } from 'd3';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, RoundedRect, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

// Seeded mulberry32 PRNG
function mulberry32(seed: number) {
  let s = seed;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Dot {
  sqft: number;   // 500–3000
  rooms: number;  // 2–8 integer
  price: number;  // 0–1 normalised, driven by space/room
}

function generateDots(n: number, seed = 53): Dot[] {
  const rand = mulberry32(seed);
  // space/room range: 500/8=62 to 3000/2=1500 sq ft/room
  const SPR_MIN = 62, SPR_RANGE = 1438;

  return Array.from({ length: n }, () => {
    const sqft  = 500 + rand() * 2500;
    const rooms = Math.max(2, Math.min(8, Math.round(2 + rand() * 6)));
    const spr   = sqft / rooms;
    const normSPR = (spr - SPR_MIN) / SPR_RANGE; // 0→1
    const noise = (rand() - 0.5) * 0.28;
    const price = Math.max(0, Math.min(1, normSPR * 0.85 + noise + 0.075));
    return { sqft: Math.round(sqft), rooms, price };
  });
}

// Compute iso-line endpoints for rooms = sqft / k, clipped to domain
function isoLine(
  k: number,
  sqftMin: number,
  sqftMax: number,
  roomMin: number,
  roomMax: number,
): { x1: number; y1: number; x2: number; y2: number } | null {
  // sqft at room boundaries
  const sqftAtRoomMin = roomMin * k;
  const sqftAtRoomMax = roomMax * k;
  // rooms at sqft boundaries
  const roomAtSqftMin = sqftMin / k;
  const roomAtSqftMax = sqftMax / k;

  const x0 = Math.max(sqftMin, sqftAtRoomMin);
  const x1 = Math.min(sqftMax, sqftAtRoomMax);

  if (x0 >= x1) return null;

  const y0 = Math.max(roomMin, Math.min(roomMax, x0 / k));
  const y1 = Math.max(roomMin, Math.min(roomMax, x1 / k));

  // Verify both endpoints are in domain
  if (x0 < sqftMin || x0 > sqftMax) return null;
  if (x1 < sqftMin || x1 > sqftMax) return null;

  return { x1: x0, y1: y0, x2: x1, y2: y1 };
}

const ISO_VALUES = [200, 300, 400] as const;
const ISO_LABELS = ['200 sq ft/room', '300 sq ft/room', '400 sq ft/room'] as const;

const useStore = createFigureStore();

export default function InteractionTermFigure({
  width,
  height,
  colors,
  animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  useEffect(() => {
    if (animate) {
      reset();
      start();
    }
  }, [animate, reset, start]);

  const dots = useMemo(() => generateDots(80), []);

  // Layout
  const padT = Math.max(28, height * 0.09);
  const padB = Math.max(32, height * 0.10);
  const padL = Math.max(40, width  * 0.10);
  const padR = Math.max(16, width  * 0.05);
  const chartW = width  - padL - padR;
  const chartH = height - padT - padB;

  const SQFT_MIN = 500, SQFT_MAX = 3000;
  const ROOM_MIN = 1.5, ROOM_MAX = 8.5; // small padding on axis domain

  const xScale = useMemo(
    () => scaleLinear().domain([SQFT_MIN, SQFT_MAX]).range([padL, padL + chartW]),
    [padL, chartW],
  );
  const yScale = useMemo(
    () => scaleLinear().domain([ROOM_MIN, ROOM_MAX]).range([padT + chartH, padT]),
    [padT, chartH],
  );

  // Animation phases
  const axisP   = ease.outCubic(localProgress(0,    0.25, progress));
  const dotP    = ease.outCubic(localProgress(0.15, 0.5,  progress));
  const isoP    = ease.outCubic(localProgress(0.5,  0.80, progress));
  const isoLblP = ease.outCubic(localProgress(0.80, 1.0,  progress));

  // Iso-line draw animation via strokeDashoffset
  const MAX_DASH = 2000;

  // Axis ticks
  const xTicks = [500, 1000, 1500, 2000, 2500, 3000];
  const yTicks = [2, 3, 4, 5, 6, 7, 8];

  const tickFsz  = Math.max(8,  width * 0.017);
  const labelFsz = Math.max(9,  width * 0.020);
  const dotR     = Math.max(3,  width * 0.008);

  // Hover handler — find nearest dot within 20px screen space
  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;

    let nearest = -1;
    let nearestDist = Infinity;
    dots.forEach((dot, i) => {
      const dx = xScale(dot.sqft) - mx;
      const dy = yScale(dot.rooms) - my;
      const dist = Math.hypot(dx, dy);
      if (dist < nearestDist) {
        nearestDist = dist;
        nearest = i;
      }
    });
    setHoveredIdx(nearestDist <= 20 ? nearest : null);
  };

  const handleMouseLeave = () => setHoveredIdx(null);

  // Tooltip for hovered dot
  const hoveredDot = hoveredIdx !== null ? dots[hoveredIdx] : null;
  const tooltipW = Math.max(140, width * 0.26);
  const tooltipH = 22;

  return (
    <svg
      width={width}
      height={height}
      style={{ display: 'block' }}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
    >
      {/* Background */}
      <rect width={width} height={height} fill={colors.bgSubtle} />

      {/* Chart axes */}
      <line
        x1={padL} y1={padT}
        x2={padL} y2={padT + chartH}
        stroke={colors.border} strokeWidth={1} opacity={axisP}
      />
      <line
        x1={padL} y1={padT + chartH}
        x2={padL + chartW} y2={padT + chartH}
        stroke={colors.border} strokeWidth={1} opacity={axisP}
      />

      {/* X-axis ticks and labels */}
      {xTicks.map((v) => (
        <g key={v} opacity={axisP}>
          <line
            x1={xScale(v)} y1={padT + chartH}
            x2={xScale(v)} y2={padT + chartH + 4}
            stroke={colors.border} strokeWidth={1}
          />
          <HaloText
            x={xScale(v)} y={padT + chartH + 14}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={tickFsz} textAnchor="middle"
          >
            {v}
          </HaloText>
        </g>
      ))}

      {/* Y-axis ticks and labels */}
      {yTicks.map((v) => (
        <g key={v} opacity={axisP}>
          <line
            x1={padL - 4} y1={yScale(v)}
            x2={padL} y2={yScale(v)}
            stroke={colors.border} strokeWidth={1}
          />
          <HaloText
            x={padL - 8} y={yScale(v)}
            fill={colors.textSubtle} bg={colors.bgSubtle}
            fontSize={tickFsz} textAnchor="end"
            dominantBaseline="middle"
          >
            {v}
          </HaloText>
        </g>
      ))}

      {/* Axis unit labels */}
      <HaloText
        x={padL + chartW / 2} y={height - padB * 0.2}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={labelFsz} textAnchor="middle"
        opacity={axisP}
      >
        Square footage →
      </HaloText>
      <HaloText
        x={padL * 0.35} y={padT + chartH / 2}
        fill={colors.textMuted} bg={colors.bgSubtle}
        fontSize={labelFsz} textAnchor="middle"
        opacity={axisP}
      >
        Rooms
      </HaloText>

      {/* Scatter dots */}
      {dots.map((dot, i) => (
        <circle
          key={i}
          cx={xScale(dot.sqft)}
          cy={yScale(dot.rooms)}
          r={dotR * (i === hoveredIdx ? 1.6 : 1)}
          fill={colors.accent}
          opacity={dotP * (0.15 + dot.price * 0.75)}
        />
      ))}

      {/* Iso-lines — space/room = k */}
      {ISO_VALUES.map((k, idx) => {
        const seg = isoLine(k, SQFT_MIN, SQFT_MAX, 2, 8);
        if (!seg) return null;
        const dashOffset = MAX_DASH * (1 - isoP);
        return (
          <line
            key={k}
            x1={xScale(seg.x1)} y1={yScale(seg.y1)}
            x2={xScale(seg.x2)} y2={yScale(seg.y2)}
            stroke={colors.textMuted}
            strokeWidth={1.5}
            strokeDasharray={`${MAX_DASH}`}
            strokeDashoffset={dashOffset}
            opacity={0.65}
          />
        );
      })}

      {/* Iso-line labels — right edge, 10px above */}
      {ISO_VALUES.map((k, idx) => {
        const seg = isoLine(k, SQFT_MIN, SQFT_MAX, 2, 8);
        if (!seg) return null;
        return (
          <HaloText
            key={k}
            x={xScale(seg.x2) - 4}
            y={yScale(seg.y2) - 10}
            fill={colors.textMuted}
            bg={colors.bgSubtle}
            fontSize={labelFsz}
            textAnchor="end"
            opacity={isoLblP}
          >
            {ISO_LABELS[idx]}
          </HaloText>
        );
      })}

      {/* Hover tooltip */}
      {hoveredDot && (() => {
        const tx = xScale(hoveredDot.sqft);
        const ty = yScale(hoveredDot.rooms) - 32;
        const clampedTx = Math.min(Math.max(tx, tooltipW / 2 + 4), width - tooltipW / 2 - 4);
        const clampedTy = Math.max(ty, padT + 4);
        const label = `${hoveredDot.sqft} sqft · ${hoveredDot.rooms} rooms · ${Math.round(hoveredDot.sqft / hoveredDot.rooms)} sq ft/room`;
        return (
          <g>
            <RoundedRect
              x={clampedTx - tooltipW / 2}
              y={clampedTy - tooltipH / 2}
              width={tooltipW}
              height={tooltipH}
              fill={colors.bgElevated}
              stroke={colors.border}
              strokeWidth={1}
              rx={4}
              ry={4}
            />
            <text
              x={clampedTx}
              y={clampedTy}
              fontSize={Math.max(9, width * 0.018)}
              textAnchor="middle"
              dominantBaseline="middle"
              fill={colors.text}
            >
              {label}
            </text>
          </g>
        );
      })()}
    </svg>
  );
}
