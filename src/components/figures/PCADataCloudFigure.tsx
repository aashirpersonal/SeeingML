// 80-point data cloud from covariance [[4,2],[2,2]].
// PC1 = (0.851, 0.526) with λ ≈ 5.24 — the direction of most variance.
// PC2 = (−0.526, 0.851) with λ ≈ 0.76 — perpendicular, least variance.
// Animation: points stagger in → ellipse → PC1 arrow → PC2 arrow.

import { useEffect } from 'react';
import { createFigureStore } from '@lib/figureStore';
import { HaloText, ease, localProgress } from './figureUtils';
import type { FigureComponentProps } from './types';

const useStore = createFigureStore();
const AMBER = '#f5a623';
const BLUE  = '#4a9eff';

// mulberry32 PRNG (seed 17)
function mulberry32(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s + 0x6D2B79F5) | 0;
    let z = Math.imul(s ^ (s >>> 15), s | 1);
    z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
    return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
  };
}

// Cholesky for Σ = [[4,2],[2,2]]: L = [[2,0],[1,1]], so x = 2z1, y = z1+z2
const POINTS: [number, number][] = (() => {
  const rand = mulberry32(17);
  const pts: [number, number][] = [];
  for (let i = 0; i < 80; i++) {
    const u1 = Math.max(rand(), 1e-10);
    const u2 = rand();
    const mag = Math.sqrt(-2 * Math.log(u1));
    const z1 = mag * Math.cos(2 * Math.PI * u2);
    const z2 = mag * Math.sin(2 * Math.PI * u2);
    pts.push([2 * z1, z1 + z2]);
  }
  return pts;
})();

// PCA constants from Σ = [[4,2],[2,2]]
const PC1 = [0.851, 0.526] as const;   // eigenvector λ ≈ 5.236
const PC2 = [-0.526, 0.851] as const;  // eigenvector λ ≈ 0.764
const L1  = 5.236;
const L2  = 0.764;
const DOMAIN = 7.0;

interface ArrowProps {
  x1: number; y1: number; x2: number; y2: number;
  color: string; opacity: number; width: number;
}
function Arrow({ x1, y1, x2, y2, color, opacity, width }: ArrowProps) {
  const dx = x2 - x1, dy = y2 - y1;
  const len = Math.sqrt(dx * dx + dy * dy);
  if (len < 5) return null;
  const nx = dx / len, ny = dy / len;
  const HS = 9;
  const pts = `${x2},${y2} ${x2 - nx * HS - ny * HS * 0.45},${y2 - ny * HS + nx * HS * 0.45} ${x2 - nx * HS + ny * HS * 0.45},${y2 - ny * HS - nx * HS * 0.45}`;
  return (
    <g opacity={opacity}>
      <line x1={x1} y1={y1} x2={x2 - nx * HS * 0.5} y2={y2 - ny * HS * 0.5}
        stroke={color} strokeWidth={width} />
      <polygon points={pts} fill={color} />
    </g>
  );
}

export default function PCADataCloudFigure({
  width, height, colors, animate,
}: FigureComponentProps) {
  const progress = useStore((s) => s.progress);
  const start    = useStore((s) => s.start);
  const reset    = useStore((s) => s.reset);

  useEffect(() => {
    if (animate) { reset(); start(); }
  }, [animate, reset, start]);

  const pPoints  = ease.outCubic(localProgress(0.00, 0.50, progress));
  const pEllipse = ease.outCubic(localProgress(0.45, 0.65, progress));
  const pPC1     = ease.outCubic(localProgress(0.62, 0.80, progress));
  const pPC2     = ease.outCubic(localProgress(0.78, 0.96, progress));

  const PAD = 20;
  const cW = width - 2 * PAD;
  const cH = height - 2 * PAD;
  const ppu = Math.min(cW, cH) / (2 * DOMAIN);
  const ox = PAD + cW / 2;
  const oy = PAD + cH / 2;

  const xS = (x: number) => ox + x * ppu;
  const yS = (y: number) => oy - y * ppu;

  // Ellipse parameters (2σ confidence ellipse)
  const rxEllipse = 2 * Math.sqrt(L1) * ppu;
  const ryEllipse = 2 * Math.sqrt(L2) * ppu;
  // Angle to rotate so major axis aligns with PC1 in screen coords
  const ellipseAngle = Math.atan2(-PC1[1], PC1[0]) * 180 / Math.PI;

  // PC arrow endpoints in screen coords (scale = 2.5 * sqrt(lambda))
  const scale = 2.5;
  const pc1EndX = xS(scale * Math.sqrt(L1) * PC1[0]);
  const pc1EndY = yS(scale * Math.sqrt(L1) * PC1[1]);
  const pc2EndX = xS(scale * Math.sqrt(L2) * PC2[0]);
  const pc2EndY = yS(scale * Math.sqrt(L2) * PC2[1]);

  const fsz = Math.max(8, width * 0.026);

  // How many points visible (stagger based on progress within pPoints phase)
  const nVisible = Math.round(pPoints * POINTS.length);

  return (
    <svg width={width} height={height} style={{ display: 'block' }}>
      <rect width={width} height={height} fill={colors.bgSubtle} />

      <g>
        {/* Grid lines */}
        {[-6,-4,-2,0,2,4,6].map((n) => (
          <g key={n}>
            <line x1={xS(n)} y1={PAD} x2={xS(n)} y2={PAD + cH}
              stroke={colors.border} strokeWidth={0.5} opacity={0.35} />
            <line x1={PAD} y1={yS(n)} x2={PAD + cW} y2={yS(n)}
              stroke={colors.border} strokeWidth={0.5} opacity={0.35} />
          </g>
        ))}

        {/* Axes */}
        <line x1={PAD} y1={oy} x2={PAD + cW} y2={oy}
          stroke={colors.border} strokeWidth={1.5} />
        <line x1={ox} y1={PAD} x2={ox} y2={PAD + cH}
          stroke={colors.border} strokeWidth={1.5} />

        {/* Data points (stagger in) */}
        {POINTS.slice(0, nVisible).map(([px, py], i) => (
          <circle key={i}
            cx={xS(px)} cy={yS(py)} r={2.8}
            fill={colors.accent ?? colors.text} opacity={0.45} />
        ))}

        {/* Confidence ellipse (2σ) */}
        {pEllipse > 0 && (
          <ellipse
            cx={ox} cy={oy}
            rx={rxEllipse} ry={ryEllipse}
            fill="none"
            stroke={colors.border}
            strokeWidth={1.5}
            strokeDasharray="6 3"
            opacity={pEllipse * 0.6}
            transform={`rotate(${ellipseAngle},${ox},${oy})`}
          />
        )}

        {/* PC1 arrow */}
        {pPC1 > 0 && (
          <>
            <Arrow
              x1={ox} y1={oy} x2={pc1EndX} y2={pc1EndY}
              color={BLUE} opacity={pPC1} width={2.5} />
            <HaloText
              x={pc1EndX + 6} y={pc1EndY - 8}
              fill={BLUE} bg={colors.bgSubtle}
              fontSize={fsz} textAnchor="start"
              opacity={pPC1}>
              PC1 (λ ≈ 5.2)
            </HaloText>
          </>
        )}

        {/* PC2 arrow */}
        {pPC2 > 0 && (
          <>
            <Arrow
              x1={ox} y1={oy} x2={pc2EndX} y2={pc2EndY}
              color={AMBER} opacity={pPC2} width={2.5} />
            <HaloText
              x={pc2EndX - 6} y={pc2EndY - 8}
              fill={AMBER} bg={colors.bgSubtle}
              fontSize={fsz} textAnchor="end"
              opacity={pPC2}>
              PC2 (λ ≈ 0.8)
            </HaloText>
          </>
        )}
      </g>
    </svg>
  );
}
