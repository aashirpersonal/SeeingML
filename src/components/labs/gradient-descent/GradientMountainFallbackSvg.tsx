import { useId, useMemo } from 'react';
import {
  DOMAIN_MAX,
  DOMAIN_MIN,
  OPTIMIZER_META,
  SURFACES,
  clampCoord,
  getSurfaceContours,
  type OptimizerId,
  type OptimizerTrajectory,
  type SurfaceId,
} from '@lib/utils/gradientMountainEngine';

interface GradientMountainFallbackSvgProps {
  surfaceId: SurfaceId;
  dropX: number;
  dropZ: number;
  enabledOptimizers: readonly OptimizerId[];
  trajectories: Record<OptimizerId, OptimizerTrajectory>;
  playStep: number;
  isLight: boolean;
  onDropPoint: (x: number, z: number) => void;
}

function domToSvg(coord: number): number {
  return Number((((clampCoord(coord) - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * 220).toFixed(2));
}

/**
 * Interactive 2D Topographic Contour SVG Fallback rendered automatically when
 * WebGL is unavailable or GPU context is lost. Click anywhere to drop racers.
 */
export function GradientMountainFallbackSvg({
  surfaceId,
  dropX,
  dropZ,
  enabledOptimizers,
  trajectories,
  playStep,
  isLight,
  onDropPoint,
}: GradientMountainFallbackSvgProps) {
  const clipId = useId();
  const surface = SURFACES[surfaceId];
  const contours = useMemo(() => getSurfaceContours(surfaceId), [surfaceId]);

  const handleMapClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const normX = (e.clientX - rect.left) / rect.width;
    const normZ = (e.clientY - rect.top) / rect.height;
    const domX = Number(clampCoord(DOMAIN_MIN + normX * (DOMAIN_MAX - DOMAIN_MIN)).toFixed(2));
    const domZ = Number(clampCoord(DOMAIN_MIN + normZ * (DOMAIN_MAX - DOMAIN_MIN)).toFixed(2));
    onDropPoint(domX, domZ);
  };

  return (
    <div className="flex h-full w-full flex-col items-center justify-center gap-2 bg-[var(--color-bg)] p-4">
      <div className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-1 text-[11px] font-medium text-[var(--color-text-muted)]">
        2D Topographic Map View (WebGL unavailable: click anywhere on the contours to drop racers)
      </div>

      <svg
        viewBox="0 0 220 220"
        className="aspect-square max-h-[420px] w-full max-w-[420px] cursor-crosshair rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
        aria-label={`Interactive 2D topographic contour map of ${surface.name}. Click to drop optimizers.`}
        onClick={handleMapClick}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x="0" y="0" width="220" height="220" rx="6" />
          </clipPath>
        </defs>

        <g clipPath={`url(#${clipId})`}>
          <rect x="0" y="0" width="220" height="220" fill="var(--color-bg-subtle)" />

          {/* Crisp precomputed elevation isolines */}
          {contours.levels.map((lvl, idx) => (
            <path
              key={idx}
              d={lvl.pathD}
              fill="none"
              stroke={lvl.major ? 'var(--color-domain-5)' : 'var(--color-border)'}
              strokeOpacity={lvl.major ? (isLight ? 0.65 : 0.72) : isLight ? 0.55 : 0.45}
              strokeWidth={lvl.major ? 1.2 : 0.7}
            />
          ))}

          {/* Surface landmarks */}
          {surface.markers.map((m) => {
            const cx = domToSvg(m.x);
            const cy = domToSvg(m.z);
            const color =
              m.kind === 'global-min'
                ? 'var(--color-domain-4)'
                : m.kind === 'decoy-min'
                  ? 'var(--color-domain-6)'
                  : 'var(--color-domain-3)';
            return (
              <g key={m.kind}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={m.kind === 'global-min' ? 6.5 : 5}
                  fill="none"
                  stroke={color}
                  strokeWidth="1.5"
                  strokeDasharray={m.kind === 'global-min' ? undefined : '2.5 2'}
                />
                <circle cx={cx} cy={cy} r={2.2} fill={color} />
              </g>
            );
          })}

          {/* Drop start marker */}
          <circle
            cx={domToSvg(dropX)}
            cy={domToSvg(dropZ)}
            r={4.5}
            fill="none"
            stroke="var(--color-accent-text)"
            strokeWidth="1.4"
          />

          {/* Live optimizer trajectories */}
          {enabledOptimizers.map((opt) => {
            const traj = trajectories[opt];
            if (!traj || traj.steps.length === 0) return null;
            const maxIdx = Math.max(0, Math.min(traj.steps.length - 1, Math.floor(playStep)));
            const color = isLight ? OPTIMIZER_META[opt].lightColor : OPTIMIZER_META[opt].darkColor;
            const pts = traj.steps
              .slice(0, maxIdx + 1)
              .map((st) => `${domToSvg(st.x)},${domToSvg(st.z)}`)
              .join(' ');
            const cur = traj.steps[maxIdx] ?? traj.steps[0];
            return (
              <g key={opt}>
                {maxIdx > 0 && (
                  <polyline
                    points={pts}
                    fill="none"
                    stroke={color}
                    strokeWidth="2.1"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    opacity={0.92}
                  />
                )}
                <circle
                  cx={domToSvg(cur.x)}
                  cy={domToSvg(cur.z)}
                  r={cur.exploded ? 5.2 : 4}
                  fill={color}
                  stroke="var(--color-bg)"
                  strokeWidth="1.3"
                />
              </g>
            );
          })}
        </g>
      </svg>
    </div>
  );
}
