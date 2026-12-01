import { useId, useMemo, useState } from 'react';

// 18 centred 2D points (standardised Floor Area x, Price y) tilted cleanly around ~37°
const CLOUD: readonly { x: number; y: number }[] = [
  { x: -2.1, y: -1.4 },
  { x: -1.8, y: -1.6 },
  { x: -1.5, y: -0.9 },
  { x: -1.2, y: -1.1 },
  { x: -0.9, y: -0.5 },
  { x: -0.7, y: -0.8 },
  { x: -0.4, y: -0.1 },
  { x: -0.2, y: -0.4 },
  { x: 0.0, y: 0.2 },
  { x: 0.2, y: -0.2 },
  { x: 0.4, y: 0.5 },
  { x: 0.7, y: 0.3 },
  { x: 0.9, y: 0.9 },
  { x: 1.2, y: 0.7 },
  { x: 1.4, y: 1.2 },
  { x: 1.7, y: 1.0 },
  { x: 1.9, y: 1.6 },
  { x: 2.1, y: 1.3 },
];

const W = 680;
const H = 265;
const CX = W / 2;
const CY = H / 2;
const SCALE = 78;

export function FindPC1DirectionLab() {
  const [angleDeg, setAngleDeg] = useState(0);
  const [showDrops, setShowDrops] = useState(true);
  const angId = useId();

  // Exact analytical PC1 angle of CLOUD from 2x2 covariance eigen-angle
  const optimal = useMemo(() => {
    let sxx = 0;
    let syy = 0;
    let sxy = 0;
    for (const p of CLOUD) {
      sxx += p.x * p.x;
      syy += p.y * p.y;
      sxy += p.x * p.y;
    }
    const n = CLOUD.length;
    sxx /= n;
    syy /= n;
    sxy /= n;
    const rad = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const deg = Math.round(((rad * 180) / Math.PI + 180) % 180);
    return { deg, totalVar: sxx + syy };
  }, []);

  const stats = useMemo(() => {
    const rad = (angleDeg * Math.PI) / 180;
    const ux = Math.cos(rad);
    const uy = Math.sin(rad);
    let projVar = 0;
    let reconErr = 0;
    const projected = CLOUD.map((p) => {
      const t = p.x * ux + p.y * uy;
      const px = t * ux;
      const py = t * uy;
      projVar += t * t;
      reconErr += (p.x - px) ** 2 + (p.y - py) ** 2;
      return {
        ox: Number((CX + p.x * SCALE).toFixed(1)),
        oy: Number((CY - p.y * SCALE).toFixed(1)),
        px: Number((CX + px * SCALE).toFixed(1)),
        py: Number((CY - py * SCALE).toFixed(1)),
      };
    });
    projVar /= CLOUD.length;
    reconErr /= CLOUD.length;
    const pctVar = Math.round((projVar / optimal.totalVar) * 100);
    return { ux, uy, projected, pctVar, reconErr: Number(reconErr.toFixed(2)) };
  }, [angleDeg, optimal.totalVar]);

  const diffOpt = Math.min(
    Math.abs(angleDeg - optimal.deg),
    180 - Math.abs(angleDeg - optimal.deg),
  );
  const isOptimal = diffOpt <= 3;

  const lineLen = 235;
  const x1 = Number((CX - stats.ux * lineLen).toFixed(1));
  const y1 = Number((CY + stats.uy * lineLen).toFixed(1));
  const x2 = Number((CX + stats.ux * lineLen).toFixed(1));
  const y2 = Number((CY - stats.uy * lineLen).toFixed(1));

  const reaction = isOptimal
    ? `Bullseye! Right around ${optimal.deg}°, the projection captures ${stats.pctVar}% of the entire 2D spread AND shrinks average reconstruction error to its lowest possible value (${stats.reconErr}). That exact direction is Principal Component 1 (PC1)!`
    : `At ${angleDeg}°, this axis only captures ${stats.pctVar}% of the variance (leaving ${stats.reconErr} average reconstruction error). Rotate the slider toward ${optimal.deg}° to stretch the green shadows out as wide as possible!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Rotate the Line to Discover Principal Component 1 (PC1)
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setAngleDeg(optimal.deg)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
          >
            Snap to True PC1 ({optimal.deg}°)
          </button>
          <button
            type="button"
            aria-pressed={showDrops}
            onClick={() => setShowDrops((v) => !v)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs text-[var(--color-text-muted)]"
          >
            {showDrops ? 'Hide Miss Lines' : 'Show Miss Lines'}
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="2D scatter cloud with rotatable PCA projection axis showing projected shadows and orthogonal reconstruction errors">
          {/* Axes */}
          <line x1={60} x2={W - 60} y1={CY} y2={CY} stroke="var(--color-border-subtle)" />
          <line x1={CX} x2={CX} y1={18} y2={H - 18} stroke="var(--color-border-subtle)" />

          {/* Rotating candidate PC1 axis */}
          <line
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={isOptimal ? '#4aaa80' : 'var(--color-accent)'}
            strokeWidth="2.8"
          />

          {/* Orthogonal drop lines (reconstruction error) */}
          {showDrops &&
            stats.projected.map((pt, i) => (
              <line
                key={`d-${i}`}
                x1={pt.ox}
                y1={pt.oy}
                x2={pt.px}
                y2={pt.py}
                stroke="#d4904a"
                strokeWidth="1.5"
                strokeDasharray="3 3"
                opacity={0.75}
              />
            ))}

          {/* Projected shadows on the axis */}
          {stats.projected.map((pt, i) => (
            <circle key={`p-${i}`} cx={pt.px} cy={pt.py} r={4.2} fill="#4aaa80" />
          ))}

          {/* Original 2D points */}
          {stats.projected.map((pt, i) => (
            <circle
              key={`o-${i}`}
              cx={pt.ox}
              cy={pt.oy}
              r={5.2}
              fill="var(--color-accent)"
              stroke="var(--color-bg)"
              strokeWidth="1.7"
            />
          ))}

          <text x={18} y={24} fontSize="10.5" fontWeight="700" fill="#4aaa80">
            Green shadows: Spread captured ({stats.pctVar}%)
          </text>
          <text x={18} y={40} fontSize="10.5" fontWeight="600" fill="#d4904a">
            Amber dashed drops: Info lost ({stats.reconErr})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={angId} className="font-medium text-[var(--color-text)]">
            Projection Axis Angle
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">
            {angleDeg}° ({stats.pctVar}% variance captured)
          </span>
        </div>
        <input id={angId} type="range" min={0} max={180} step={1} value={angleDeg} onChange={(e) => setAngleDeg(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {reaction}
        </p>
      </div>
    </div>
  );
}
