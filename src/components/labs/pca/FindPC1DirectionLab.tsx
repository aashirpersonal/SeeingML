import { useId, useMemo, useState } from 'react';

// 18 centered 2D points (standardized Floor Area x, Flat Price y) tilted around ~36 deg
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
const H = 296;
const PLOT_LEFT = 82;
const PLOT_RIGHT = 646;
const PLOT_TOP = 20;
const PLOT_BOTTOM = 248;
const CX = (PLOT_LEFT + PLOT_RIGHT) / 2;
const CY = (PLOT_TOP + PLOT_BOTTOM) / 2;
const SCALE = 60;

const X_TICKS = [-2, -1, 0, 1, 2] as const;
const Y_TICKS = [-1, 0, 1] as const;

export function FindPC1DirectionLab() {
  const [angleDeg, setAngleDeg] = useState(0);
  const [showDrops, setShowDrops] = useState(true);
  const angId = useId();

  // Exact analytical PC1 angle of CLOUD from 2x2 second-moment matrix
  const optimal = useMemo(() => {
    let sxx = 0;
    let syy = 0;
    let sxy = 0;
    for (const p of CLOUD) {
      sxx += p.x * p.x;
      syy += p.y * p.y;
      sxy += p.x * p.y;
    }
    const rad = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const deg = Math.round(((rad * 180) / Math.PI + 180) % 180);
    return { deg, totalSpread: sxx + syy };
  }, []);

  const stats = useMemo(() => {
    const rad = (angleDeg * Math.PI) / 180;
    const ux = Math.cos(rad);
    const uy = Math.sin(rad);
    let projSum = 0;
    let missSum = 0;

    const projected = CLOUD.map((p) => {
      const t = p.x * ux + p.y * uy;
      const px = t * ux;
      const py = t * uy;
      projSum += t * t;
      missSum += (p.x - px) ** 2 + (p.y - py) ** 2;
      return {
        ox: Number((CX + p.x * SCALE).toFixed(1)),
        oy: Number((CY - p.y * SCALE).toFixed(1)),
        px: Number((CX + px * SCALE).toFixed(1)),
        py: Number((CY - py * SCALE).toFixed(1)),
      };
    });

    const pctVar = Math.round((projSum / optimal.totalSpread) * 100);
    const pctMiss = 100 - pctVar;
    return {
      ux,
      uy,
      projected,
      pctVar,
      pctMiss,
      totalMiss: Number(missSum.toFixed(1)),
    };
  }, [angleDeg, optimal.totalSpread]);

  const diffOpt = Math.min(
    Math.abs(angleDeg - optimal.deg),
    180 - Math.abs(angleDeg - optimal.deg),
  );
  const isOptimal = diffOpt <= 3;

  // Clip the rotating projection line cleanly inside the plot frame at every angle
  const hw = (PLOT_RIGHT - PLOT_LEFT) / 2 - 14;
  const hh = (PLOT_BOTTOM - PLOT_TOP) / 2 - 10;
  const maxTx = Math.abs(stats.ux) > 1e-6 ? hw / Math.abs(stats.ux) : Infinity;
  const maxTy = Math.abs(stats.uy) > 1e-6 ? hh / Math.abs(stats.uy) : Infinity;
  const halfLen = Math.min(220, maxTx, maxTy);

  const x1 = Number((CX - stats.ux * halfLen).toFixed(1));
  const y1 = Number((CY + stats.uy * halfLen).toFixed(1));
  const x2 = Number((CX + stats.ux * halfLen).toFixed(1));
  const y2 = Number((CY - stats.uy * halfLen).toFixed(1));

  const reaction = isOptimal
    ? `Bullseye! Right around ${optimal.deg}°, the green shadows capture ${stats.pctVar}% of the 2D spread AND the total amber drop-line miss (reconstruction error) shrinks to its smallest possible value (${stats.totalMiss}). That exact line is Principal Component 1 (PC1)!`
    : stats.pctVar <= 15
      ? `Almost sideways! At ${angleDeg}°, the green shadows collapse to just ${stats.pctVar}% of the spread while the total amber drop-line miss (reconstruction error) swells to ${stats.totalMiss}. Rotate toward ${optimal.deg}° to open the shadows wide.`
      : `At ${angleDeg}°, this axis captures ${stats.pctVar}% of the variance, leaving a total amber drop-line miss (reconstruction error) of ${stats.totalMiss}. Drag toward ${optimal.deg}° (or click Snap to True PC1) to stretch the green shadows out as wide as possible.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Rotate the Line to Discover Principal Component 1 (PC1)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setAngleDeg(optimal.deg)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)]"
          >
            Snap to True PC1 ({optimal.deg}°)
          </button>
          <button
            type="button"
            aria-pressed={showDrops}
            onClick={() => setShowDrops((v) => !v)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)]"
          >
            {showDrops ? 'Hide Miss Lines' : 'Show Miss Lines'}
          </button>
        </div>
      </div>

      {/* Clear legend bar above SVG */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1.5 text-[var(--color-text-muted)]">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            Original flats (2D)
          </span>
          <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-domain-4)]">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
            Green shadows: spread captured ({stats.pctVar}%)
          </span>
          <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-domain-5)]">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
            Amber drops: total miss ({stats.totalMiss})
          </span>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label="2D scatter cloud of Floor Area versus Flat Price with a rotatable PCA projection axis showing green projected shadows and amber perpendicular drop-line misses"
        >
          {/* Plot frame */}
          <rect
            x={PLOT_LEFT}
            y={PLOT_TOP}
            width={PLOT_RIGHT - PLOT_LEFT}
            height={PLOT_BOTTOM - PLOT_TOP}
            fill="none"
            stroke="var(--color-border-subtle)"
            strokeWidth="1"
          />

          {/* Subtle gridlines + X ticks */}
          {X_TICKS.map((tick) => {
            const tx = CX + tick * SCALE;
            const isZero = tick === 0;
            return (
              <g key={`xt-${tick}`}>
                <line
                  x1={tx}
                  x2={tx}
                  y1={PLOT_TOP}
                  y2={PLOT_BOTTOM}
                  stroke={isZero ? 'var(--color-border)' : 'var(--color-border-subtle)'}
                  strokeDasharray={isZero ? undefined : '3 4'}
                  strokeWidth={isZero ? 1.2 : 1}
                />
                <line
                  x1={tx}
                  x2={tx}
                  y1={PLOT_BOTTOM}
                  y2={PLOT_BOTTOM + 5}
                  stroke="var(--color-text-subtle)"
                  strokeWidth="1"
                />
                <text
                  x={tx}
                  y={PLOT_BOTTOM + 18}
                  textAnchor="middle"
                  fontSize="10.5"
                  fill="var(--color-text-subtle)"
                >
                  {tick > 0 ? `+${tick}` : `${tick}`}
                </text>
              </g>
            );
          })}

          {/* Subtle gridlines + Y ticks */}
          {Y_TICKS.map((tick) => {
            const ty = CY - tick * SCALE;
            const isZero = tick === 0;
            return (
              <g key={`yt-${tick}`}>
                <line
                  x1={PLOT_LEFT}
                  x2={PLOT_RIGHT}
                  y1={ty}
                  y2={ty}
                  stroke={isZero ? 'var(--color-border)' : 'var(--color-border-subtle)'}
                  strokeDasharray={isZero ? undefined : '3 4'}
                  strokeWidth={isZero ? 1.2 : 1}
                />
                <line
                  x1={PLOT_LEFT - 5}
                  x2={PLOT_LEFT}
                  y1={ty}
                  y2={ty}
                  stroke="var(--color-text-subtle)"
                  strokeWidth="1"
                />
                <text
                  x={PLOT_LEFT - 10}
                  y={ty + 3.5}
                  textAnchor="end"
                  fontSize="10.5"
                  fill="var(--color-text-subtle)"
                >
                  {tick > 0 ? `+${tick}` : `${tick}`}
                </text>
              </g>
            );
          })}

          {/* Axis labels */}
          <text
            x={CX}
            y={H - 8}
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="600"
            fill="var(--color-text)"
          >
            Floor Area (centered)
          </text>
          <text
            x={24}
            y={CY}
            textAnchor="middle"
            fontSize="11.5"
            fontWeight="600"
            fill="var(--color-text)"
            transform={`rotate(-90 24 ${CY})`}
          >
            Flat Price (centered)
          </text>

          {/* Rotating candidate PC1 axis */}
          <line
            x1={x1}
            y1={y1}
            x2={x2}
            y2={y2}
            stroke={isOptimal ? 'var(--color-domain-4)' : 'var(--color-accent)'}
            strokeWidth="2.8"
          />

          {/* Perpendicular drop lines (reconstruction error) */}
          {showDrops &&
            stats.projected.map((pt, i) => (
              <line
                key={`d-${i}`}
                x1={pt.ox}
                y1={pt.oy}
                x2={pt.px}
                y2={pt.py}
                stroke="var(--color-domain-5)"
                strokeWidth="1.6"
                strokeDasharray="3 3"
                opacity={0.85}
              />
            ))}

          {/* Projected shadows on the axis */}
          {stats.projected.map((pt, i) => (
            <circle key={`p-${i}`} cx={pt.px} cy={pt.py} r={4.2} fill="var(--color-domain-4)" />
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

          {/* Status badge inside plot corner */}
          {isOptimal && (
            <g>
              <rect
                x={PLOT_RIGHT - 92}
                y={PLOT_TOP + 8}
                width={82}
                height={22}
                rx={6}
                fill="var(--color-tip-subtle)"
                stroke="var(--color-domain-4)"
                strokeWidth="1"
              />
              <text
                x={PLOT_RIGHT - 51}
                y={PLOT_TOP + 22.5}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                PC1 Found!
              </text>
            </g>
          )}
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        {/* Live dual balance meters showing variance conservation */}
        <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2">
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--color-text)]">Green Shadow Spread (Variance Kept)</span>
              <span className="font-mono font-bold text-[var(--color-domain-4)]">{stats.pctVar}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-100"
                style={{ width: `${stats.pctVar}%` }}
              />
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2">
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--color-text)]">Total Amber Drop-Line Miss (Reconstruction Error)</span>
              <span className="font-mono font-bold text-[var(--color-domain-5)]">{stats.totalMiss}</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[var(--color-domain-5)] transition-all duration-100"
                style={{ width: `${stats.pctMiss}%` }}
              />
            </div>
          </div>
        </div>

        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={angId} className="font-medium text-[var(--color-text)]">
            Projection Axis Angle
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">
            {angleDeg}° ({stats.pctVar}% variance captured)
          </span>
        </div>
        <input
          id={angId}
          type="range"
          min={0}
          max={180}
          step={1}
          value={angleDeg}
          onChange={(e) => setAngleDeg(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
