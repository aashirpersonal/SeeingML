import { useId, useMemo, useState } from 'react';
import { mulberry32 } from '@lib/utils/dataSplits';

const SAMPLE_POINTS = 45;
const MAX_DIMS = 100;

// Deterministic 45 x 100 uniform points so increasing dimensions appends columns to the same points
const BASE_POINTS: readonly (readonly number[])[] = (() => {
  const rand = mulberry32(999);
  const pts: number[][] = [];
  for (let i = 0; i < SAMPLE_POINTS; i++) {
    const row: number[] = [];
    for (let j = 0; j < MAX_DIMS; j++) row.push(rand());
    pts.push(row);
  }
  return pts;
})();

// Deterministic polar angles & base radial ranks for 16 visual dots inside the orange-peel SVG
const PEEL_DOTS: readonly { angle: number; rank: number }[] = (() => {
  const rand = mulberry32(4242);
  return Array.from({ length: 16 }, (_, idx) => ({
    angle: (idx / 16) * Math.PI * 2 + (rand() - 0.5) * 0.25,
    rank: (idx + 0.5) / 16,
  }));
})();

const PRESETS = [
  { dims: 2, label: '2D Coin' },
  { dims: 3, label: '3D Orange' },
  { dims: 20, label: '20D' },
  { dims: 100, label: '100D' },
] as const;

export function CurseOfDimensionalityLab() {
  const [dims, setDims] = useState(2);
  const dimId = useId();

  const metrics = useMemo(() => {
    const query = BASE_POINTS[0];
    const dists: number[] = [];
    let minD = Infinity;
    let maxD = 0;

    for (let i = 1; i < SAMPLE_POINTS; i++) {
      let sq = 0;
      const row = BASE_POINTS[i];
      for (let j = 0; j < dims; j++) {
        const diff = row[j] - query[j];
        sq += diff * diff;
      }
      const d = Math.sqrt(sq);
      dists.push(d);
      if (d < minD) minD = d;
      if (d > maxD) maxD = d;
    }

    const safeMax = Math.max(1e-6, maxD);
    const ratio = Number((maxD / Math.max(1e-6, minD)).toFixed(2));
    const normDists = dists.map((d) => d / safeMax);
    const minNorm = minD / safeMax;

    const coreFrac = Math.pow(0.9, dims);
    const shellFrac = 1 - coreFrac;
    const rawShellPct = shellFrac * 100;
    const shellLabel = rawShellPct >= 99.9 ? rawShellPct.toFixed(3) : rawShellPct.toFixed(1);
    const rawCorePct = coreFrac * 100;
    const coreLabel = rawCorePct < 0.1 ? rawCorePct.toFixed(3) : rawCorePct.toFixed(1);

    // Radius of inner core circle whose area equals coreFrac of the full orange circle (R = 42)
    const outerR = 42;
    const innerR = Number((outerR * Math.sqrt(coreFrac)).toFixed(2));

    return {
      ratio,
      normDists,
      minNorm,
      coreFrac,
      shellFrac,
      rawShellPct,
      shellLabel,
      coreLabel,
      outerR,
      innerR,
    };
  }, [dims]);

  const reaction =
    dims <= 3
      ? `In ${dims}D space (${dims === 2 ? 'like a flat coin' : 'like a real orange'}), your nearest neighbor is ${metrics.ratio.toFixed(2)}x closer than your farthest neighbor, and only ${metrics.shellLabel}% of volume sits in the outer 10% peel. Everyday distance intuition works cleanly here!`
      : dims < 20
        ? `At ${dims} feature columns, distance contrast is already fading fast: your farthest neighbor is now only ${metrics.ratio.toFixed(2)}x farther than your nearest neighbor, and ${metrics.shellLabel}% of the entire space has shifted into the thin outer peel.`
        : `Welcome to the Curse of Dimensionality (${dims} columns)! Your farthest neighbor is now only ${metrics.ratio.toFixed(2)}x farther than your nearest neighbor (everyone bunches up near the far edge), and ${metrics.shellLabel}% of the entire space sits inside the thin outer orange peel!`;

  const ratioColor = metrics.ratio < 1.8 ? 'var(--color-domain-6)' : metrics.ratio < 3 ? 'var(--color-domain-5)' : 'var(--color-domain-4)';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: The Curse of Dimensionality (When Distances Collapse)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-accent-text)]">
          Columns: <strong>d = {dims}</strong>
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-2">
        {/* Card 1: Nearest vs. Farthest Distance Concentration */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Farthest ÷ Nearest Distance Ratio
          </div>
          <div className="mt-1 font-mono text-2xl font-bold text-[var(--color-text)]">
            {metrics.ratio.toFixed(2)}×
          </div>

          <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full transition-all duration-150"
              style={{
                width: `${Math.min(100, Math.round((metrics.ratio / 10.5) * 100))}%`,
                backgroundColor: ratioColor,
              }}
            />
          </div>

          {/* Crisp mini SVG ruler showing all 44 neighbor distances bunching toward the far edge */}
          <svg
            viewBox="0 0 240 54"
            className="mt-3 h-auto w-full select-none"
            aria-label={`Distance spread across 44 neighbors in ${dims} dimensions: nearest neighbor is at ${Math.round(metrics.minNorm * 100)} percent of farthest distance`}
          >
            <line x1={18} y1={24} x2={222} y2={24} stroke="var(--color-border)" strokeWidth="2" strokeLinecap="round" />

            {/* Highlighted span from nearest to farthest */}
            <line
              x1={18 + metrics.minNorm * 204}
              y1={24}
              x2={222}
              y2={24}
              stroke={ratioColor}
              strokeWidth="4"
              strokeLinecap="round"
              opacity={0.45}
            />

            {/* All 44 neighbors */}
            {metrics.normDists.map((nd, idx) => (
              <circle
                key={`nd-${idx}`}
                cx={Number((18 + nd * 204).toFixed(1))}
                cy={24}
                r={2.8}
                fill="var(--color-text-subtle)"
                opacity={0.55}
              />
            ))}

            {/* Query dot ("You") */}
            <circle cx={18} cy={24} r={5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.5" />
            <text x={18} y={44} textAnchor="middle" fontSize="9" fontWeight="700" fill="var(--color-accent-text)">
              You
            </text>

            {/* Nearest neighbor dot */}
            <circle
              cx={Number((18 + metrics.minNorm * 204).toFixed(1))}
              cy={24}
              r={5}
              fill={ratioColor}
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
            <text
              x={Number(Math.min(176, Math.max(46, 18 + metrics.minNorm * 204)).toFixed(1))}
              y={11}
              textAnchor="middle"
              fontSize="8.5"
              fontWeight="700"
              fill={ratioColor}
            >
              Nearest
            </text>

            {/* Farthest neighbor dot */}
            <circle cx={222} cy={24} r={5} fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="1.5" />
            <text x={222} y={44} textAnchor="end" fontSize="9" fontWeight="700" fill="var(--color-domain-6)">
              Farthest
            </text>
          </svg>

          <div className="mt-1 text-[11px] leading-snug text-[var(--color-text-muted)]">
            Watch the 44 gray neighbors march to the far edge as columns grow, shrinking the gap toward 1.0×.
          </div>
        </div>

        {/* Card 2: Outer 10% Orange-Peel Volume + Crisp Mini SVG */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Volume Inside Outer 10% Orange Peel
          </div>

          <div className="mt-2 flex items-center gap-4">
            {/* Crisp mini Orange-Peel SVG visual */}
            <svg
              viewBox="0 0 100 100"
              className="h-[88px] w-[88px] shrink-0 select-none"
              aria-label={`Orange peel cross section showing ${metrics.shellLabel} percent volume in the outer peel and ${metrics.coreLabel} percent remaining in the inner core`}
            >
              {/* Outer 10% orange peel ring (full disk tinted amber) */}
              <circle
                cx={50}
                cy={50}
                r={metrics.outerR}
                fill="var(--color-domain-5)"
                fillOpacity={0.32}
                stroke="var(--color-domain-5)"
                strokeWidth="2.4"
              />

              {/* Shrinking interior core (area equals remaining interior volume) */}
              <circle
                cx={50}
                cy={50}
                r={Math.max(0.8, metrics.innerR)}
                fill="var(--color-bg)"
                stroke="var(--color-border)"
                strokeWidth="1.5"
                strokeDasharray="3 2"
              />

              {/* Sample data points migrating from core into the outer peel */}
              {PEEL_DOTS.map((dot, idx) => {
                // Map area-uniform radial rank to exact radius inside full circle
                const r = Math.sqrt(dot.rank) * (metrics.outerR - 3);
                const x = Number((50 + r * Math.cos(dot.angle)).toFixed(1));
                const y = Number((50 + r * Math.sin(dot.angle)).toFixed(1));
                const inPeel = r >= metrics.innerR;
                return (
                  <circle
                    key={`pd-${idx}`}
                    cx={x}
                    cy={y}
                    r={2.5}
                    fill={inPeel ? 'var(--color-domain-5)' : 'var(--color-domain-4)'}
                  />
                );
              })}

              {/* Center dot */}
              <circle cx={50} cy={50} r={2.2} fill="var(--color-text-subtle)" />
            </svg>

            <div className="min-w-0 flex-1">
              <div className="font-mono text-2xl font-bold text-[var(--color-domain-5)]">
                {metrics.shellLabel}%
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full bg-[var(--color-domain-5)] transition-all duration-150"
                  style={{ width: `${Math.min(100, metrics.rawShellPct)}%` }}
                />
              </div>
              <div className="mt-2 text-[11px] leading-snug text-[var(--color-text-muted)]">
                Only <strong className="text-[var(--color-text)]">{metrics.coreLabel}%</strong> stays in the cozy interior core.
              </div>
            </div>
          </div>

          <div className="mt-2.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
            Orange dots sit in the outer peel; green dots sit in the core. In high dimensions, nearly every point gets pushed to the lonely crust.
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <label htmlFor={dimId} className="text-xs font-medium text-[var(--color-text)]">
            Number of Feature Columns (d): <span className="font-mono text-[var(--color-accent-text)]">{dims} dimensions</span>
          </label>

          <div className="flex flex-wrap gap-1" role="group" aria-label="Dimension presets">
            {PRESETS.map((preset) => (
              <button
                key={preset.dims}
                type="button"
                aria-pressed={dims === preset.dims}
                onClick={() => setDims(preset.dims)}
                className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                  dims === preset.dims
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <input
          id={dimId}
          type="range"
          min={2}
          max={100}
          step={1}
          value={dims}
          onChange={(e) => setDims(Number(e.target.value))}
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
