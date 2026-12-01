import { useId, useMemo, useState } from 'react';
import { mulberry32 } from '@lib/utils/dataSplits';

export function CurseOfDimensionalityLab() {
  const [dims, setDims] = useState(2);
  const dimId = useId();

  // Compute deterministic nearest vs farthest Euclidean distance among 50 random uniform points in [0,1]^d
  const metrics = useMemo(() => {
    const rand = mulberry32(999);
    const n = 45;
    const pts: number[][] = [];
    for (let i = 0; i < n; i++) {
      const v: number[] = [];
      for (let j = 0; j < dims; j++) v.push(rand());
      pts.push(v);
    }
    const query = pts[0];
    let minD = Infinity;
    let maxD = 0;
    for (let i = 1; i < n; i++) {
      let sq = 0;
      for (let j = 0; j < dims; j++) {
        const diff = pts[i][j] - query[j];
        sq += diff * diff;
      }
      const d = Math.sqrt(sq);
      if (d < minD) minD = d;
      if (d > maxD) maxD = d;
    }
    const ratio = Number((maxD / Math.max(1e-6, minD)).toFixed(2));
    // Fraction of d-ball volume inside the outer 10% skin: 1 - 0.9^d
    const shellPct = Number(((1 - Math.pow(0.9, dims)) * 100).toFixed(1));
    return { ratio, shellPct };
  }, [dims]);

  const reaction =
    dims <= 5
      ? `In ${dims}D space, your nearest neighbour is dramatically closer than the farthest point (${metrics.ratio}x ratio), and only ${metrics.shellPct}% of volume sits in the outer skin. Everyday intuition works cleanly here!`
      : `Welcome to the Curse of Dimensionality (${dims} features)! Your farthest neighbour is now only ${metrics.ratio}x farther than your closest neighbour (everyone starts looking almost equally far away), and ${metrics.shellPct}% of the entire space gets pushed into the thin outer shell!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: The Curse of Dimensionality (When Distances Collapse)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-accent-text)]">
          Dimensions: <strong>d = {dims}</strong>
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-2">
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Farthest ÷ Nearest Distance Ratio
          </p>
          <p className="mt-1 font-mono text-2xl font-bold text-[var(--color-text)]">
            {metrics.ratio.toFixed(2)}×
          </p>
          <div className="mt-2.5 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full transition-all duration-150"
              style={{
                width: `${Math.min(100, Math.round((metrics.ratio / 9) * 100))}%`,
                backgroundColor: metrics.ratio < 1.8 ? '#c45c5c' : '#4aaa80',
              }}
            />
          </div>
          <p className="mt-2 text-[11px] text-[var(--color-text-muted)]">
            Approaches 1.0× as features grow: nearest and farthest become nearly indistinguishable!
          </p>
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Volume Pushed Into Outer 10% Shell
          </p>
          <p className="mt-1 font-mono text-2xl font-bold text-[#d4904a]">
            {metrics.shellPct}%
          </p>
          <div className="mt-2.5 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full bg-[#d4904a] transition-all duration-150"
              style={{ width: `${metrics.shellPct}%` }}
            />
          </div>
          <p className="mt-2 text-[11px] text-[var(--color-text-muted)]">
            Formula: 1 − 0.9ᵈ. In high dimensions, almost every data point lives out on the lonely edges.
          </p>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={dimId} className="font-medium text-[var(--color-text)]">
            Number of Feature Columns (d)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">{dims} dimensions</span>
        </div>
        <input id={dimId} type="range" min={2} max={100} step={2} value={dims} onChange={(e) => setDims(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {reaction}
        </p>
      </div>
    </div>
  );
}
