import { useState } from 'react';

const NEIGHBOURS = [
  { name: 'Dark Bean #1', roast: 'Dark' as const, dist: 4 },
  { name: 'Light Bean #1', roast: 'Light' as const, dist: 32 },
  { name: 'Light Bean #2', roast: 'Light' as const, dist: 38 },
];

export function KnnDistanceWeightLab() {
  const [weighted, setWeighted] = useState(false);

  const votes = NEIGHBOURS.map((n) => ({
    ...n,
    weight: weighted ? Number((1 / n.dist).toFixed(3)) : 1,
  }));

  const darkTotal = Number(
    votes.filter((v) => v.roast === 'Dark').reduce((a, b) => a + b.weight, 0).toFixed(3),
  );
  const lightTotal = Number(
    votes.filter((v) => v.roast === 'Light').reduce((a, b) => a + b.weight, 0).toFixed(3),
  );
  const winner = darkTotal > lightTotal ? 'Dark' : 'Light';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Uniform Votes vs. Distance-Weighted Votes (1 / d)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose voting rule">
          <button
            type="button"
            aria-pressed={!weighted}
            onClick={() => setWeighted(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !weighted ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Uniform (Equal Votes)
          </button>
          <button
            type="button"
            aria-pressed={weighted}
            onClick={() => setWeighted(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              weighted ? 'bg-[#d4904a] text-[#1c1714]' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Distance-Weighted (1/d)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {votes.map((v) => (
            <div key={v.name} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs">
              <div className="flex items-center justify-between">
                <strong className={v.roast === 'Dark' ? 'text-[#d4904a]' : 'text-[var(--color-domain-4)]'}>
                  {v.name}
                </strong>
                <span className="font-mono text-[var(--color-text-subtle)]">dist = {v.dist}</span>
              </div>
              <p className="mt-2 font-mono text-lg font-bold text-[var(--color-text)]">
                Vote: {v.weight}
              </p>
              <p className="text-[11px] text-[var(--color-text-muted)]">
                {v.dist <= 10 ? 'Right next door!' : 'Far away across the map'}
              </p>
            </div>
          ))}
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3 font-mono text-xs">
          <span>
            Dark total: <strong className="text-[#d4904a]">{darkTotal}</strong> | Light total:{' '}
            <strong className="text-[var(--color-domain-4)]">{lightTotal}</strong>
          </span>
          <span>
            Winner: <strong className="text-[var(--color-text)]">{winner} Roast</strong>
          </span>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {weighted
            ? 'With 1/d distance weighting, the immediate next-door Dark Bean (dist 4 → weight 0.250) easily outweighs two distant Light Beans (0.031 + 0.026 = 0.057)!'
            : 'Under plain Uniform Voting (K = 3), two far-away Light Beans outvote one immediate next-door Dark Bean 2-to-1 simply because every neighbour gets an identical vote of 1.'}
        </p>
      </div>
    </div>
  );
}
