import { useState } from 'react';

const FEATURES = [
  { name: 'Monthly Support Tickets', mdi: 36, perm: 48, isNoise: false },
  { name: 'Customer Tenure (Months)', mdi: 24, perm: 39, isNoise: false },
  { name: 'Random Account ID (Pure Noise!)', mdi: 28, perm: 0, isNoise: true },
  { name: 'Contract Plan Tier', mdi: 8, perm: 11, isNoise: false },
  { name: 'Region Code', mdi: 4, perm: 2, isNoise: false },
] as const;

export function ForestImportanceLab() {
  const [method, setMethod] = useState<'mdi' | 'perm'>('mdi');

  const sorted = [...FEATURES].sort((a, b) =>
    method === 'mdi' ? b.mdi - a.mdi : b.perm - a.perm,
  );

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Impurity Importance (MDI) vs. Permutation Importance
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose importance metric">
          <button
            type="button"
            aria-pressed={method === 'mdi'}
            onClick={() => setMethod('mdi')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              method === 'mdi' ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Built-in Impurity (MDI)
          </button>
          <button
            type="button"
            aria-pressed={method === 'perm'}
            onClick={() => setMethod('perm')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              method === 'perm' ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Permutation Importance (Honest)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="flex flex-col gap-3">
          {sorted.map((f) => {
            const val = method === 'mdi' ? f.mdi : f.perm;
            const barWidth = Number(Math.min(100, Math.max(2, val * 1.9)).toFixed(1));
            return (
              <div key={f.name} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className={`font-medium ${f.isNoise ? 'text-[#c45c5c]' : 'text-[var(--color-text)]'}`}>
                    {f.name}
                  </span>
                  <span className="font-mono font-semibold text-[var(--color-text-muted)]">
                    {val}%
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      f.isNoise ? 'bg-[#c45c5c]' : 'bg-[var(--color-accent)]'
                    }`}
                    style={{ width: `${barWidth}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {method === 'mdi'
            ? 'Trap! Default feature_importances_ (Mean Decrease in Impurity) is computed purely on Training splits. Because a high-cardinality "Random Account ID" offers thousands of unique split cutpoints to memorise noise, MDI falsely ranks pure garbage at #2 (28%)!'
            : 'Fixed! Permutation Importance randomly shuffles ONE column on the held-out Validation Set and measures how much accuracy actually drops. Shuffling "Random Account ID" hurts validation score by 0%, immediately exposing it as pure noise.'}
        </p>
      </div>
    </div>
  );
}
