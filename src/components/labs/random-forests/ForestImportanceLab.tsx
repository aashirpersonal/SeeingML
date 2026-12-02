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
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Default Split Score (MDI) vs. Shuffle Test (Permutation Importance)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose importance method"
        >
          <button
            type="button"
            aria-pressed={method === 'mdi'}
            onClick={() => setMethod('mdi')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              method === 'mdi'
                ? 'bg-[var(--color-domain-6)] font-semibold text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Default Split Score (MDI)
          </button>
          <button
            type="button"
            aria-pressed={method === 'perm'}
            onClick={() => setMethod('perm')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              method === 'perm'
                ? 'bg-[var(--color-accent)] font-semibold text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Shuffle Test (Permutation Importance)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
          <span>
            Watch where <strong>Random Account ID</strong> ranks when you switch from Default Split Score to the Shuffle Test.
          </span>
          <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
            {method === 'mdi' ? 'Training Split Score Share' : 'Unseen Shuffle Drop Share'}
          </span>
        </div>

        <div className="flex flex-col gap-3">
          {sorted.map((f, index) => {
            const val = method === 'mdi' ? f.mdi : f.perm;
            const barWidth = val === 0 ? 0 : Number(Math.min(100, Math.max(4, val * 1.9)).toFixed(1));
            return (
              <div
                key={f.name}
                className={`rounded-[var(--radius-md)] border bg-[var(--color-bg)] px-3.5 py-2.5 transition-colors ${
                  f.isNoise && method === 'mdi'
                    ? 'border-[var(--color-domain-6)]/50'
                    : f.isNoise && method === 'perm'
                      ? 'border-[var(--color-domain-4)]/45'
                      : 'border-[var(--color-border-subtle)]'
                }`}
              >
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex h-5 w-6 items-center justify-center rounded bg-[var(--color-bg-elevated)] font-mono text-[10px] font-bold text-[var(--color-text-subtle)]">
                      #{index + 1}
                    </span>
                    <span className={`font-medium ${f.isNoise ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-text)]'}`}>
                      {f.name}
                    </span>
                    {f.isNoise && (
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                          method === 'mdi'
                            ? 'bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                            : 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                        }`}
                      >
                        {method === 'mdi' ? 'Fooled by Unique IDs!' : 'Exposed: 0% Drop!'}
                      </span>
                    )}
                  </div>
                  <span className="font-mono font-semibold text-[var(--color-text-muted)]">
                    {val}%
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      f.isNoise ? 'bg-[var(--color-domain-6)]' : 'bg-[var(--color-accent)]'
                    }`}
                    style={{ width: `${barWidth}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {method === 'mdi'
            ? 'Trap! The Default Split Score (MDI) is calculated purely on training splits. Because a Random Account ID has thousands of unique ID values, it gives the tree endless lucky ways to memorize rows, falsely ranking pure noise at #2 (28%)!'
            : 'Fixed! The Shuffle Test (Permutation Importance) shuffles ONE column like a deck of cards on unseen validation data and checks how much accuracy drops. Shuffling Random Account ID hurts validation accuracy by 0%, exposing it immediately as pure noise.'}
        </div>
      </div>
    </div>
  );
}
