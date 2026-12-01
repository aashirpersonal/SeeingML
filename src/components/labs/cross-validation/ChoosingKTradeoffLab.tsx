import { useState } from 'react';

interface KOption {
  readonly id: string;
  readonly label: string;
  readonly trainPct: number;
  readonly fits: string;
  readonly biasLevel: number; // 0..100 (lower better)
  readonly computeCost: number; // 0..100 (lower faster)
  readonly verdict: string;
}

const OPTIONS: readonly KOption[] = [
  {
    id: '2',
    label: '2-Fold',
    trainPct: 50,
    fits: '2 models',
    biasLevel: 78,
    computeCost: 12,
    verdict:
      'Very fast, but each fold only trains on 50% of your data. Because half the examples are missing during training, the score is noticeably pessimistic (high bias).',
  },
  {
    id: '5',
    label: '5-Fold (Default)',
    trainPct: 80,
    fits: '5 models',
    biasLevel: 26,
    computeCost: 30,
    verdict:
      'The industry workhorse. Each fold trains on 80% of the data, giving low bias, tight stability, and a very reasonable 5x training time.',
  },
  {
    id: '10',
    label: '10-Fold (Gold Standard)',
    trainPct: 90,
    fits: '10 models',
    biasLevel: 14,
    computeCost: 52,
    verdict:
      'Widely recommended for tabular datasets of 200 to 20,000 rows: trains on 90% of the data every round with very low bias and crisp variance.',
  },
  {
    id: 'loocv',
    label: 'Leave-One-Out (k = n)',
    trainPct: 99,
    fits: 'n models (e.g. 1,000+)',
    biasLevel: 5,
    computeCost: 98,
    verdict:
      'Almost zero training-size bias (uses n − 1 rows each round), but painfully slow on larger datasets and the nearly identical training sets create surprisingly noisy variance across folds.',
  },
];

export function ChoosingKTradeoffLab() {
  const [selectedId, setSelectedId] = useState('5');
  const current = OPTIONS.find((o) => o.id === selectedId) ?? OPTIONS[1];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Choosing K (Accuracy vs. Compute Cost)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Model fits required: <strong className="text-[var(--color-text)]">{current.fits}</strong>
        </span>
      </div>

      {/* Selector buttons */}
      <div className="p-5">
        <div className="mb-5 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Compare K values">
          {OPTIONS.map((opt) => {
            const active = opt.id === selectedId;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedId(opt.id)}
                className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        {/* 3 Live Visual Bars */}
        <div className="space-y-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--color-text)]">
                Training Data Available per Fold (Higher is closer to full model)
              </span>
              <span className="font-mono font-semibold text-[var(--color-domain-4)]">
                {current.trainPct}%
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[#4aaa80] transition-all duration-200"
                style={{ width: `${current.trainPct}%` }}
              />
            </div>
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--color-text)]">
                Pessimistic Error Bias (Lower is more accurate)
              </span>
              <span className="font-mono font-semibold text-[#d4904a]">
                {current.biasLevel <= 20 ? 'Very Low' : current.biasLevel <= 35 ? 'Low' : 'High'}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[#d4904a] transition-all duration-200"
                style={{ width: `${current.biasLevel}%` }}
              />
            </div>
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--color-text)]">
                Compute Time &amp; Cost (Lower is faster)
              </span>
              <span className="font-mono font-semibold text-[var(--color-domain-6)]">
                {current.fits}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[#c45c5c] transition-all duration-200"
                style={{ width: `${current.computeCost}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Verdict */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {current.verdict}
        </p>
      </div>
    </div>
  );
}
