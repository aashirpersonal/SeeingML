import { useState } from 'react';

const LIMITS = [
  {
    id: 'lazy',
    title: '1. Slow at Prediction Time (Lazy Learner)',
    problem:
      'KNN does zero training upfront: it memorises the entire training table and scans distances for EVERY new prediction. On 10 million rows, one query crawls.',
    fix: 'Use approximate nearest-neighbour indexes like KD-Trees (low dimensions) or HNSW / FAISS vector databases (high-dimensional AI embeddings).',
    metricLabel: 'Queries per second on 1M rows (d = 64)',
    badLabel: 'Brute-force KNN scan',
    badPct: 12,
    badText: '~14 q/s (full scan)',
    goodLabel: 'HNSW / FAISS index',
    goodPct: 94,
    goodText: '~18,000 q/s (99% recall)',
  },
  {
    id: 'scale',
    title: '2. Breaks Instantly Without Feature Scaling',
    problem:
      'Because KNN lives purely on distance, unscaled Salary (£50,000) completely swamps Age (30) unless both columns are standardised first.',
    fix: 'Always wrap StandardScaler or RobustScaler directly ahead of KNeighborsClassifier inside a Pipeline.',
    metricLabel: 'Share of Euclidean distance driven by Salary vs. Age',
    badLabel: 'Unscaled raw units',
    badPct: 99,
    badText: '99.9% Salary, 0.1% Age',
    goodLabel: 'After StandardScaler',
    goodPct: 50,
    goodText: '50% Salary, 50% Age',
  },
  {
    id: 'curse',
    title: '3. Fails in High Dimensions (Curse of Dimensionality)',
    problem:
      'When a dataset carries 100+ noisy columns, nearest and farthest neighbours look almost equally far away, turning KNN voting into noise.',
    fix: 'Prune junk columns with feature selection, compress correlated inputs with PCA, or switch to Random Forests / Gradient Boosting.',
    metricLabel: 'Distance contrast (Nearest / Farthest ratio: lower = clearer)',
    badLabel: '120 noisy raw columns',
    badPct: 92,
    badText: '0.92 (all points look far)',
    goodLabel: 'Top 8 PCA / selected features',
    goodPct: 28,
    goodText: '0.28 (clear neighbourhood)',
  },
] as const;

export function KnnLimitsLab() {
  const [selected, setSelected] = useState<string>('lazy');
  const active = LIMITS.find((l) => l.id === selected) ?? LIMITS[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Three Places Where KNN Struggles (and Real Fixes)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose KNN limitation">
          {LIMITS.map((l) => (
            <button
              key={l.id}
              type="button"
              aria-pressed={l.id === selected}
              onClick={() => setSelected(l.id)}
              className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                l.id === selected
                  ? 'border-[#c45c5c] bg-[#c45c5c] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {l.title}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <p className="text-[var(--color-text)]">
            <strong>What goes wrong:</strong> {active.problem}
          </p>
          <p className="mt-2.5 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-domain-4)]">Practical fix:</strong> {active.fix}
          </p>

          <div className="mt-4 border-t border-[var(--color-border-subtle)] pt-3.5">
            <p className="mb-2.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              {active.metricLabel}
            </p>
            <div className="flex flex-col gap-2.5">
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-[var(--color-text-muted)]">{active.badLabel}</span>
                  <span className="font-mono font-semibold text-[#c45c5c]">{active.badText}</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div className="h-full rounded-full bg-[#c45c5c]" style={{ width: `${active.badPct}%` }} />
                </div>
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-[var(--color-text-muted)]">{active.goodLabel}</span>
                  <span className="font-mono font-semibold text-[var(--color-domain-4)]">{active.goodText}</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div className="h-full rounded-full bg-[#4aaa80]" style={{ width: `${active.goodPct}%` }} />
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
