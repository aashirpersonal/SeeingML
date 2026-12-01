import { useState } from 'react';

const MODELS = [
  { name: 'K-Nearest Neighbours (KNN)', needs: true, why: 'Computes raw Euclidean distance between rows; large-unit columns drown out small ones.' },
  { name: 'Linear / Logistic (Ridge & Lasso)', needs: true, why: 'L1/L2 penalties punish weight size. Unscaled features receive unfairly harsh or tiny penalties.' },
  { name: 'Neural Networks & Deep Learning', needs: true, why: 'Gradient descent zigzags on unscaled inputs and activation functions saturate immediately.' },
  { name: 'PCA & K-Means Clustering', needs: true, why: 'Both maximise variance / shrink Euclidean distance; £500k house prices overwhelm 1–5 room counts.' },
  { name: 'Decision Trees & Random Forests', needs: false, why: 'Trees split one column at a time using thresholds (Salary > £50k). Multiplying a column by 1,000 never changes the split!' },
  { name: 'Gradient Boosted Trees (XGBoost / LightGBM)', needs: false, why: 'Rank-based tree splits depend only on sorted order, making them naturally invariant to monotonic scaling.' },
] as const;

export function WhichModelsNeedScalingLab() {
  const [filter, setFilter] = useState<'all' | 'needs' | 'free'>('all');
  const shown = MODELS.filter((m) =>
    filter === 'all' ? true : filter === 'needs' ? m.needs : !m.needs,
  );

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Which Models Need Scaling (and Which Don&apos;t)?
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Filter models by scaling requirement">
          {[
            { id: 'all' as const, label: 'All Models (6)' },
            { id: 'needs' as const, label: 'Must Scale (4)' },
            { id: 'free' as const, label: 'Scale-Invariant (2)' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={filter === opt.id}
              onClick={() => setFilter(opt.id)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                filter === opt.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 p-4 sm:grid-cols-2">
        {shown.map((m) => (
          <div
            key={m.name}
            className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs"
          >
            <div className="flex items-center justify-between gap-2">
              <strong className="text-[var(--color-text)]">{m.name}</strong>
              <span
                className={`shrink-0 rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                  m.needs
                    ? 'bg-[#d4904a]/20 text-[#d4904a]'
                    : 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
                }`}
              >
                {m.needs ? 'Needs Scaling' : 'Scale-Free'}
              </span>
            </div>
            <p className="mt-1.5 leading-relaxed text-[var(--color-text-muted)]">{m.why}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
