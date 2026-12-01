import { useState } from 'react';

const BAGGING_TREES = [
  { id: 'Tree 1', root: 'Debt Ratio', childL: 'Late Bills', childR: 'Credit Score' },
  { id: 'Tree 2', root: 'Debt Ratio', childL: 'Late Bills', childR: 'Credit Score' },
  { id: 'Tree 3', root: 'Debt Ratio', childL: 'Income', childR: 'Credit Score' },
  { id: 'Tree 4', root: 'Debt Ratio', childL: 'Late Bills', childR: 'Savings' },
  { id: 'Tree 5', root: 'Debt Ratio', childL: 'Late Bills', childR: 'Credit Score' },
] as const;

const RF_TREES = [
  { id: 'Tree 1', root: 'Debt Ratio', childL: 'Savings', childR: 'Tenure' },
  { id: 'Tree 2', root: 'Credit Score', childL: 'Late Bills', childR: 'Income' },
  { id: 'Tree 3', root: 'Late Bills', childL: 'Income', childR: 'Savings' },
  { id: 'Tree 4', root: 'Income', childL: 'Credit Score', childR: 'Debt Ratio' },
  { id: 'Tree 5', root: 'Savings', childL: 'Tenure', childR: 'Late Bills' },
] as const;

export function FeatureSubsamplingLab() {
  const [mode, setMode] = useState<'bagging' | 'rf'>('bagging');
  const trees = mode === 'bagging' ? BAGGING_TREES : RF_TREES;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Random Forests Hide Columns at Every Split (max_features)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose feature selection mode">
          <button
            type="button"
            aria-pressed={mode === 'bagging'}
            onClick={() => setMode('bagging')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'bagging' ? 'bg-[#d4904a] text-[#1c1714]' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Plain Bagging (All Columns)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'rf'}
            onClick={() => setMode('rf')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'rf' ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Random Forest (√p Subset)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-5">
          {trees.map((t) => {
            const isClonedRoot = t.root === 'Debt Ratio' && mode === 'bagging';
            return (
              <div
                key={t.id}
                className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 text-center text-xs"
              >
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  {t.id}
                </span>
                <div
                  className={`mt-2 rounded px-2 py-1.5 font-semibold ${
                    isClonedRoot
                      ? 'border border-[#d4904a]/50 bg-[#d4904a]/15 text-[#d4904a]'
                      : 'border border-[var(--color-domain-4)]/40 bg-[#4aaa80]/12 text-[var(--color-domain-4)]'
                  }`}
                >
                  {t.root}
                </div>
                <div className="my-1 text-[10px] text-[var(--color-text-subtle)]">↙ ↘</div>
                <div className="grid grid-cols-2 gap-1 text-[10px] text-[var(--color-text-muted)]">
                  <span className="truncate rounded bg-[var(--color-bg-elevated)] px-1 py-1">{t.childL}</span>
                  <span className="truncate rounded bg-[var(--color-bg-elevated)] px-1 py-1">{t.childR}</span>
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Pairwise Tree Correlation (ρ)
            </span>
            <p className={`mt-1 font-mono text-base font-bold ${mode === 'bagging' ? 'text-[#d4904a]' : 'text-[var(--color-domain-4)]'}`}>
              {mode === 'bagging' ? 'ρ = 0.86 (Near-identical clones)' : 'ρ = 0.28 (Genuinely diverse experts)'}
            </p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Ensemble Variance Drop (100 Trees)
            </span>
            <p className={`mt-1 font-mono text-base font-bold ${mode === 'bagging' ? 'text-[#d4904a]' : 'text-[var(--color-domain-4)]'}`}>
              {mode === 'bagging' ? 'Only -14% variance reduction' : '-71% variance reduction!'}
            </p>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'bagging'
            ? 'When every tree sees ALL 6 columns at every split, one superstar predictor ("Debt Ratio") wins the root split in every single tree! Asking 100 near-identical clones for a vote barely cancels out their shared mistakes.'
            : 'Random Forests add a clever second source of randomness: at EVERY split, each tree only peeks at a random √p subset of columns! Temporarily hiding "Debt Ratio" forces other trees to unlock signal in Credit Score, Savings, and Income, decorrelating the forest and slashing variance.'}
        </p>
      </div>
    </div>
  );
}
