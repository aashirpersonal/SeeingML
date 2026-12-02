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
  const similarityPct = mode === 'bagging' ? 86 : 28;
  const wobbleDropPct = mode === 'bagging' ? 14 : 71;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Random Forests Hide Columns at Every Split
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose column selection mode"
        >
          <button
            type="button"
            aria-pressed={mode === 'bagging'}
            onClick={() => setMode('bagging')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'bagging'
                ? 'bg-[var(--color-domain-5)] font-semibold text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Plain Bagging (All 6 Columns)
          </button>
          <button
            type="button"
            aria-pressed={mode === 'rf'}
            onClick={() => setMode('rf')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'rf'
                ? 'bg-[var(--color-accent)] font-semibold text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Random 2-of-6 Columns
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="text-[var(--color-text-muted)]">
            Compare the top split chosen by 5 trees trained on the same 6-column loan table:
          </span>
          <span
            className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
              mode === 'bagging'
                ? 'bg-[var(--color-domain-5)]/20 text-[var(--color-domain-5)]'
                : 'bg-[var(--color-domain-4)]/20 text-[var(--color-domain-4)]'
            }`}
          >
            {mode === 'bagging' ? '5 of 5 trees clone Debt Ratio!' : '5 unique top splits across the forest!'}
          </span>
        </div>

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
                  className={`mt-2 rounded px-2 py-1.5 font-semibold transition-colors ${
                    isClonedRoot
                      ? 'border border-[var(--color-domain-5)]/50 bg-[var(--color-domain-5)]/15 text-[var(--color-domain-5)]'
                      : 'border border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/12 text-[var(--color-domain-4)]'
                  }`}
                >
                  {t.root}
                </div>

                <svg viewBox="0 0 80 18" className="mx-auto my-0.5 h-4 w-16" aria-hidden="true">
                  <line x1="40" y1="0" x2="18" y2="16" stroke="var(--color-border)" strokeWidth="1.5" />
                  <line x1="40" y1="0" x2="62" y2="16" stroke="var(--color-border)" strokeWidth="1.5" />
                </svg>

                <div className="grid grid-cols-2 gap-1 text-[10px] leading-tight text-[var(--color-text-muted)]">
                  <span className="rounded bg-[var(--color-bg-elevated)] px-1 py-1">{t.childL}</span>
                  <span className="rounded bg-[var(--color-bg-elevated)] px-1 py-1">{t.childR}</span>
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              How Similar the Trees Are
            </span>
            <div
              className={`mt-1 font-mono text-sm font-bold sm:text-base ${
                mode === 'bagging' ? 'text-[var(--color-domain-5)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {mode === 'bagging' ? '86% Similar (Near-identical clones)' : '28% Similar (Genuinely diverse experts)'}
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  mode === 'bagging' ? 'bg-[var(--color-domain-5)]' : 'bg-[var(--color-domain-4)]'
                }`}
                style={{ width: `${similarityPct}%` }}
              />
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Error Wobble Drop (100 Trees)
            </span>
            <div
              className={`mt-1 font-mono text-sm font-bold sm:text-base ${
                mode === 'bagging' ? 'text-[var(--color-domain-5)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {mode === 'bagging' ? 'Only 14% less error wobble' : '71% less error wobble!'}
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className={`h-full rounded-full transition-all duration-300 ${
                  mode === 'bagging' ? 'bg-[var(--color-domain-5)]' : 'bg-[var(--color-domain-4)]'
                }`}
                style={{ width: `${wobbleDropPct}%` }}
              />
            </div>
          </div>
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'bagging'
            ? 'Problem: When every tree sees all 6 columns at every split, one superstar clue (Debt Ratio) wins the top split in every single tree! Asking 100 near-identical clones to vote barely cancels out their shared mistakes (only 14% less error wobble).'
            : 'Fixed! At every split, each tree only peeks at 2 random columns out of 6. Temporarily hiding Debt Ratio forces other trees to unlock patterns in Credit Score, Savings, and Income. Diverse experts drop tree similarity from 86% to 28% and cut error wobble by 71%!'}
        </div>
      </div>
    </div>
  );
}
