import { useState } from 'react';

const ENGINES = [
  {
    id: 'xgboost',
    name: 'XGBoost',
    tagline: 'The Regularized All-Rounder (Chen & Guestrin, 2016)',
    growth: 'Depth-wise (balanced levels) with optional histogram mode',
    superpower: 'Uses both 1st-order gradients (g) and 2nd-order curvature (h) plus explicit L1/L2 penalties on leaf weights, and learns optimal paths for missing NaN values automatically.',
    bestFor: 'General tabular benchmarks, Kaggle competitions, finance & risk scoring where fine-grained regularization shines.',
    speedPct: 74,
    catPct: 68,
    regPct: 96,
  },
  {
    id: 'lightgbm',
    name: 'LightGBM',
    tagline: 'The Speed Demon for Huge Tables (Microsoft, 2017)',
    growth: 'Leaf-wise (always splits whichever single leaf cuts loss the most)',
    superpower: 'Buckets continuous columns into compact 256-bin histograms and skips near-zero gradients (GOSS), training 5x to 15x faster than classic exact trees on millions of rows.',
    bestFor: 'Massive tabular datasets (100k to 50M rows), real-time ranking, and rapid hyperparameter sweeps (watch max_depth / num_leaves on tiny datasets).',
    speedPct: 98,
    catPct: 78,
    regPct: 86,
  },
  {
    id: 'catboost',
    name: 'CatBoost',
    tagline: 'The Categorical & Low-Tuning Specialist (Yandex, 2018)',
    growth: 'Oblivious (symmetric) trees where every node at a depth shares one split rule',
    superpower: 'Ordered Target Statistics encode raw string categories (city, merchant, postcode) with zero target leakage, and symmetric trees act like built-in regularization with fast CPU inference.',
    bestFor: 'Category-heavy business tables (e-commerce, ad clicks, insurance) where you want top accuracy right out of the box with minimal tuning.',
    speedPct: 72,
    catPct: 98,
    regPct: 92,
  },
] as const;

export function ModernGbdtsLab() {
  const [selected, setSelected] = useState<string>('xgboost');
  const active = ENGINES.find((e) => e.id === selected) ?? ENGINES[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Inside the Big Three (XGBoost vs. LightGBM vs. CatBoost)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-3 gap-2" role="group" aria-label="Choose GBDT library">
          {ENGINES.map((e) => (
            <button
              key={e.id}
              type="button"
              aria-pressed={e.id === selected}
              onClick={() => setSelected(e.id)}
              className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                e.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {e.name}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className="text-sm font-bold text-[var(--color-text)]">{active.name}</h3>
            <span className="text-[11px] font-medium text-[var(--color-accent-text)]">{active.tagline}</span>
          </div>

          <p className="mt-2.5 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Tree growth style:</strong> {active.growth}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Secret weapon:</strong> {active.superpower}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-domain-4)]">Pick it when:</strong> {active.bestFor}
          </p>

          <div className="mt-4 grid grid-cols-1 gap-2.5 border-t border-[var(--color-border-subtle)] pt-3.5 sm:grid-cols-3">
            {[
              { label: 'Big-Data Speed', pct: active.speedPct },
              { label: 'Native Categoricals', pct: active.catPct },
              { label: 'Out-of-Box Regularization', pct: active.regPct },
            ].map((bar) => (
              <div key={bar.label}>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-[var(--color-text-muted)]">{bar.label}</span>
                  <span className="font-mono font-semibold text-[var(--color-text)]">{bar.pct}/100</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div className="h-full rounded-full bg-[var(--color-accent)] transition-all duration-300" style={{ width: `${bar.pct}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
