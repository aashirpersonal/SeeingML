import { useState } from 'react';

export function SilentBugsLab() {
  const [bug, setBug] = useState<'duplicates' | 'units' | 'sentinels'>('duplicates');

  const details = {
    duplicates: {
      title: 'Duplicate Rows Leaking Across Train & Test',
      example: 'Same customer application exported twice: Row #142 (Train) & Row #891 (Test)',
      damage: 'Model memorizes exact duplicate rows and reports a fake 95% test score (+13% mirage) before dropping to 82% live.',
      fix: 'Deduplicate strictly on entity/transaction keys BEFORE splitting into Train, Validation, and Test.',
      fakeScore: '95% (Leakage!)',
      realScore: '82% (Honest)',
    },
    units: {
      title: 'Mixed Measurement Units in One Column',
      example: 'UK warehouse logs parcel weight in kg (2.4), US branch logs in lbs (5.3) in the same column',
      damage: 'Same physical box looks 2.2x heavier depending on branch, silently splitting the feature distribution into two false clusters.',
      fix: 'Enforce strict schema & unit checks at ingestion, and inspect histograms split by data source.',
      fakeScore: '±£14 miss',
      realScore: '±£4 miss after fix',
    },
    sentinels: {
      title: 'Hidden Sentinel Codes (-999 or 0) Disguised as Numbers',
      example: 'Legacy hospital form writes -999 for unknown cholesterol and 0 for missing blood pressure',
      damage: 'The model treats -999 as an extreme medical measurement instead of missing data, wrecking both Mean and slope weights.',
      fix: 'Inspect min/max values and value counts of every numeric column, converting sentinel codes to real NaN first.',
      fakeScore: 'Mean: -84 mg/dL!',
      realScore: 'Mean: 196 mg/dL',
    },
  }[bug];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Three Silent Data Bugs That Crash Real Models
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose silent data bug">
          {[
            { id: 'duplicates' as const, label: '1. Duplicate Rows' },
            { id: 'units' as const, label: '2. Mixed Units (kg/lbs)' },
            { id: 'sentinels' as const, label: '3. Hidden -999 Codes' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={bug === opt.id}
              onClick={() => setBug(opt.id)}
              className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                bug === opt.id
                  ? 'border-[#c45c5c] bg-[#c45c5c] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[var(--color-text)]">{details.title}</h3>
            <div className="flex items-center gap-3 font-mono text-[11px]">
              <span className="text-[var(--color-domain-6)]">Before: {details.fakeScore}</span>
              <span className="text-[var(--color-domain-4)]">After: {details.realScore}</span>
            </div>
          </div>
          <p className="mt-2 rounded-[var(--radius-sm)] bg-[var(--color-bg-subtle)] px-3 py-2 font-mono text-[11px] text-[var(--color-accent-text)]">
            {details.example}
          </p>
          <p className="mt-3 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Why it hurts:</strong> {details.damage}
          </p>
          <p className="mt-1.5 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-domain-4)]">Clean fix:</strong> {details.fix}
          </p>
        </div>
      </div>
    </div>
  );
}
