import { useState } from 'react';

interface CardLevel {
  readonly id: string;
  readonly label: string;
  readonly uniqueCount: number;
  readonly sparsityPct: string;
  readonly recommended: string;
  readonly reason: string;
}

const LEVELS: readonly CardLevel[] = [
  {
    id: 'low',
    label: 'Payment Method (4)',
    uniqueCount: 4,
    sparsityPct: '75%',
    recommended: 'One-Hot Encoding',
    reason: 'Just 3 to 4 clean columns. Fast, transparent, zero overfitting risk.',
  },
  {
    id: 'med',
    label: 'UK Postcode Area (120)',
    uniqueCount: 120,
    sparsityPct: '99.2%',
    recommended: 'Smoothed Target or Frequency Encoding',
    reason: '120 binary columns bloat linear models and starve tree splits. Target encoding compresses all 120 postcodes into 1 rich numeric column.',
  },
  {
    id: 'high',
    label: 'Street Names (15,000)',
    uniqueCount: 15000,
    sparsityPct: '99.99%',
    recommended: 'Out-of-Fold Target Encoding or Hashing',
    reason: 'One-Hot creates 15,000 mostly-zero columns (huge memory, instant overfitting). Target encoding with smoothing handles rare streets safely.',
  },
  {
    id: 'mega',
    label: 'Product / User IDs (250,000)',
    uniqueCount: 250000,
    sparsityPct: '99.9996%',
    recommended: 'Learned Neural Embeddings',
    reason: 'At hundreds of thousands of IDs, deep networks map each ID into a compact 16-to-64-number embedding vector that learns similarity automatically.',
  },
];

export function HighCardinalityLab() {
  const [selectedId, setSelectedId] = useState('low');
  const active = LEVELS.find((l) => l.id === selectedId) ?? LEVELS[0];
  const barPct = Math.min(100, Math.round((Math.log10(active.uniqueCount) / 5.5) * 100));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: When One-Hot Explodes (Cardinality Picker)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-domain-4)]">
          Best pick: <strong>{active.recommended}</strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Choose category cardinality">
          {LEVELS.map((lv) => (
            <button
              key={lv.id}
              type="button"
              aria-pressed={lv.id === selectedId}
              onClick={() => setSelectedId(lv.id)}
              className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                lv.id === selectedId
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {lv.label}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--color-text)]">
              One-Hot Columns Created (Log Scale)
            </span>
            <span className="font-mono font-bold text-[var(--color-domain-6)]">
              {active.uniqueCount.toLocaleString()} columns ({active.sparsityPct} zeros!)
            </span>
          </div>
          <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full transition-all duration-200"
              style={{
                width: `${Math.max(8, barPct)}%`,
                backgroundColor: active.uniqueCount > 50 ? '#c45c5c' : '#4aaa80',
              }}
            />
          </div>

          <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">{active.recommended}:</strong> {active.reason}
          </p>
        </div>
      </div>
    </div>
  );
}
