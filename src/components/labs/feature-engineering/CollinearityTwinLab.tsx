import { useState } from 'react';

// Precomputed realistic OLS weight swings across 4 slightly different training samples
// when both Area (m²) and its r=0.998 twin Area (sq ft) are included vs Area alone.
const SAMPLES_TWIN = [
  { label: 'Sample 1', wSqm: 142, wSqft: -12.8 },
  { label: 'Sample 2', wSqm: -96, wSqft: 9.3 },
  { label: 'Sample 3', wSqm: 218, wSqft: -19.9 },
  { label: 'Sample 4', wSqm: -164, wSqft: 15.6 },
];

const SAMPLES_CLEAN = [
  { label: 'Sample 1', wSqm: 4.1 },
  { label: 'Sample 2', wSqm: 3.9 },
  { label: 'Sample 3', wSqm: 4.2 },
  { label: 'Sample 4', wSqm: 4.0 },
];

export function CollinearityTwinLab() {
  const [withTwin, setWithTwin] = useState(true);
  const [sampleIdx, setSampleIdx] = useState(0);

  const twin = SAMPLES_TWIN[sampleIdx % SAMPLES_TWIN.length];
  const clean = SAMPLES_CLEAN[sampleIdx % SAMPLES_CLEAN.length];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Redundant Twin Columns Scramble Model Weights
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle redundant twin column">
          <button
            type="button"
            aria-pressed={withTwin}
            onClick={() => setWithTwin(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              withTwin ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Both Twins (m² + sq ft)
          </button>
          <button
            type="button"
            aria-pressed={!withTwin}
            onClick={() => setWithTwin(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !withTwin ? 'bg-[#4aaa80] text-[#1c1714]' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Drop Redundant Twin (m² Only)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Learned Weight on Floor Area (m²)
            </p>
            <p
              className={`mt-1 font-mono text-2xl font-bold ${
                withTwin ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {withTwin ? `${twin.wSqm > 0 ? '+' : ''}£${twin.wSqm}k / m²` : `+£${clean.wSqm.toFixed(1)}k / m²`}
            </p>
            <p className="mt-1 text-xs text-[var(--color-text-muted)]">
              {withTwin
                ? 'Swings wildly from negative to +£218k on tiny data nudges!'
                : 'Rock-solid around the true £4.0k per m² across every sample!'}
            </p>
          </div>

          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Learned Weight on Floor Area (sq ft)
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#d4904a]">
              {withTwin ? `${twin.wSqft > 0 ? '+' : ''}£${twin.wSqft}k / sq ft` : 'Dropped (Clean!)'}
            </p>
            <p className="mt-1 text-xs text-[var(--color-text-muted)]">
              {withTwin
                ? 'Opposing giant weight cancels out m² (VIF > 200!).'
                : 'Zero collinearity. Every remaining weight has an honest real-world meaning.'}
            </p>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            onClick={() => setSampleIdx((i) => (i + 1) % 4)}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
          >
            Retrain on Slightly Different Sample ({twin.label})
          </button>

          <span className="font-mono text-xs text-[var(--color-text-subtle)]">
            Correlation between m² &amp; sq ft: r = 0.998
          </span>
        </div>
      </div>
    </div>
  );
}
