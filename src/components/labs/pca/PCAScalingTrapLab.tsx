import { useState } from 'react';

export function PCAScalingTrapLab() {
  const [scaled, setScaled] = useState(false);

  const loadings = scaled
    ? [
        { name: 'Annual Income (£)', share: 38, color: 'var(--color-accent)' },
        { name: 'Floor Area (m²)', share: 36, color: '#4aaa80' },
        { name: 'Bedrooms (count)', share: 26, color: '#d4904a' },
      ]
    : [
        { name: 'Annual Income (£25k to £120k)', share: 99.8, color: '#c45c5c' },
        { name: 'Floor Area (35 to 140 m²)', share: 0.19, color: '#4aaa80' },
        { name: 'Bedrooms (1 to 4)', share: 0.01, color: '#d4904a' },
      ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Unscaled Units Hijack PC1 Completely
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle scaling before PCA">
          <button
            type="button"
            aria-pressed={!scaled}
            onClick={() => setScaled(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !scaled ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Broken: Raw Unscaled Units
          </button>
          <button
            type="button"
            aria-pressed={scaled}
            onClick={() => setScaled(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scaled ? 'bg-[#4aaa80] text-[#1c1714]' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Safe: StandardScaler Before PCA
          </button>
        </div>
      </div>

      <div className="space-y-3 p-5">
        <p className="text-xs font-medium text-[var(--color-text)]">
          What makes up Principal Component 1 (PC1)?
        </p>
        {loadings.map((l) => (
          <div key={l.name} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--color-text)]">{l.name}</span>
              <span className="font-mono font-bold text-[var(--color-text)]">{l.share}% of PC1</span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full transition-all duration-200"
                style={{ width: `${Math.max(1.5, l.share)}%`, backgroundColor: l.color }}
              />
            </div>
          </div>
        ))}

        <p aria-live="polite" className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {scaled
            ? 'After StandardScaler puts every column on equal unit variance (SD = 1), PC1 genuinely captures the shared "overall household size & wealth" signal across all three features!'
            : 'Because PCA chases raw variance, £25,000 to £120,000 has a billion times larger squared variance than 1 to 4 bedrooms. Unscaled PCA simply hands you back the Income column disguised as PC1!'}
        </p>
      </div>
    </div>
  );
}
