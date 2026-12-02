import { useState } from 'react';

interface FeatureShare {
  readonly name: string;
  readonly scaleNote: string;
  readonly share: number;
  readonly color: string;
}

export function PCAScalingTrapLab() {
  const [scaled, setScaled] = useState(false);

  const loadings: readonly FeatureShare[] = scaled
    ? [
        {
          name: 'Annual Income (£)',
          scaleNote: 'Rescaled: mean 0, spread (SD) = 1',
          share: 38,
          color: 'var(--color-accent)',
        },
        {
          name: 'Floor Area (m²)',
          scaleNote: 'Rescaled: mean 0, spread (SD) = 1',
          share: 36,
          color: 'var(--color-domain-4)',
        },
        {
          name: 'Bedrooms (count)',
          scaleNote: 'Rescaled: mean 0, spread (SD) = 1',
          share: 26,
          color: 'var(--color-domain-5)',
        },
      ]
    : [
        {
          name: 'Annual Income (£25,000 to £120,000)',
          scaleNote: 'Huge raw numbers -> massive variance (squared spread)',
          share: 99.8,
          color: 'var(--color-domain-6)',
        },
        {
          name: 'Floor Area (35 to 140 m²)',
          scaleNote: 'Medium raw numbers -> dwarfed by pounds',
          share: 0.19,
          color: 'var(--color-domain-4)',
        },
        {
          name: 'Bedrooms (1 to 4)',
          scaleNote: 'Tiny raw numbers -> practically invisible to PC1',
          share: 0.01,
          color: 'var(--color-domain-5)',
        },
      ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: scaled ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Unscaled Units Hijack PC1 Completely
          </span>
        </div>

        <div
          className="flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle feature rescaling before PCA"
        >
          <button
            type="button"
            aria-pressed={!scaled}
            onClick={() => setScaled(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !scaled
                ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Broken: Raw Unscaled Units
          </button>
          <button
            type="button"
            aria-pressed={scaled}
            onClick={() => setScaled(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scaled
                ? 'bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Fixed: Rescaled to Equal Spread (SD = 1)
          </button>
        </div>
      </div>

      <div className="space-y-3 p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-medium text-[var(--color-text)]">
            What makes up Principal Component 1 (PC1)?
          </span>
          <span className="font-mono text-[var(--color-text-subtle)]">
            {scaled ? 'Balanced across all 3 columns' : 'Income hijacks 99.8% of PC1'}
          </span>
        </div>

        {loadings.map((l) => (
          <div
            key={l.name}
            className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3"
          >
            <div className="mb-0.5 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[var(--color-text)]">{l.name}</span>
              <span className="font-mono font-bold text-[var(--color-text)]">{l.share}% of PC1</span>
            </div>
            <div className="mb-2 text-[11px] text-[var(--color-text-subtle)]">{l.scaleNote}</div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full transition-all duration-200"
                style={{ width: `${Math.max(1.5, l.share)}%`, backgroundColor: l.color }}
              />
            </div>
          </div>
        ))}

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {scaled
            ? 'After rescaling every column to equal spread (mean 0, SD = 1) using training data, no unit can bully the rest. PC1 genuinely blends all three features (38% Income, 36% Floor Area, 26% Bedrooms) into one shared "overall household size and wealth" axis!'
            : 'Because PCA chases raw variance (squared spread), £25,000 to £120,000 produces roughly a billion times larger squared spread than 1 to 4 bedrooms. Unscaled PCA simply hands you back the Income column disguised as PC1! Switch to Fixed above to rescale every column first.'}
        </div>
      </div>
    </div>
  );
}
