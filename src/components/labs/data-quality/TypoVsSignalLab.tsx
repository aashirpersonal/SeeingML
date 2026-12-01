import { useState } from 'react';

interface CaseItem {
  readonly id: string;
  readonly badge: string;
  readonly record: string;
  readonly verdict: string;
  readonly action: string;
  readonly wrongMove: string;
  readonly tone: 'danger' | 'keep' | 'cap';
}

const CASES: readonly CaseItem[] = [
  {
    id: 'typo',
    badge: 'Data-Entry Typo',
    record: 'Patient Age: 240 years (recorded during hospital intake)',
    verdict: 'Physically impossible measurement error.',
    action: 'Fix from source records if possible, or replace with NaN and impute cleanly.',
    wrongMove: 'Leaving 240 inside linear regression tilts the entire age slope for every real patient.',
    tone: 'danger',
  },
  {
    id: 'vip',
    badge: 'Real High-Value Signal',
    record: 'Fraud Alert: £18,500 overseas card transfer at 3:14 AM',
    verdict: 'Genuine extreme event, NOT an error!',
    action: 'KEEP IT! In fraud, anomaly detection, and VIP spending, outliers ARE the exact signal you are trying to predict.',
    wrongMove: 'Blindly running "drop everything above 3 SD" deletes the very frauds your bank pays you to catch.',
    tone: 'keep',
  },
  {
    id: 'heavy-tail',
    badge: 'Noisy Legitimate Heavy Tail',
    record: 'Delivery Duration: 195 minutes (freak motorway closure during storm)',
    verdict: 'Real event, yet too rare to dominate everyday ETA predictions.',
    action: 'Winsorise (cap at the 99th percentile, e.g. 90 min), apply log transform, or train with an outlier-calm Huber loss.',
    wrongMove: 'Unclipped squared error lets one snowstorm ruin dry-weather delivery estimates.',
    tone: 'cap',
  },
];

export function TypoVsSignalLab() {
  const [selectedId, setSelectedId] = useState('typo');
  const active = CASES.find((c) => c.id === selectedId) ?? CASES[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Never Delete Outliers Blindly (Typo vs. Real Signal)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose real-world outlier case">
          {CASES.map((c) => {
            const activeBtn = c.id === selectedId;
            return (
              <button
                key={c.id}
                type="button"
                aria-pressed={activeBtn}
                onClick={() => setSelectedId(c.id)}
                className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                  activeBtn
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {c.badge}
              </button>
            );
          })}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <p className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
            {active.record}
          </p>
          <p className="mt-2 text-sm font-semibold text-[var(--color-text)]">{active.verdict}</p>

          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="rounded-[var(--radius-md)] border border-[#4aaa80]/45 bg-[#4aaa80]/10 p-3 text-xs">
              <p className="font-semibold text-[var(--color-domain-4)]">Right Engineering Move</p>
              <p className="mt-1 leading-relaxed text-[var(--color-text-muted)]">{active.action}</p>
            </div>
            <div className="rounded-[var(--radius-md)] border border-[#c45c5c]/45 bg-[#c45c5c]/10 p-3 text-xs">
              <p className="font-semibold text-[var(--color-domain-6)]">Costly Mistake</p>
              <p className="mt-1 leading-relaxed text-[var(--color-text-muted)]">{active.wrongMove}</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
