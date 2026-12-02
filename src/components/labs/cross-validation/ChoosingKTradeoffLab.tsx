import { useState } from 'react';

interface KOption {
  readonly id: '2' | '5' | '10' | 'loocv';
  readonly label: string;
  readonly subLabel: string;
  readonly sliceCount: number;
  readonly trainPct: number;
  readonly trainLabel: string;
  readonly stripSummary: string;
  readonly fits: string;
  readonly harshnessLevel: number; // 0..100 (lower is better)
  readonly computeCost: number; // 0..100 (lower is faster)
  readonly verdict: string;
}

const OPTIONS: readonly KOption[] = [
  {
    id: '2',
    label: '2-Fold',
    subLabel: '2 big halves',
    sliceCount: 2,
    trainPct: 50,
    trainLabel: '50% of rows',
    stripSummary: '2 equal halves: 20 rows train (50%), 20 rows take the exam each round.',
    fits: '2 models',
    harshnessLevel: 78,
    computeCost: 12,
    verdict:
      'Very fast (only 2 trainings), yet each round trains on just 50% of your rows. Because half the table is missing during training, the score looks noticeably too harsh compared to retraining on 100% of your data.',
  },
  {
    id: '5',
    label: '5-Fold (Default)',
    subLabel: '5 equal slices',
    sliceCount: 5,
    trainPct: 80,
    trainLabel: '80% of rows',
    stripSummary: '5 equal slices: 32 rows train (80%), 8 rows take the exam each round.',
    fits: '5 models',
    harshnessLevel: 26,
    computeCost: 30,
    verdict:
      'The industry workhorse. Each round trains on 80% of your rows, keeping the score estimate honest and steady while only paying for 5 model trainings.',
  },
  {
    id: '10',
    label: '10-Fold (Gold Standard)',
    subLabel: '10 equal slices',
    sliceCount: 10,
    trainPct: 90,
    trainLabel: '90% of rows',
    stripSummary: '10 equal slices: 36 rows train (90%), 4 rows take the exam each round.',
    fits: '10 models',
    harshnessLevel: 14,
    computeCost: 52,
    verdict:
      'Widely recommended for standard spreadsheet tables of 200 to 20,000 rows: each round trains on 90% of your data, giving a very accurate, steady estimate without blowing up compute time.',
  },
  {
    id: 'loocv',
    label: 'Leave-One-Out',
    subLabel: 'Leave 1 row out each round',
    sliceCount: 40,
    trainPct: 98,
    trainLabel: 'Every row except 1',
    stripSummary:
      '40 razor-thin slices: every row except 1 trains (39 rows), leaving 1 single row out each round.',
    fits: '1 model per row (e.g. 1,000+)',
    harshnessLevel: 5,
    computeCost: 98,
    verdict:
      'Leave 1 row out each round: each model trains on every row except 1, so the score does not look artificially harsh. The catch is cost (1 full model training per row) and surprisingly jumpy fold scores because every training round looks almost identical.',
  },
];

export function ChoosingKTradeoffLab() {
  const [selectedId, setSelectedId] = useState<KOption['id']>('5');
  const current = OPTIONS.find((o) => o.id === selectedId) ?? OPTIONS[1];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Choosing K (Accuracy vs. Compute Cost)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Models trained: <strong className="text-[var(--color-text)]">{current.fits}</strong>
        </span>
      </div>

      {/* Selector buttons + visual fold-count strip + live bars */}
      <div className="space-y-4 p-5">
        <div
          className="grid grid-cols-2 gap-2 sm:grid-cols-4"
          role="group"
          aria-label="Compare number of cross-validation folds"
        >
          {OPTIONS.map((opt) => {
            const active = opt.id === selectedId;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedId(opt.id)}
                className={`flex min-h-[52px] cursor-pointer flex-col items-center justify-center rounded-[var(--radius-md)] border px-2.5 py-2 text-center transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                <span className="text-xs font-semibold leading-tight">{opt.label}</span>
                <span
                  className={`mt-0.5 text-[10px] leading-tight ${
                    active ? 'text-white/85' : 'text-[var(--color-text-subtle)]'
                  }`}
                >
                  {opt.subLabel}
                </span>
              </button>
            );
          })}
        </div>

        {/* Visual Fold-Count Strip */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[var(--color-text)]">
              How 1 round slices a 40-row table ({current.label}):
            </span>
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--color-text-muted)]">
              <span className="inline-flex items-center gap-1.5">
                <span
                  className="h-2.5 w-2.5 rounded-[2px] bg-[var(--color-accent)]"
                  aria-hidden="true"
                />
                <span>Train</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  className="h-2.5 w-2.5 rounded-[2px] border border-[var(--color-domain-5)]"
                  style={{
                    backgroundColor:
                      'color-mix(in srgb, var(--color-domain-5) 35%, var(--color-bg))',
                  }}
                  aria-hidden="true"
                />
                <span>Validation Exam</span>
              </span>
            </div>
          </div>

          <div
            className={`flex w-full items-stretch ${
              current.sliceCount === 40 ? 'gap-[1px] sm:gap-[2px]' : 'gap-1.5'
            }`}
            role="img"
            aria-label={`Visual fold strip showing ${current.sliceCount} slices for ${current.label}: ${current.stripSummary}`}
          >
            {Array.from({ length: current.sliceCount }, (_, idx) => {
              const isExam = idx === current.sliceCount - 1;
              return (
                <div
                  key={idx}
                  className={`flex h-7 min-w-0 flex-1 items-center justify-center rounded-[3px] font-mono text-[10px] font-semibold transition-all duration-200 ${
                    isExam
                      ? 'border border-[var(--color-domain-5)] text-[var(--color-text)]'
                      : 'bg-[var(--color-accent)] text-white'
                  }`}
                  style={
                    isExam
                      ? {
                          backgroundColor:
                            'color-mix(in srgb, var(--color-domain-5) 32%, var(--color-bg))',
                        }
                      : undefined
                  }
                >
                  {current.sliceCount <= 5
                    ? isExam
                      ? 'Exam'
                      : 'Train'
                    : current.sliceCount === 10
                      ? isExam
                        ? 'Ex'
                        : ''
                      : ''}
                </div>
              );
            })}
          </div>

          <div className="mt-2 text-[11px] text-[var(--color-text-subtle)]">
            {current.stripSummary}
          </div>
        </div>

        {/* 3 Live Visual Bars */}
        <div className="space-y-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div>
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[var(--color-text)]">
                Training Data Available per Round (Higher is closer to full model)
              </span>
              <span className="font-mono font-semibold text-[var(--color-domain-4)]">
                {current.trainLabel}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-200"
                style={{ width: `${current.trainPct}%` }}
              />
            </div>
          </div>

          <div>
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[var(--color-text)]">
                Score Looks Slightly Too Harsh (Lower is more accurate)
              </span>
              <span className="font-mono font-semibold text-[var(--color-domain-5)]">
                {current.harshnessLevel <= 20
                  ? 'Very Low'
                  : current.harshnessLevel <= 35
                    ? 'Low'
                    : 'High'}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[var(--color-domain-5)] transition-all duration-200"
                style={{ width: `${current.harshnessLevel}%` }}
              />
            </div>
          </div>

          <div>
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[var(--color-text)]">
                Compute Time &amp; Cost (Lower is faster)
              </span>
              <span className="font-mono font-semibold text-[var(--color-domain-6)]">
                {current.fits}
              </span>
            </div>
            <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div
                className="h-full rounded-full bg-[var(--color-domain-6)] transition-all duration-200"
                style={{ width: `${current.computeCost}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {/* Verdict */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {current.verdict}
        </div>
      </div>
    </div>
  );
}
