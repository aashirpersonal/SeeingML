import { useMemo, useState } from 'react';
import { drawBootstrapBag } from '@lib/utils/randomForest';

const TOTAL_ROWS = 12;

export function BootstrapBaggingLab() {
  const [bagSeed, setBagSeed] = useState(1);

  const { counts, oobIndices } = useMemo(() => drawBootstrapBag(TOTAL_ROWS, bagSeed), [bagSeed]);
  const inBagUnique = TOTAL_ROWS - oobIndices.length;
  const oobPct = Math.round((oobIndices.length / TOTAL_ROWS) * 100);
  const maxRepeats = Math.max(...counts);
  const nextTree = (bagSeed % 6) + 1;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Bootstrap Bagging &amp; Free Out-of-Bag (OOB) Validation
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 font-mono text-xs font-semibold text-[var(--color-text)]">
            Showing Tree #{bagSeed}
          </span>
          <button
            type="button"
            onClick={() => setBagSeed(nextTree)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
          >
            Draw Tree #{nextTree} →
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-3 text-xs text-[var(--color-text-muted)]">
          Each tree pulls <strong>12 marbles (rows) with replacement</strong> from your 12-row table. Green dots show how many copies landed in Tree #{bagSeed}&apos;s bag; amber cards were skipped completely.
        </div>

        <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
          {counts.map((c, idx) => {
            const isOob = c === 0;
            return (
              <div
                key={idx}
                className={`rounded-[var(--radius-md)] border p-2.5 text-center transition-colors ${
                  isOob
                    ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)]/15'
                    : 'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10'
                }`}
              >
                <span className="block font-mono text-xs font-bold text-[var(--color-text)]">
                  Row #{idx + 1}
                </span>

                <div className="mt-1.5 flex min-h-[12px] items-center justify-center gap-1" aria-hidden="true">
                  {isOob ? (
                    <span className="h-2.5 w-2.5 rounded-full border border-dashed border-[var(--color-domain-5)]" />
                  ) : (
                    Array.from({ length: c }).map((_, dotIdx) => (
                      <span key={dotIdx} className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" />
                    ))
                  )}
                </div>

                <span
                  className={`mt-1.5 inline-block rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                    isOob
                      ? 'bg-[var(--color-domain-5)]/20 text-[var(--color-domain-5)]'
                      : 'bg-[var(--color-domain-4)]/20 text-[var(--color-domain-4)]'
                  }`}
                >
                  {isOob ? 'OOB (0x)' : `In Bag (${c}x)`}
                </span>
              </div>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Bag Size (With Replacement)</span>
            <div className="mt-1 font-mono font-bold text-[var(--color-text)]">12 draws ({inBagUnique} unique rows)</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-5)]/40 bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-domain-5)]">Left Out-of-Bag (OOB)</span>
            <div className="mt-1 font-mono font-bold text-[var(--color-domain-5)]">
              {oobIndices.length} rows ({oobPct}%)
            </div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Typical Skipped Share</span>
            <div className="mt-1 font-mono font-bold text-[var(--color-text)]">~36.8% skipped on average</div>
          </div>
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          For <strong>Tree #{bagSeed}</strong>, drawing <strong>12 rows with replacement</strong> picked {inBagUnique} unique rows (up to {maxRepeats}x for repeat draws) and left <strong>{oobIndices.length} amber Out-of-Bag rows ({oobPct}%)</strong> untouched. Because Tree #{bagSeed} never trained on those skipped rows, we can immediately grade Tree #{bagSeed} on them for a free built-in Out-of-Bag score!
        </div>
      </div>
    </div>
  );
}
