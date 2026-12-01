import { useMemo, useState } from 'react';
import { drawBootstrapBag } from '@lib/utils/randomForest';

const TOTAL_ROWS = 12;

export function BootstrapBaggingLab() {
  const [bagSeed, setBagSeed] = useState(1);

  const { counts, oobIndices } = useMemo(() => drawBootstrapBag(TOTAL_ROWS, bagSeed), [bagSeed]);
  const inBagUnique = TOTAL_ROWS - oobIndices.length;
  const oobPct = Math.round((oobIndices.length / TOTAL_ROWS) * 100);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Bootstrap Bagging &amp; Free Out-of-Bag (OOB) Validation
          </span>
        </div>

        <button
          type="button"
          onClick={() => setBagSeed((s) => (s % 6) + 1)}
          className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
        >
          Draw Next Bootstrap Bag (Tree #{bagSeed})
        </button>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
          {counts.map((c, idx) => {
            const isOob = c === 0;
            return (
              <div
                key={idx}
                className={`rounded-[var(--radius-md)] border p-2.5 text-center transition-colors ${
                  isOob
                    ? 'border-[#d4904a] bg-[#d4904a]/15'
                    : 'border-[var(--color-domain-4)]/40 bg-[#4aaa80]/10'
                }`}
              >
                <span className="block font-mono text-xs font-bold text-[var(--color-text)]">
                  Row #{idx + 1}
                </span>
                <span
                  className={`mt-1 inline-block rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                    isOob
                      ? 'bg-[#d4904a]/25 text-[#d4904a]'
                      : 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
                  }`}
                >
                  {isOob ? 'OOB (0x)' : `In Bag (${c}x)`}
                </span>
              </div>
            );
          })}
        </div>

        <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-3 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Bag Size (With Replacement)</span>
            <p className="mt-1 font-mono font-bold text-[var(--color-text)]">12 draws ({inBagUnique} unique rows)</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[#d4904a]/40 bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[#d4904a]">Left Out-of-Bag (OOB)</span>
            <p className="mt-1 font-mono font-bold text-[#d4904a]">{oobIndices.length} rows ({oobPct}%)</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Theoretical OOB Average</span>
            <p className="mt-1 font-mono font-bold text-[var(--color-text)]">e⁻¹ ≈ 36.8% untouched</p>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Each tree draws <strong>12 rows with replacement</strong>, so some rows appear 2x or 3x while roughly <strong>36.8%</strong> never get picked at all. Because Tree #{bagSeed} has never seen those gold <strong>Out-of-Bag</strong> rows during training, we can immediately grade Tree #{bagSeed} on them for a built-in validation score (`oob_score=True`)!
        </p>
      </div>
    </div>
  );
}
