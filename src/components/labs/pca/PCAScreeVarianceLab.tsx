import { useState } from 'react';

// 8 correlated housing features rotated into 8 perpendicular shadow axes
const PC_SHARES = [46, 24, 13, 7, 4, 3, 2, 1] as const;

export function PCAScreeVarianceLab() {
  const [keepK, setKeepK] = useState(3);

  const retained = PC_SHARES.slice(0, keepK).reduce((a, b) => a + b, 0);
  const droppedCols = PC_SHARES.length - keepK;

  const takeaway =
    keepK === 3
      ? 'Classic scree elbow at the first 3 components! Compressing 8 housing columns down to just 3 perpendicular shadow axes keeps 83% of all variance while dropping 5 tiny noise axes.'
      : keepK === 4
        ? 'Right inside the common 85% to 95% target zone! Keeping the first 4 components preserves 90% of total variance while still cutting half the columns (4 tiny noise axes dropped).'
        : keepK <= 2
          ? `Heavy compression (first ${keepK} component${keepK > 1 ? 's' : ''}, ${retained}% kept): handy when you need a flat 1D or 2D chart, though you drop ${100 - retained}% of finer detail.`
          : keepK === 8
            ? 'Keeping all 8 components preserves 100% of total variance with zero compression (0 tiny noise axes dropped). Click PC3 or PC4 to see where the steep cliff flattens into tiny pebbles of noise.'
            : `Keeping the first ${keepK} components retains ${retained}% of total variance while dropping ${droppedCols} tiny noise ${droppedCols === 1 ? 'axis' : 'axes'}. Notice how little extra spread each late bar adds after the elbow.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Scree Plot (How Many Components to Keep?)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-domain-4)]">
          Retained: <strong>{retained}%</strong> ({keepK}/8 components)
        </span>
      </div>

      <div className="p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
          <span>Click any bar (PC1 to PC8) to move your cutoff:</span>
          <span className="font-mono">
            Dropped:{' '}
            <strong className="text-[var(--color-text)]">
              {droppedCols} tiny noise {droppedCols === 1 ? 'axis' : 'axes'}
            </strong>
          </span>
        </div>

        {/* Visual slope guide */}
        <div className="mb-1.5 flex items-center justify-between px-1 text-[11px] text-[var(--color-text-subtle)]">
          <span>Steep cliff (real signal)</span>
          <span>Flat gravel slope (tiny noise axes)</span>
        </div>

        {/* Clickable Scree Bars */}
        <div
          className="grid grid-cols-8 items-end gap-1.5 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 pb-3 pt-6 sm:gap-2 sm:px-4"
          style={{ height: '196px' }}
          role="group"
          aria-label="Scree plot bars for principal components 1 through 8"
        >
          {PC_SHARES.map((pct, idx) => {
            const pcNum = idx + 1;
            const kept = pcNum <= keepK;
            const cumHere = PC_SHARES.slice(0, pcNum).reduce((a, b) => a + b, 0);
            const barHeightPct = Math.max(8, Math.round((pct / 50) * 100));
            return (
              <button
                key={pcNum}
                type="button"
                aria-pressed={pcNum === keepK}
                aria-label={`Keep first ${pcNum} component${pcNum > 1 ? 's' : ''} (${pct}% here, ${cumHere}% total variance)`}
                onClick={() => setKeepK(pcNum)}
                className="group flex h-full min-h-[28px] cursor-pointer flex-col items-center justify-end gap-1.5 focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)]"
              >
                <span
                  className={`font-mono text-[10px] font-semibold ${
                    kept ? 'text-[var(--color-text)]' : 'text-[var(--color-text-subtle)]'
                  }`}
                >
                  {pct}%
                </span>
                <div
                  className={`w-full rounded-t-[5px] transition-all duration-150 ${
                    kept
                      ? 'bg-[var(--color-accent)]'
                      : 'bg-[var(--color-border)] opacity-50 group-hover:opacity-80'
                  }`}
                  style={{ height: `${barHeightPct}%` }}
                />
                <span
                  className={`font-mono text-[10px] ${
                    pcNum === keepK
                      ? 'font-bold text-[var(--color-accent-text)]'
                      : 'text-[var(--color-text-subtle)]'
                  }`}
                >
                  PC{pcNum}
                </span>
              </button>
            );
          })}
        </div>

        <div className="mt-1.5 flex items-center justify-between px-1 text-[11px] text-[var(--color-text-subtle)]">
          <span>Ranked perpendicular shadow axes (most spread to least)</span>
          <span>Bar height = share of total variance</span>
        </div>

        {/* Cumulative Meter */}
        <div className="mt-4">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--color-text)]">
              Cumulative Variance Preserved (target: 85% to 95%)
            </span>
            <span className="font-mono font-bold text-[var(--color-domain-4)]">{retained}%</span>
          </div>
          <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-150"
              style={{ width: `${retained}%` }}
            />
            {/* 85% reference tick */}
            <div
              aria-hidden="true"
              className="absolute bottom-0 top-0 w-0.5 bg-[var(--color-text)] opacity-50"
              style={{ left: '85%' }}
              title="85% retention guideline"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
