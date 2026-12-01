import { useState } from 'react';

// 8 correlated housing features compressed into 8 orthogonal PCA components
const PC_SHARES = [46, 24, 13, 7, 4, 3, 2, 1] as const;

export function PCAScreeVarianceLab() {
  const [keepK, setKeepK] = useState(3);

  const retained = PC_SHARES.slice(0, keepK).reduce((a, b) => a + b, 0);
  const droppedCols = PC_SHARES.length - keepK;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Scree Plot (How Many Components to Keep?)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-domain-4)]">
          Retained: <strong>{retained}%</strong> ({keepK}/8 columns)
        </span>
      </div>

      <div className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
          <span>Click any bar (PC1 to PC8) to choose your cutoff:</span>
          <span className="font-mono">
            Dropped: <strong className="text-[var(--color-text)]">{droppedCols} noisy axes</strong>
          </span>
        </div>

        {/* Clickable Scree Bars */}
        <div className="grid grid-cols-8 items-end gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 pb-3 pt-6" style={{ height: '190px' }}>
          {PC_SHARES.map((pct, idx) => {
            const pcNum = idx + 1;
            const kept = pcNum <= keepK;
            const barHeightPct = Math.max(8, Math.round((pct / 50) * 100));
            return (
              <button
                key={pcNum}
                type="button"
                aria-pressed={pcNum === keepK}
                onClick={() => setKeepK(pcNum)}
                className="group flex h-full cursor-pointer flex-col items-center justify-end gap-1.5 focus-visible:outline-[2px] focus-visible:outline-[var(--color-accent)]"
              >
                <span className={`font-mono text-[10px] font-semibold ${kept ? 'text-[var(--color-text)]' : 'text-[var(--color-text-subtle)]'}`}>
                  {pct}%
                </span>
                <div
                  className={`w-full rounded-t-[5px] transition-all duration-150 ${
                    kept ? 'bg-[var(--color-accent)]' : 'bg-[var(--color-border)] opacity-50 group-hover:opacity-80'
                  }`}
                  style={{ height: `${barHeightPct}%` }}
                />
                <span className={`font-mono text-[10px] ${pcNum === keepK ? 'font-bold text-[var(--color-accent-text)]' : 'text-[var(--color-text-subtle)]'}`}>
                  PC{pcNum}
                </span>
              </button>
            );
          })}
        </div>

        {/* Cumulative Meter */}
        <div className="mt-4">
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--color-text)]">Cumulative Information Preserved</span>
            <span className="font-mono font-bold text-[var(--color-domain-4)]">{retained}%</span>
          </div>
          <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div className="h-full rounded-full bg-[#4aaa80] transition-all duration-150" style={{ width: `${retained}%` }} />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {keepK === 3
            ? 'Classic scree elbow at k = 3! Compressing 8 housing columns down to just 3 orthogonal components keeps 83% of all variance while shedding 5 mostly-redundant axes.'
            : keepK <= 2
              ? `Aggressive compression (${keepK} axis${keepK > 1 ? 'es' : ''}, ${retained}% retained): great for 2D scatter plots, though you drop ${100 - retained}% of finer nuance.`
              : `Keeping ${keepK} components retains ${retained}% of total variance (cutting ${droppedCols} trailing tail axes).`}
        </p>
      </div>
    </div>
  );
}
