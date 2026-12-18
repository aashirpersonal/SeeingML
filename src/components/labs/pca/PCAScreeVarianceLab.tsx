import { useState } from 'react';

// 8 correlated housing features rotated into 8 perpendicular shadow axes
const PC_SHARES = [46, 24, 13, 7, 4, 3, 2, 1] as const;

export function PCAScreeVarianceLab() {
  const [keepK, setKeepK] = useState(3);

  const retained = PC_SHARES.slice(0, keepK).reduce((a, b) => a + b, 0);
  const droppedCols = PC_SHARES.length - keepK;

  const takeaway = `The first ${keepK} components retain ${retained}% of the variance. ${keepK===8 ? 'The final coordinate still separates these homes.' : 'These two homes collapse onto one point. Their only difference was along PC8.'}`;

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
              {droppedCols} {droppedCols === 1 ? 'axis' : 'axes'}
            </strong>
          </span>
        </div>

        {/* Visual slope guide */}
        <div className="mb-1.5 flex items-center justify-between px-1 text-[11px] text-[var(--color-text-subtle)]">
          <span>Larger variance</span>
          <span>Smaller variance</span>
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
            const barHeightPct = pct * 1.4;
            return (
              <button
                key={pcNum}
                type="button"
                aria-pressed={pcNum === keepK}
                aria-label={`${pct}% PC${pcNum} · Keep first ${pcNum} component${pcNum > 1 ? 's' : ''} (${cumHere}% total variance)`}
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
                  className={`w-full shrink-0 rounded-t-[2px] motion-safe:transition-all motion-safe:duration-150 ${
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

        <div className="mt-3 rounded-lg border border-[var(--color-border)] p-3 text-xs">
          <strong>Two homes with identical scores on PC1 to PC7</strong>
          <div className="my-3 grid grid-cols-2 gap-2">
            {['A · Insured','B · Uninsured'].map((name,i)=>
              <div key={name}>{name}
                <div className="mt-1 font-mono">PC8 · {keepK < 8 ? 'omitted' : i ? '−1' : '+1'}</div>
              </div>)}
          </div>
          <div className="relative my-1 h-12 rounded-md bg-[var(--color-bg)]" role="img"
            aria-label={keepK===8?'A and B have different scores on component eight':'A and B coincide after projection'}>
            <div className="absolute inset-x-3 top-1/2 border-t border-[var(--color-border)]"/>
            {['A','B'].map((label,i)=><span key={label}
              className="absolute grid h-6 w-6 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border border-[var(--color-accent)] bg-[var(--color-bg-elevated)] font-bold motion-safe:transition-all"
              style={{left:keepK===8?(i?'20%':'80%'):'50%',top:'50%'}}>{keepK===8 ? label:'AB'}</span>)}
          </div>
          <div className="flex flex-wrap gap-2 mt-2">
            {[7,8].map(k=><button className="min-h-10 rounded-md border border-[var(--color-border)] px-3 aria-pressed:border-[var(--color-accent)]" key={k} type="button" aria-pressed={keepK===k} onClick={()=>setKeepK(k)}>Keep {k}</button>)}
          </div>
        </div>
        {/* Cumulative Meter */}
        <div className="mt-4">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--color-text)]">
              Cumulative variance · 90% reference
            </span>
            <span className="font-mono font-bold text-[var(--color-domain-4)]">{retained}%</span>
          </div>
          <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-150"
              style={{ width: `${retained}%` }}
            />
            {/* 90% reference tick */}
            <div
              aria-hidden="true"
              className="absolute bottom-0 top-0 w-0.5 bg-[var(--color-text)] opacity-50"
              style={{ left: '90%' }}
              title="90% example target"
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
