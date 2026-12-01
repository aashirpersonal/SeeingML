import { useId, useState } from 'react';

// Global city average luxury rate = 30%
const GLOBAL_PRIOR = 0.3;

const STREETS = [
  { name: 'Rare Mews (1 flat seen)', count: 1, rawRate: 1.0 },
  { name: 'Quiet Lane (5 flats seen)', count: 5, rawRate: 0.8 },
  { name: 'Busy High St (150 flats seen)', count: 150, rawRate: 0.62 },
] as const;

export function TargetEncodingSmoothingLab() {
  const [smoothingM, setSmoothingM] = useState(0);
  const mId = useId();

  const smoothVal = (count: number, rawRate: number) =>
    (count * rawRate + smoothingM * GLOBAL_PRIOR) / (count + smoothingM);

  const rareEncoded = Math.round(smoothVal(1, 1.0) * 100);
  const busyEncoded = Math.round(smoothVal(150, 0.62) * 100);

  const reaction =
    smoothingM === 0
      ? `Zero smoothing (m = 0): the tiny street with just 1 observed flat gets encoded as 100% luxury! That memorizes a single row and overfits badly on unseen flats. Slide Smoothing m up to 10!`
      : `With Smoothing m = ${smoothingM}, the 1-flat street gets pulled calmly toward the 30% city average (${rareEncoded}%), while the busy 150-flat street barely moves (${busyEncoded}%) because we have plenty of real evidence there.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Smoothed Target Encoding (Taming Rare Categories)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Citywide Prior: <strong className="text-[var(--color-text)]">30%</strong>
        </span>
      </div>

      <div className="space-y-3 p-5">
        {STREETS.map((st) => {
          const encodedPct = Math.round(smoothVal(st.count, st.rawRate) * 100);
          const rawPct = Math.round(st.rawRate * 100);
          return (
            <div key={st.name} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[var(--color-text)]">{st.name}</span>
                <span className="font-mono">
                  Raw: <span className="text-[var(--color-text-subtle)]">{rawPct}%</span> → Encoded:{' '}
                  <strong className={st.count === 1 && smoothingM === 0 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
                    {encodedPct}%
                  </strong>
                </span>
              </div>
              <div className="relative h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                {/* 30% city prior tick */}
                <div className="absolute bottom-0 top-0 z-10 w-0.5 bg-[#d4904a]" style={{ left: '30%' }} />
                <div
                  className="h-full rounded-full transition-all duration-150"
                  style={{
                    width: `${encodedPct}%`,
                    backgroundColor: st.count === 1 && smoothingM === 0 ? '#c45c5c' : '#4aaa80',
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={mId} className="font-medium text-[var(--color-text)]">
            Smoothing Strength (m): pull tiny categories toward the 30% city average
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">m = {smoothingM}</span>
        </div>
        <input
          id={mId}
          type="range"
          min={0}
          max={25}
          step={1}
          value={smoothingM}
          onChange={(e) => setSmoothingM(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
