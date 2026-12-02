import { useId, useState } from 'react';

// Citywide average luxury home rate = 30%
const CITYWIDE_AVG = 0.3;

const STREETS = [
  { name: 'Rare Mews (1 home seen)', count: 1, rawRate: 1.0 },
  { name: 'Quiet Lane (5 homes seen)', count: 5, rawRate: 0.8 },
  { name: 'Busy High St (150 homes seen)', count: 150, rawRate: 0.62 },
] as const;

export function TargetEncodingSmoothingLab() {
  const [smoothingM, setSmoothingM] = useState(0);
  const mId = useId();

  const smoothVal = (count: number, rawRate: number) =>
    (count * rawRate + smoothingM * CITYWIDE_AVG) / (count + smoothingM);

  const rareEncoded = Math.round(smoothVal(1, 1.0) * 100);
  const quietEncoded = Math.round(smoothVal(5, 0.8) * 100);
  const busyEncoded = Math.round(smoothVal(150, 0.62) * 100);

  const reaction =
    smoothingM === 0
      ? 'No blending yet (m = 0): Rare Mews has only 1 observed home, so raw Target Encoding marks the entire street as 100% luxury! That memorizes a one-home fluke (overfitting). Drag Blending Strength up toward 10 to see smoothing tame it.'
      : smoothingM < 18
        ? `With Blending Strength (m = ${smoothingM}), the 1-home fluke on Rare Mews drops safely from 100% to ${rareEncoded}% (pulled toward the 30% citywide average), while Busy High St stays steady at ${busyEncoded}% because 150 real homes provide strong evidence.`
        : `Strong blending (m = ${smoothingM}) pulls Rare Mews down to ${rareEncoded}% and softens Quiet Lane to ${quietEncoded}%, while Busy High St (150 homes) still holds firm at ${busyEncoded}% thanks to its large sample size.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{
              backgroundColor:
                smoothingM === 0 ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
            }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Smoothed Target Encoding (Taming Rare Categories)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Citywide Average: <strong className="text-[var(--color-domain-5)]">30%</strong>
        </span>
      </div>

      {/* Chart Area with shared 30% City Avg vertical line */}
      <div className="p-5">
        {/* Mini Legend */}
        <div className="mb-3 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-subtle)]">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-4 rounded-full"
              style={{
                backgroundColor:
                  smoothingM === 0 ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
              }}
              aria-hidden="true"
            />
            Encoded Score
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-4 rounded-full border border-dashed border-[var(--color-text-subtle)]"
              aria-hidden="true"
            />
            Raw Street Average
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-3 w-0.5 bg-[var(--color-domain-5)]"
              aria-hidden="true"
            />
            <span className="text-[var(--color-domain-5)]">30% City Avg Marker</span>
          </span>
        </div>

        {/* Chart Frame */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 pb-4 pt-3">
          {/* Scale Header with 30% City Avg label anchored directly above the orange line */}
          <div className="relative mb-2 h-7 font-mono text-[10px] text-[var(--color-text-subtle)]">
            <span className="absolute bottom-1 left-0">0%</span>
            <span className="absolute bottom-1 right-0">100%</span>
            <div
              className="absolute bottom-0 flex -translate-x-1/2 flex-col items-center"
              style={{ left: '30%' }}
            >
              <span className="whitespace-nowrap rounded-[var(--radius-sm)] border border-[var(--color-domain-5)] bg-[color-mix(in_srgb,var(--color-domain-5)_18%,var(--color-bg))] px-1.5 py-0.5 text-[10px] font-bold text-[var(--color-domain-5)]">
                30% City Avg
              </span>
              <span className="h-1.5 w-0.5 bg-[var(--color-domain-5)]" aria-hidden="true" />
            </div>
          </div>

          {/* Street Bars with continuous vertical 30% orange line */}
          <div className="relative space-y-3.5">
            {/* Continuous vertical orange marker line at 30% across the entire chart */}
            <div
              className="pointer-events-none absolute bottom-0 top-0 z-10 w-0.5 -translate-x-1/2 bg-[var(--color-domain-5)] opacity-35"
              style={{ left: '30%' }}
              aria-hidden="true"
            />

            {STREETS.map((st) => {
              const encodedPct = Math.round(smoothVal(st.count, st.rawRate) * 100);
              const rawPct = Math.round(st.rawRate * 100);
              const isOverfitFluke = st.count === 1 && smoothingM === 0;
              return (
                <div key={st.name} className="relative z-20">
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="rounded-[var(--radius-sm)] bg-[var(--color-bg)] pr-1.5 font-semibold text-[var(--color-text)]">
                      {st.name}
                    </span>
                    <span className="rounded-[var(--radius-sm)] bg-[var(--color-bg)] pl-1.5 font-mono text-[11px]">
                      Raw: <span className="text-[var(--color-text-subtle)]">{rawPct}%</span>
                      {' -> '}Encoded:{' '}
                      <strong
                        className={
                          isOverfitFluke
                            ? 'text-[var(--color-domain-6)]'
                            : 'text-[var(--color-domain-4)]'
                        }
                      >
                        {encodedPct}%
                      </strong>
                    </span>
                  </div>

                  {/* Bar Track */}
                  <div className="relative h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                    {/* Ghost dashed outline showing original Raw Street Average */}
                    <div
                      className="pointer-events-none absolute inset-y-0 left-0 rounded-full border border-dashed border-[var(--color-text-subtle)] opacity-55"
                      style={{ width: `${rawPct}%` }}
                      aria-hidden="true"
                    />

                    {/* Filled Smoothed Encoded Bar */}
                    <div
                      className="relative h-full rounded-full transition-all duration-150"
                      style={{
                        width: `${encodedPct}%`,
                        backgroundColor: isOverfitFluke
                          ? 'var(--color-domain-6)'
                          : 'var(--color-domain-4)',
                      }}
                    />

                    {/* Crisp orange vertical marker tick directly on the track */}
                    <div
                      className="pointer-events-none absolute bottom-0 top-0 z-10 w-0.5 -translate-x-1/2 bg-[var(--color-domain-5)]"
                      style={{ left: '30%' }}
                      aria-hidden="true"
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Controls & Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={mId} className="font-semibold text-[var(--color-text)]">
            Blending Strength (m = {smoothingM})
          </label>
          <span className="font-mono text-[11px] text-[var(--color-accent-text)]">
            {smoothingM === 0
              ? 'Raw averages (no blending)'
              : `Mixes in ${smoothingM} virtual city-avg ${smoothingM === 1 ? 'home' : 'homes'}`}
          </span>
        </div>

        <input
          id={mId}
          type="range"
          min={0}
          max={25}
          step={1}
          value={smoothingM}
          onChange={(e) => setSmoothingM(Number(e.target.value))}
          className="w-full cursor-pointer accent-[var(--color-accent)]"
        />

        <div className="mt-0.5 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
          <span>0 (Raw / Overfit)</span>
          <span>10 (Balanced)</span>
          <span>25 (Strong Pull)</span>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
