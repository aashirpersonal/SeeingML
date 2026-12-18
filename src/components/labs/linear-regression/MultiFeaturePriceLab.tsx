import { useId, useState } from 'react';

const BASE_K = 90;
const PER_SQM_K = 3.6;
const PER_BED_K = 38;
const TUBE_BONUS_K = 55;

export function MultiFeaturePriceLab() {
  const [sizeSqm, setSizeSqm] = useState(75);
  const [bedrooms, setBedrooms] = useState(2);
  const [nearTube, setNearTube] = useState(true);

  const sizeId = useId();
  const bedId = useId();

  const sizePart = Math.round(sizeSqm * PER_SQM_K);
  const bedPart = bedrooms * PER_BED_K;
  const tubePart = nearTube ? TUBE_BONUS_K : 0;
  const total = BASE_K + sizePart + bedPart + tubePart;

  const segments = [
    {
      label: 'Base',
      value: BASE_K,
      color: 'var(--color-bg-overlay)',
      textColor: 'var(--color-text)',
    },
    {
      label: `${sizeSqm} m²`,
      value: sizePart,
      color: 'var(--color-accent)',
      textColor: 'var(--color-bg)',
    },
    {
      label: `${bedrooms} bed`,
      value: bedPart,
      color: 'var(--color-domain-3)',
      textColor: 'var(--color-bg)',
    },
    ...(nearTube
      ? [
          {
            label: 'Near Tube',
            value: tubePart,
            color: 'var(--color-domain-4)',
            textColor: 'var(--color-bg)',
          },
        ]
      : []),
  ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Using Multiple Clues at Once
          </span>
        </div>
        <span className="font-mono text-sm font-bold text-[var(--color-text)]">
          Predicted price: £{total}k
        </span>
      </div>

      <div className="p-4 sm:p-5">
        {/* Stacked visual price bar */}
        <div
          className="flex h-12 w-full overflow-hidden rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Predicted price £${total}k built from base £${BASE_K}k, floor area £${sizePart}k, bedrooms £${bedPart}k${nearTube ? `, and near Tube £${tubePart}k` : ''}`}
        >
          {segments.map((seg) => {
            const pct = (seg.value / total) * 100;
            return (
              <div
                key={seg.label}
                style={{ width: `${pct}%`, backgroundColor: seg.color, color: seg.textColor }}
                className="flex items-center justify-center overflow-hidden px-1.5 text-[11px] font-semibold transition-all duration-200"
              >
                {pct >= 14 && <span className="truncate">+£{seg.value}k</span>}
              </div>
            );
          })}
        </div>

        {/* Equation breakdown tiles */}
        <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              <span className="h-2 w-2 rounded-full bg-[var(--color-bg-overlay)] ring-1 ring-[var(--color-border)]" aria-hidden="true" />
              <span>Starting base</span>
            </div>
            <div className="mt-1 font-mono text-sm font-bold text-[var(--color-text)]">£{BASE_K}k</div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">Fixed baseline</div>
          </div>

          <div
            className="rounded-[var(--radius-md)] border bg-[var(--color-bg)] p-3"
            style={{ borderColor: 'color-mix(in srgb, var(--color-accent) 42%, transparent)' }}
          >
            <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
              <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
              <span>Floor area</span>
            </div>
            <div className="mt-1 font-mono text-sm font-bold text-[var(--color-text)]">+£{sizePart}k</div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">{sizeSqm} m² × £{PER_SQM_K}k</div>
          </div>

          <div
            className="rounded-[var(--radius-md)] border bg-[var(--color-bg)] p-3"
            style={{ borderColor: 'color-mix(in srgb, var(--color-domain-3) 42%, transparent)' }}
          >
            <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-3)]">
              <span className="h-2 w-2 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
              <span>Bedrooms</span>
            </div>
            <div className="mt-1 font-mono text-sm font-bold text-[var(--color-text)]">+£{bedPart}k</div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">{bedrooms} × £{PER_BED_K}k</div>
          </div>

          <div
            className="rounded-[var(--radius-md)] border bg-[var(--color-bg)] p-3"
            style={{ borderColor: 'color-mix(in srgb, var(--color-domain-4) 42%, transparent)' }}
          >
            <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
              <span>Near Tube</span>
            </div>
            <div className="mt-1 font-mono text-sm font-bold text-[var(--color-text)]">+£{tubePart}k</div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              {nearTube ? 'Under 5 min walk' : 'Further away'}
            </div>
          </div>
        </div>

        {/* Friendly sliders & toggle */}
        <div className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-3 sm:items-end">
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <label htmlFor={sizeId} className="font-medium text-[var(--color-text-muted)]">Floor area</label>
              <span className="font-mono text-[var(--color-text)]">{sizeSqm} m²</span>
            </div>
            <input
              id={sizeId}
              type="range"
              min={35}
              max={135}
              step={5}
              value={sizeSqm}
              onChange={(e) => setSizeSqm(e.target.valueAsNumber)}
              className="w-full cursor-pointer accent-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <label htmlFor={bedId} className="font-medium text-[var(--color-text-muted)]">Bedrooms</label>
              <span className="font-mono text-[var(--color-text)]">{bedrooms}</span>
            </div>
            <input
              id={bedId}
              type="range"
              min={1}
              max={4}
              step={1}
              value={bedrooms}
              onChange={(e) => setBedrooms(e.target.valueAsNumber)}
              className="w-full cursor-pointer accent-[var(--color-domain-3)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            />
          </div>

          <div className="flex items-center justify-between rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2">
            <span className="text-xs font-medium text-[var(--color-text-muted)]">Near Tube station</span>
            <button
              type="button"
              role="switch"
              aria-checked={nearTube}
              aria-label="Near Tube station"
              onClick={() => setNearTube((v) => !v)}
              className={`min-h-[28px] w-11 cursor-pointer rounded-full border p-0.5 transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                nearTube
                  ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-elevated)]'
              }`}
            >
              <span
                className={`block h-5 w-5 rounded-full bg-white shadow transition-transform ${
                  nearTube ? 'translate-x-5' : 'translate-x-0'
                }`}
              />
            </button>
          </div>
        </div>

        {/* 1-line reactive takeaway */}
        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5 text-xs text-[var(--color-text-muted)]"
        >
          The learned weights stay fixed (£{PER_SQM_K}k per m², £{PER_BED_K}k per bedroom, +£{TUBE_BONUS_K}k near the Tube); your sliders simply plug this {sizeSqm} m², {bedrooms}-bedroom flat ({nearTube ? 'near Tube' : 'not near Tube'}) into the same recipe for <strong className="font-mono text-[var(--color-text)]">£{total}k</strong>.
        </div>
      </div>
    </div>
  );
}
