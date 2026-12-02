import { useState } from 'react';

// Precomputed realistic linear-regression weight swings across 4 slightly different training samples
// when both Floor Area (m²) and its near-duplicate Floor Area (sq ft) are included vs m² alone.
// For a 50 m² flat (= 538 sq ft), 50 * wSqm + 538 * wSqft stays near £200k despite wild swings.
const FLAT_SQM = 50;
const FLAT_SQFT = 538;
const MAX_CONTRIB = 11500;

const SAMPLES_TWIN = [
  { label: 'Sample 1', wSqm: 144, wSqft: -13.0 },
  { label: 'Sample 2', wSqm: -96, wSqft: 9.3 },
  { label: 'Sample 3', wSqm: 218, wSqft: -19.9 },
  { label: 'Sample 4', wSqm: -164, wSqft: 15.6 },
] as const;

const SAMPLES_CLEAN = [
  { label: 'Sample 1', wSqm: 4.1 },
  { label: 'Sample 2', wSqm: 3.9 },
  { label: 'Sample 3', wSqm: 4.2 },
  { label: 'Sample 4', wSqm: 4.0 },
] as const;

const fmtSignedK = (val: number) => {
  const rounded = Math.round(val);
  const absStr = Math.abs(rounded).toLocaleString('en-US');
  return `${rounded >= 0 ? '+' : '-'}£${absStr}k`;
};

export function CollinearityTwinLab() {
  const [withTwin, setWithTwin] = useState(true);
  const [sampleIdx, setSampleIdx] = useState(0);

  const idx = sampleIdx % SAMPLES_TWIN.length;
  const twin = SAMPLES_TWIN[idx];
  const clean = SAMPLES_CLEAN[idx];

  const sqmContrib = withTwin ? FLAT_SQM * twin.wSqm : FLAT_SQM * clean.wSqm;
  const sqftContrib = withTwin ? Math.round(FLAT_SQFT * twin.wSqft) : 0;
  const predictedPriceK = Math.round(sqmContrib + sqftContrib);

  const barWidthPct = (val: number) => Math.min(48, Math.max(2, (Math.abs(val) / MAX_CONTRIB) * 48));

  const takeaway = withTwin
    ? `Tug-of-war trap (${twin.label}): Floor Area (m²) pushes ${fmtSignedK(sqmContrib)} while Floor Area (sq ft) pulls ${fmtSignedK(sqftContrib)}. Those two massive opposing weights nearly cancel out to £${predictedPriceK}k for our 50 m² flat, so predictions look normal, yet the individual weights flip wildly between negative and positive! Click "Retrain" to watch them swing, then click "Drop Redundant Twin (m² Only)".`
    : `Clean and trustworthy (${clean.label}): after dropping the duplicate sq ft column, the single remaining Floor Area (m²) weight stays steady at +£${clean.wSqm.toFixed(1)}k per m² (predicting £${predictedPriceK}k for our 50 m² flat). Click "Retrain" across all 4 samples to verify it barely budges!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Twin Columns Scramble Model Weights
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle redundant twin column"
        >
          <button
            type="button"
            aria-pressed={withTwin}
            onClick={() => setWithTwin(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              withTwin ? 'bg-[var(--color-domain-6)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Both Twins (m² + sq ft)
          </button>
          <button
            type="button"
            aria-pressed={!withTwin}
            onClick={() => setWithTwin(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
              !withTwin
                ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                : 'border-transparent text-[var(--color-text-muted)]'
            }`}
          >
            Drop Redundant Twin (m² Only)
          </button>
        </div>
      </div>

      <div className="p-5">
        {/* Learned weights side by side */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Learned Weight on Floor Area (m²)
            </div>
            <div
              className={`mt-1 font-mono text-2xl font-bold ${
                withTwin ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {withTwin ? `${twin.wSqm > 0 ? '+' : ''}£${twin.wSqm}k / m²` : `+£${clean.wSqm.toFixed(1)}k / m²`}
            </div>
            <div className="mt-1 text-xs text-[var(--color-text-muted)]">
              {withTwin
                ? 'Swings wildly from -£164k to +£218k on tiny sample shifts!'
                : 'Rock-solid around the true £4.0k per m² across every sample!'}
            </div>
          </div>

          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Learned Weight on Floor Area (sq ft)
            </div>
            <div
              className={`mt-1 font-mono text-2xl font-bold ${
                withTwin ? 'text-[var(--color-domain-5)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {withTwin ? `${twin.wSqft > 0 ? '+' : ''}£${twin.wSqft.toFixed(1)}k / sq ft` : 'Dropped (Clean!)'}
            </div>
            <div className="mt-1 text-xs text-[var(--color-text-muted)]">
              {withTwin
                ? 'Swings in the exact opposite direction to cancel out the m² weight.'
                : 'Duplicate removed. The remaining weight has an honest real-world meaning.'}
            </div>
          </div>
        </div>

        {/* Visual Tug-of-War & Live Predicted Price for a 50 m² Flat */}
        <div className="mt-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold text-[var(--color-text)]">
              Predicted Price for a 50 m² Flat (538 sq ft)
            </div>
            <div className="flex items-center gap-2 font-mono text-sm font-bold">
              <span className="rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[var(--color-text)]">
                £{predictedPriceK}k
              </span>
              <span
                className={`text-[11px] font-medium ${
                  withTwin ? 'text-[var(--color-domain-5)]' : 'text-[var(--color-domain-4)]'
                }`}
              >
                {withTwin ? 'Barely changes despite wild weights!' : 'Stable & trustworthy!'}
              </span>
            </div>
          </div>

          {/* Visual tug-of-war bars around £0 center line */}
          <div className="mt-3 space-y-2.5">
            <div>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-[var(--color-text-muted)]">50 m² contribution</span>
                <span
                  className={`font-mono font-semibold ${
                    withTwin ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
                  }`}
                >
                  {fmtSignedK(sqmContrib)}
                </span>
              </div>
              <div className="relative h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div className="absolute bottom-0 left-1/2 top-0 w-px bg-[var(--color-border)]" aria-hidden="true" />
                <div
                  className="absolute bottom-0 top-0 rounded-full transition-all duration-200"
                  style={{
                    left: sqmContrib >= 0 ? '50%' : `${50 - barWidthPct(sqmContrib)}%`,
                    width: `${barWidthPct(sqmContrib)}%`,
                    backgroundColor: withTwin ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                  }}
                />
              </div>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-[var(--color-text-muted)]">538 sq ft contribution</span>
                <span className="font-mono font-semibold text-[var(--color-domain-5)]">
                  {withTwin ? fmtSignedK(sqftContrib) : '£0 (Dropped)'}
                </span>
              </div>
              <div className="relative h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div className="absolute bottom-0 left-1/2 top-0 w-px bg-[var(--color-border)]" aria-hidden="true" />
                {withTwin && (
                  <div
                    className="absolute bottom-0 top-0 rounded-full transition-all duration-200"
                    style={{
                      left: sqftContrib >= 0 ? '50%' : `${50 - barWidthPct(sqftContrib)}%`,
                      width: `${barWidthPct(sqftContrib)}%`,
                      backgroundColor: 'var(--color-domain-5)',
                    }}
                  />
                )}
              </div>
            </div>

            <div className="flex items-center justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
              <span>-£11,500k</span>
              <span>£0</span>
              <span>+£11,500k</span>
            </div>
          </div>

          <div className="mt-2.5 border-t border-[var(--color-border-subtle)] pt-2.5 font-mono text-xs text-[var(--color-text-muted)]">
            {withTwin
              ? `Net Flat Price: (${fmtSignedK(sqmContrib)}) + (${fmtSignedK(sqftContrib)}) = £${predictedPriceK}k`
              : `Net Flat Price: 50 m² × £${clean.wSqm.toFixed(1)}k = £${predictedPriceK}k`}
          </div>
        </div>

        {/* Controls */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setSampleIdx((i) => (i + 1) % SAMPLES_TWIN.length)}
              className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
            >
              Retrain on Slightly Different Sample ({twin.label})
            </button>

            <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-[11px]" role="group" aria-label="Jump to sample">
              {SAMPLES_TWIN.map((s, i) => (
                <button
                  key={s.label}
                  type="button"
                  aria-pressed={idx === i}
                  onClick={() => setSampleIdx(i)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2 py-0.5 font-mono transition-colors ${
                    idx === i
                      ? 'bg-[var(--color-bg-elevated)] font-semibold text-[var(--color-text)]'
                      : 'text-[var(--color-text-subtle)] hover:text-[var(--color-text)]'
                  }`}
                >
                  S{i + 1}
                </button>
              ))}
            </div>
          </div>

          <span className="font-mono text-xs text-[var(--color-text-subtle)]">
            Twin correlation (m² vs sq ft): r = 0.998
          </span>
        </div>

        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
