import { useId, useState } from 'react';

const FEATURES = [
  { name: 'Floor Area (m²)', real: true, baseWeight: 92 },
  { name: 'Near Tube Station', real: true, baseWeight: 68 },
  { name: 'Bedrooms', real: true, baseWeight: 48 },
  { name: 'House Number', real: false, baseWeight: 22 },
  { name: 'Seller Birth Month', real: false, baseWeight: 18 },
  { name: 'Listing Weekday', real: false, baseWeight: 14 },
] as const;

export function LassoFeatureSelectionLab() {
  const [penalty, setPenalty] = useState(0); // 0..32 soft-thresholding shrinkage
  const penId = useId();

  // Soft-thresholding effect of Lasso (L1) shrinkage: max(0, |w| - penalty)
  const weights = FEATURES.map((f) => ({
    ...f,
    weight: Math.max(0, f.baseWeight - penalty),
  }));

  const junkAlive = weights.filter((w) => !w.real && w.weight > 0).length;
  const realAlive = weights.filter((w) => w.real && w.weight > 0).length;

  const validationErrorK =
    penalty === 0
      ? 29
      : penalty <= 12
        ? 25
        : penalty <= 20
          ? 20
          : penalty <= 26
            ? 16
            : 22;

  const isSweetSpot = penalty <= 26 && junkAlive === 0 && realAlive === 3;
  const isTooStrict = penalty > 26;

  const reaction =
    penalty === 0
      ? 'All six features have weight. Which reaches zero first as you increase the penalty?'
      : isTooStrict
        ? 'All three noise features stay at zero. The useful weights are still shrinking, though. Compare the bedrooms weight here and at 22.'
        : isSweetSpot
          ? 'All three noise features are at zero. In this example their starting weights were the smallest. In real data a useful feature can disappear first.'
          : `${junkAlive} noise feature${junkAlive === 1 ? '' : 's'} still active. Compare the remaining coefficients with the validation error.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Which weights reach zero under Lasso?
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Example validation error:{' '}
          <strong className={isSweetSpot ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
            £{validationErrorK}k
          </strong>
        </span>
      </div>

      <div className="p-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          This simplified Lasso example subtracts λ from each positive weight down to zero.
          The starting weights and validation errors are illustrative. No house prices are fitted here.
        </p>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--color-text-subtle)]">
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
              Assumed signal ({realAlive}/3 active)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
              Assumed noise ({junkAlive}/3 active)
            </span>
          </div>
          <span
            className={`font-mono font-semibold ${
              isSweetSpot
                ? 'text-[var(--color-domain-4)]'
                : isTooStrict
                  ? 'text-[var(--color-domain-6)]'
                  : 'text-[var(--color-domain-5)]'
            }`}
          >
            {penalty === 0
              ? 'No Pruning'
              : isTooStrict
                ? 'Validation error rose'
                : isSweetSpot
                  ? 'Lowest illustrated error'
                  : 'Shrinkage in progress'}
          </span>
        </div>

        <div className="space-y-2.5">
          {weights.map((f) => {
            const pruned = f.weight === 0;
            return (
              <div
                key={f.name}
                className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5"
              >
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className={pruned ? 'text-[var(--color-text-subtle)] line-through' : 'font-medium text-[var(--color-text)]'}>
                    {f.name}
                  </span>
                  <span
                    className={`font-mono font-semibold ${
                      pruned
                        ? 'text-[var(--color-text-subtle)]'
                        : f.real
                          ? 'text-[var(--color-domain-4)]'
                          : 'text-[var(--color-domain-6)]'
                    }`}
                  >
                    {pruned ? '0.00 (Pruned!)' : f.weight.toFixed(0)}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full transition-all duration-150"
                    style={{
                      width: `${f.weight}%`,
                      backgroundColor: f.real ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={penId} className="font-medium text-[var(--color-text)]">
            Shrinkage Penalty (λ)
          </label>
          <span className="font-mono font-semibold text-[var(--color-accent-text)]">
            Shrinkage Penalty (λ) = {penalty}
          </span>
        </div>
        <input
          id={penId}
          type="range"
          min={0}
          max={32}
          step={2}
          value={penalty}
          onChange={(e) => setPenalty(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />
        <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
          <span>0 · No penalty</span>
          <span className="text-[var(--color-domain-4)]"></span>
          <span className="text-[var(--color-domain-6)]">32 · Larger penalty</span>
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
