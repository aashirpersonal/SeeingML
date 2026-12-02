import { useId, useState } from 'react';

const FEATURES = [
  { name: 'Floor Area (m²)', real: true, baseWeight: 92 },
  { name: 'Near Tube Station', real: true, baseWeight: 68 },
  { name: 'Bedrooms', real: true, baseWeight: 48 },
  { name: 'House Number (Junk)', real: false, baseWeight: 22 },
  { name: 'Seller Birth Month (Junk)', real: false, baseWeight: 18 },
  { name: 'Listing Weekday (Junk)', real: false, baseWeight: 14 },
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

  const testErrorK =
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

  // Check penalty > 26 BEFORE junkAlive === 0 && realAlive === 3 so high penalties
  // accurately warn that real clues are getting over-squeezed as test error climbs back up!
  const reaction =
    penalty === 0
      ? 'At Shrinkage Penalty (λ) = 0, all 3 random junk columns keep noisy weights, hurting unseen test error (£29k). Slide the penalty up toward 22 to watch Lasso squeeze them to exact zero!'
      : isTooStrict
        ? `Too strict! At Shrinkage Penalty (λ) = ${penalty}, all junk is gone, yet the heavy weight tax is now squeezing real clues (like Bedrooms) too hard, pushing unseen test error back up to £${testErrorK}k. Dial it back into the 22 to 26 sweet spot!`
        : isSweetSpot
          ? `Sweet spot! At Shrinkage Penalty (λ) = ${penalty}, Lasso squeezed all 3 junk columns to EXACT ZERO while keeping all 3 genuine clues alive, cutting unseen test error down to £${testErrorK}k. Try dragging past 26 to see what happens when the tax gets too strict!`
          : `Shrinking away noise (${junkAlive} junk clue${junkAlive === 1 ? '' : 's'} left, test error £${testErrorK}k). Push Shrinkage Penalty (λ) up to 22 to prune the remaining noise down to exact zero.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Pruning Junk Columns to Exact Zero With Lasso (L1)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Unseen Test Error:{' '}
          <strong className={isSweetSpot ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
            £{testErrorK}k
          </strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--color-text-subtle)]">
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
              Real Clues ({realAlive}/3 active)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
              Random Junk Columns ({junkAlive}/3 active)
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
                ? 'Over-Squeezing Real Clues!'
                : isSweetSpot
                  ? 'Sweet Spot (Clean Model!)'
                  : 'Pruning Noise...'}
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
          <span>0 (No Tax)</span>
          <span className="text-[var(--color-domain-4)]">22 to 26 (Sweet Spot)</span>
          <span className="text-[var(--color-domain-6)]">32 (Too Strict)</span>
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
