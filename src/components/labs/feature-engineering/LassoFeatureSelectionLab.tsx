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
  const [penalty, setPenalty] = useState(0); // 0..30 soft-thresholding shrinkage
  const penId = useId();

  // Soft-thresholding effect of Lasso L1 penalty: max(0, |w| - penalty)
  const weights = FEATURES.map((f) => ({
    ...f,
    weight: Math.max(0, f.baseWeight - penalty),
  }));

  const junkAlive = weights.filter((w) => !w.real && w.weight > 0).length;
  const realAlive = weights.filter((w) => w.real && w.weight > 0).length;

  const testErrorK =
    penalty === 0
      ? 29
      : penalty <= 15
        ? 23
        : penalty <= 26
          ? 16
          : 22;

  const reaction =
    penalty === 0
      ? 'At Lasso penalty λ = 0, all 3 pure-noise junk columns keep noisy non-zero weights, hurting unseen test error (£29k). Slide λ up to 22 to watch Lasso zero them out automatically!'
      : junkAlive === 0 && realAlive === 3
        ? `Clean automatic feature selection! Lasso shrank all 3 junk columns to EXACT ZERO while keeping all 3 genuine clues alive, cutting unseen test error down to £${testErrorK}k!`
        : penalty > 26
          ? 'Careful! Cranking Lasso too high starts starving real clues too, nudging test error back up.'
          : `Shrinking away noise (${junkAlive} junk clue${junkAlive > 1 ? 's' : ''} left). Push λ slightly further to prune the last noise column to exact zero.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Pruning Junk Columns to Exact Zero With Lasso (L1)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Unseen Test Error:{' '}
          <strong className={testErrorK <= 18 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
            £{testErrorK}k
          </strong>
        </span>
      </div>

      <div className="space-y-2.5 p-5">
        {weights.map((f) => {
          const pruned = f.weight === 0;
          return (
            <div key={f.name} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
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
                    backgroundColor: f.real ? '#4aaa80' : '#c45c5c',
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={penId} className="font-medium text-[var(--color-text)]">
            Lasso L1 Penalty Strength (λ)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">λ = {penalty}</span>
        </div>
        <input id={penId} type="range" min={0} max={32} step={2} value={penalty} onChange={(e) => setPenalty(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {reaction}
        </p>
      </div>
    </div>
  );
}
