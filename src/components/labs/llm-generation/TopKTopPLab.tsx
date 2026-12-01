import { useMemo, useState } from 'react';
import { filterTopK, filterTopP } from '@lib/utils/decoding';

const PROMPTS = {
  factual: {
    label: 'Factual Prompt: "The capital of France is ___"',
    items: [
      { word: 'Paris', prob: 0.94 },
      { word: 'Lyon', prob: 0.025 },
      { word: 'located', prob: 0.015 },
      { word: 'famous', prob: 0.01 },
      { word: 'banana', prob: 0.005 },
      { word: 'purple', prob: 0.005 },
    ],
  },
  creative: {
    label: 'Open Creative Prompt: "She opened the old chest and saw ___"',
    items: [
      { word: 'gold', prob: 0.28 },
      { word: 'letters', prob: 0.24 },
      { word: 'a', prob: 0.21 },
      { word: 'silver', prob: 0.14 },
      { word: 'dust', prob: 0.08 },
      { word: 'spiders', prob: 0.05 },
    ],
  },
} as const;

function formatPct(val: number): string {
  const pct = val * 100;
  return Number.isInteger(Number(pct.toFixed(1))) ? `${Math.round(pct)}%` : `${pct.toFixed(1)}%`;
}

export function TopKTopPLab() {
  const [promptKey, setPromptKey] = useState<'factual' | 'creative'>('factual');
  const [method, setMethod] = useState<'topk' | 'topp'>('topk');

  const active = PROMPTS[promptKey];

  const res = useMemo(() => {
    const probs = active.items.map((x) => x.prob);
    return method === 'topk' ? filterTopK(probs, 3) : filterTopP(probs, 0.9);
  }, [method, active]);

  const runningSums = useMemo(() => {
    let acc = 0;
    return active.items.map((it) => {
      acc += it.prob;
      return Number(acc.toFixed(4));
    });
  }, [active]);

  const keptCount = res.kept.filter(Boolean).length;
  const keptRawTotal = active.items.reduce((acc, it, i) => (res.kept[i] ? acc + it.prob : acc), 0);

  const runningSumFormula =
    method === 'topp'
      ? promptKey === 'factual'
        ? '94% >= 90% target -> Stop after 1 word!'
        : '28% + 24% + 21% + 14% + 8% = 95% (>= 90% target) -> Keeps 5 words!'
      : promptKey === 'factual'
        ? 'Fixed K = 3 keeps 3 words: 94% + 2.5% + 1.5% = 98% (even though "Paris" alone is already 94%!)'
        : 'Fixed K = 3 stops at 3 words: 28% + 24% + 21% = 73% (drops "silver" 14% and "dust" 8%!)';

  const guidedTip =
    method === 'topk' && promptKey === 'factual'
      ? 'Step 1: Look at how Fixed Top-K forces "Lyon" and "located" into the pool. Now click Adaptive Top-P (90%)!'
      : method === 'topp' && promptKey === 'factual'
        ? 'Step 2: Shrunk cleanly to 1 word! Now switch to Open Creative Prompt to see Top-P widen automatically.'
        : method === 'topp' && promptKey === 'creative'
          ? 'Aha! The exact same 90% rule now keeps 5 vivid words. Flip back to Fixed Top-K (3) to compare!'
          : 'Notice how Fixed Top-K slices off after 3 words, throwing away great story choices like "silver" and "dust".';

  const note =
    method === 'topp'
      ? promptKey === 'factual'
        ? 'Smart! On a factual prompt where "Paris" already reaches 94% (>= 90% target), Adaptive Top-P (Nucleus Sampling) automatically shrinks the pool to JUST 1 word ("Paris"), blocking "Lyon" completely!'
        : 'Adaptive! On an open story prompt, the exact same Top-P = 90% rule expands smoothly to 5 vivid choices ("gold", "letters", "a", "silver", "dust") while still pruning the weakest tail word ("spiders")!'
      : promptKey === 'factual'
        ? 'Clunky! Fixed Top-K (K = 3) always forces 3 words into the dice roll even though "Paris" is 94% certain, keeping silly distractions like "Lyon" and "located" alive!'
        : 'Too rigid! Fixed Top-K (K = 3) cuts off strictly after 3 words on an open story prompt, throwing away strong creative options like "silver" (14%) and "dust" (8%)!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Fixed Top-K (K = 3) vs. Adaptive Top-P (90% Nucleus)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
          Kept Pool: {keptCount} of 6 words
        </span>
      </div>

      <div className="p-5">
        <div className="mb-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-accent-text)]">Try this:</strong> {guidedTip}
        </div>

        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose prompt certainty">
            {(['factual', 'creative'] as const).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={promptKey === k}
                onClick={() => setPromptKey(k)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                  promptKey === k
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {k === 'factual' ? 'Factual Prompt' : 'Open Creative Prompt'}
              </button>
            ))}
          </div>

          <div
            className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
            role="group"
            aria-label="Choose sampling cutoff"
          >
            <button
              type="button"
              aria-pressed={method === 'topk'}
              onClick={() => setMethod('topk')}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
                method === 'topk'
                  ? 'bg-[var(--color-domain-5)] text-[#1c1714]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Fixed Top-K (K = 3)
            </button>
            <button
              type="button"
              aria-pressed={method === 'topp'}
              onClick={() => setMethod('topp')}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
                method === 'topp'
                  ? 'bg-[var(--color-domain-4)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Adaptive Top-P (90%)
            </button>
          </div>
        </div>

        <div className="mb-3 font-mono text-xs font-semibold text-[var(--color-text)]">
          {active.label}
        </div>

        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold text-[var(--color-text)]">
              Cumulative Probability Bar (Running Sum)
            </span>
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              Kept Raw Mass: {formatPct(keptRawTotal)}
            </span>
          </div>

          <div className="relative h-6 w-full overflow-hidden rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-elevated)]">
            <div className="flex h-full w-full">
              {active.items.map((it, i) => {
                const kept = res.kept[i];
                const barColor = kept
                  ? method === 'topp'
                    ? i % 2 === 0
                      ? 'bg-[var(--color-domain-4)]'
                      : 'bg-[var(--color-domain-3)]'
                    : i % 2 === 0
                      ? 'bg-[var(--color-domain-5)]'
                      : 'bg-[var(--color-accent)]'
                  : 'bg-[var(--color-bg-elevated)]';
                return (
                  <div
                    key={it.word}
                    title={`"${it.word}": ${formatPct(it.prob)} (${kept ? 'kept' : 'pruned'})`}
                    className={`flex h-full items-center justify-center overflow-hidden border-r border-[var(--color-bg)] text-[10px] font-bold transition-all duration-300 last:border-r-0 ${barColor} ${
                      kept ? 'text-white' : 'text-[var(--color-text-subtle)] opacity-45'
                    }`}
                    style={{ width: `${it.prob * 100}%` }}
                  >
                    {it.prob >= 0.12 ? it.word : ''}
                  </div>
                );
              })}
            </div>

            <div
              className={`pointer-events-none absolute top-0 bottom-0 border-l-2 border-dashed ${
                method === 'topp'
                  ? 'border-[var(--color-text)] opacity-90'
                  : 'border-[var(--color-text-subtle)] opacity-40'
              }`}
              style={{ left: '90%' }}
              aria-hidden="true"
            />
          </div>

          <div className="mt-1 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
            <span>0%</span>
            <span>50%</span>
            <span className={method === 'topp' ? 'font-bold text-[var(--color-text)]' : ''}>
              90% Top-P Goal
            </span>
            <span>100%</span>
          </div>

          <div className="mt-2 rounded-[var(--radius-sm)] bg-[var(--color-bg-elevated)] px-2.5 py-1.5 font-mono text-[11px] font-semibold text-[var(--color-text)]">
            {runningSumFormula}
          </div>
        </div>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
          {active.items.map((it, i) => {
            const kept = res.kept[i];
            const rescaledPct =
              res.renorm[i] === 1
                ? '100%'
                : `${(res.renorm[i] * 100).toFixed(1)}%`;
            return (
              <div
                key={it.word}
                className={`rounded-[var(--radius-md)] border p-2.5 text-center font-mono text-xs transition-all ${
                  kept
                    ? method === 'topp'
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-text)]'
                      : 'border-[var(--color-domain-5)] bg-[var(--color-warning-subtle)] text-[var(--color-text)]'
                    : 'border-dashed border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)] opacity-55'
                }`}
              >
                <span className="block text-[10px] text-[var(--color-text-subtle)]">#{i + 1}</span>
                <span className="mt-0.5 block font-bold">"{it.word}"</span>
                <span className="mt-1 block text-[10px]">raw {formatPct(it.prob)}</span>
                <span className="block text-[10px] text-[var(--color-text-subtle)]">
                  sum {formatPct(runningSums[i])}
                </span>
                <span
                  className={`mt-1.5 inline-block rounded px-1.5 py-0.5 text-[10px] font-bold ${
                    kept
                      ? method === 'topp'
                        ? 'bg-[var(--color-domain-4)]/20 text-[var(--color-domain-4)]'
                        : 'bg-[var(--color-domain-5)]/20 text-[var(--color-domain-5)]'
                      : 'text-[var(--color-domain-6)]'
                  }`}
                >
                  {kept ? `kept ${rescaledPct}` : 'pruned'}
                </span>
              </div>
            );
          })}
        </div>

        <div className="mt-3 text-[11px] leading-relaxed text-[var(--color-text-subtle)]">
          <strong className="text-[var(--color-text-muted)]">Why kept percentages rise:</strong>{' '}
          Once pruned words are tossed out, the remaining pool is rescaled proportionally so the surviving chances add back up to 100% before rolling.
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {note}
        </div>
      </div>
    </div>
  );
}
