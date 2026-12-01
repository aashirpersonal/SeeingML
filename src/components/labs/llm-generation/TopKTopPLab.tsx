import { useMemo, useState } from 'react';
import { filterTopK, filterTopP } from '@lib/utils/decoding';

const PROMPTS = {
  factual: {
    label: 'Confident Prompt: "The capital of France is..."',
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
    label: 'Open Prompt: "She opened the old chest and saw..."',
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

export function TopKTopPLab() {
  const [promptKey, setPromptKey] = useState<'factual' | 'creative'>('factual');
  const [method, setMethod] = useState<'topk' | 'topp'>('topp');

  const active = PROMPTS[promptKey];
  const probs = active.items.map((x) => x.prob);

  const res = useMemo(
    () => (method === 'topk' ? filterTopK(probs, 3) : filterTopP(probs, 0.9)),
    [method, probs],
  );
  const keptCount = res.kept.filter(Boolean).length;

  const note =
    method === 'topp'
      ? promptKey === 'factual'
        ? 'Smart! On a factual prompt where "Paris" already holds 94% (>= 90% threshold), Top-P (Nucleus Sampling) automatically shrinks the pool to JUST 1 token ("Paris"), blocking "Lyon" completely!'
        : 'Adaptive! Switch to an open story prompt and the exact same Top-P = 0.90 expands smoothly to 5 vivid candidates ("gold", "letters", "a", "silver", "dust") while still pruning the weakest tail!'
      : promptKey === 'factual'
        ? 'Clunky! Fixed Top-K = 3 forces 3 words into the dice roll even though "Paris" is 94% certain, keeping silly distractions like "Lyon" and "located" alive!'
        : 'Fixed Top-K = 3 cuts off completely after 3 words on an open creative prompt, needlessly throwing away great story options like "silver" (14%) and "dust" (8%)!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Fixed Top-K (K = 3) vs. Adaptive Top-P (P = 0.90 Nucleus)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-accent-text)]">
          Active Pool: {keptCount} of 6 words
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose prompt certainty">
            {(['factual', 'creative'] as const).map((k) => (
              <button
                key={k}
                type="button"
                aria-pressed={promptKey === k}
                onClick={() => setPromptKey(k)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium ${
                  promptKey === k
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                }`}
              >
                {k === 'factual' ? 'Factual Prompt' : 'Open Creative Prompt'}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose sampling cutoff">
            <button
              type="button"
              aria-pressed={method === 'topk'}
              onClick={() => setMethod('topk')}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium ${
                method === 'topk' ? 'bg-[#d4904a] text-[#1c1714]' : 'text-[var(--color-text-muted)]'
              }`}
            >
              Fixed Top-K (3)
            </button>
            <button
              type="button"
              aria-pressed={method === 'topp'}
              onClick={() => setMethod('topp')}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium ${
                method === 'topp' ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              Adaptive Top-P (0.90)
            </button>
          </div>
        </div>

        <p className="mb-3 font-mono text-xs font-semibold text-[var(--color-text)]">{active.label}</p>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-6">
          {active.items.map((it, i) => {
            const kept = res.kept[i];
            return (
              <div
                key={it.word}
                className={`rounded-[var(--radius-md)] border p-2.5 text-center font-mono text-xs transition-all ${
                  kept
                    ? 'border-[#4aaa80] bg-[#4aaa80]/15 text-[var(--color-text)]'
                    : 'border-dashed border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)] opacity-50'
                }`}
              >
                <span className="block font-bold">"{it.word}"</span>
                <span className="mt-1 block text-[10px]">raw {(it.prob * 100).toFixed(1)}%</span>
                <span className={`mt-1 inline-block rounded px-1.5 py-0.5 text-[10px] font-bold ${kept ? 'bg-[#4aaa80]/25 text-[var(--color-domain-4)]' : 'text-[#c45c5c]'}`}>
                  {kept ? `kept ${Math.round(res.renorm[i] * 100)}%` : 'pruned'}
                </span>
              </div>
            );
          })}
        </div>

        <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {note}
        </p>
      </div>
    </div>
  );
}
