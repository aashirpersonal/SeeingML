import { useState } from 'react';

const STEPS = [
  {
    prompt: 'The corner café serves the best',
    candidates: [
      { word: 'espresso', pct: 52 },
      { word: 'coffee', pct: 28 },
      { word: 'croissants', pct: 14 },
      { word: 'tea', pct: 6 },
    ],
    picked: 'espresso',
  },
  {
    prompt: 'The corner café serves the best espresso',
    candidates: [
      { word: 'in', pct: 64 },
      { word: 'on', pct: 18 },
      { word: 'around', pct: 11 },
      { word: 'for', pct: 7 },
    ],
    picked: 'in',
  },
  {
    prompt: 'The corner café serves the best espresso in',
    candidates: [
      { word: 'town', pct: 58 },
      { word: 'London', pct: 24 },
      { word: 'the', pct: 13 },
      { word: 'all', pct: 5 },
    ],
    picked: 'town',
  },
  {
    prompt: 'The corner café serves the best espresso in town',
    candidates: [
      { word: '.', pct: 61 },
      { word: ',', pct: 22 },
      { word: 'every', pct: 12 },
      { word: '!', pct: 5 },
    ],
    picked: '.',
  },
  {
    prompt: 'The corner café serves the best espresso in town.',
    candidates: [
      { word: '<EOS> (Stop!)', pct: 74 },
      { word: 'Their', pct: 14 },
      { word: 'Every', pct: 8 },
      { word: 'It', pct: 4 },
    ],
    picked: '<EOS>',
  },
] as const;

export function AutoregressiveLoopLab() {
  const [step, setStep] = useState(0);
  const cur = STEPS[step];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Autoregressive Next-Token Loop (One Word at a Time!)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-accent-text)]">
          Turn {step + 1} of {STEPS.length}
        </span>
      </div>

      <div className="p-5">
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Current Context Fed Into Transformer
          </span>
          <p className="mt-1.5 font-mono text-sm font-semibold text-[var(--color-text)]">
            {cur.prompt}{' '}
            <span className="rounded bg-[var(--color-accent)]/20 px-1.5 py-0.5 text-[var(--color-accent-text)]">
              [{cur.picked}]
            </span>
          </p>

          <span className="mt-4 block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Top-4 Next-Token Probabilities (Out of ~100,000 Vocabulary Words)
          </span>
          <div className="mt-2 flex flex-col gap-2">
            {cur.candidates.map((c, idx) => (
              <div key={c.word}>
                <div className="mb-0.5 flex justify-between font-mono text-xs">
                  <span className={idx === 0 ? 'font-bold text-[var(--color-text)]' : 'text-[var(--color-text-muted)]'}>
                    "{c.word}" {idx === 0 ? '← Sampled & Appended!' : ''}
                  </span>
                  <span className="font-bold text-[var(--color-accent-text)]">{c.pct}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${idx === 0 ? 'bg-[#4aaa80]' : 'bg-[var(--color-accent)]/60'}`}
                    style={{ width: `${c.pct}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex gap-2">
            <button
              type="button"
              disabled={step === 0}
              onClick={() => setStep(0)}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              Reset Prompt
            </button>
            <button
              type="button"
              onClick={() => setStep((s) => (s + 1) % STEPS.length)}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
            >
              {step === STEPS.length - 1 ? 'Restart Sentence' : 'Append & Predict Next Token →'}
            </button>
          </div>
          <span className="text-xs text-[var(--color-text-subtle)]">
            Stops automatically when &lt;EOS&gt; (End-of-Sequence) wins!
          </span>
        </div>
      </div>
    </div>
  );
}
