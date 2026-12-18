import { useState } from 'react';

interface LoopStep {
  readonly basePrompt: string;
  readonly gluedSoFar: readonly string[];
  readonly candidates: readonly { readonly word: string; readonly pct: number }[];
  readonly picked: string;
  readonly isStop?: boolean;
  readonly takeaway: string;
}

const STEPS: readonly LoopStep[] = [
  {
    basePrompt: 'The corner cafe serves the best',
    gluedSoFar: [],
    candidates: [
      { word: 'espresso', pct: 52 },
      { word: 'coffee', pct: 28 },
      { word: 'croissants', pct: 14 },
      { word: 'tea', pct: 6 },
    ],
    picked: 'espresso',
    takeaway:
      'The first guess is “espresso” at 52%. Once it joins the prompt, what kind of token do you expect next?',
  },
  {
    basePrompt: 'The corner cafe serves the best',
    gluedSoFar: ['espresso'],
    candidates: [
      { word: 'in', pct: 64 },
      { word: 'on', pct: 18 },
      { word: 'around', pct: 11 },
      { word: 'for', pct: 7 },
    ],
    picked: 'in',
    takeaway:
      'Turn 2: "espresso" is now glued into the prompt! Reading the longer sentence, the model predicts "in" (64%) next.',
  },
  {
    basePrompt: 'The corner cafe serves the best',
    gluedSoFar: ['espresso', 'in'],
    candidates: [
      { word: 'town', pct: 58 },
      { word: 'London', pct: 24 },
      { word: 'the', pct: 13 },
      { word: 'all', pct: 5 },
    ],
    picked: 'town',
    takeaway:
      'Turn 3: With "espresso in" added to the sentence, the model spots a familiar phrase forming and gives "town" 58% probability.',
  },
  {
    basePrompt: 'The corner cafe serves the best',
    gluedSoFar: ['espresso', 'in', 'town'],
    candidates: [
      { word: '.', pct: 61 },
      { word: ',', pct: 22 },
      { word: 'every', pct: 12 },
      { word: '!', pct: 5 },
    ],
    picked: '.',
    takeaway:
      'Turn 4: The thought is complete, so punctuation takes over: a period "." climbs to 61% as the most likely next token.',
  },
  {
    basePrompt: 'The corner cafe serves the best',
    gluedSoFar: ['espresso', 'in', 'town', '.'],
    candidates: [
      { word: '<EOS> (Stop / Done)', pct: 74 },
      { word: 'Their', pct: 14 },
      { word: 'Every', pct: 8 },
      { word: 'It', pct: 4 },
    ],
    picked: '<EOS>',
    isStop: true,
    takeaway:
      'Turn 5 (Done!): After the period, the special <EOS> ("Stop / Done") signal surges to 74%, cleanly ending the loop so the AI stops talking.',
  },
];

export function AutoregressiveLoopLab() {
  const [step, setStep] = useState(0);
  const cur = STEPS[step];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: One-Token-at-a-Time Loop (Autoregressive)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
          Turn {step + 1} of {STEPS.length}
        </span>
      </div>

      <div className="p-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Each turn uses four preset choices and selects the most likely one. Step through to see how the new token changes the next prediction.
        </p>
        <div className="mb-3 flex flex-wrap items-center gap-1.5" role="group" aria-label="Jump to generation turn">
          {STEPS.map((s, idx) => (
            <button
              key={s.picked}
              type="button"
              aria-pressed={idx === step}
              onClick={() => setStep(idx)}
              className={`min-h-[28px] cursor-pointer rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium transition-colors ${
                idx === step
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : idx < step
                    ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)]'
              }`}
            >
              {idx === STEPS.length - 1 ? '5. Stop' : `${idx + 1}. "${s.picked}"`}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Prompt So Far (Fed Into Model)
            </span>
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
              {cur.isStop ? 'Loop Finished' : 'Next Word About to Be Glued On'}
            </span>
          </div>

          <div className="mt-2 flex flex-wrap items-center gap-1.5 font-mono text-sm leading-relaxed text-[var(--color-text)]">
            <span className="font-medium">{cur.basePrompt}</span>
            {cur.gluedSoFar.map((tok, i) => (
              <span
                key={`${tok}-${i}`}
                className="rounded border border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] px-1.5 py-0.5 font-semibold text-[var(--color-domain-4)]"
              >
                {tok}
              </span>
            ))}
            <span
              className={`inline-flex items-center gap-1 rounded border border-dashed px-2 py-0.5 text-xs font-bold ${
                cur.isStop
                  ? 'border-[var(--color-domain-5)] bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                  : 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
              }`}
            >
              {cur.isStop ? 'Next pick: <EOS> (Stop / Done)' : `Next pick: "${cur.picked}"`}
            </span>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Illustrative next-token probabilities
            </span>
            <span className="text-[10px] text-[var(--color-text-subtle)]">
              Green bar = picked &amp; glued next
            </span>
          </div>

          <div className="mt-2.5 flex flex-col gap-2">
            {cur.candidates.map((c, idx) => (
              <div key={c.word}>
                <div className="mb-0.5 flex flex-wrap justify-between gap-1 font-mono text-xs">
                  <span
                    className={
                      idx === 0
                        ? 'font-bold text-[var(--color-text)]'
                        : 'text-[var(--color-text-muted)]'
                    }
                  >
                    "{c.word}"{' '}
                    {idx === 0 ? (
                      <span className="text-[var(--color-domain-4)]">
                        {cur.isStop ? '← Stop signal wins!' : '← Picked & glued next'}
                      </span>
                    ) : null}
                  </span>
                  <span
                    className={`font-bold ${
                      idx === 0 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-text-muted)]'
                    }`}
                  >
                    {c.pct}%
                  </span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      idx === 0 ? 'bg-[var(--color-domain-4)]' : 'bg-[var(--color-accent)]/55'
                    }`}
                    style={{ width: `${c.pct}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-2">
            <button
              type="button"
              disabled={step === 0}
              onClick={() => setStep(0)}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              Reset Prompt
            </button>
            <button
              type="button"
              onClick={() => setStep((s) => (s + 1) % STEPS.length)}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
            >
              {cur.isStop
                ? 'Restart Loop from Turn 1'
                : `Glue "${cur.picked}" & Predict Next →`}
            </button>
          </div>
          <span className="text-xs text-[var(--color-text-subtle)]">
            Each turn adds 1 word, then feeds the longer sentence back in.
          </span>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {cur.takeaway}
        </div>
      </div>
    </div>
  );
}
