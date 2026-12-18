import { useState } from 'react';

const W = 740;
const H = 216;
const PILL_H = 30;
const PILL_Y = 152;
const PILL_GAP = 16;

interface SentenceCase {
  readonly id: 'tired' | 'wide';
  readonly buttonLabel: string;
  readonly shortLabel: string;
  readonly tokens: readonly string[];
  readonly weightsFromIt: readonly number[]; // weights when querying token index 7 ("it")
  readonly focusWord: string;
  readonly clueWord: string;
  readonly explain: string;
}

const PILL_WIDTHS = [42, 56, 58, 48, 38, 52, 62, 36, 42, 40, 50] as const;

const CASES: Record<'tired' | 'wide', SentenceCase> = {
  tired: {
    id: 'tired',
    buttonLabel: 'Ending: "...because it was too tired"',
    shortLabel: 'too tired',
    tokens: ['The', 'animal', 'did not', 'cross', 'the', 'street', 'because', 'it', 'was', 'too', 'tired'],
    weightsFromIt: [0.01, 0.66, 0.02, 0.02, 0.01, 0.06, 0.02, 0.05, 0.02, 0.02, 0.11],
    focusWord: 'animal',
    clueWord: 'tired',
    explain:
      '“Tired” makes the animal a plausible referent. In a bidirectional model, earlier layers can pass that clue to “it” before this attention pattern is computed. Try “wide”.',
  },
  wide: {
    id: 'wide',
    buttonLabel: 'Ending: "...because it was too wide"',
    shortLabel: 'too wide',
    tokens: ['The', 'animal', 'did not', 'cross', 'the', 'street', 'because', 'it', 'was', 'too', 'wide'],
    weightsFromIt: [0.01, 0.05, 0.02, 0.03, 0.01, 0.68, 0.02, 0.04, 0.02, 0.02, 0.10],
    focusWord: 'street',
    clueWord: 'wide',
    explain:
      '“Wide” suggests the street. With both directions available, a later layer can use that clue. Turn on the causal mask, then switch endings again. What stays fixed?',
  },
};

// A causal query has the same prefix with either ending. Equal weights here
// illustrate ambiguity, not a property imposed by the mask.
const PREFIX_WEIGHTS = [0.02, 0.34, 0.03, 0.08, 0.02, 0.34, 0.07, 0.10, 0, 0, 0] as const;

function computeCenters(widths: readonly number[]): number[] {
  const totalWidth = widths.reduce((sum, w) => sum + w, 0) + PILL_GAP * (widths.length - 1);
  let cursor = (W - totalWidth) / 2;
  return widths.map((w) => {
    const center = Number((cursor + w / 2).toFixed(1));
    cursor += w + PILL_GAP;
    return center;
  });
}

const CENTERS = computeCenters(PILL_WIDTHS);

export function AttentionSpotlightLab() {
  const [ending, setEnding] = useState<'tired' | 'wide'>('tired');
  const [causal, setCausal] = useState(false);
  const active = CASES[ending];
  const weights = causal ? PREFIX_WEIGHTS : active.weightsFromIt;
  const percentage = (i: number) => Math.round(weights[i] * 100);
  const description = causal
    ? 'Causal attention at “it”. The last three words are masked. Both animal and street receive 34%.'
    : `Bidirectional attention at “it” with the ending “${active.shortLabel}”. Animal receives ${percentage(1)}%, street receives ${percentage(5)}%.`;
  const itIdx = 7;
  const clueIdx = 10;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Self-Attention Spotlight (What Does "it" Mean?)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {causal ? 'Causal · ending masked' : `Bidirectional · ${active.focusWord} ${Math.round(Math.max(...weights) * 100)}%`}
        </span>
      </div>

      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <div className="mb-2.5 text-xs text-[var(--color-text-muted)]">
          Change the ending, then try the same switch with a causal mask.
          The weights are illustrative and use word groups. No model was run.
        </div>

        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Choose sentence ending">
          {(['tired', 'wide'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={ending === k}
              onClick={() => setEnding(k)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                ending === k
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              {CASES[k].buttonLabel}
            </button>
          ))}
        </div>

        <label className="mb-3 flex min-h-[32px] w-fit cursor-pointer items-center gap-2 text-xs font-medium text-[var(--color-text)]">
          <input
            type="checkbox"
            checked={causal}
            onChange={(event) => setCausal(event.target.checked)}
            className="size-4 accent-[var(--color-accent)]"
          />
          Apply a causal mask at “it”
        </label>

        <div className="space-y-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:hidden">
          <p className="m-0 text-sm leading-relaxed text-[var(--color-text)]">
            The animal did not cross the street because <strong className="text-[var(--color-accent-text)]">it</strong>{' '}
            <span className={causal ? 'line-through' : undefined}>was too {active.clueWord}</span>.
          </p>
          {[1, 5, clueIdx].map((i) => (
            <div key={i} className="grid grid-cols-[4rem_1fr_4rem] items-center gap-2 text-xs text-[var(--color-text-muted)]">
              <span>{active.tokens[i]}</span>
              <div className="overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                <div className="h-2 rounded-full bg-[var(--color-accent)]" style={{ width: `${percentage(i)}%` }} />
              </div>
              <span className="text-end font-mono">{causal && i > itIdx ? 'masked' : `${percentage(i)}%`}</span>
            </div>
          ))}
          <p className="m-0 text-xs text-[var(--color-text-muted)]">
            Other words including “it” receive {100 - percentage(1) - percentage(5) - percentage(clueIdx)}%.
          </p>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="hidden h-auto w-full select-none sm:block rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={description}
        >
          {/* Attention arcs from "it" (index 7) to every other token */}
          {weights.map((w, i) => {
            if (i === itIdx || w < 0.03) return null;
            const x1 = CENTERS[itIdx];
            const x2 = CENTERS[i];
            const midX = Number(((x1 + x2) / 2).toFixed(1));
            const dist = Math.abs(x1 - x2);
            const startY = PILL_Y - PILL_H / 2;
            const ctrlY = Number(Math.max(18, startY - 30 - dist * 0.28).toFixed(1));
            const apexY = Number((0.25 * startY + 0.5 * ctrlY + 0.25 * startY).toFixed(1));
            const sw = Number(Math.max(1.5, w * 9).toFixed(1));
            const op = Number(Math.min(0.95, 0.28 + w * 1.05).toFixed(2));
            const isMain = causal ? i === 1 || i === 5 : w > 0.5;
            const isClue = !causal && i === clueIdx;

            return (
              <g key={`arc-${i}`}>
                <path
                  d={`M ${x1} ${startY} Q ${midX} ${ctrlY} ${x2} ${startY}`}
                  fill="none"
                  stroke={isMain ? 'var(--color-accent)' : 'var(--color-domain-3)'}
                  strokeWidth={sw}
                  opacity={op}
                  strokeLinecap="round"
                />
                {(isMain || isClue) && (
                  <text
                    x={midX}
                    y={Number((apexY - 7).toFixed(1))}
                    textAnchor="middle"
                    fontSize={isMain ? '12.5' : '10.5'}
                    fontWeight={isMain ? '800' : '700'}
                    fontFamily="var(--font-mono)"
                    fill={isMain ? 'var(--color-accent-text)' : 'var(--color-domain-3)'}
                  >
                    {Math.round(w * 100)}%
                  </text>
                )}
              </g>
            );
          })}

          {/* Token pills */}
          {active.tokens.map((tok, i) => {
            const w = weights[i];
            const pw = PILL_WIDTHS[i];
            const isQuery = i === itIdx;
            const isMain = causal ? i === 1 || i === 5 : w > 0.5;
            const isClue = !causal && i === clueIdx;

            const fill = isQuery
              ? 'var(--color-accent)'
              : isMain
                ? 'var(--color-accent-subtle)'
                : 'var(--color-bg-subtle)';
            const stroke =
              isQuery || isMain
                ? 'var(--color-accent)'
                : isClue
                  ? 'var(--color-domain-3)'
                  : 'var(--color-border)';

            return (
              <g key={`${tok}-${i}`} opacity={causal && i > itIdx ? 0.65 : 1}>
                <rect
                  x={Number((CENTERS[i] - pw / 2).toFixed(1))}
                  y={PILL_Y - PILL_H / 2}
                  width={pw}
                  height={PILL_H}
                  rx={8}
                  fill={fill}
                  stroke={stroke}
                  strokeWidth={isQuery || isMain || isClue ? '2' : '1.2'}
                />
                <text
                  x={CENTERS[i]}
                  y={PILL_Y + 4}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontWeight={isQuery || isMain || isClue ? '700' : '500'}
                  fill={isQuery ? '#ffffff' : 'var(--color-text)'}
                >
                  {tok}
                </text>
                <text
                  x={CENTERS[i]}
                  y={PILL_Y + 31}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight={isMain ? '700' : '500'}
                  fontFamily="var(--font-mono)"
                  fill={
                    isMain
                      ? 'var(--color-accent-text)'
                      : isClue
                        ? 'var(--color-domain-3)'
                        : 'var(--color-text-subtle)'
                  }
                >
                  {causal && i > itIdx ? 'masked' : `${percentage(i)}%`}
                </text>
                {(isQuery || isMain || isClue) && (
                  <text
                    x={CENTERS[i]}
                    y={PILL_Y + 47}
                    textAnchor="middle"
                    fontSize="9"
                    fontWeight="600"
                    fill={
                      isQuery || isMain
                        ? 'var(--color-accent-text)'
                        : 'var(--color-domain-3)'
                    }
                  >
                    {isQuery ? 'active' : isMain ? 'high weight' : 'clue word'}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        <p className="mt-2 hidden text-xs text-[var(--color-text-muted)] sm:block">
          {causal
            ? 'The masked positions receive zero weight. Compare animal and street as you change the ending.'
            : 'Arcs show links to other word groups with at least 3% weight. The numbers include the weight on “it” itself.'}
        </p>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {causal
            ? 'The words through “it” are identical in both sentences. A causal model cannot use “tired” or “wide” at this position. The 34% tie is just one example. What must stay the same is the whole row.'
            : active.explain}
        </div>
      </div>
    </div>
  );
}
