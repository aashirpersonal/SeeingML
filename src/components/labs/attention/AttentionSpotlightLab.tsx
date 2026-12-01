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
  readonly focusPct: number;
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
    focusPct: 66,
    clueWord: 'tired',
    explain:
      'Because "tired" describes a living creature, the spotlight from "it" locks straight onto "animal" (66%) and pulls the meaning of "animal" into "it". Now flip the last word to "wide" to see what changes!',
  },
  wide: {
    id: 'wide',
    buttonLabel: 'Ending: "...because it was too wide"',
    shortLabel: 'too wide',
    tokens: ['The', 'animal', 'did not', 'cross', 'the', 'street', 'because', 'it', 'was', 'too', 'wide'],
    weightsFromIt: [0.01, 0.05, 0.02, 0.03, 0.01, 0.68, 0.02, 0.04, 0.02, 0.02, 0.10],
    focusWord: 'street',
    focusPct: 68,
    clueWord: 'wide',
    explain:
      'Changing ONE single word at the end from "tired" to "wide" flips the spotlight instantly from "animal" to "street" (68%)! Every word dynamically gathers clues across the entire sentence at once.',
  },
};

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
  const active = CASES[ending];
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
          "it" shines most on:{' '}
          <strong className="text-[var(--color-accent-text)]">
            {active.focusWord} ({active.focusPct}%)
          </strong>
        </span>
      </div>

      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <div className="mb-2.5 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Flip the last word between{' '}
          <span className="font-mono text-[var(--color-text)]">"tired"</span> and{' '}
          <span className="font-mono text-[var(--color-text)]">"wide"</span> to watch where{' '}
          <span className="font-mono text-[var(--color-accent-text)]">"it"</span> shines its spotlight.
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

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Self-attention spotlight arcs from the pronoun it for the sentence ending ${active.shortLabel}, focusing ${active.focusPct}% on ${active.focusWord}`}
        >
          {/* Attention arcs from "it" (index 7) to every other token */}
          {active.weightsFromIt.map((w, i) => {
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
            const isMain = w > 0.5;
            const isClue = i === clueIdx;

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
            const w = active.weightsFromIt[i];
            const pw = PILL_WIDTHS[i];
            const isQuery = i === itIdx;
            const isMain = w > 0.5;
            const isClue = i === clueIdx;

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
              <g key={`${tok}-${i}`}>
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
                  {Math.round(w * 100)}%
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
                    {isQuery ? 'active' : isMain ? 'main match' : 'clue word'}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        <div className="mt-2.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[var(--color-text-subtle)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            Main spotlight target ({active.focusWord})
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
            Supporting context clue ({active.clueWord})
          </span>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.explain}
        </div>
      </div>
    </div>
  );
}
