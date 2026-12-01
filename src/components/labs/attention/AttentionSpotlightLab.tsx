import { useState } from 'react';

const W = 680;
const H = 200;

interface SentenceCase {
  readonly id: 'tired' | 'wide';
  readonly label: string;
  readonly tokens: readonly string[];
  readonly weightsFromIt: readonly number[]; // weights when querying token index 6 ("it")
  readonly focusTarget: string;
  readonly explain: string;
}

const CASES: Record<'tired' | 'wide', SentenceCase> = {
  tired: {
    id: 'tired',
    label: 'Ending: "...because it was too tired"',
    tokens: ['The', 'animal', 'did not', 'cross', 'street', 'because', 'it', 'was', 'tired'],
    weightsFromIt: [0.02, 0.66, 0.02, 0.03, 0.07, 0.02, 0.05, 0.02, 0.11],
    focusTarget: 'animal (66%)',
    explain: 'Because "tired" describes a living creature, Self-Attention fires a massive 66% spotlight straight from "it" back to "animal", pouring the meaning of "animal" directly into "it"!',
  },
  wide: {
    id: 'wide',
    label: 'Ending: "...because it was too wide"',
    tokens: ['The', 'animal', 'did not', 'cross', 'street', 'because', 'it', 'was', 'wide'],
    weightsFromIt: [0.02, 0.06, 0.02, 0.04, 0.68, 0.02, 0.04, 0.02, 0.10],
    focusTarget: 'street (68%)',
    explain: 'Change ONE word at the very end from "tired" to "wide": immediately the spotlight flips 180 degrees from "animal" to "street" (68%)! Every token dynamically gathers clues from the entire sentence.',
  },
};

export function AttentionSpotlightLab() {
  const [ending, setEnding] = useState<'tired' | 'wide'>('tired');
  const active = CASES[ending];
  const itIdx = 6;

  // Token centres across SVG width
  const xs = active.tokens.map((_, i) => Number((44 + (i / (active.tokens.length - 1)) * (W - 88)).toFixed(1)));
  const pillY = 148;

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
          "it" attends most to: <strong className="text-[var(--color-accent-text)]">{active.focusTarget}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Choose sentence ending">
          {(['tired', 'wide'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={ending === k}
              onClick={() => setEnding(k)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                ending === k
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {CASES[k].label}
            </button>
          ))}
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Self-attention arcs from the pronoun it for ${active.label}`}>
          {/* Attention arcs from "it" (index 6) to every other token */}
          {active.weightsFromIt.map((w, i) => {
            if (i === itIdx || w < 0.03) return null;
            const x1 = xs[itIdx];
            const x2 = xs[i];
            const midX = Number(((x1 + x2) / 2).toFixed(1));
            const dist = Math.abs(x1 - x2);
            const ctrlY = Number(Math.max(18, pillY - 34 - dist * 0.28).toFixed(1));
            const sw = Number(Math.max(1.2, w * 8.5).toFixed(1));
            const op = Number(Math.min(0.95, 0.2 + w * 1.1).toFixed(2));
            const isMain = w > 0.5;
            return (
              <g key={`arc-${i}`}>
                <path
                  d={`M ${x1} ${pillY - 14} Q ${midX} ${ctrlY} ${x2} ${pillY - 14}`}
                  fill="none"
                  stroke={isMain ? 'var(--color-accent)' : '#4aadbd'}
                  strokeWidth={sw}
                  opacity={op}
                  strokeLinecap="round"
                />
                {isMain && (
                  <text x={midX} y={Number((ctrlY * 0.55 + (pillY - 14) * 0.45 - 8).toFixed(1))} textAnchor="middle" fontSize="11.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
                    {Math.round(w * 100)}%
                  </text>
                )}
              </g>
            );
          })}

          {/* Token pills */}
          {active.tokens.map((tok, i) => {
            const w = active.weightsFromIt[i];
            const isQuery = i === itIdx;
            const isMain = w > 0.5;
            return (
              <g key={`${tok}-${i}`}>
                <rect
                  x={Number((xs[i] - 32).toFixed(1))}
                  y={pillY - 14}
                  width={64}
                  height={28}
                  rx={8}
                  fill={
                    isQuery
                      ? 'var(--color-accent)'
                      : isMain
                        ? 'var(--color-accent-subtle)'
                        : 'var(--color-bg-subtle)'
                  }
                  stroke={isQuery || isMain ? 'var(--color-accent)' : 'var(--color-border)'}
                  strokeWidth={isQuery || isMain ? '2' : '1.2'}
                />
                <text
                  x={xs[i]}
                  y={pillY + 4}
                  textAnchor="middle"
                  fontSize="11"
                  fontWeight={isQuery || isMain ? '700' : '500'}
                  fill={isQuery ? '#ffffff' : 'var(--color-text)'}
                >
                  {tok}
                </text>
                <text
                  x={xs[i]}
                  y={pillY + 30}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill={isMain ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}
                >
                  {Math.round(w * 100)}%
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.explain}
        </p>
      </div>
    </div>
  );
}
