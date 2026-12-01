import { useMemo, useState } from 'react';
import { computeAttentionForQuery, TINY_QKV_TOKENS } from '@lib/utils/attention';

export function QkvLibraryLab() {
  const [qIdx, setQIdx] = useState(3); // default "slept" looking for its subject "cat"!
  const res = useMemo(() => computeAttentionForQuery(qIdx), [qIdx]);
  const queryTok = TINY_QKV_TOKENS[qIdx];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Inside Query (Q), Key (K), and Value (V) Step by Step
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Active Query: <strong className="text-[var(--color-accent-text)]">"{queryTok.word}"</strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 flex flex-wrap items-center gap-2" role="group" aria-label="Choose query token">
          <span className="text-xs font-semibold text-[var(--color-text)]">Pick Query Token (What am I looking for?):</span>
          {TINY_QKV_TOKENS.map((t, i) => (
            <button
              key={t.word}
              type="button"
              aria-pressed={qIdx === i}
              onClick={() => setQIdx(i)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                qIdx === i
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              "{t.word}" ({t.role})
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-4">
          {TINY_QKV_TOKENS.map((tok, i) => {
            const pct = Math.round(res.weights[i] * 100);
            const isTop = res.weights[i] === Math.max(...res.weights);
            return (
              <div
                key={tok.word}
                className={`rounded-[var(--radius-md)] border p-3 font-mono text-xs ${
                  isTop
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                    : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)]'
                }`}
              >
                <div className="flex items-center justify-between">
                  <strong className="text-sm text-[var(--color-text)]">"{tok.word}"</strong>
                  <span className="text-[10px] text-[var(--color-text-subtle)]">Key #{i + 1}</span>
                </div>
                <div className="mt-2 space-y-1 text-[11px] text-[var(--color-text-muted)]">
                  <div>1. Q · K = <strong className="text-[var(--color-text)]">{res.rawDots[i].toFixed(2)}</strong></div>
                  <div>2. ÷ √4 = <strong className="text-[var(--color-text)]">{res.scaled[i].toFixed(2)}</strong></div>
                  <div>3. Softmax = <strong className={isTop ? 'text-[var(--color-accent-text)]' : 'text-[var(--color-text)]'}>{pct}%</strong></div>
                </div>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div className="h-full rounded-full bg-[var(--color-accent)] transition-all duration-300" style={{ width: `${Math.max(3, pct)}%` }} />
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/40 bg-[#4aaa80]/10 px-4 py-3 text-xs">
          <strong className="text-[var(--color-domain-4)]">4. Blended Output Vector for "{queryTok.word}":</strong>{' '}
          <span className="font-mono font-bold text-[var(--color-text)]">
            [{res.output[0].toFixed(2)}, {res.output[1].toFixed(2)}]
          </span>{' '}
          <span className="text-[var(--color-text-muted)]">
            (exact weighted sum of every token's Value vector using the 4 Softmax % bars above!)
          </span>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Think of a library search: your current word writes a <strong>Query (Q)</strong> slip ("Who did the sleeping?"), matches it against every book's spine label <strong>Key (K)</strong> via dot product, converts scores to percentages with Softmax, and blends the actual book pages <strong>Values (V)</strong> together!
        </p>
      </div>
    </div>
  );
}
