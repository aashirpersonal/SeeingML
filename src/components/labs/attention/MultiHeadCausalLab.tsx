import { useState } from 'react';

const TOKENS = ['The', 'fast', 'fox', 'jumped', 'high'] as const;

const HEADS = [
  {
    id: 'h1',
    name: 'Head 1: Subject ↔ Action',
    desc: 'Links "jumped" straight back to who jumped ("fox") across the sentence.',
    highlight: [
      [0, 0], [1, 1], [2, 2], [3, 2], [4, 3],
    ],
  },
  {
    id: 'h2',
    name: 'Head 2: Adjective ↔ Noun',
    desc: 'Links descriptive words ("fast") straight to the noun they describe ("fox").',
    highlight: [
      [0, 0], [1, 2], [2, 1], [3, 3], [4, 3],
    ],
  },
] as const;

export function MultiHeadCausalLab() {
  const [tab, setTab] = useState<'causal' | 'heads'>('causal');
  const [causalMask, setCausalMask] = useState(true);
  const [headIdx, setHeadIdx] = useState(0);

  const activeHead = HEADS[headIdx];
  const pairSet = new Set(activeHead.highlight.map(([r, c]) => `${r}-${c}`));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Causal Look-Ahead Mask &amp; Multi-Head Attention
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose attention feature">
          <button
            type="button"
            aria-pressed={tab === 'causal'}
            onClick={() => setTab('causal')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              tab === 'causal' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Causal Mask (No Peeking!)
          </button>
          <button
            type="button"
            aria-pressed={tab === 'heads'}
            onClick={() => setTab('heads')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              tab === 'heads' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Multi-Head Specialists
          </button>
        </div>
      </div>

      <div className="p-5">
        {tab === 'causal' ? (
          <>
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[var(--color-text)]">
                Row = Query Token · Column = Visible Key Tokens
              </span>
              <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs">
                <button
                  type="button"
                  aria-pressed={!causalMask}
                  onClick={() => setCausalMask(false)}
                  className={`min-h-[28px] cursor-pointer rounded px-2.5 py-0.5 font-medium ${!causalMask ? 'bg-[#4aadbd] text-white' : 'text-[var(--color-text-muted)]'}`}
                >
                  Bidirectional (BERT)
                </button>
                <button
                  type="button"
                  aria-pressed={causalMask}
                  onClick={() => setCausalMask(true)}
                  className={`min-h-[28px] cursor-pointer rounded px-2.5 py-0.5 font-medium ${causalMask ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'}`}
                >
                  Causal Mask (GPT / LLM)
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <div className="mx-auto grid w-fit grid-cols-6 gap-1.5 text-center font-mono text-xs">
                <div />
                {TOKENS.map((t) => (
                  <div key={`h-${t}`} className="py-1 font-bold text-[var(--color-text-subtle)]">{t}</div>
                ))}
                {TOKENS.map((rowTok, r) => (
                  <div key={`row-${rowTok}`} className="contents">
                    <div className="flex items-center justify-end pr-2 font-bold text-[var(--color-text)]">{rowTok}</div>
                    {TOKENS.map((colTok, c) => {
                      const blocked = causalMask && c > r;
                      return (
                        <div
                          key={`${r}-${c}`}
                          className={`flex h-10 w-14 items-center justify-center rounded font-semibold ${
                            blocked
                              ? 'border border-dashed border-[#c45c5c]/40 bg-[#c45c5c]/10 text-[#c45c5c]'
                              : 'border border-[#4aaa80]/40 bg-[#4aaa80]/15 text-[var(--color-domain-4)]'
                          }`}
                        >
                          {blocked ? '-∞ (0%)' : '✓ Sees'}
                        </div>
                      );
                    })}
                  </div>
                ))}
              </div>
            </div>

            <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
              {causalMask
                ? 'With a Causal Mask, every future column (c > r) is set to -∞ before Softmax so its attention weight equals exact 0%! That prevents "fox" from peeking ahead at "jumped", allowing GPUs to train on ALL next-token positions simultaneously in one parallel pass!'
                : 'In Bidirectional Attention (used by BERT encoders and embedding models), every token sees both past AND future words freely, ideal for search and classification but forbidden for next-word generation.'}
            </p>
          </>
        ) : (
          <>
            <div className="mb-4 flex flex-wrap gap-2" role="group" aria-label="Choose attention head">
              {HEADS.map((h, i) => (
                <button
                  key={h.id}
                  type="button"
                  aria-pressed={headIdx === i}
                  onClick={() => setHeadIdx(i)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold ${
                    headIdx === i
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {h.name}
                </button>
              ))}
            </div>

            <div className="overflow-x-auto">
              <div className="mx-auto grid w-fit grid-cols-6 gap-1.5 text-center font-mono text-xs">
                <div />
                {TOKENS.map((t) => (
                  <div key={`mh-${t}`} className="py-1 font-bold text-[var(--color-text-subtle)]">{t}</div>
                ))}
                {TOKENS.map((rowTok, r) => (
                  <div key={`mrow-${rowTok}`} className="contents">
                    <div className="flex items-center justify-end pr-2 font-bold text-[var(--color-text)]">{rowTok}</div>
                    {TOKENS.map((_, c) => {
                      const hot = pairSet.has(`${r}-${c}`);
                      return (
                        <div
                          key={`m-${r}-${c}`}
                          className={`flex h-10 w-14 items-center justify-center rounded font-semibold ${
                            hot
                              ? 'border border-[var(--color-accent)] bg-[var(--color-accent)]/25 text-[var(--color-accent-text)]'
                              : 'border border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text-subtle)]'
                          }`}
                        >
                          {hot ? 'High' : '·'}
                        </div>
                      );
                    })}
                  </div>
                ))}
              </div>
            </div>

            <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
              <strong>{activeHead.name}:</strong> {activeHead.desc} Real LLMs run 32 to 128 independent attention heads side by side in every layer, then concatenate their findings so one layer captures grammar, pronouns, facts, and code brackets all at once!
            </p>
          </>
        )}
      </div>
    </div>
  );
}
