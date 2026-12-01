import { useMemo, useState } from 'react';
import { computeAttentionForQuery, TINY_QKV_TOKENS } from '@lib/utils/attention';

interface LibraryMeta {
  readonly questionCard: string;
  readonly topicTag: string;
  readonly meaningNote: string;
  readonly blendedSummary: string;
  readonly colorVar: string;
}

const LIBRARY_META: readonly LibraryMeta[] = [
  {
    questionCard: 'Which specific thing in this sentence am I pointing to?',
    topicTag: 'Pointer / Grammar word',
    meaningNote: 'Pointer (The)',
    blendedSummary:
      'Updated "The" leans heavily toward "cat", so the model links this pointer directly to the main animal.',
    colorVar: 'var(--color-domain-3)',
  },
  {
    questionCard: 'Who or what in this sentence is feeling tired?',
    topicTag: 'Feeling / State (adjective)',
    meaningNote: 'Low energy (tired)',
    blendedSummary:
      'Updated "tired" pulls in mostly "cat", anchoring this sleepy feeling directly to the animal.',
    colorVar: 'var(--color-domain-5)',
  },
  {
    questionCard: 'What describes me, and what action did I do?',
    topicTag: 'Living animal (subject)',
    meaningNote: 'Animal (cat)',
    blendedSummary:
      'Updated "cat" blends "tired" and "slept" almost evenly, turning a generic cat into a sleepy cat taking a nap!',
    colorVar: 'var(--color-accent)',
  },
  {
    questionCard: 'Who did the sleeping, and how did they feel?',
    topicTag: 'Resting action (verb)',
    meaningNote: 'Action (slept)',
    blendedSummary:
      'Updated "slept" blends mostly "cat", its own action "slept", and "tired", so the model knows a tired cat did the sleeping!',
    colorVar: 'var(--color-domain-4)',
  },
];

function toWholePercents(weights: readonly number[]): number[] {
  const exact = weights.map((w) => w * 100);
  const floors = exact.map((v) => Math.floor(v));
  const remainder = 100 - floors.reduce((a, b) => a + b, 0);
  const order = exact
    .map((v, i) => ({ i, frac: v - floors[i] }))
    .sort((a, b) => b.frac - a.frac);
  const out = [...floors];
  for (let k = 0; k < remainder; k++) {
    out[order[k % order.length].i] += 1;
  }
  return out;
}

export function QkvLibraryLab() {
  const [qIdx, setQIdx] = useState(3); // default "slept" searching for who did the sleeping ("cat")
  const res = useMemo(() => computeAttentionForQuery(qIdx), [qIdx]);
  const percents = useMemo(() => toWholePercents(res.weights), [res.weights]);

  const queryTok = TINY_QKV_TOKENS[qIdx];
  const queryMeta = LIBRARY_META[qIdx];

  const topIdx = useMemo(() => {
    let best = 0;
    for (let i = 1; i < percents.length; i++) {
      if (percents[i] > percents[best]) best = i;
    }
    return best;
  }, [percents]);

  const rankedMix = useMemo(
    () =>
      TINY_QKV_TOKENS.map((tok, i) => ({
        index: i,
        word: tok.word,
        pct: percents[i],
        meaningNote: LIBRARY_META[i].meaningNote,
        colorVar: LIBRARY_META[i].colorVar,
      })).sort((a, b) => b.pct - a.pct),
    [percents],
  );

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: The Library Search (Query, Key, and Value)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Active word: <strong className="text-[var(--color-accent-text)]">"{queryTok.word}"</strong>
        </span>
      </div>

      <div className="p-4 sm:p-5">
        <div className="mb-4 flex flex-wrap items-center gap-2" role="group" aria-label="Choose active word to search the sentence">
          <span className="text-xs font-semibold text-[var(--color-text)]">
            Click a word in the sentence:
          </span>
          {TINY_QKV_TOKENS.map((t, i) => (
            <button
              key={t.word}
              type="button"
              aria-pressed={qIdx === i}
              onClick={() => setQIdx(i)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                qIdx === i
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              "{t.word}"
            </button>
          ))}
        </div>

        {/* Step 1: Question Card (Query) */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-accent)]/45 bg-[var(--color-accent-subtle)] px-4 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-[var(--color-accent)] font-mono text-[11px] font-bold text-white">
              1
            </span>
            <span className="text-xs font-bold uppercase tracking-wider text-[var(--color-accent-text)]">
              Question Card (Query) for "{queryTok.word}"
            </span>
          </div>
          <div className="mt-1.5 text-sm font-semibold text-[var(--color-text)]">
            "{queryMeta.questionCard}"
          </div>
        </div>

        {/* Visual flow connector */}
        <div className="my-2 flex items-center justify-center gap-2 text-[11px] font-semibold text-[var(--color-text-subtle)]" aria-hidden="true">
          <span>↓</span>
          <span>Compare this Question Card against every word's Topic Tag below</span>
          <span>↓</span>
        </div>

        {/* Step 2: Topic Tags (Keys) -> Match Score -> Softmax % Spotlight */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 sm:p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-[var(--color-domain-3)] font-mono text-[11px] font-bold text-white">
                2
              </span>
              <span className="text-xs font-bold uppercase tracking-wider text-[var(--color-text)]">
                Match Against Every Word's Topic Tag (Key) -&gt; Spotlight % (Softmax)
              </span>
            </div>
            <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
              Percentages always sum to 100%
            </span>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {TINY_QKV_TOKENS.map((tok, i) => {
              const meta = LIBRARY_META[i];
              const pct = percents[i];
              const isTop = i === topIdx;
              return (
                <div
                  key={tok.word}
                  className={`rounded-[var(--radius-md)] border p-3 transition-colors ${
                    isTop
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)]'
                      : 'border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5">
                      <span
                        className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                        style={{ backgroundColor: meta.colorVar }}
                        aria-hidden="true"
                      />
                      <strong className="text-sm text-[var(--color-text)]">"{tok.word}"</strong>
                    </div>
                    {isTop && (
                      <span className="rounded bg-[var(--color-accent)] px-1.5 py-0.5 text-[10px] font-bold text-white">
                        Top match
                      </span>
                    )}
                  </div>

                  <div className="mt-1.5 text-[11px] text-[var(--color-text-muted)]">
                    <span className="font-semibold text-[var(--color-text-subtle)]">Topic Tag:</span>{' '}
                    {meta.topicTag}
                  </div>

                  <div className="mt-2.5 flex items-center justify-between rounded bg-[var(--color-bg)] px-2 py-1.5 font-mono text-[11px]">
                    <span className="text-[var(--color-text-muted)]">
                      Match <strong className="text-[var(--color-text)]">{res.scaled[i].toFixed(2)}</strong>
                    </span>
                    <span className="text-[var(--color-text-subtle)]" aria-hidden="true">-&gt;</span>
                    <strong
                      className={isTop ? 'text-[var(--color-accent-text)]' : 'text-[var(--color-text)]'}
                    >
                      {pct}%
                    </strong>
                  </div>

                  <div
                    className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]"
                    role="progressbar"
                    aria-valuenow={pct}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`Spotlight share for ${tok.word}`}
                  >
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{
                        width: `${Math.max(4, pct)}%`,
                        backgroundColor: meta.colorVar,
                      }}
                    />
                  </div>

                  <div className="mt-2 text-[10.5px] text-[var(--color-text-subtle)]">
                    Notes inside: <span className="font-medium text-[var(--color-text-muted)]">{meta.meaningNote}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Visual flow connector */}
        <div className="my-2 flex items-center justify-center gap-2 text-[11px] font-semibold text-[var(--color-text-subtle)]" aria-hidden="true">
          <span>↓</span>
          <span>Mix each word's Meaning Notes using those exact percentages</span>
          <span>↓</span>
        </div>

        {/* Step 3: Blended Meaning Summary (Value) */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-domain-4)]/45 bg-[var(--color-bg)] p-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-[var(--color-domain-4)] font-mono text-[11px] font-bold text-white">
              3
            </span>
            <span className="text-xs font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
              Blended Meaning Summary (Value) for "{queryTok.word}"
            </span>
          </div>

          {/* 100% Stacked Meaning Mix Bar */}
          <div
            className="mt-3 flex h-6 w-full overflow-hidden rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)]"
            role="img"
            aria-label={`Blended meaning mix for ${queryTok.word}: ${rankedMix.map((m) => `${m.pct}% ${m.meaningNote}`).join(', ')}`}
          >
            {rankedMix.map((seg) => (
              <div
                key={seg.word}
                className="flex h-full items-center justify-center overflow-hidden text-[10px] font-bold text-white transition-all duration-300"
                style={{
                  width: `${seg.pct}%`,
                  backgroundColor: seg.colorVar,
                }}
                title={`${seg.pct}% ${seg.meaningNote}`}
              >
                {seg.pct >= 15 ? `${seg.pct}%` : ''}
              </div>
            ))}
          </div>

          {/* Human-readable recipe breakdown */}
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
            {rankedMix.map((seg, idx) => (
              <div key={seg.word} className="inline-flex items-center gap-1.5">
                {idx > 0 && (
                  <span className="font-mono font-bold text-[var(--color-text-subtle)]" aria-hidden="true">
                    +
                  </span>
                )}
                <span className="inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-1 font-medium text-[var(--color-text)]">
                  <span
                    className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                    style={{ backgroundColor: seg.colorVar }}
                    aria-hidden="true"
                  />
                  <span className="font-mono font-bold">{seg.pct}%</span>
                  <span className="text-[var(--color-text-muted)]">{seg.meaningNote}</span>
                </span>
              </div>
            ))}
          </div>

          <div className="mt-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Result:</strong> {queryMeta.blendedSummary}
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Library recap for "{queryTok.word}":</strong>{' '}
          "{queryTok.word}" sent out its Question Card (Query), found the strongest Topic Tag (Key) match on{' '}
          <strong className="text-[var(--color-accent-text)]">
            "{TINY_QKV_TOKENS[topIdx].word}" ({percents[topIdx]}%)
          </strong>
          , and blended all four words' Meaning Notes (Values) into a context-rich update. Click another word above to watch the search question and meaning mix change!
        </div>
      </div>
    </div>
  );
}
