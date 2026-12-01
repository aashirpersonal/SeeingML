import { useState } from 'react';

type LabPart = 'chunking' | 'hybrid';
type ChunkMode = 'badCut' | 'cleanOverlap';
type QueryStyle = 'exactCode' | 'paraphrase';

const TEST_QUERIES = {
  exactCode: {
    label: 'Exact Code Query: "Error INV-402"',
    queryText: 'What does Error Code INV-402 mean?',
    engines: [
      {
        name: 'Exact Keywords (BM25)',
        score: 96,
        status: 'Hit',
        colorVar: 'var(--color-domain-4)',
        snippetSource: 'billing_handbook.pdf · p.12',
        snippetText:
          'Error Code INV-402: Shown when an invoice over $1,000 is missing a valid tax ID. Fix: add tax ID and click Re-issue Invoice.',
        note: 'Wins! Exact word matching locks straight onto the literal code "INV-402".',
      },
      {
        name: 'Meaning Search (Vectors)',
        score: 42,
        status: 'Wrong Code',
        colorVar: 'var(--color-domain-5)',
        snippetSource: 'billing_handbook.pdf · p.15',
        snippetText:
          'Error Code INV-408: Shown when a PDF invoice download link expires after 7 days. Fix: send a fresh link.',
        note: 'Struggles! Meaning embeddings blur rare arbitrary codes like INV-402 and INV-408 together.',
      },
      {
        name: 'Hybrid Search (BM25 + Vectors + Reranker)',
        score: 99,
        status: 'Best Hit',
        colorVar: 'var(--color-domain-4)',
        isHybrid: true,
        snippetSource: 'billing_handbook.pdf · p.12',
        snippetText:
          'Error Code INV-402: Shown when an invoice over $1,000 is missing a valid tax ID. Fix: add tax ID and click Re-issue Invoice.',
        note: 'Wins both! Rank merging (RRF) pulls the exact BM25 match to the top, and the Reranker confirms it directly answers the question.',
      },
    ],
    takeaway:
      'Pure Meaning Search guessed the wrong invoice code (INV-408 instead of INV-402)! Hybrid Search merges Exact Keywords (BM25) with Meaning Search via RRF so rare codes never slip through.',
  },
  paraphrase: {
    label: 'Meaning Query: "Can I get my money back?"',
    queryText: 'Can I get my money back on a Pro plan?',
    engines: [
      {
        name: 'Exact Keywords (BM25)',
        score: 18,
        status: 'Missed',
        colorVar: 'var(--color-domain-6)',
        snippetSource: 'office_perks.md · p.2',
        snippetText:
          'Need cash back after buying team snacks? Upload your receipt to the office expenses folder by Friday.',
        note: 'Fails! Your policy says "refund", never "money back", so pure keyword search grabs an unrelated cash-back page.',
      },
      {
        name: 'Meaning Search (Vectors)',
        score: 93,
        status: 'Hit',
        colorVar: 'var(--color-domain-4)',
        snippetSource: 'policy_q4_2026.pdf · p.4',
        snippetText:
          'Effective Oct 1, 2026: Annual Pro subscriptions qualify for a 14-day full refund; monthly renewals are refundable within 48 hours.',
        note: 'Wins! Meaning embeddings know "money back" and "refund" sit right next door in meaning space.',
      },
      {
        name: 'Hybrid Search (BM25 + Vectors + Reranker)',
        score: 97,
        status: 'Best Hit',
        colorVar: 'var(--color-domain-4)',
        isHybrid: true,
        snippetSource: 'policy_q4_2026.pdf · p.4',
        snippetText:
          'Effective Oct 1, 2026: Annual Pro subscriptions qualify for a 14-day full refund; monthly renewals are refundable within 48 hours.',
        note: 'Wins! Rank merging (RRF) keeps the strong meaning match at #1 while the Reranker drops the off-topic cash-back snippet.',
      },
    ],
    takeaway:
      'Pure Exact Keywords failed because the user said "money back" instead of "refund". Hybrid Search keeps Meaning Search\'s superpower while staying rock-solid on exact codes too!',
  },
} as const;

export function ChunkingHybridLab() {
  const [part, setPart] = useState<LabPart>('chunking');
  const [chunkMode, setChunkMode] = useState<ChunkMode>('badCut');
  const [qType, setQType] = useState<QueryStyle>('exactCode');
  const activeQuery = TEST_QUERIES[qType];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ background: 'var(--color-domain-3)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Document Chunking &amp; Hybrid Search
          </span>
        </div>

        {/* Part Switcher */}
        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose lab part"
        >
          <button
            type="button"
            aria-pressed={part === 'chunking'}
            onClick={() => setPart('chunking')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              part === 'chunking'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Part 1: Chunking
          </button>
          <button
            type="button"
            aria-pressed={part === 'hybrid'}
            onClick={() => setPart('hybrid')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              part === 'hybrid'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Part 2: Hybrid Search
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {part === 'chunking' ? (
          <div>
            {/* Chunking Mode Toggle */}
            <div
              className="mb-4 flex flex-wrap gap-2"
              role="group"
              aria-label="Choose document chunking style"
            >
              <button
                type="button"
                aria-pressed={chunkMode === 'badCut'}
                onClick={() => setChunkMode('badCut')}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  chunkMode === 'badCut'
                    ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Bad Tiny Cut (Splits Answer in Half)
              </button>
              <button
                type="button"
                aria-pressed={chunkMode === 'cleanOverlap'}
                onClick={() => setChunkMode('cleanOverlap')}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  chunkMode === 'cleanOverlap'
                    ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Clean Overlapping Chunks (~300 to 600 words)
              </button>
            </div>

            {/* Visual Slicing Preview */}
            <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs">
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Handbook Page: policy_q4_2026.pdf
                </span>
                <span
                  className="rounded-full px-2 py-0.5 text-[10px] font-bold"
                  style={{
                    backgroundColor:
                      chunkMode === 'badCut'
                        ? 'color-mix(in srgb, var(--color-domain-6) 16%, transparent)'
                        : 'color-mix(in srgb, var(--color-domain-4) 16%, transparent)',
                    color:
                      chunkMode === 'badCut'
                        ? 'var(--color-domain-6)'
                        : 'var(--color-domain-4)',
                  }}
                >
                  {chunkMode === 'badCut'
                    ? 'Chopped mid-sentence! (No overlap)'
                    : 'Clean paragraph split + ~10% to 15% overlap'}
                </span>
              </div>

              {chunkMode === 'badCut' ? (
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <div
                    className="rounded-[var(--radius-md)] border p-3"
                    style={{
                      borderColor: 'color-mix(in srgb, var(--color-domain-6) 55%, transparent)',
                      backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 8%, transparent)',
                    }}
                  >
                    <div className="mb-1 flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--color-domain-6)]">
                      <span>Chunk A (Retrieved by Search)</span>
                      <span>Cut Here ✂</span>
                    </div>
                    <div className="leading-relaxed text-[var(--color-text)]">
                      "Effective Oct 1, 2026: Pro subscriptions qualify for a{' '}
                      <strong>14-day full refund</strong> with no cancellation fee..."
                    </div>
                  </div>

                  <div className="rounded-[var(--radius-md)] border border-dashed border-[var(--color-border)] bg-[var(--color-bg-elevated)] p-3 opacity-75">
                    <div className="mb-1 flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-subtle)]">
                      <span>Chunk B (Left Behind!)</span>
                      <span>Not Retrieved</span>
                    </div>
                    <div className="leading-relaxed text-[var(--color-text-muted)]">
                      "...for <strong>Annual plans only</strong>. Monthly plan renewals are only
                      refundable within 48 hours of billing."
                    </div>
                  </div>
                </div>
              ) : (
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <div
                    className="rounded-[var(--radius-md)] border p-3"
                    style={{
                      borderColor: 'color-mix(in srgb, var(--color-domain-4) 55%, transparent)',
                      backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 8%, transparent)',
                    }}
                  >
                    <div className="mb-1 flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
                      <span>Chunk 1 (Complete Refund Rule)</span>
                      <span>~350 words</span>
                    </div>
                    <div className="leading-relaxed text-[var(--color-text)]">
                      "Effective Oct 1, 2026: Pro subscriptions qualify for a 14-day full refund
                      for Annual plans only.{' '}
                      <span
                        className="rounded px-1 py-0.5 font-medium"
                        style={{
                          backgroundColor:
                            'color-mix(in srgb, var(--color-domain-5) 22%, transparent)',
                          color: 'var(--color-text)',
                        }}
                      >
                        Monthly plan renewals are only refundable within 48 hours of billing.
                      </span>
                      "
                    </div>
                  </div>

                  <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] p-3">
                    <div className="mb-1 flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]">
                      <span>Chunk 2 (Next Section + Overlap Bridge)</span>
                      <span>~10% to 15% shared</span>
                    </div>
                    <div className="leading-relaxed text-[var(--color-text-muted)]">
                      <span
                        className="rounded px-1 py-0.5 font-medium"
                        style={{
                          backgroundColor:
                            'color-mix(in srgb, var(--color-domain-5) 22%, transparent)',
                          color: 'var(--color-text)',
                        }}
                      >
                        Monthly plan renewals are only refundable within 48 hours of billing.
                      </span>{' '}
                      Self-serve refunds process back to your original payment card within 5
                      business days.
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Resulting AI Answer */}
            <div
              className="rounded-[var(--radius-lg)] border p-3.5 text-xs leading-relaxed"
              style={{
                borderColor:
                  chunkMode === 'badCut'
                    ? 'color-mix(in srgb, var(--color-domain-6) 50%, transparent)'
                    : 'color-mix(in srgb, var(--color-domain-4) 50%, transparent)',
                backgroundColor:
                  chunkMode === 'badCut'
                    ? 'color-mix(in srgb, var(--color-domain-6) 10%, transparent)'
                    : 'color-mix(in srgb, var(--color-domain-4) 10%, transparent)',
              }}
            >
              <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-subtle)]">
                User asks: "Can I get a 14-day refund on my monthly Pro renewal?"
              </div>
              <div className="mt-1.5 text-sm font-medium text-[var(--color-text)]">
                {chunkMode === 'badCut'
                  ? 'AI sees only Chunk A -> "Yes! Pro plans include a 14-day full refund." (Wrong! The exception was chopped off!)'
                  : 'AI sees Chunk 1 intact -> "No: the 14-day refund applies to Annual plans only. Monthly renewals have a 48-hour refund window."'}
              </div>
              <div
                aria-live="polite"
                className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-2.5 text-[var(--color-text-muted)]"
              >
                <span>
                  {chunkMode === 'badCut'
                    ? 'A tiny cut sliced the rule right before its exception. Click "Clean Overlapping Chunks" to fix it!'
                    : 'Rule of thumb: slice into ~300 to 600 word chunks on paragraph breaks with ~10% to 15% overlap (amber bridge above) so every snippet stays self-contained!'}
                </span>
                <button
                  type="button"
                  onClick={() => setPart('hybrid')}
                  className="min-h-[28px] shrink-0 cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-2.5 py-1 text-[11px] font-semibold text-white transition-opacity hover:opacity-90"
                >
                  Next: Part 2 (Hybrid Search) →
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div>
            {/* Query Style Toggle */}
            <div
              className="mb-3 flex flex-wrap gap-2"
              role="group"
              aria-label="Choose search query style"
            >
              {(['exactCode', 'paraphrase'] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  aria-pressed={qType === k}
                  onClick={() => setQType(k)}
                  className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                    qType === k
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {TEST_QUERIES[k].label}
                </button>
              ))}
            </div>

            <div className="mb-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text-muted)]">
              <strong className="text-[var(--color-text)]">Searching company handbook for:</strong>{' '}
              "{activeQuery.queryText}"
            </div>

            {/* Engine Comparison Rows */}
            <div className="flex flex-col gap-3">
              {activeQuery.engines.map((e) => (
                <div
                  key={e.name}
                  className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs"
                >
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <strong className="text-[var(--color-text)]">{e.name}</strong>
                      {'isHybrid' in e && e.isHybrid && (
                        <span className="rounded-full bg-[var(--color-accent-subtle)] px-2 py-0.5 text-[10px] font-semibold text-[var(--color-accent-text)]">
                          Rank Merge (RRF) + Reranker
                        </span>
                      )}
                    </div>
                    <span
                      className="font-mono text-xs font-bold"
                      style={{ color: e.colorVar }}
                    >
                      Found Answer in Top 3: {e.score}%
                    </span>
                  </div>

                  {/* Bar */}
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{ width: `${e.score}%`, background: e.colorVar }}
                    />
                  </div>

                  {/* Concrete #1 Winning Snippet */}
                  <div className="mt-2.5 rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3 py-2 text-[11px]">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[10px] font-semibold text-[var(--color-text-subtle)]">
                        #1 Retrieved Snippet: {e.snippetSource}
                      </span>
                      <span
                        className="rounded-full px-2 py-0.5 text-[10px] font-bold text-white"
                        style={{ background: e.colorVar }}
                      >
                        {e.status}
                      </span>
                    </div>
                    <div className="mt-1 leading-relaxed text-[var(--color-text)]">
                      "{e.snippetText}"
                    </div>
                  </div>

                  <div className="mt-2 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                    {e.note}
                  </div>
                </div>
              ))}
            </div>

            {/* Reactive Takeaway */}
            <div
              aria-live="polite"
              className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
            >
              <strong className="text-[var(--color-text)]">Key takeaway:</strong>{' '}
              {activeQuery.takeaway}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
