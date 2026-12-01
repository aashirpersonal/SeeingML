import { useState } from 'react';

const TEST_QUERIES = {
  paraphrase: {
    label: 'Meaning Query: "Can I get my money back?"',
    bm25Score: 18,
    bm25Note: 'FAILS! Your policy uses the word "refund", never "money back", so pure keyword BM25 scores almost 0.',
    vecScore: 93,
    vecNote: 'WINS! Semantic embeddings know "money back" and "refund" sit right next door in meaning space!',
    hybridScore: 97,
    hybridNote: 'WINS! Hybrid Search combines semantic embeddings + BM25 + Cross-Encoder Reranking cleanly.',
  },
  exactCode: {
    label: 'Exact ID Query: "ERR_5092 idempotency"',
    bm25Score: 96,
    bm25Note: 'WINS! Exact lexical matching locks immediately onto the literal token "ERR_5092"!',
    vecScore: 42,
    vecNote: 'STRUGGLES! Dense vector embeddings blur rare arbitrary error IDs like ERR_5092 and ERR_5098 together.',
    hybridScore: 99,
    hybridNote: 'WINS BOTH! Reciprocal Rank Fusion merges BM25 exact hits with semantic vector hits, crushing both query types!',
  },
} as const;

export function ChunkingHybridLab() {
  const [qType, setQType] = useState<'paraphrase' | 'exactCode'>('exactCode');
  const active = TEST_QUERIES[qType];

  const engines = [
    { name: 'Keyword Only (BM25)', score: active.bm25Score, note: active.bm25Note, color: active.bm25Score >= 80 ? '#4aaa80' : '#c45c5c' },
    { name: 'Vector Embeddings Only', score: active.vecScore, note: active.vecNote, color: active.vecScore >= 80 ? '#4aaa80' : '#d4904a' },
    { name: 'Hybrid Search (BM25 + Vectors + Reranker)', score: active.hybridScore, note: active.hybridNote, color: '#4aaa80' },
  ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aadbd]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Why Production RAG Uses Hybrid Search (BM25 + Vectors)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 flex flex-wrap gap-2" role="group" aria-label="Choose search query style">
          {(['exactCode', 'paraphrase'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={qType === k}
              onClick={() => setQType(k)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                qType === k
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
              }`}
            >
              {TEST_QUERIES[k].label}
            </button>
          ))}
        </div>

        <div className="flex flex-col gap-3">
          {engines.map((e) => (
            <div key={e.name} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs">
              <div className="mb-1.5 flex items-center justify-between">
                <strong className="text-[var(--color-text)]">{e.name}</strong>
                <span className="font-mono font-bold" style={{ color: e.color }}>
                  Recall@3: {e.score}%
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div className="h-full rounded-full transition-all duration-300" style={{ width: `${e.score}%`, background: e.color }} />
              </div>
              <p className="mt-2 text-[11px] leading-relaxed text-[var(--color-text-muted)]">{e.note}</p>
            </div>
          ))}
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong>Chunking rule of thumb:</strong> slice documents into ~300–600 token chunks with ~10–15% overlap (splitting cleanly on headings and paragraphs, never mid-sentence) so each retrieved snippet carries crisp, self-contained context!
        </p>
      </div>
    </div>
  );
}
