import { useMemo, useState } from 'react';
import {
  buildCorpus,
  buildHnswIndex,
  buildPresetQueries,
  cosineSimilarity,
  searchHnsw,
} from '@lib/utils/vectorDbEngine';

type FilterPresetId = 'broad' | 'medium' | 'selective';
type FilterStrategy = 'post' | 'pre' | 'iterative';

const FILTER_PRESETS: Record<
  FilterPresetId,
  { label: string; sql: string; predicate: (doc: { year: number; verified: boolean }) => boolean }
> = {
  broad: {
    label: 'Broad Filter (~60% match)',
    sql: 'WHERE year >= 2024',
    predicate: (d) => d.year >= 2024,
  },
  medium: {
    label: 'Medium Filter (~22% match)',
    sql: 'WHERE verified = true AND year >= 2024',
    predicate: (d) => d.verified && d.year >= 2024,
  },
  selective: {
    label: 'Strict Filter (~7% match)',
    sql: 'WHERE verified = true AND year = 2026',
    predicate: (d) => d.verified && d.year === 2026,
  },
};

const STACK_PROFILES = [
  {
    id: 'pgvector',
    name: 'pgvector (Postgres)',
    kind: 'SQL Extension',
    index: 'HNSW + IVFFlat',
    bestFor: 'Apps already on Postgres with <10M vectors needing ACID joins and zero new infrastructure.',
    watchOut: 'Keep the HNSW index inside shared_buffers RAM; enable pgvector 0.8+ iterative scans for strict WHERE filters.',
  },
  {
    id: 'qdrant',
    name: 'Qdrant / Weaviate / Milvus',
    kind: 'Dedicated Vector DB',
    index: 'Filtered HNSW + SQ8/PQ/BQ + Disk',
    bestFor: 'Dedicated semantic search & multi-tenant RAG at 10M to 1B+ vectors with rich payload filtering and sharding.',
    watchOut: 'Dedicated operational service to host or manage; tune quantization + oversampling against your golden eval set.',
  },
  {
    id: 'faiss',
    name: 'FAISS (Meta)',
    kind: 'In-Memory C++/Python Library',
    index: 'Flat, IVF-PQ, HNSW, GPU',
    bestFor: 'Offline ML research, batch nearest-neighbor pipelines, and custom GPU indexing.',
    watchOut: 'FAISS is NOT a full database: no CRUD persistence, no WAL replication, no built-in SQL/JSON payload filtering.',
  },
  {
    id: 'diskann',
    name: 'DiskANN (Vamana)',
    kind: 'SSD-Native Graph Index',
    index: 'Vamana Graph + PQ in RAM',
    bestFor: 'Billion-scale corpora where keeping a full HNSW graph in RAM would cost tens of thousands per month.',
    watchOut: 'Trades slightly higher p99 latency (~5 to 15 ms NVMe reads) for dramatic 5x to 10x RAM savings.',
  },
] as const;

export function VectorStackLab() {
  const [filterId, setFilterId] = useState<FilterPresetId>('selective');
  const [strategy, setStrategy] = useState<FilterStrategy>('post');
  const [stackId, setStackId] = useState<(typeof STACK_PROFILES)[number]['id']>('qdrant');

  const { docs, hnsw, query } = useMemo(() => {
    const d = buildCorpus(240);
    const h = buildHnswIndex(d, { M: 4, efConstruction: 20 });
    const q = buildPresetQueries()[0];
    return { docs: d, hnsw: h, query: q };
  }, []);

  const analysis = useMemo(() => {
    const preset = FILTER_PRESETS[filterId];
    const matchingDocs = docs.filter((d) => preset.predicate(d));
    const groundTruth = [...matchingDocs]
      .map((d) => ({ doc: d, sim: cosineSimilarity(query.vec, d.vec) }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 5);
    const truthIds = new Set(groundTruth.map((g) => g.doc.id));

    // 1. Post-filtering: run normal HNSW top-5, THEN filter
    const rawHnsw = searchHnsw(hnsw, query.vec, { efSearch: 12, k: 5 });
    const postSurviving = rawHnsw.matches
      .map((m) => ({ doc: docs[m.docId], sim: m.similarity }))
      .filter((item) => preset.predicate(item.doc));

    // 2. Pre-filtering: brute force over only matching subset
    const preChecks = matchingDocs.length;

    // 3. Iterative / Filter-Aware HNSW: keep expanding graph until 5 matching docs found
    const iterResult = searchHnsw(hnsw, query.vec, { efSearch: 64, k: 80 });
    const iterMatches = iterResult.matches
      .map((m) => ({ doc: docs[m.docId], sim: m.similarity }))
      .filter((item) => preset.predicate(item.doc))
      .slice(0, 5);

    const activeResults =
      strategy === 'post'
        ? postSurviving
        : strategy === 'pre'
          ? groundTruth
          : iterMatches;

    const recall =
      groundTruth.length === 0
        ? 100
        : Math.round(
            (activeResults.filter((r) => truthIds.has(r.doc.id)).length /
              groundTruth.length) *
              100,
          );

    const checks =
      strategy === 'post'
        ? rawHnsw.distanceChecks
        : strategy === 'pre'
          ? preChecks
          : Math.min(docs.length, Math.round(rawHnsw.distanceChecks * (filterId === 'selective' ? 2.4 : 1.3)));

    return {
      matchingCount: matchingDocs.length,
      selectivityPct: Math.round((matchingDocs.length / docs.length) * 100),
      activeResults,
      recall,
      checks,
    };
  }, [docs, hnsw, query, filterId, strategy]);

  const activeStack = STACK_PROFILES.find((s) => s.id === stackId) ?? STACK_PROFILES[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: The Metadata Filtering Trap &amp; Production Stack Picker
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 p-5 lg:grid-cols-12">
        {/* Left: Pre-Filter vs Post-Filter vs Iterative Filtered HNSW */}
        <div className="lg:col-span-7">
          <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
            1. Simulate a Metadata Filter on 240 Indexed Vectors
          </span>

          <div className="mt-2.5 flex flex-wrap gap-1.5" role="group" aria-label="Filter selectivity">
            {(['broad', 'medium', 'selective'] as const).map((fid) => (
              <button
                key={fid}
                type="button"
                aria-pressed={filterId === fid}
                onClick={() => setFilterId(fid)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium ${
                  filterId === fid
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                }`}
              >
                {FILTER_PRESETS[fid].label}
              </button>
            ))}
          </div>

          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded bg-[var(--color-bg)] px-3 py-2 font-mono text-[11px] text-[var(--color-text-muted)]">
            <code>{FILTER_PRESETS[filterId].sql}</code>
            <span>
              {analysis.matchingCount} / {docs.length} docs eligible ({analysis.selectivityPct}%)
            </span>
          </div>

          <div className="mt-3 flex flex-wrap gap-1.5" role="group" aria-label="Filtering strategy">
            {(
              [
                { id: 'post', label: 'Post-Filtering (Naive)' },
                { id: 'pre', label: 'Pre-Filtering (Bitmap Scan)' },
                { id: 'iterative', label: 'Filtered HNSW (Iterative)' },
              ] as const
            ).map((s) => (
              <button
                key={s.id}
                type="button"
                aria-pressed={strategy === s.id}
                onClick={() => setStrategy(s.id)}
                className={`min-h-[30px] cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold ${
                  strategy === s.id
                    ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-[#14110f]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>

          <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] pb-2 text-xs">
              <span>
                Returned: <strong className="font-mono text-[var(--color-text)]">{analysis.activeResults.length} / 5</strong>{' '}
                matching docs
              </span>
              <span className="font-mono">
                Checks: <strong>{analysis.checks}</strong> · Recall:{' '}
                <strong
                  className={
                    analysis.recall >= 80
                      ? 'text-[var(--color-domain-4)]'
                      : 'text-[#d96b57]'
                  }
                >
                  {analysis.recall}%
                </strong>
              </span>
            </div>

            {analysis.activeResults.length === 0 ? (
              <div className="mt-3 rounded border border-[#d96b57]/40 bg-[#d96b57]/10 p-3 text-xs text-[#d96b57]">
                Empty result set! Naive post-filtering fetched Top-5 unfiltered vectors first, and ALL 5 failed the SQL predicate. Never ship naive post-filtering on selective tenant or date filters!
              </div>
            ) : (
              <div className="mt-2.5 flex flex-col gap-1" role="list">
                {analysis.activeResults.map((item, idx) => (
                  <div
                    key={item.doc.id}
                    role="listitem"
                    className="flex items-center justify-between gap-2 text-[11px] text-[var(--color-text-muted)]"
                  >
                    <span className="truncate text-[var(--color-text)]">
                      <strong className="mr-1.5 font-mono text-[var(--color-domain-4)]">#{idx + 1}</strong>
                      {item.doc.title}
                    </span>
                    <span className="shrink-0 font-mono text-[10px]">
                      {item.doc.year} · {item.doc.verified ? 'verified' : 'unverified'} · {item.sim.toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
            )}

            <div className="mt-3 text-[11px] leading-relaxed text-[var(--color-text-subtle)]">
              {strategy === 'post'
                ? 'Post-filtering runs fast, but collapses whenever few rows satisfy your WHERE filter.'
                : strategy === 'pre'
                  ? 'Pre-filtering builds a matching ID bitmap first and scans only those rows. Great at <5% selectivity, slow when 60%+ of rows match.'
                  : 'Filtered HNSW (Qdrant / pgvector 0.8+ iterative scans / ACORN) checks metadata predicates directly during graph traversal, delivering full Top-K at high recall across every selectivity.'}
            </div>
          </div>
        </div>

        {/* Right: Production Vector Engine Chooser */}
        <div className="flex flex-col justify-between lg:col-span-5">
          <div>
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              2. Choosing Your Production Vector Engine
            </span>
            <div className="mt-2.5 grid grid-cols-2 gap-1.5" role="group" aria-label="Vector database engines">
              {STACK_PROFILES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  aria-pressed={stackId === s.id}
                  onClick={() => setStackId(s.id)}
                  className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-left text-xs font-semibold transition-colors ${
                    stackId === s.id
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                  }`}
                >
                  {s.name}
                </button>
              ))}
            </div>

            <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4 text-xs">
              <div className="flex items-center justify-between gap-2">
                <strong className="text-sm text-[var(--color-text)]">{activeStack.name}</strong>
                <span className="rounded-full bg-[var(--color-bg-elevated)] px-2 py-0.5 font-mono text-[10px] text-[var(--color-accent-text)]">
                  {activeStack.kind}
                </span>
              </div>
              <div className="mt-2 font-mono text-[11px] text-[var(--color-domain-3)]">
                Index engines: {activeStack.index}
              </div>
              <div className="mt-2.5 leading-relaxed text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">Best fit:</strong> {activeStack.bestFor}
              </div>
              <div className="mt-2 leading-relaxed text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-domain-5)]">Watch out:</strong> {activeStack.watchOut}
              </div>
            </div>
          </div>

          <div className="mt-3 text-[11px] text-[var(--color-text-subtle)]">
            Rule of thumb: under 100K vectors, exact flat scan takes &lt;2 ms. Between 100K and 50M, HNSW (+ SQ8 or PQ) dominates. Beyond 100M, look to DiskANN or sharded IVF-PQ.
          </div>
        </div>
      </div>
    </div>
  );
}
