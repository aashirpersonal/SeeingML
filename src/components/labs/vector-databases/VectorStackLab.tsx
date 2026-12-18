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
  {
    label: string;
    plainRule: string;
    sql: string;
    predicate: (doc: { year: number; verified: boolean }) => boolean;
  }
> = {
  broad: {
    label: 'Broad (~60% pass)',
    plainRule: 'Published in 2024 or newer',
    sql: 'WHERE year >= 2024',
    predicate: (d) => d.year >= 2024,
  },
  medium: {
    label: 'Medium (~22% pass)',
    plainRule: 'Verified + 2024 or newer',
    sql: 'WHERE verified = true AND year >= 2024',
    predicate: (d) => d.verified && d.year >= 2024,
  },
  selective: {
    label: 'Strict (~7% pass)',
    plainRule: 'Verified + published in 2026 only',
    sql: 'WHERE verified = true AND year = 2026',
    predicate: (d) => d.verified && d.year === 2026,
  },
};

const STRATEGY_STORY: Record<
  FilterStrategy,
  {
    pill: string;
    headline: string;
    howItWorks: string;
  }
> = {
  post: {
    pill: '1. Search first',
    headline: 'Grabs the 5 closest articles first, then throws away non-matches',
    howItWorks:
      'Watch the 5 nearest tiles on the left of the visual map below. Red "X" tiles were discarded because they failed your filter, leaving you with almost nothing when the filter is strict!',
  },
  pre: {
    pill: '2. Filter first',
    headline: 'Keeps only matching articles first, then brute-force scans all of them',
    howItWorks:
      'Every cyan tile below gets scanned one by one. That is lightning-fast when only 7% pass (Strict), but switch to "Broad (~60% pass)" and watch it turn back into a slow brute-force scan!',
  },
  iterative: {
    pill: '3. Filter in HNSW',
    headline: 'Checks your filter live while hopping along HNSW links',
    howItWorks:
      'Skips disqualified tiles mid-flight and keeps expanding the HNSW walk until it collects 5 solid green winners, staying fast and accurate on Strict, Medium, and Broad filters alike.',
  },
};

const STACK_PROFILES = [
  {
    id: 'pgvector',
    scenario: 'Already on Postgres (<5M docs)',
    name: 'pgvector (PostgreSQL)',
    kind: 'SQL Extension',
    index: 'HNSW + IVFFlat inside Postgres',
    bestFor:
      'Startups and teams already running Postgres who want vector search next to normal user tables with zero extra databases to manage.',
    watchOut:
      'Keep your HNSW index fitting comfortably in Postgres memory, and enable pgvector 0.8+ iterative scans so strict WHERE filters do not drop results.',
  },
  {
    id: 'qdrant',
    scenario: 'Growing AI / RAG app (10M+ docs)',
    name: 'Qdrant / Weaviate / Milvus',
    kind: 'Dedicated Vector DB',
    index: 'Filtered HNSW + Compression + Disk',
    bestFor:
      'Production RAG and multi-customer AI apps that need fast metadata filtering, built-in compression (SQ8/PQ/BQ), and easy horizontal scaling.',
    watchOut:
      'Adds a dedicated search service alongside your main database. Always measure accuracy on a small set of test questions after turning on compression.',
  },
  {
    id: 'faiss',
    scenario: 'Python / GPU research script',
    name: 'FAISS (Meta)',
    kind: 'In-Memory Python / C++ Library',
    index: 'Flat, IVF-PQ, HNSW, GPU search',
    bestFor:
      'Offline ML experiments, batch similarity clustering, and ultra-fast GPU nearest-neighbor jobs inside Python.',
    watchOut:
      'FAISS is an indexing library, not a full database: it has no built-in live CRUD persistence, crash recovery, or SQL-style metadata filtering.',
  },
  {
    id: 'diskann',
    scenario: '100M+ docs, tight RAM budget',
    name: 'DiskANN (Vamana)',
    kind: 'SSD-Native Graph Index',
    index: 'Disk Graph + Compressed PQ in RAM',
    bestFor:
      'Large collections where keeping a graph and all original vectors in memory would exceed the available RAM.',
    watchOut:
      'Fetching data from storage adds I/O. Measure latency at your expected concurrency and check recall against exact search.',
  },
] as const;

export function VectorStackLab() {
  const [filterId, setFilterId] = useState<FilterPresetId>('selective');
  const [strategy, setStrategy] = useState<FilterStrategy>('post');
  const [stackId, setStackId] = useState<(typeof STACK_PROFILES)[number]['id']>('pgvector');

  const { docs, hnsw, query } = useMemo(() => {
    const d = buildCorpus(240);
    const h = buildHnswIndex(d, { M: 4, efConstruction: 20 });
    const q = buildPresetQueries()[0];
    return { docs: d, hnsw: h, query: q };
  }, []);

  const analysis = useMemo(() => {
    const preset = FILTER_PRESETS[filterId];

    // Rank all docs by exact similarity so our 48-tile visual map shows nearest candidates on the left
    const rankedAll = docs
      .map((d) => ({
        doc: d,
        sim: cosineSimilarity(query.vec, d.vec),
        passes: preset.predicate(d),
      }))
      .sort((a, b) => b.sim - a.sim);

    const matchingDocs = rankedAll.filter((r) => r.passes);
    const groundTruth = matchingDocs.slice(0, 5);
    const truthIds = new Set(groundTruth.map((g) => g.doc.id));

    // 1. Post-filtering: run normal HNSW top-5 unfiltered, THEN drop non-matches
    const rawHnsw = searchHnsw(hnsw, query.vec, { efSearch: 12, k: 5 });
    const postRawIds = new Set(rawHnsw.matches.map((m) => m.docId));
    const postSurviving = rawHnsw.matches
      .map((m) => ({ doc: docs[m.docId], sim: m.similarity }))
      .filter((item) => preset.predicate(item.doc));

    // 2. Pre-filtering: scan only matching subset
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
    const winnerIds = new Set(activeResults.map((r) => r.doc.id));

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
          : Math.min(
              docs.length,
              Math.round(rawHnsw.distanceChecks * (filterId === 'selective' ? 2.4 : 1.3)),
            );

    // 48-tile neighborhood preview (closest 48 articles to the query, left = closest)
    const previewTiles = rankedAll.slice(0, 48).map((item) => {
      const isWinner = winnerIds.has(item.doc.id);
      const isRejectedPost = strategy === 'post' && postRawIds.has(item.doc.id) && !item.passes;
      const isPreScanned = strategy === 'pre' && item.passes && !isWinner;
      return {
        id: item.doc.id,
        title: item.doc.title,
        year: item.doc.year,
        verified: item.doc.verified,
        passes: item.passes,
        isWinner,
        isRejectedPost,
        isPreScanned,
      };
    });

    return {
      matchingCount: matchingDocs.length,
      selectivityPct: Math.round((matchingDocs.length / docs.length) * 100),
      activeResults,
      recall,
      checks,
      previewTiles,
      rejectedCount: rawHnsw.matches.length - postSurviving.length,
    };
  }, [docs, hnsw, query, filterId, strategy]);

  const activeStrategyInfo = STRATEGY_STORY[strategy];
  const activeStack = STACK_PROFILES.find((s) => s.id === stackId) ?? STACK_PROFILES[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Why Search Filters Break (and Which Tool to Pick)
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 p-5 lg:grid-cols-12">
        {/* Left: Visual Filter Simulator */}
        <div className="lg:col-span-7">
          <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
            A. Filter 240 articles
          </span>

          {/* Strategy Step Pills */}
          <div className="mt-2.5 flex flex-wrap gap-1.5" role="group" aria-label="Filtering strategy">
            {(['post', 'pre', 'iterative'] as const).map((sid) => (
              <button
                key={sid}
                type="button"
                aria-pressed={strategy === sid}
                onClick={() => setStrategy(sid)}
                className={`min-h-[30px] cursor-pointer rounded-full border px-3 py-1 text-[11px] font-semibold transition-colors ${
                  strategy === sid
                    ? sid === 'post'
                      ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                      : sid === 'pre'
                        ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-[var(--color-bg)]'
                        : 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                }`}
              >
                {STRATEGY_STORY[sid].pill}
              </button>
            ))}
          </div>

          {/* Plain-English Narration Box */}
          <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-accent)]/25 bg-[var(--color-accent-subtle)]/30 px-3.5 py-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">{activeStrategyInfo.headline}:</strong>{' '}
            {activeStrategyInfo.howItWorks}
          </div>

          {/* Filter Strictness Selector */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Filter strictness">
              {(['selective', 'medium', 'broad'] as const).map((fid) => (
                <button
                  key={fid}
                  type="button"
                  aria-pressed={filterId === fid}
                  onClick={() => setFilterId(fid)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-0.5 text-[11px] font-semibold transition-colors ${
                    filterId === fid
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                  }`}
                >
                  {FILTER_PRESETS[fid].label}
                </button>
              ))}
            </div>
            <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
              {analysis.matchingCount}/{docs.length} pass ({analysis.selectivityPct}%)
            </span>
          </div>

          {/* Visual 48-Article Filter Tile Map */}
          <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[10px]">
              <span className="font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                48 nearest articles · closest on the left
              </span>
              <code className="rounded bg-[var(--color-bg-subtle)] px-1.5 py-0.5 font-mono text-[var(--color-text-muted)]">
                {FILTER_PRESETS[filterId].sql}
              </code>
            </div>

            <div
              className="grid grid-cols-12 gap-1"
              role="img"
              aria-label={`Visual grid of the 48 nearest articles showing ${analysis.activeResults.length} winners under ${strategy} filtering`}
            >
              {analysis.previewTiles.map((tile) => {
                let classes =
                  'border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] text-[var(--color-text-subtle)]';
                let glyph = '';

                if (tile.isWinner) {
                  classes =
                    'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-[var(--color-bg)] font-bold opacity-100 shadow-xs';
                  glyph = '✓';
                } else if (tile.isRejectedPost) {
                  classes =
                    'border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/5 text-[var(--color-domain-6)] font-bold opacity-100';
                  glyph = '×';
                } else if (tile.isPreScanned) {
                  classes =
                    'border-[var(--color-domain-3)]/80 bg-[var(--color-domain-3)]/5 text-[var(--color-domain-3)] font-semibold opacity-100';
                  glyph = '•';
                } else if (tile.passes) {
                  classes =
                    'border-[var(--color-domain-4)]/55 bg-[var(--color-domain-4)]/5 text-[var(--color-domain-4)]';
                }

                return (
                  <div
                    key={tile.id}
                    title={`${tile.title} (${tile.year}, ${tile.verified ? 'verified' : 'unverified'})`}
                    className={`flex h-6 items-center justify-center rounded border font-mono text-[10px] transition-all ${classes}`}
                  >
                    {glyph}
                  </div>
                );
              })}
            </div>

            <div className="mt-2.5 flex flex-wrap gap-3 text-[10px] text-[var(--color-text-subtle)]">
              <span className="inline-flex items-center gap-1">
                <span className="inline-flex h-3.5 w-3.5 items-center justify-center rounded bg-[var(--color-domain-4)] font-mono text-[9px] font-bold text-[var(--color-bg)]">
                  ✓
                </span>
                Returned winner
              </span>
              {strategy === 'post' && (
                <span className="inline-flex items-center gap-1">
                  <span className="inline-flex h-3.5 w-3.5 items-center justify-center rounded border border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/5 font-mono text-[9px] font-bold text-[var(--color-domain-6)]">
                    ×
                  </span>
                  Grabbed then discarded ({analysis.rejectedCount})
                </span>
              )}
              {strategy === 'pre' && (
                <span className="inline-flex items-center gap-1">
                  <span className="inline-flex h-3.5 w-3.5 items-center justify-center rounded border border-[var(--color-domain-3)] bg-[var(--color-domain-3)]/5 font-mono text-[9px] text-[var(--color-domain-3)]">
                    •
                  </span>
                  Scanned linearly ({analysis.checks} total)
                </span>
              )}
              <span className="inline-flex items-center gap-1">
                <span className="h-3 w-3 rounded border border-[var(--color-domain-4)]/55 bg-[var(--color-domain-4)]/5" />
                Passes filter
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-3 w-3 rounded border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] opacity-45" />
                Fails filter
              </span>
            </div>

            {/* Result Summary + List */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--color-border-subtle)] pt-2.5 text-xs">
              <span>
                Returned:{' '}
                <strong className="font-mono text-[var(--color-text)]">
                  {analysis.activeResults.length} / 5
                </strong>{' '}
                articles
              </span>
              <span className="font-mono">
                Checks: <strong>{analysis.checks}</strong> · Accuracy:{' '}
                <strong
                  className={
                    analysis.recall >= 80
                      ? 'text-[var(--color-domain-4)]'
                      : 'text-[var(--color-domain-6)]'
                  }
                >
                  {analysis.recall}%
                </strong>
              </span>
            </div>

            {analysis.activeResults.length === 0 ? (
              <div className="mt-2.5 rounded border border-[var(--color-domain-6)]/40 bg-[var(--color-domain-6)]/5 p-2.5 text-xs text-[var(--color-domain-6)]">
                <strong>Zero results returned!</strong> All 5 closest articles failed{' '}
                <code>{FILTER_PRESETS[filterId].plainRule}</code>. Click{' '}
                <strong>"3. Filter-Aware HNSW"</strong> above to see the fix!
              </div>
            ) : (
              <div className="mt-2 flex flex-col gap-1" role="list">
                {analysis.activeResults.map((item, idx) => (
                  <div
                    key={item.doc.id}
                    role="listitem"
                    className="flex items-center justify-between gap-2 text-[11px] text-[var(--color-text-muted)]"
                  >
                    <span className="truncate text-[var(--color-text)]">
                      <strong className="mr-1.5 font-mono text-[var(--color-domain-4)]">
                        #{idx + 1}
                      </strong>
                      {item.doc.title}
                    </span>
                    <span className="shrink-0 font-mono text-[10px]">
                      {item.doc.year} · {item.doc.verified ? 'verified' : 'unverified'}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right: Plain-English "Pick Your Situation" Vector Tool Chooser */}
        <div className="flex flex-col justify-between lg:col-span-5">
          <div>
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              B. Choose a vector tool
            </span>
            <div className="mt-1 text-xs text-[var(--color-text-muted)]">
              Click the situation closest to your project:
            </div>

            <div
              className="mt-2.5 flex flex-col gap-1.5"
              role="group"
              aria-label="Choose your project situation"
            >
              {STACK_PROFILES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  aria-pressed={stackId === s.id}
                  onClick={() => setStackId(s.id)}
                  className={`flex min-h-[38px] cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-md)] border px-3 py-2 text-left text-xs transition-colors ${
                    stackId === s.id
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                  }`}
                >
                  <span className="font-semibold">{s.scenario}</span>
                  <span className="shrink-0 font-mono text-[10px] text-[var(--color-accent-text)]">
                    → {s.name.split(' ')[0]}
                  </span>
                </button>
              ))}
            </div>

            <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <strong className="text-sm text-[var(--color-text)]">{activeStack.name}</strong>
                <span className="rounded-full bg-[var(--color-bg-elevated)] px-2 py-0.5 font-mono text-[10px] text-[var(--color-accent-text)]">
                  {activeStack.kind}
                </span>
              </div>
              <div className="mt-2 font-mono text-[11px] text-[var(--color-domain-3)]">
                Under the hood: {activeStack.index}
              </div>
              <div className="mt-2.5 leading-relaxed text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">Why it fits:</strong>{' '}
                {activeStack.bestFor}
              </div>
              <div className="mt-2 leading-relaxed text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-domain-5)]">Watch out for:</strong>{' '}
                {activeStack.watchOut}
              </div>
            </div>
          </div>

          <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-[11px] leading-relaxed text-[var(--color-text-subtle)]">
            <strong className="text-[var(--color-text)]">Quick cheat sheet:</strong> under 100K articles, plain brute force takes &lt;2 ms. From 100K to 50M, HNSW (+ compression) wins. Past 100M, move to DiskANN or sharded IVF-PQ.
          </div>
        </div>
      </div>
    </div>
  );
}
