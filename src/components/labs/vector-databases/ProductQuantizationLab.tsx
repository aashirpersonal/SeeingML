import { useMemo, useState } from 'react';
import {
  buildCorpus,
  buildPresetQueries,
  evaluatePqQuery,
  trainProductQuantizer,
} from '@lib/utils/vectorDbEngine';

const SUBSPACE_OPTIONS = [
  { m: 16, tier: 'Extreme', subDim: 96 },
  { m: 48, tier: 'High', subDim: 32 },
  { m: 96, tier: 'Balanced', subDim: 16 },
  { m: 192, tier: 'Gentle', subDim: 8 },
] as const;

type PqStage = 1 | 2 | 3;

const PQ_STAGES: readonly {
  id: PqStage;
  pill: string;
  headline: string;
  explanation: string;
}[] = [
  {
    id: 1,
    pill: '1. The 61 GB Problem',
    headline: 'Full precision eats 61.44 GB of RAM for 10M articles',
    explanation:
      'Every standard AI embedding stores 1,536 decimal numbers (4 bytes each = 6,144 bytes). Multiply by 10 million articles and you need an expensive 64+ GB RAM server before adding a single search highway.',
  },
  {
    id: 2,
    pill: '2. Shrink 64x with Swatch IDs',
    headline: 'Slice each vector and store 1-byte recipe IDs instead',
    explanation:
      'Product Quantization slices a vector into short chunks and replaces each chunk with the ID (0 to 255 = 1 byte) of the closest pattern in a shared Swatch Book. RAM drops from 61.44 GB to ~1 GB, but notice the orange "PQ Drift" slips in the Top-5 list below!',
  },
  {
    id: 3,
    pill: '3. Fix Drift with 4x Rerank',
    headline: 'Keep the 1 GB RAM footprint and get 100% accuracy back',
    explanation:
      'Instead of returning the top 5 compressed guesses directly, the database grabs the top 20 compressed candidates in microseconds, loads just those 20 full-detail originals from disk, and re-sorts them cleanly back to 100% accuracy.',
  },
];

export function ProductQuantizationLab() {
  const [stage, setStage] = useState<PqStage>(1);
  const [subspaceIdx, setSubspaceIdx] = useState(2); // m = 96 bytes (64x compression)
  const [queryIdx, setQueryIdx] = useState(1); // "Coffee Caramelization": dramatic 60% -> 100% rerank recovery!

  // Train real 4-subspace PQ codebook on our 16D deterministic corpus
  const { docs, queries, pqModel } = useMemo(() => {
    const d = buildCorpus(120);
    const q = buildPresetQueries();
    const pq = trainProductQuantizer(d, 4, 16);
    return { docs: d, queries: q, pqModel: pq };
  }, []);

  const pqEval = useMemo(
    () => evaluatePqQuery(pqModel, docs, queries[queryIdx].vec, 5, 4),
    [pqModel, docs, queries, queryIdx],
  );

  const prodOpt = SUBSPACE_OPTIONS[subspaceIdx];
  const rawBytes = 1536 * 4; // 6,144 bytes
  const pqBytes = prodOpt.m; // 1 byte per subspace (256 swatch patterns)
  const compressionRatio = Math.round(rawBytes / pqBytes);
  const rawRam10M = (10_000_000 * rawBytes) / 1e9; // 61.44 GB
  const sq8Ram10M = (10_000_000 * 1536) / 1e9; // 15.36 GB
  const pqRam10M = (10_000_000 * (pqBytes + 8)) / 1e9;

  const activeStage = PQ_STAGES.find((s) => s.id === stage) ?? PQ_STAGES[0];
  const sampleDoc = docs[pqEval.sampleDocId];

  // Stage 1 = exact raw vectors (100% recall, 61.44 GB);
  // Stage 2 = raw PQ codes only (shows real PQ drift);
  // Stage 3 = PQ + 4x oversample exact rerank (100% recall, ~1 GB RAM).
  const activeMatches = stage === 2 ? pqEval.pqMatches : pqEval.rerankedMatches;
  const activeRecall = stage === 1 ? 100 : stage === 2 ? pqEval.recallPq : pqEval.recallReranked;
  const activeRamGb = stage === 1 ? rawRam10M : pqRam10M;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Shrinking 61 GB to 1 GB with Product Quantization
          </span>
        </div>

        <div className="flex items-center gap-1.5 text-[11px] font-mono">
          <span className="rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 text-[var(--color-text-muted)]">
            10M RAM: <strong className="text-[var(--color-text)]">{activeRamGb.toFixed(2)} GB</strong>
          </span>
          <span
            className={`rounded px-2 py-0.5 font-bold ${
              activeRecall >= 100
                ? 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
                : 'bg-[#d4904a]/20 text-[var(--color-domain-5)]'
            }`}
          >
            Accuracy: {activeRecall}%
          </span>
        </div>
      </div>

      {/* 3-Step Interactive Story Bar */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Product Quantization steps">
            {PQ_STAGES.map((st) => (
              <button
                key={st.id}
                type="button"
                aria-pressed={stage === st.id}
                onClick={() => setStage(st.id)}
                className={`min-h-[28px] cursor-pointer rounded-full border px-3 py-0.5 text-[11px] font-semibold transition-colors ${
                  stage === st.id
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : st.id < stage
                      ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/10 text-[var(--color-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {st.pill}
              </button>
            ))}
          </div>

          {stage < 3 ? (
            <button
              type="button"
              onClick={() => setStage((s) => (s < 3 ? ((s + 1) as PqStage) : 3))}
              className="min-h-[28px] cursor-pointer rounded bg-[var(--color-accent)] px-3 py-0.5 text-[11px] font-semibold text-white hover:bg-[var(--color-accent-hover)]"
            >
              Next: Step {stage + 1} →
            </button>
          ) : (
            <button
              type="button"
              onClick={() => setStage(1)}
              className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              ↻ Start from Step 1
            </button>
          )}
        </div>

        <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-accent)]/25 bg-[var(--color-accent-subtle)]/30 px-3.5 py-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">{activeStage.headline}:</strong>{' '}
          {activeStage.explanation}
        </div>
      </div>

      <div className="p-5">
        {/* Visual Pipeline: Slice -> Swatch IDs -> Optional Disk Rerank */}
        <div className="mb-5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              How One Article Vector Shrinks ({rawBytes.toLocaleString()} Bytes → {pqBytes} Bytes)
            </span>
            {stage >= 2 && (
              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Compression level">
                {SUBSPACE_OPTIONS.map((opt, idx) => (
                  <button
                    key={opt.m}
                    type="button"
                    aria-pressed={subspaceIdx === idx}
                    onClick={() => setSubspaceIdx(idx)}
                    className={`min-h-[26px] cursor-pointer rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold transition-colors ${
                      subspaceIdx === idx
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                    }`}
                  >
                    {opt.tier} · m={opt.m} ({Math.round(rawBytes / opt.m)}x)
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 md:grid-cols-12 md:items-center">
            {/* Full float32 bar split into 4 visual blocks */}
            <div
              className={`rounded-[var(--radius-md)] p-2 transition-opacity md:col-span-5 ${
                stage === 1
                  ? 'border border-[#d96b57]/60 bg-[#d96b57]/5 opacity-100'
                  : 'opacity-90'
              }`}
            >
              <span className="text-[10px] font-mono uppercase text-[var(--color-text-subtle)]">
                Original Full Vector ({rawBytes.toLocaleString()} Bytes)
              </span>
              <div className="mt-1.5 grid grid-cols-4 gap-1.5">
                {pqEval.sampleCodes.map((cid, mIdx) => {
                  const colors = ['#7c6fcd', '#4aadbd', '#d4904a', '#c45c99'];
                  return (
                    <div
                      key={mIdx}
                      className="rounded border p-2 text-center"
                      style={{
                        borderColor: `${colors[mIdx]}80`,
                        background: `${colors[mIdx]}18`,
                      }}
                    >
                      <span className="block font-mono text-[9px] text-[var(--color-text-subtle)]">
                        Slice {mIdx + 1}
                      </span>
                      <span className="mt-0.5 block font-mono text-[10px] font-semibold text-[var(--color-text)]">
                        {prodOpt.subDim} nums
                      </span>
                      <span
                        className="mt-1 block font-mono text-[9px] font-semibold"
                        style={{ color: colors[mIdx] }}
                      >
                        {stage === 1 ? '4B each' : `Swatch #${cid}`}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Arrow */}
            <div className="flex flex-col items-center justify-center text-center md:col-span-2">
              {stage === 1 ? (
                <span className="rounded-full border border-[#d96b57]/50 bg-[#d96b57]/10 px-2.5 py-0.5 font-mono text-[11px] font-bold text-[#d96b57]">
                  Uncompressed
                </span>
              ) : (
                <>
                  <span className="rounded-full bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-mono text-xs font-bold text-[var(--color-accent-text)]">
                    {compressionRatio}x smaller
                  </span>
                  <span className="mt-1 text-[10px] text-[var(--color-text-subtle)]">
                    1 byte per slice
                  </span>
                </>
              )}
            </div>

            {/* Compressed Byte Code */}
            <div
              className={`rounded-[var(--radius-md)] p-2 transition-all md:col-span-5 ${
                stage === 1
                  ? 'border border-dashed border-[var(--color-border)] opacity-45'
                  : 'border border-[#4aaa80]/60 bg-[#4aaa80]/5 opacity-100'
              }`}
            >
              <span className="text-[10px] font-mono uppercase text-[var(--color-text-subtle)]">
                {stage === 1
                  ? 'Click Step 2 to Compress Into Swatch IDs'
                  : `Stored Compact Code (${pqBytes} Bytes in RAM)`}
              </span>
              <div className="mt-1.5 flex flex-wrap items-center gap-1.5 rounded border border-[#4aaa80]/45 bg-[var(--color-bg)] px-3 py-2 font-mono text-xs">
                <span className="text-[var(--color-text-subtle)]">[</span>
                {pqEval.sampleCodes.map((c, idx) => (
                  <span
                    key={idx}
                    className="rounded bg-[#4aaa80]/15 px-2 py-0.5 font-bold text-[var(--color-domain-4)]"
                  >
                    #{String(c).padStart(2, '0')}
                  </span>
                ))}
                <span className="text-[var(--color-text-subtle)]">... ({prodOpt.m} bytes total)</span>
                <span className="text-[var(--color-text-subtle)]">]</span>
              </div>
              <div className="mt-1.5 text-[11px] text-[var(--color-text-muted)]">
                {stage === 3
                  ? 'Step 3 bonus: grab top 20 fast RAM matches, load just 20 originals from disk, and re-sort accurately!'
                  : `Query time: add ${prodOpt.m} quick swatch-table lookups instead of multiplying 1,536 decimals.`}
              </div>
            </div>
          </div>
        </div>

        {/* Bottom Split: 10M RAM Comparison + Live Accuracy Before/After Reranking */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* RAM Bars for 10M x 1536D */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 lg:col-span-6">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
              Memory (RAM) Needed for 10 Million Articles
            </span>
            <div className="mt-3.5 flex flex-col gap-3">
              {[
                {
                  id: 'raw',
                  label: 'Original Full Numbers (Float32)',
                  gb: rawRam10M,
                  pct: 100,
                  color: '#d96b57',
                  active: stage === 1,
                },
                {
                  id: 'sq8',
                  label: 'Light Rounding (SQ8 · 4x smaller)',
                  gb: sq8Ram10M,
                  pct: (sq8Ram10M / rawRam10M) * 100,
                  color: '#d4904a',
                  active: false,
                },
                {
                  id: 'pq',
                  label: `Product Quantization (m=${prodOpt.m} bytes)`,
                  gb: pqRam10M,
                  pct: Math.max(3.5, (pqRam10M / rawRam10M) * 100),
                  color: '#4aaa80',
                  active: stage >= 2,
                },
              ].map((bar) => (
                <div
                  key={bar.id}
                  className={`rounded-[var(--radius-md)] p-2 transition-colors ${
                    bar.active
                      ? 'border border-[var(--color-accent)]/40 bg-[var(--color-bg-subtle)]'
                      : 'border border-transparent'
                  }`}
                >
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="font-medium text-[var(--color-text)]">{bar.label}</span>
                    <span className="font-mono font-bold text-[var(--color-text)]">
                      {bar.gb.toFixed(2)} GB
                    </span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                    <div
                      className="h-full rounded-full transition-all duration-300"
                      style={{ width: `${bar.pct}%`, background: bar.color }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <div className="mt-3 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
              Shrinking <strong>61.44 GB</strong> down to <strong>{pqRam10M.toFixed(2)} GB</strong> lets 10 million embeddings fit inside a single modest server instead of an expensive memory cluster.
            </div>
          </div>

          {/* Live Engine Top-5 Comparison */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 lg:col-span-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
                Live Top-5 Search Accuracy Test
              </span>
              <div className="flex flex-wrap gap-1" role="group" aria-label="Sample question">
                {[
                  { idx: 1, label: 'Coffee' },
                  { idx: 0, label: 'Space' },
                  { idx: 2, label: 'AI GPUs' },
                ].map((opt) => (
                  <button
                    key={opt.idx}
                    type="button"
                    aria-pressed={queryIdx === opt.idx}
                    onClick={() => setQueryIdx(opt.idx)}
                    className={`cursor-pointer rounded border px-2 py-0.5 text-[10px] font-semibold ${
                      queryIdx === opt.idx
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded bg-[var(--color-bg-subtle)] px-3 py-2 text-xs">
              <span className="text-[var(--color-text-muted)]">
                {stage === 1
                  ? 'Mode: Full exact vectors (61.44 GB RAM)'
                  : stage === 2
                    ? `Mode: Raw compressed swatches only (exact dist ${pqEval.sampleExactDist} vs. swatch ${pqEval.sampleAdcDist})`
                    : 'Mode: Top-20 compressed RAM shortlist + exact disk rerank'}
              </span>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-xs font-bold ${
                  activeRecall >= 100
                    ? 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
                    : 'bg-[#d4904a]/20 text-[var(--color-domain-5)]'
                }`}
              >
                {activeRecall}% match
              </span>
            </div>

            <div className="mt-2.5 flex flex-col gap-1" role="list">
              {activeMatches.map((m, idx) => {
                const doc = docs[m.docId];
                const isTrue = stage === 1 ? true : m.isTrueTopK;
                return (
                  <div
                    key={`${doc.id}-${idx}`}
                    role="listitem"
                    className="flex items-center justify-between gap-2 rounded border border-[var(--color-border-subtle)] px-2.5 py-1 text-[11px]"
                  >
                    <span className="truncate text-[var(--color-text)]">
                      <strong className="mr-1.5 font-mono text-[var(--color-text-subtle)]">
                        #{idx + 1}
                      </strong>
                      {doc.title}
                    </span>
                    <span
                      className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                        isTrue
                          ? 'bg-[#4aaa80]/15 text-[var(--color-domain-4)]'
                          : 'bg-[#d96b57]/15 text-[#d96b57]'
                      }`}
                    >
                      {isTrue ? 'True Top-5' : 'PQ Drift'}
                    </span>
                  </div>
                );
              })}
            </div>

            <div className="mt-2.5 text-[11px] leading-relaxed text-[var(--color-text-subtle)]">
              {stage === 1
                ? `Showing exact top 5 for "${queries[queryIdx].label}". Click Step 2 above to compress every article into tiny swatch IDs and see what happens.`
                : stage === 2
                  ? `Notice the red "PQ Drift" tags! Rounding "${sampleDoc.title}" to its nearest swatch slightly nudged the ranking. Click Step 3 above to fix it with 4x Rerank.`
                  : 'All 5 results snapped back to True Top-5 (100% accuracy) while still saving 98%+ of your RAM!'}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
