import { useMemo, useState } from 'react';
import {
  buildCorpus,
  buildPresetQueries,
  evaluatePqQuery,
  trainProductQuantizer,
} from '@lib/utils/vectorDbEngine';

const SUBSPACE_OPTIONS = [
  { m: 16, label: 'm = 16 bytes (384x smaller)', subDim: 96, pqRecallEst: 72 },
  { m: 48, label: 'm = 48 bytes (128x smaller)', subDim: 32, pqRecallEst: 84 },
  { m: 96, label: 'm = 96 bytes (64x smaller)', subDim: 16, pqRecallEst: 91 },
  { m: 192, label: 'm = 192 bytes (32x smaller)', subDim: 8, pqRecallEst: 96 },
] as const;

export function ProductQuantizationLab() {
  const [subspaceIdx, setSubspaceIdx] = useState(2); // m = 96 bytes (64x compression)
  const [rerankOn, setRerankOn] = useState(true);
  const [queryIdx, setQueryIdx] = useState(0);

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
  const pqBytes = prodOpt.m; // 1 byte per subspace (k* = 256 centroids)
  const compressionRatio = Math.round(rawBytes / pqBytes);
  const rawRam10M = (10_000_000 * rawBytes) / 1e9; // 61.44 GB
  const sq8Ram10M = (10_000_000 * 1536) / 1e9; // 15.36 GB
  const pqRam10M = (10_000_000 * (pqBytes + 8)) / 1e9;

  const sampleDoc = docs[pqEval.sampleDocId];
  const activeMatches = rerankOn ? pqEval.rerankedMatches : pqEval.pqMatches;
  const activeRecall = rerankOn ? pqEval.recallReranked : pqEval.recallPq;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Product Quantization (PQ) Memory Shrinker &amp; ADC Lookup
          </span>
        </div>

        <button
          type="button"
          aria-pressed={rerankOn}
          onClick={() => setRerankOn((v) => !v)}
          className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
            rerankOn
              ? 'border-[#4aaa80] bg-[#4aaa80] text-[#14110f]'
              : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          {rerankOn ? 'Oversample 4x + Exact Rerank: ON' : 'Raw PQ Codes Only (Click to Rerank)'}
        </button>
      </div>

      <div className="p-5">
        <div className="mb-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Instead of storing all 1,536 decimal numbers for every article in RAM, Product Quantization slices each vector into short chunks and stores a 1-byte nearest-centroid ID per chunk. Click any compression preset below and toggle Exact Rerank to see how recall recovers.
        </div>

        {/* Step 1: Visual Subspace Slicing Diagram */}
        <div className="mb-5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              1. Slice One Big Vector (1,536 Numbers = 6,144 Bytes) Into Short Chunks (m)
            </span>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="PQ subspace count">
              {SUBSPACE_OPTIONS.map((opt, idx) => (
                <button
                  key={opt.m}
                  type="button"
                  aria-pressed={subspaceIdx === idx}
                  onClick={() => setSubspaceIdx(idx)}
                  className={`min-h-[26px] cursor-pointer rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-semibold ${
                    subspaceIdx === idx
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                  }`}
                >
                  m={opt.m} ({Math.round(rawBytes / opt.m)}x)
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 md:grid-cols-12 md:items-center">
            {/* Full float32 bar split into 4 visual blocks */}
            <div className="md:col-span-5">
              <span className="text-[10px] font-mono uppercase text-[var(--color-text-subtle)]">
                Raw Float32 Embedding ({rawBytes.toLocaleString()} B)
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
                        Sub {mIdx + 1}
                      </span>
                      <span className="mt-0.5 block font-mono text-[10px] font-semibold text-[var(--color-text)]">
                        {prodOpt.subDim} floats
                      </span>
                      <span className="mt-1 block font-mono text-[9px]" style={{ color: colors[mIdx] }}>
                        → ID #{cid}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Arrow */}
            <div className="flex flex-col items-center justify-center text-center md:col-span-2">
              <span className="rounded-full bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-mono text-xs font-bold text-[var(--color-accent-text)]">
                {compressionRatio}x smaller
              </span>
              <span className="mt-1 text-[10px] text-[var(--color-text-subtle)]">
                1 byte / subvector
              </span>
            </div>

            {/* Compressed Byte Code */}
            <div className="md:col-span-5">
              <span className="text-[10px] font-mono uppercase text-[var(--color-text-subtle)]">
                Stored PQ Byte Code ({pqBytes} Bytes)
              </span>
              <div className="mt-1.5 flex items-center gap-1.5 rounded border border-[#4aaa80]/50 bg-[#4aaa80]/10 px-3 py-2.5 font-mono text-xs">
                <span className="text-[var(--color-text-subtle)]">[</span>
                {pqEval.sampleCodes.map((c, idx) => (
                  <span
                    key={idx}
                    className="rounded bg-[var(--color-bg)] px-2 py-0.5 font-bold text-[var(--color-domain-4)]"
                  >
                    {String(c).padStart(2, '0')}
                  </span>
                ))}
                <span className="text-[var(--color-text-subtle)]">... ({prodOpt.m} uint8)</span>
                <span className="text-[var(--color-text-subtle)]">]</span>
              </div>
              <div className="mt-1.5 text-[11px] text-[var(--color-text-muted)]">
                ADC sums <strong>{prodOpt.m} table lookups</strong> instead of multiplying 1,536 floats!
              </div>
            </div>
          </div>
        </div>

        {/* Step 2: 10M Vector RAM Comparison + Real Engine ADC Demo */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* RAM Bars for 10M x 1536D */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 lg:col-span-6">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
              2. RAM Footprint for 10 Million Vectors (1,536 Dims)
            </span>
            <div className="mt-3.5 flex flex-col gap-3">
              {[
                { label: 'Float32 (Exact)', gb: rawRam10M, pct: 100, color: '#d96b57' },
                { label: 'Scalar Quantization (SQ8 / int8)', gb: sq8Ram10M, pct: (sq8Ram10M / rawRam10M) * 100, color: '#d4904a' },
                { label: `Product Quantization (PQ m=${prodOpt.m})`, gb: pqRam10M, pct: Math.max(3, (pqRam10M / rawRam10M) * 100), color: '#4aaa80' },
              ].map((bar) => (
                <div key={bar.label}>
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
            <div className="mt-3.5 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
              Shrinking <strong>61.44 GB</strong> down to <strong>{pqRam10M.toFixed(2)} GB</strong> lets 10 million embeddings fit inside a single modest server instead of an expensive memory cluster.
            </div>
          </div>

          {/* Live Engine PQ vs Oversample + Rerank Accuracy */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 lg:col-span-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
                3. Live Client PQ + Rerank Test (16D Engine)
              </span>
              <div className="flex gap-1">
                {queries.slice(0, 3).map((q, idx) => (
                  <button
                    key={q.id}
                    type="button"
                    aria-pressed={queryIdx === idx}
                    onClick={() => setQueryIdx(idx)}
                    className={`cursor-pointer rounded border px-2 py-0.5 text-[10px] font-medium ${
                      queryIdx === idx
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] text-[var(--color-text-muted)]'
                    }`}
                  >
                    Q{idx + 1}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-2.5 flex items-center justify-between rounded bg-[var(--color-bg-subtle)] px-3 py-2 text-xs">
              <span>
                Top-1 exact L2: <strong className="font-mono text-[var(--color-text)]">{pqEval.sampleExactDist}</strong> vs. PQ ADC:{' '}
                <strong className="font-mono text-[var(--color-domain-5)]">{pqEval.sampleAdcDist}</strong>
              </span>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-xs font-bold ${
                  activeRecall >= 100
                    ? 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
                    : 'bg-[#d4904a]/20 text-[var(--color-domain-5)]'
                }`}
              >
                Recall@5: {activeRecall}%
              </span>
            </div>

            <div className="mt-2.5 flex flex-col gap-1" role="list">
              {activeMatches.map((m, idx) => {
                const doc = docs[m.docId];
                return (
                  <div
                    key={`${doc.id}-${idx}`}
                    role="listitem"
                    className="flex items-center justify-between gap-2 rounded border border-[var(--color-border-subtle)] px-2.5 py-1 text-[11px]"
                  >
                    <span className="truncate text-[var(--color-text)]">
                      <strong className="mr-1.5 font-mono text-[var(--color-text-subtle)]">#{idx + 1}</strong>
                      {doc.title}
                    </span>
                    <span
                      className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                        m.isTrueTopK
                          ? 'bg-[#4aaa80]/15 text-[var(--color-domain-4)]'
                          : 'bg-[#d96b57]/15 text-[#d96b57]'
                      }`}
                    >
                      {m.isTrueTopK ? 'True Top-5' : 'PQ Drift'}
                    </span>
                  </div>
                );
              })}
            </div>

            <div className="mt-2 text-[11px] text-[var(--color-text-subtle)]">
              Sample compressed doc: <em>{sampleDoc.title}</em>. Toggle <strong>Oversample 4x + Rerank</strong> above to fetch top-20 PQ candidates from RAM and rescore them from disk with exact float32!
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
