import { useMemo, useState } from 'react';
import {
  buildCorpus,
  buildPresetQueries,
  evaluatePqQuery,
  trainProductQuantizer,
  searchFlat,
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
    headline: 'What does exact search cost?',
    explanation:
      'Estimate the RAM for ten million articles, then search a small sample. The five closest articles give us a reference for measuring recall.',
  },
  {
    id: 2,
    pill: '2. Compress with swatch IDs',
    headline: 'Replace each slice with a swatch ID.',
    explanation:
      'One byte selects one of 256 patterns in the RAM estimate. Search adds one distance per slice from a lookup table. Try changing the slice count (m).',
  },
  {
    id: 3,
    pill: '3. Rerank a shortlist',
    headline: 'Can the exact neighbors be recovered?',
    explanation:
      'Rescore five candidates, then twenty, using the original vectors. Only articles on the shortlist can enter the top five.',
  },
];

export function ProductQuantizationLab() {
  const [factor, setFactor] = useState(4);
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
    () => evaluatePqQuery(pqModel, docs, queries[queryIdx].vec, 5, factor),
    [pqModel, docs, queries, queryIdx, factor],
  );

  const prodOpt = SUBSPACE_OPTIONS[subspaceIdx];
  const rawBytes = 1536 * 4; // 6,144 bytes
  const pqBytes = prodOpt.m; // 1 byte per subspace (256 swatch patterns)
  const compressionRatio = Math.round(rawBytes / pqBytes);
  const rawRam10M = (10_000_000 * rawBytes) / 1e9; // 61.44 GB
  const sq8Ram10M = (10_000_000 * 1536) / 1e9; // 15.36 GB
  const pqRam10M = (10_000_000 * (pqBytes + 8)) / 1e9;

  const activeStage = PQ_STAGES.find((s) => s.id === stage) ?? PQ_STAGES[0];
  const exact = useMemo(
    () => searchFlat(docs, queries[queryIdx].vec, 5),
    [docs, queries, queryIdx],
  );

  const activeMatches =
    stage === 1 ? exact.matches : stage === 2 ? pqEval.pqMatches : pqEval.rerankedMatches;
  const activeRecall = stage === 1 ? 100 : stage === 2 ? pqEval.recallPq : pqEval.recallReranked;
  const activeRamGb = stage === 1 ? rawRam10M : pqRam10M;

  return (
    <div className="@container my-8 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[13px] leading-[1.45] text-[var(--color-text-muted)]">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-t-[var(--radius-xl)] border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3 py-2.5 sm:px-4">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-5)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold text-[var(--color-text)] @min-[47rem]:uppercase @min-[47rem]:tracking-wider">
            Interactive Lab 3: Product quantization and reranking
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs" aria-live="polite">
          <span className="rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5">
            10M RAM:{' '}
            <strong className="text-[var(--color-text)]">{activeRamGb.toFixed(2)} GB</strong>
          </span>
          <span
            className={`rounded px-2 py-0.5 font-bold ${
              activeRecall >= 100
                ? 'bg-[var(--color-domain-4)]/5 text-[var(--color-domain-4)]'
                : 'bg-[var(--color-domain-5)]/5 text-[var(--color-domain-5)]'
            }`}
          >
            Recall@5: {activeRecall}%
          </span>
        </div>
      </div>

      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2.5 sm:px-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            className="grid w-full gap-1.5 @min-[36rem]:flex @min-[36rem]:w-auto"
            role="group"
            aria-label="Product Quantization steps"
          >
            {PQ_STAGES.map((st) => (
              <button
                key={st.id}
                type="button"
                aria-pressed={stage === st.id}
                onClick={() => setStage(st.id)}
                className={`min-h-9 cursor-pointer rounded-full border px-3 py-1 text-xs font-semibold transition-colors sm:min-h-8 ${
                  stage === st.id
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : st.id < stage
                      ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/5 text-[var(--color-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {st.pill}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setStage(stage === 1 ? 2 : stage === 2 ? 3 : 1)}
            className="ml-auto min-h-9 cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-text)] hover:border-[var(--color-accent)] sm:min-h-8"
          >
            {stage < 3 ? `Next: Step ${stage + 1} →` : '↻ Start from Step 1'}
          </button>
        </div>
        <div className="mt-2 rounded-[var(--radius-md)] border border-[var(--color-accent)]/25 bg-[var(--color-accent-subtle)]/30 px-3 py-1.5 @min-[48rem]:min-h-[calc(2lh+0.875rem)]">
          <strong className="text-[var(--color-text)]">{activeStage.headline}</strong>{' '}
          {activeStage.explanation}
        </div>
      </div>

      {/* Keep the projected storage and the separate, fixed search model side by side. */}
      <div className="grid gap-2 p-2 @min-[43rem]:grid-cols-[minmax(0,1fr)_minmax(25rem,1fr)] @min-[52rem]:gap-3 @min-[52rem]:p-3">
        <div className="flex flex-col justify-between gap-2.5 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2 @min-[52rem]:p-3">
          <div className="flex min-h-8 flex-wrap items-center justify-between gap-x-1.5">
            <span className="font-semibold text-[var(--color-text)]">RAM for 10M vectors</span>
            <span className="font-mono text-xs">1,536 values each</span>
          </div>

          {stage === 1 ? (
            <div className="flex min-h-14 flex-wrap items-center justify-center gap-x-2 rounded-[var(--radius-md)] border border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/5 px-2 py-2 font-mono">
              <span>1,536 × 4 bytes</span>
              <strong className="text-[var(--color-text)]">
                = {rawBytes.toLocaleString()} bytes
              </strong>
            </div>
          ) : (
            <div
              className="grid grid-cols-2 gap-1 @min-[25rem]:grid-cols-4 @min-[52rem]:gap-1.5"
              role="group"
              aria-label="Compression level"
            >
              {SUBSPACE_OPTIONS.map((opt, idx) => (
                <button
                  key={opt.m}
                  type="button"
                  aria-pressed={subspaceIdx === idx}
                  onClick={() => setSubspaceIdx(idx)}
                  className={`min-h-14 cursor-pointer rounded-[var(--radius-md)] border py-1 text-xs transition-colors ${
                    subspaceIdx === idx
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                      : 'border-[var(--color-border)] hover:border-[var(--color-accent)]'
                  }`}
                >
                  <span className="block font-semibold">{opt.tier}</span>
                  <span className="mt-1 block font-mono">
                    m={opt.m}{' '}
                    <span className="@min-[43rem]:@max-[46rem]:block">
                      {Math.round(rawBytes / opt.m)}×
                    </span>
                  </span>
                </button>
              ))}
            </div>
          )}

          <div className="@min-[52rem]:min-h-[2lh]">
            {stage === 1
              ? 'Each coordinate takes four bytes. At this scale, storing the original vectors alone requires 61.44 GB.'
              : `Split each vector into ${prodOpt.m} slices of ${prodOpt.subDim} values. Its code takes ${pqBytes} bytes, ${compressionRatio}× smaller than the original 6,144 bytes.`}
          </div>

          <div className="grid gap-1.5">
            {[
              {
                label: 'Full precision (float32)',
                gb: rawRam10M,
                color: 'var(--color-domain-6)',
                active: stage === 1,
              },
              {
                label: 'Scalar quantization (SQ8)',
                gb: sq8Ram10M,
                color: 'var(--color-domain-5)',
                active: false,
              },
              {
                label: 'Product quantization',
                gb: pqRam10M,
                color: 'var(--color-domain-4)',
                active: stage >= 2,
              },
            ].map((bar) => (
              <div
                key={bar.color}
                className={`rounded-[var(--radius-md)] border px-2 py-1.5 transition-colors ${
                  bar.active
                    ? 'border-[var(--color-accent)]/40 bg-[var(--color-bg-subtle)]'
                    : 'border-transparent'
                }`}
              >
                <div className="mb-1.5 flex items-center justify-between gap-2 text-[var(--color-text)]">
                  <span className="font-medium">{bar.label}</span>
                  <span className="shrink-0 font-mono font-bold">{bar.gb.toFixed(2)} GB</span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full transition-[width] duration-300"
                    style={{ width: `${(bar.gb / rawRam10M) * 100}%`, background: bar.color }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div>
            PQ uses <strong className="text-[var(--color-text)]">{pqBytes} bytes</strong> per code
            plus 8 bytes per record ID. The estimate excludes codebooks and original vectors.
          </div>
        </div>

        <div className="flex flex-col gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2 @min-[52rem]:p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-[var(--color-text)]">Live top-5 search</span>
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
                  className={`min-h-9 cursor-pointer rounded border px-2 py-1 text-xs font-semibold sm:min-h-8 ${
                    queryIdx === opt.idx
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                      : 'border-[var(--color-border)] hover:border-[var(--color-accent)]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="font-medium text-[var(--color-text)]">{queries[queryIdx].text}</div>
          <div>
            This separate test uses 120 synthetic 16D vectors. The closest article has four slices
            with 16 possible patterns each.
          </div>

          <div
            className="grid grid-cols-2 gap-1.5 @min-[19rem]:grid-cols-4"
            aria-label="Slices of the closest article"
            role="group"
          >
            {pqEval.sampleCodes.map((cid, idx) => {
              const color = [
                'var(--color-domain-1)',
                'var(--color-domain-3)',
                'var(--color-domain-5)',
                'var(--color-domain-7)',
              ][idx];
              return (
                <div
                  key={idx}
                  className="rounded border py-1 text-center font-mono text-xs"
                  style={{
                    borderColor: `color-mix(in srgb, ${color} 50%, transparent)`,
                    background: `color-mix(in srgb, ${color} 5%, transparent)`,
                  }}
                >
                  <span className="block">Slice {idx + 1}</span>
                  <span className="block font-semibold" style={{ color }}>
                    {stage === 1 ? '4 floats' : `ID #${cid}`}
                  </span>
                </div>
              );
            })}
          </div>

          <div className="flex min-h-8 flex-wrap items-center justify-between gap-1">
            {stage === 3 ? (
              <div role="group" aria-label="Candidates to rerank" className="flex flex-wrap gap-1">
                {[1, 4].map((count) => (
                  <button
                    key={count}
                    type="button"
                    aria-pressed={factor === count}
                    className="min-h-9 cursor-pointer rounded border border-[var(--color-border)] px-2 text-xs font-semibold hover:border-[var(--color-accent)] aria-pressed:border-[var(--color-accent)] aria-pressed:bg-[var(--color-accent)] aria-pressed:text-[var(--color-bg)] sm:min-h-8"
                    onClick={() => setFactor(count)}
                  >
                    Rerank {5 * count}
                  </button>
                ))}
              </div>
            ) : stage === 1 ? (
              <span>Exact search over all 120 articles</span>
            ) : (
              <span>
                Distance · exact {pqEval.sampleExactDist} vs. PQ {pqEval.sampleAdcDist}
              </span>
            )}
            <strong className="font-mono text-xs text-[var(--color-text)]">
              {activeRecall / 20}/5 matches
            </strong>
          </div>

          <div className="grid gap-1" role="list">
            {activeMatches.map((m, idx) => {
              const doc = docs[m.docId];
              const isTrue = stage === 1 || m.isTrueTopK;
              return (
                <div
                  key={doc.id}
                  role="listitem"
                  className="flex items-center justify-between gap-1.5 rounded border border-[var(--color-border-subtle)] px-2 py-1"
                >
                  <span className="min-w-0 text-[var(--color-text)] [overflow-wrap:anywhere]">
                    <strong className="mr-1.5 font-mono text-xs text-[var(--color-text-muted)]">
                      #{idx + 1}
                    </strong>
                    {doc.title}
                  </span>
                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 text-xs font-semibold ${
                      isTrue
                        ? 'bg-[var(--color-domain-4)]/5 text-[var(--color-domain-4)]'
                        : 'bg-[var(--color-domain-6)]/5 text-[var(--color-domain-6)]'
                    }`}
                  >
                    {isTrue ? 'Top 5' : 'PQ drift'}
                  </span>
                </div>
              );
            })}
          </div>

          <div className="mt-auto @min-[52rem]:min-h-[2lh]" aria-live="polite">
            {stage === 1
              ? 'These are the five closest articles. Switch to step 2 to see which ones the compressed search finds.'
              : stage === 2
                ? `PQ found ${activeRecall / 20} of the five exact neighbors. Can reordering just these five results recover another?`
                : `The top ${5 * factor} compressed candidates contained ${activeRecall / 20} of the five exact neighbors. Reranking orders only these candidates.`}
          </div>
        </div>
      </div>
    </div>
  );
}
