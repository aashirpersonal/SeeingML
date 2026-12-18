import { useMemo, useState } from 'react';
import {
  buildCorpus,
  buildPresetQueries,
  estimateProductionScale,
  runRecallLatencySweep,
  type ParetoPoint,
} from '@lib/utils/vectorDbEngine';

const SCALE_PRESETS = [
  { label: '100K', full: '100,000', n: 100_000 },
  { label: '1M', full: '1 million', n: 1_000_000 },
  { label: '10M', full: '10 million', n: 10_000_000 },
  { label: '100M', full: '100 million', n: 100_000_000 },
] as const;

type GuidedPromptId = 'sweet-spot' | 'scale-wall' | 'ram-cost';

interface GuidedPrompt {
  id: GuidedPromptId;
  badge: string;
  label: string;
  headline: string;
  explanation: string;
  scaleIdx: number;
  highlightMethod: 'hnsw' | 'flat' | 'ivf';
  efSearch: number;
  nprobe: number;
  M: number;
}

const GUIDED_PROMPTS: readonly GuidedPrompt[] = [
  {
    id: 'sweet-spot',
    badge: '1',
    label: 'Distance checks and recall',
    headline: 'How much search is enough?',
    explanation:
      'Compare efSearch 1 and 2 in Inspect a point. How many extra checks recover the missed neighbor across six queries?',
    scaleIdx: 1,
    highlightMethod: 'hnsw',
    efSearch: 64,
    nprobe: 16,
    M: 16,
  },
  {
    id: 'scale-wall',
    badge: '2',
    label: 'Project 100M vectors',
    headline: 'How does search scale?',
    explanation:
      'A flat scan checks each vector. HNSW estimates combine logarithmic growth with a cost for wider searches. Compare 1M and 100M.',
    scaleIdx: 3,
    highlightMethod: 'flat',
    efSearch: 64,
    nprobe: 16,
    M: 16,
  },
  {
    id: 'ram-cost',
    badge: '3',
    label: 'Compare memory',
    headline: 'How much RAM do links add?',
    explanation:
      'Compare flat and HNSW memory. Increase links per article. Which part of the estimate changes?',
    scaleIdx: 2,
    highlightMethod: 'ivf',
    efSearch: 64,
    nprobe: 16,
    M: 24,
  },
];

function formatMs(ms: number): string {
  if (ms < 0.01) return '<0.01 ms';
  if (ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 100) return `${ms.toFixed(1)} ms`;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

function formatGb(gb: number): string {
  if (gb < 0.1) return `${Math.round(gb * 1000)} MB`;
  if (gb < 10) return `${gb.toFixed(2)} GB`;
  return `${gb.toFixed(1)} GB`;
}

function formatCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

function logBarPct(value: number, maxVal: number): number {
  if (value <= 0 || maxVal <= 0) return 4;
  const num = Math.log10(value * 100 + 1);
  const den = Math.log10(maxVal * 100 + 1);
  return Math.max(5, Math.min(100, (num / Math.max(0.001, den)) * 100));
}

export function RecallLatencyLab() {
  const [activePromptId, setActivePromptId] = useState<GuidedPromptId>('sweet-spot');
  const [scaleIdx, setScaleIdx] = useState(1); // Start friendly at 1M vectors
  const [efSearch, setEfSearch] = useState(64);
  const [nprobe, setNprobe] = useState(16);
  const [M, setM] = useState(16);
  const [showSliders, setShowSliders] = useState(false);

  // Real deterministic sweep averaged across all 6 preset queries on 240-doc corpus
  const pareto = useMemo(() => {
    const docs = buildCorpus(240);
    const queries = buildPresetQueries();
    return runRecallLatencySweep(docs, queries, 4, 20, 16, 5);
  }, []);

  const hnswPoints = useMemo(() => pareto.filter((p) => p.method === 'hnsw'), [pareto]);
  const ivfPoints = useMemo(() => pareto.filter((p) => p.method === 'ivf'), [pareto]);
  const flatPoint = useMemo(() => pareto.find((p) => p.method === 'flat')!, [pareto]);

  // Default selected chart dot: middle HNSW sweet-spot point
  const [selectedKey, setSelectedKey] = useState<string>(() => {
    const mid = hnswPoints[Math.min(2, hnswPoints.length - 1)];
    return mid ? `hnsw:${mid.paramLabel}` : 'flat:Exact';
  });

  const selectedPoint: ParetoPoint = useMemo(() => {
    const found = pareto.find((p) => `${p.method}:${p.paramLabel}` === selectedKey);
    return found ?? hnswPoints[Math.min(2, hnswPoints.length - 1)] ?? flatPoint;
  }, [pareto, selectedKey, hnswPoints, flatPoint]);

  const activePrompt = GUIDED_PROMPTS.find((g) => g.id === activePromptId) ?? GUIDED_PROMPTS[0];

  const applyGuidedPrompt = (prompt: GuidedPrompt) => {
    setActivePromptId(prompt.id);
    setScaleIdx(prompt.scaleIdx);
    setEfSearch(prompt.efSearch);
    setNprobe(prompt.nprobe);
    setM(prompt.M);

    if (prompt.highlightMethod === 'hnsw') {
      const sweet = hnswPoints[Math.min(2, hnswPoints.length - 1)];
      if (sweet) setSelectedKey(`hnsw:${sweet.paramLabel}`);
    } else if (prompt.highlightMethod === 'flat') {
      setSelectedKey(`flat:${flatPoint.paramLabel}`);
    } else {
      const midIvf = ivfPoints[Math.min(2, ivfPoints.length - 1)];
      if (midIvf) setSelectedKey(`ivf:${midIvf.paramLabel}`);
    }
  };

  const scalePreset = SCALE_PRESETS[scaleIdx];
  const scaleEst = useMemo(
    () => estimateProductionScale(scalePreset.n, 1536, M, efSearch, nprobe, 48),
    [scalePreset.n, M, efSearch, nprobe],
  );

  // Chart geometry (SVG 520 x 250)
  const W = 520;
  const H = 250;
  const PAD = { top: 20, right: 24, bottom: 48, left: 68 };
  const innerW = W - PAD.left - PAD.right;
  const innerH = H - PAD.top - PAD.bottom;

  const sx = (checks: number) => PAD.left + (Math.min(240, checks) / 240) * innerW;
  const sy = (recall: number) => PAD.top + ((100 - Math.max(50, recall)) / 50) * innerH;

  const toPolyline = (pts: readonly { avgDistChecks: number; avgRecall: number }[]) =>
    pts.map((p) => `${sx(p.avgDistChecks).toFixed(1)},${sy(p.avgRecall).toFixed(1)}`).join(' ');

  const rows = [
    {
      id: 'flat',
      name: 'Flat',
      subtitle: 'all vectors',
      color: 'var(--color-domain-6)',
      checks: scaleEst.flatChecks,
      ms: scaleEst.flatMs,
      ram: scaleEst.flatRamGB,
    },
    {
      id: 'ivf',
      name: 'IVF',
      subtitle: `nprobe=${nprobe}`,
      color: 'var(--color-domain-3)',
      checks: scaleEst.ivfChecks,
      ms: scaleEst.ivfMs,
      ram: scaleEst.flatRamGB * 1.02,
    },
    {
      id: 'hnsw',
      name: 'HNSW',
      subtitle: `M=${M}, ef=${efSearch}`,
      color: 'var(--color-domain-7)',
      checks: scaleEst.hnswChecks,
      ms: scaleEst.hnswMs,
      ram: scaleEst.hnswRamGB,
    },
    {
      id: 'pq',
      name: 'IVF-PQ',
      subtitle: '48 B code + 8 B ID',
      color: 'var(--color-domain-4)',
      checks: scaleEst.ivfChecks,
      ms: scaleEst.ivfMs * 0.25,
      ram: scaleEst.ivfPqRamGB,
    },
  ];

  const maxMs = Math.max(...rows.map((r) => r.ms), 1);
  const maxRam = Math.max(...rows.map((r) => r.ram), 1);
  const speedupVsFlat = Math.max(
    1,
    Math.round(scaleEst.flatChecks / Math.max(1, scaleEst.hnswChecks)),
  );

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Lab 2 · Recall, time and memory
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Library size"
        >
          {SCALE_PRESETS.map((sp, i) => (
            <button
              key={sp.label}
              type="button"
              aria-label={`${sp.full} vectors`}
              aria-pressed={scaleIdx === i}
              onClick={() => setScaleIdx(i)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-0.5 font-mono text-[11px] font-semibold transition-colors ${
                scaleIdx === i
                  ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {sp.label}
              <span className="hidden sm:inline"> vecs</span>
            </button>
          ))}
        </div>
      </div>

      {/* 3-Step Guided Story Bar */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3">
        <div
          className="flex flex-wrap items-center gap-1.5"
          role="group"
          aria-label="Guided comparisons"
        >
          <span className="mr-1 text-[10px] font-semibold uppercase tracking-widest text-[var(--color-text-subtle)]">
            Walk through:
          </span>
          {GUIDED_PROMPTS.map((gp) => (
            <button
              key={gp.id}
              type="button"
              aria-pressed={activePromptId === gp.id}
              onClick={() => applyGuidedPrompt(gp)}
              className={`min-h-[28px] cursor-pointer rounded-full border px-3 py-0.5 text-[11px] font-semibold transition-colors ${
                activePromptId === gp.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              {gp.badge}. {gp.label}
            </button>
          ))}
        </div>
        <div className="mt-2.5 content-center lg:min-h-[57px] rounded-[var(--radius-md)] border border-[var(--color-accent)]/25 bg-[var(--color-accent-subtle)]/30 px-3.5 py-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">{activePrompt.headline}</strong>{' '}
          {activePrompt.explanation}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 p-5 lg:grid-cols-12 lg:gap-x-4 lg:px-4">
        {/* Left: Interactive Clickable Speed-vs-Accuracy Chart */}
        <div className="lg:col-span-6">
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              Six queries against 240 synthetic vectors
            </span>
          </div>
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
            <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" aria-hidden="true">
              {/* Sweet spot shading in top-left */}
              <rect
                x={PAD.left}
                y={PAD.top}
                width={innerW * 0.3}
                height={innerH * 0.34}
                fill="var(--color-domain-4)"
                fillOpacity={0.1}
              />
              <text
                x={PAD.left + 8}
                y={PAD.top + 51}
                fontSize="13"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                HIGH RECALL
              </text>

              {/* Grid lines */}
              {[60, 70, 80, 90, 100].map((r) => (
                <g key={r}>
                  <line
                    x1={PAD.left}
                    y1={sy(r)}
                    x2={W - PAD.right}
                    y2={sy(r)}
                    stroke="var(--color-border-subtle)"
                    strokeDasharray={r === 100 ? undefined : '3 3'}
                  />
                  <text
                    x={PAD.left - 8}
                    y={sy(r) + 3.5}
                    textAnchor="end"
                    fontSize="14"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-subtle)"
                  >
                    {r}%
                  </text>
                </g>
              ))}
              {[0, 60, 120, 180, 240].map((c) => (
                <g key={c}>
                  <line
                    x1={sx(c)}
                    y1={PAD.top}
                    x2={sx(c)}
                    y2={H - PAD.bottom}
                    stroke="var(--color-border-subtle)"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={sx(c)}
                    y={H - PAD.bottom + 18}
                    textAnchor="middle"
                    fontSize="14"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-subtle)"
                  >
                    {c}
                  </text>
                </g>
              ))}

              {/* Axis labels */}
              <text
                x={PAD.left + innerW / 2}
                y={H - 6}
                textAnchor="middle"
                fontSize="15"
                fill="var(--color-text-muted)"
              >
                Distance checks per query
              </text>
              <text
                x={14}
                y={PAD.top + innerH / 2}
                textAnchor="middle"
                fontSize="15"
                fill="var(--color-text-muted)"
                transform={`rotate(-90 14 ${PAD.top + innerH / 2})`}
              >
                Recall@5
              </text>

              {/* IVF curve */}
              <polyline
                points={toPolyline(ivfPoints)}
                fill="none"
                stroke="var(--color-domain-3)"
                strokeWidth="2.4"
                strokeDasharray="5 3"
              />
              {ivfPoints.map((p) => {
                const key = `ivf:${p.paramLabel}`;
                const isSel = selectedKey === key;
                return (
                  <g key={key} className="cursor-pointer" onClick={() => setSelectedKey(key)}>
                    {isSel && (
                      <circle
                        cx={sx(p.avgDistChecks)}
                        cy={sy(p.avgRecall)}
                        r={10}
                        fill="var(--color-domain-3)"
                        fillOpacity={0.22}
                        stroke="var(--color-domain-3)"
                        strokeWidth={1.5}
                      />
                    )}
                    <circle
                      cx={sx(p.avgDistChecks)}
                      cy={sy(p.avgRecall)}
                      r={isSel ? 6 : 4.8}
                      fill="var(--color-domain-3)"
                      stroke="var(--color-bg)"
                      strokeWidth={1.5}
                    >
                      <title>{`IVF ${p.paramLabel}: ${p.avgDistChecks} articles checked, ${p.avgRecall}% recall`}</title>
                    </circle>
                  </g>
                );
              })}

              {/* HNSW curve */}
              <polyline
                points={toPolyline(hnswPoints)}
                fill="none"
                stroke="var(--color-domain-7)"
                strokeWidth="2.8"
              />
              {hnswPoints.map((p) => {
                const key = `hnsw:${p.paramLabel}`;
                const isSel = selectedKey === key;
                return (
                  <g key={key} className="cursor-pointer" onClick={() => setSelectedKey(key)}>
                    {isSel && (
                      <circle
                        cx={sx(p.avgDistChecks)}
                        cy={sy(p.avgRecall)}
                        r={10.5}
                        fill="var(--color-domain-7)"
                        fillOpacity={0.24}
                        stroke="var(--color-domain-7)"
                        strokeWidth={1.6}
                      />
                    )}
                    <circle
                      cx={sx(p.avgDistChecks)}
                      cy={sy(p.avgRecall)}
                      r={isSel ? 6.4 : 5}
                      fill="var(--color-domain-7)"
                      stroke="var(--color-bg)"
                      strokeWidth={1.5}
                    >
                      <title>{`HNSW ${p.paramLabel}: ${p.avgDistChecks} articles checked, ${p.avgRecall}% recall`}</title>
                    </circle>
                  </g>
                );
              })}

              {/* Brute-Force Flat point */}
              <g
                className="cursor-pointer"
                onClick={() => setSelectedKey(`flat:${flatPoint.paramLabel}`)}
              >
                {selectedKey === `flat:${flatPoint.paramLabel}` && (
                  <circle
                    cx={sx(flatPoint.avgDistChecks)}
                    cy={sy(flatPoint.avgRecall)}
                    r={11}
                    fill="var(--color-domain-6)"
                    fillOpacity={0.22}
                    stroke="var(--color-domain-6)"
                    strokeWidth={1.5}
                  />
                )}
                <rect
                  x={sx(flatPoint.avgDistChecks) - 5.5}
                  y={sy(flatPoint.avgRecall) - 5.5}
                  width={11}
                  height={11}
                  rx={2}
                  fill="var(--color-domain-6)"
                  stroke="var(--color-bg)"
                  strokeWidth={1.5}
                />
                <text
                  x={sx(flatPoint.avgDistChecks) - 8}
                  y={sy(flatPoint.avgRecall) + 19}
                  textAnchor="end"
                  fontSize="13"
                  fontFamily="var(--font-mono)"
                  fontWeight="700"
                  fill="var(--color-domain-6)"
                >
                  Flat (all 240)
                </text>
              </g>
            </svg>
          </div>

          <label className="mt-3 flex flex-wrap items-center gap-2 text-xs text-[var(--color-text-muted)]">
            Inspect a point
            <select
              className="min-h-9 max-w-full rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 text-[var(--color-text)]"
              value={selectedKey}
              onChange={(event) => setSelectedKey(event.target.value)}
            >
              {pareto.map((point) => {
                const key = `${point.method}:${point.paramLabel}`;
                return (
                  <option key={key} value={key}>
                    {point.method.toUpperCase()} · {point.paramLabel}
                  </option>
                );
              })}
            </select>
          </label>

          {/* Same inspector for chart clicks and keyboard selection. */}
          <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[var(--color-text)]">
                Selected:{' '}
                <span
                  style={{
                    color:
                      selectedPoint.method === 'hnsw'
                        ? 'var(--color-domain-7)'
                        : selectedPoint.method === 'ivf'
                          ? 'var(--color-domain-3)'
                          : 'var(--color-domain-6)',
                  }}
                >
                  {selectedPoint.method === 'hnsw'
                    ? `HNSW (${selectedPoint.paramLabel})`
                    : selectedPoint.method === 'ivf'
                      ? `IVF Zones (${selectedPoint.paramLabel})`
                      : 'Brute-Force Flat Scan'}
                </span>
              </span>
              <span className="font-mono text-[11px] font-bold text-[var(--color-domain-4)]">
                {selectedPoint.avgRecall}% recall · {selectedPoint.avgDistChecks}/240 checked
              </span>
            </div>
            <div className="mt-1 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
              {selectedPoint.method === 'flat'
                ? 'The flat scan checks every vector. Recall measures agreement with its five nearest neighbors, regardless of how relevant the articles are to a reader.'
                : `This setting recovers about ${((selectedPoint.avgRecall / 100) * 5).toFixed(1)} of the five exact neighbors on average across six queries. Compare the distance checks with flat search.`}
            </div>
          </div>

          <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-7)]" /> HNSW
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-3)]" /> IVF
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs bg-[var(--color-domain-6)]" /> Flat
            </span>
          </div>
        </div>

        {/* Right: Visual Speed & RAM Bars at Real-World Scale */}
        <div className="flex flex-col justify-between gap-3.5 lg:col-span-6">
          <div>
            <div className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              Projection · {scalePreset.label} vectors × 1,536 dimensions
            </div>
            <p className="mt-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
              Assume 4-byte floats and 120 ns per check (30 ns for IVF-PQ). Time bars use a log
              scale and omit overhead. Hardware and data affect actual times.
            </p>

            <button
              type="button"
              aria-expanded={showSliders}
              onClick={() => setShowSliders((v) => !v)}
              className="mt-2 min-h-9 cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-3 text-xs text-[var(--color-text)] hover:border-[var(--color-accent)] lg:hidden"
            >
              {showSliders ? 'Hide tuning sliders' : 'Tune search settings'}
            </button>
            <div
              className={`mt-2.5 grid-cols-1 gap-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-3 lg:grid ${showSliders ? 'grid' : 'hidden'}`}
            >
              <div>
                <div className="flex justify-between text-[11px]">
                  <label htmlFor="scale-ef" className="text-[var(--color-text-muted)]">
                    Width (ef)
                  </label>
                  <span className="font-mono font-bold text-[var(--color-text)]">{efSearch}</span>
                </div>
                <input
                  id="scale-ef"
                  type="range"
                  min={16}
                  max={256}
                  step={16}
                  value={efSearch}
                  onChange={(e) => setEfSearch(Number(e.target.value))}
                  className="vdb-range mt-1 w-full"
                />
              </div>
              <div>
                <div className="flex justify-between text-[11px]">
                  <label htmlFor="scale-m" className="text-[var(--color-text-muted)]">
                    Links (M)
                  </label>
                  <span className="font-mono font-bold text-[var(--color-text)]">{M}</span>
                </div>
                <input
                  id="scale-m"
                  type="range"
                  min={8}
                  max={48}
                  step={4}
                  value={M}
                  onChange={(e) => setM(Number(e.target.value))}
                  className="vdb-range mt-1 w-full"
                />
              </div>
              <div>
                <div className="flex justify-between text-[11px]">
                  <label htmlFor="scale-nprobe" className="text-[var(--color-text-muted)]">
                    Zones opened
                  </label>
                  <span className="font-mono font-bold text-[var(--color-text)]">{nprobe}</span>
                </div>
                <input
                  id="scale-nprobe"
                  type="range"
                  min={1}
                  max={64}
                  step={1}
                  value={nprobe}
                  onChange={(e) => setNprobe(Number(e.target.value))}
                  className="vdb-range mt-1 w-full"
                />
              </div>
            </div>

            {/* Visual Speed + RAM Bars */}
            <div className="mt-3 flex flex-col gap-2.5">
              {rows.map((row) => {
                const isFocused =
                  (activePromptId === 'scale-wall' && row.id === 'flat') ||
                  (activePromptId === 'sweet-spot' && row.id === 'hnsw') ||
                  (activePromptId === 'ram-cost' && (row.id === 'hnsw' || row.id === 'pq'));
                return (
                  <div
                    key={row.id}
                    className={`rounded-[var(--radius-md)] border px-3 py-2.5 lg:py-1 text-xs transition-colors ${
                      isFocused
                        ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                        : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)]'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ background: row.color }}
                          aria-hidden="true"
                        />
                        <strong className="text-[var(--color-text)]">{row.name}</strong>
                        <span className="text-[10px] text-[var(--color-text-subtle)]">
                          ({row.subtitle})
                        </span>
                      </div>
                      <span className="font-mono text-[10px] text-[var(--color-text-muted)]">
                        {formatCount(row.checks)} checks
                      </span>
                    </div>

                    {/* Visual latency & RAM bars side by side */}
                    <div className="mt-2 grid grid-cols-2 gap-3">
                      <div>
                        <div className="mb-1 flex justify-between text-[10px]">
                          <span className="text-[var(--color-text-subtle)]">Est. time</span>
                          <span className="font-mono font-bold text-[var(--color-text)]">
                            {formatMs(row.ms)}
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${logBarPct(row.ms, maxMs)}%`,
                              background: row.color,
                            }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="mb-1 flex justify-between text-[10px]">
                          <span className="text-[var(--color-text-subtle)]">RAM</span>
                          <span className="font-mono font-bold text-[var(--color-accent-text)]">
                            {formatGb(row.ram)}
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${Math.max(4, (row.ram / maxRam) * 100)}%`,
                              background: row.color,
                              opacity: 0.78,
                            }}
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="content-center lg:min-h-[52px] rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
            Flat makes{' '}
            <strong className="font-mono text-[var(--color-text)]">
              {speedupVsFlat.toLocaleString()}×
            </strong>{' '}
            as many checks as HNSW. Links add{' '}
            <strong className="font-mono text-[var(--color-text)]">
              {formatGb(scaleEst.hnswRamGB - scaleEst.flatRamGB)}
            </strong>
            .
          </div>
        </div>
      </div>
    </div>
  );
}
