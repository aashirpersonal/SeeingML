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
    label: 'The Speed vs. Accuracy Sweet Spot',
    headline: 'Skip 80%+ of articles and still find the top 5',
    explanation:
      'Click any dot on the chart below. Notice how HNSW (magenta) hugs the green top-left sweet spot: it checks a tiny fraction of articles while still hitting 95% to 100% accuracy.',
    scaleIdx: 1,
    highlightMethod: 'hnsw',
    efSearch: 64,
    nprobe: 16,
    M: 16,
  },
  {
    id: 'scale-wall',
    badge: '2',
    label: 'Watch 100M Vectors Break Brute Force',
    headline: 'At 100 million articles, checking everyone stalls',
    explanation:
      'Brute-Force Flat Scan grows straight up with library size (O(N)), taking over a second per query at 100M vectors. HNSW grows logarithmically (O(log N)) and stays near 1 millisecond.',
    scaleIdx: 3,
    highlightMethod: 'flat',
    efSearch: 64,
    nprobe: 16,
    M: 16,
  },
  {
    id: 'ram-cost',
    badge: '3',
    label: 'The Catch: Memory (RAM) Bill',
    headline: 'Fast HNSW highways cost extra RAM',
    explanation:
      'Look at the RAM bars on the right for 10M articles: raw vectors alone take 61 GB, and HNSW highway links push it to ~75 GB. That memory bill is why compression (next section!) matters.',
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

  const activePrompt =
    GUIDED_PROMPTS.find((g) => g.id === activePromptId) ?? GUIDED_PROMPTS[0];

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
  const PAD = { top: 20, right: 24, bottom: 42, left: 52 };
  const innerW = W - PAD.left - PAD.right;
  const innerH = H - PAD.top - PAD.bottom;

  const sx = (checks: number) => PAD.left + (Math.min(240, checks) / 240) * innerW;
  const sy = (recall: number) => PAD.top + ((100 - Math.max(50, recall)) / 50) * innerH;

  const toPolyline = (pts: readonly { avgDistChecks: number; avgRecall: number }[]) =>
    pts.map((p) => `${sx(p.avgDistChecks).toFixed(1)},${sy(p.avgRecall).toFixed(1)}`).join(' ');

  const rows = [
    {
      id: 'flat',
      name: 'Brute-Force Flat',
      subtitle: 'Checks every single article',
      color: '#d96b57',
      checks: scaleEst.flatChecks,
      ms: scaleEst.flatMs,
      ram: scaleEst.flatRamGB,
    },
    {
      id: 'ivf',
      name: `IVF Zones (open ${nprobe})`,
      subtitle: 'Scans nearest topic rooms only',
      color: '#4aadbd',
      checks: scaleEst.ivfChecks,
      ms: scaleEst.ivfMs,
      ram: scaleEst.flatRamGB * 1.02,
    },
    {
      id: 'hnsw',
      name: `HNSW 3-Floor Map`,
      subtitle: `M=${M} links, width=${efSearch}`,
      color: '#c45c99',
      checks: scaleEst.hnswChecks,
      ms: scaleEst.hnswMs,
      ram: scaleEst.hnswRamGB,
    },
    {
      id: 'pq',
      name: 'Compressed IVF-PQ (Preview)',
      subtitle: 'Shrunk with next section trick',
      color: '#4aaa80',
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
            Interactive Lab 2: Speed vs. Accuracy &amp; Why Scale Breaks Brute Force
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
              aria-pressed={scaleIdx === i}
              onClick={() => setScaleIdx(i)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-0.5 font-mono text-[11px] font-semibold transition-colors ${
                scaleIdx === i
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {sp.label} vecs
            </button>
          ))}
        </div>
      </div>

      {/* 3-Step Guided Story Bar */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3">
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Guided comparisons">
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
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              {gp.badge}. {gp.label}
            </button>
          ))}
        </div>
        <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-accent)]/25 bg-[var(--color-accent-subtle)]/30 px-3.5 py-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">{activePrompt.headline}:</strong>{' '}
          {activePrompt.explanation}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 p-5 lg:grid-cols-12">
        {/* Left: Interactive Clickable Speed-vs-Accuracy Chart */}
        <div className="lg:col-span-6">
          <div className="mb-2 flex items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              Live 240-Article Test (Click Any Dot to Inspect)
            </span>
          </div>
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="h-auto w-full"
              role="img"
              aria-label="Interactive chart comparing top-5 accuracy against average articles checked for HNSW, IVF, and Brute-Force Flat Scan"
            >
              {/* Sweet spot shading in top-left */}
              <rect
                x={PAD.left}
                y={PAD.top}
                width={innerW * 0.3}
                height={innerH * 0.34}
                fill="#4aaa80"
                fillOpacity={0.1}
              />
              <text
                x={PAD.left + 8}
                y={PAD.top + 42}
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                BEST ZONE (FAST + ACCURATE)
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
                    fontSize="10"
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
                    y={H - PAD.bottom + 15}
                    textAnchor="middle"
                    fontSize="10"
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
                fontSize="10.5"
                fill="var(--color-text-muted)"
              >
                Articles Checked per Query (Farther Left = Faster)
              </text>
              <text
                x={14}
                y={PAD.top + innerH / 2}
                textAnchor="middle"
                fontSize="10.5"
                fill="var(--color-text-muted)"
                transform={`rotate(-90 14 ${PAD.top + innerH / 2})`}
              >
                Top-5 Accuracy
              </text>

              {/* IVF curve */}
              <polyline
                points={toPolyline(ivfPoints)}
                fill="none"
                stroke="#4aadbd"
                strokeWidth="2.4"
                strokeDasharray="5 3"
              />
              {ivfPoints.map((p) => {
                const key = `ivf:${p.paramLabel}`;
                const isSel = selectedKey === key;
                return (
                  <g
                    key={key}
                    className="cursor-pointer"
                    onClick={() => setSelectedKey(key)}
                  >
                    {isSel && (
                      <circle
                        cx={sx(p.avgDistChecks)}
                        cy={sy(p.avgRecall)}
                        r={10}
                        fill="#4aadbd"
                        fillOpacity={0.22}
                        stroke="#4aadbd"
                        strokeWidth={1.5}
                      />
                    )}
                    <circle
                      cx={sx(p.avgDistChecks)}
                      cy={sy(p.avgRecall)}
                      r={isSel ? 6 : 4.8}
                      fill="#4aadbd"
                      stroke="var(--color-bg)"
                      strokeWidth={1.5}
                    >
                      <title>{`IVF ${p.paramLabel}: ${p.avgDistChecks} articles checked, ${p.avgRecall}% accuracy`}</title>
                    </circle>
                  </g>
                );
              })}

              {/* HNSW curve */}
              <polyline
                points={toPolyline(hnswPoints)}
                fill="none"
                stroke="#c45c99"
                strokeWidth="2.8"
              />
              {hnswPoints.map((p) => {
                const key = `hnsw:${p.paramLabel}`;
                const isSel = selectedKey === key;
                return (
                  <g
                    key={key}
                    className="cursor-pointer"
                    onClick={() => setSelectedKey(key)}
                  >
                    {isSel && (
                      <circle
                        cx={sx(p.avgDistChecks)}
                        cy={sy(p.avgRecall)}
                        r={10.5}
                        fill="#c45c99"
                        fillOpacity={0.24}
                        stroke="#c45c99"
                        strokeWidth={1.6}
                      />
                    )}
                    <circle
                      cx={sx(p.avgDistChecks)}
                      cy={sy(p.avgRecall)}
                      r={isSel ? 6.4 : 5}
                      fill="#c45c99"
                      stroke="var(--color-bg)"
                      strokeWidth={1.5}
                    >
                      <title>{`HNSW ${p.paramLabel}: ${p.avgDistChecks} articles checked, ${p.avgRecall}% accuracy`}</title>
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
                    fill="#d96b57"
                    fillOpacity={0.22}
                    stroke="#d96b57"
                    strokeWidth={1.5}
                  />
                )}
                <rect
                  x={sx(flatPoint.avgDistChecks) - 5.5}
                  y={sy(flatPoint.avgRecall) - 5.5}
                  width={11}
                  height={11}
                  rx={2}
                  fill="#d96b57"
                  stroke="var(--color-bg)"
                  strokeWidth={1.5}
                />
                <text
                  x={sx(flatPoint.avgDistChecks) - 8}
                  y={sy(flatPoint.avgRecall) + 19}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fontWeight="700"
                  fill="#d96b57"
                >
                  Flat (all 240)
                </text>
              </g>
            </svg>
          </div>

          {/* Plain-English Inspector Card for the Clicked Dot */}
          <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[var(--color-text)]">
                Selected:{' '}
                <span
                  style={{
                    color:
                      selectedPoint.method === 'hnsw'
                        ? '#c45c99'
                        : selectedPoint.method === 'ivf'
                          ? '#4aadbd'
                          : '#d96b57',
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
                {selectedPoint.avgRecall}% accuracy · {selectedPoint.avgDistChecks}/240 checked
              </span>
            </div>
            <div className="mt-1 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
              {selectedPoint.method === 'flat'
                ? 'Brute force checks every single article (240 of 240). Always 100% accurate, but slow when your library grows to millions.'
                : `Skipped ${Math.max(0, Math.round(((240 - selectedPoint.avgDistChecks) / 240) * 100))}% of the library (${(240 / Math.max(1, selectedPoint.avgDistChecks)).toFixed(1)}x less work than brute force) while finding ${Math.round((selectedPoint.avgRecall / 100) * 5)} of 5 true winners on average.`}
            </div>
          </div>

          <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#c45c99]" /> HNSW (3-floor highway)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#4aadbd]" /> IVF (topic zones)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs bg-[#d96b57]" /> Brute-Force Flat
            </span>
          </div>
        </div>

        {/* Right: Visual Speed & RAM Bars at Real-World Scale */}
        <div className="flex flex-col justify-between gap-3.5 lg:col-span-6">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
                Real-World Scale ({scalePreset.full} Articles · Standard AI Embeddings)
              </span>
              <button
                type="button"
                aria-expanded={showSliders}
                onClick={() => setShowSliders((v) => !v)}
                className="cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-0.5 text-[10px] font-semibold text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
              >
                {showSliders ? 'Hide tuning sliders' : 'Tune knobs (optional)'}
              </button>
            </div>

            {showSliders && (
              <div className="mt-2.5 grid grid-cols-1 gap-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-3">
                <div>
                  <div className="flex justify-between text-[11px]">
                    <label htmlFor="scale-ef" className="text-[var(--color-text-muted)]">
                      Search width (ef)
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
                      Links/article (M)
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
            )}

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
                    className={`rounded-[var(--radius-md)] border px-3 py-2.5 text-xs transition-colors ${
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
                          <span className="text-[var(--color-text-subtle)]">Query wait</span>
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
                          <span className="text-[var(--color-text-subtle)]">RAM needed</span>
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

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Bottom line at {scalePreset.label} articles:</strong>{' '}
            HNSW does <strong className="font-mono text-[var(--color-text)]">{speedupVsFlat.toLocaleString()}x less work</strong> than Brute Force, cutting wait time from{' '}
            <strong className="font-mono text-[#d96b57]">{formatMs(scaleEst.flatMs)}</strong> down to{' '}
            <strong className="font-mono text-[var(--color-domain-4)]">{formatMs(scaleEst.hnswMs)}</strong>.
            The catch: keeping full vectors plus highway links in RAM still costs{' '}
            <strong className="font-mono text-[var(--color-text)]">{formatGb(scaleEst.hnswRamGB)}</strong>. Next, see how compression shrinks that bill 64x!
          </div>
        </div>
      </div>
    </div>
  );
}
