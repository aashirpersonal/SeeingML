import { useMemo, useState } from 'react';
import {
  buildCorpus,
  buildPresetQueries,
  estimateProductionScale,
  runRecallLatencySweep,
} from '@lib/utils/vectorDbEngine';

const SCALE_PRESETS = [
  { label: '100K', n: 100_000 },
  { label: '1M', n: 1_000_000 },
  { label: '10M', n: 10_000_000 },
  { label: '100M', n: 100_000_000 },
] as const;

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

export function RecallLatencyLab() {
  const [scaleIdx, setScaleIdx] = useState(2); // Default: 10M vectors
  const [efSearch, setEfSearch] = useState(64);
  const [nprobe, setNprobe] = useState(16);
  const [M, setM] = useState(16);

  // Real engine Pareto sweep averaged across all 6 preset queries on 240-doc corpus
  const pareto = useMemo(() => {
    const docs = buildCorpus(240);
    const queries = buildPresetQueries();
    return runRecallLatencySweep(docs, queries, 4, 20, 16, 5);
  }, []);

  const hnswPoints = pareto.filter((p) => p.method === 'hnsw');
  const ivfPoints = pareto.filter((p) => p.method === 'ivf');
  const flatPoint = pareto.find((p) => p.method === 'flat')!;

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

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Recall@5 vs. Latency Pareto Frontier &amp; Scale Calculator
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Dataset scale">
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

      <div className="grid grid-cols-1 gap-6 p-5 lg:grid-cols-12">
        {/* Left: Real Measured Engine Pareto Curve */}
        <div className="lg:col-span-6">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              Measured Live on 240-Doc Engine (Top-Left = Best)
            </span>
          </div>
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="h-auto w-full"
              role="img"
              aria-label="Pareto curve comparing Recall@5 against average distance checks for HNSW, IVF, and Flat Scan"
            >
              {/* Sweet spot shading in top-left */}
              <rect
                x={PAD.left}
                y={PAD.top}
                width={innerW * 0.28}
                height={innerH * 0.34}
                fill="#4aaa80"
                fillOpacity={0.09}
              />
              <text
                x={PAD.left + 8}
                y={PAD.top + 14}
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                SWEET SPOT (FAST + HIGH RECALL)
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
                Avg. Distance Checks per Query (Lower = Faster)
              </text>
              <text
                x={14}
                y={PAD.top + innerH / 2}
                textAnchor="middle"
                fontSize="10.5"
                fill="var(--color-text-muted)"
                transform={`rotate(-90 14 ${PAD.top + innerH / 2})`}
              >
                Recall@5
              </text>

              {/* IVF curve */}
              <polyline
                points={toPolyline(ivfPoints)}
                fill="none"
                stroke="#4aadbd"
                strokeWidth="2.4"
                strokeDasharray="5 3"
              />
              {ivfPoints.map((p) => (
                <circle
                  key={p.paramLabel}
                  cx={sx(p.avgDistChecks)}
                  cy={sy(p.avgRecall)}
                  r={4.2}
                  fill="#4aadbd"
                  stroke="var(--color-bg)"
                  strokeWidth={1.4}
                >
                  <title>{`IVF ${p.paramLabel}: ${p.avgDistChecks} checks, ${p.avgRecall}% recall`}</title>
                </circle>
              ))}

              {/* HNSW curve */}
              <polyline
                points={toPolyline(hnswPoints)}
                fill="none"
                stroke="#c45c99"
                strokeWidth="2.8"
              />
              {hnswPoints.map((p) => (
                <circle
                  key={p.paramLabel}
                  cx={sx(p.avgDistChecks)}
                  cy={sy(p.avgRecall)}
                  r={4.8}
                  fill="#c45c99"
                  stroke="var(--color-bg)"
                  strokeWidth={1.5}
                >
                  <title>{`HNSW ${p.paramLabel}: ${p.avgDistChecks} checks, ${p.avgRecall}% recall`}</title>
                </circle>
              ))}

              {/* Brute-Force Flat point */}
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
                y={sy(flatPoint.avgRecall) + 18}
                textAnchor="end"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill="#d96b57"
              >
                Flat (240)
              </text>
            </svg>
          </div>
          <div className="mt-2.5 flex flex-wrap gap-4 text-[11px] text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#c45c99]" /> HNSW (efSearch sweep)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[#4aadbd]" /> IVF (nprobe sweep)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs bg-[#d96b57]" /> Brute-Force Flat
            </span>
          </div>
        </div>

        {/* Right: Production Scale Estimator (1,536-dim float32 embeddings) */}
        <div className="flex flex-col justify-between gap-4 lg:col-span-6">
          <div>
            <span className="text-[10px] font-semibold uppercase tracking-widest text-[var(--color-accent-text)]">
              Production Extrapolation ({scalePreset.label} Vectors · 1,536 Dims · Float32)
            </span>

            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <div className="flex justify-between text-[11px]">
                  <label htmlFor="scale-ef" className="text-[var(--color-text-muted)]">Thoroughness (efSearch)</label>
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
                  <label htmlFor="scale-m" className="text-[var(--color-text-muted)]">Links/Node (M)</label>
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
                  <label htmlFor="scale-nprobe" className="text-[var(--color-text-muted)]">Zones Opened (nprobe)</label>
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

            <div className="mt-4 flex flex-col gap-2">
              {[
                {
                  name: 'Brute-Force Flat',
                  color: '#d96b57',
                  checks: scaleEst.flatChecks,
                  ms: scaleEst.flatMs,
                  ram: scaleEst.flatRamGB,
                  note: '100% recall, O(N) latency wall',
                },
                {
                  name: `IVF-Flat (nprobe=${nprobe})`,
                  color: '#4aadbd',
                  checks: scaleEst.ivfChecks,
                  ms: scaleEst.ivfMs,
                  ram: scaleEst.flatRamGB * 1.02,
                  note: 'Fast build, lower RAM than HNSW',
                },
                {
                  name: `HNSW (M=${M}, ef=${efSearch})`,
                  color: '#c45c99',
                  checks: scaleEst.hnswChecks,
                  ms: scaleEst.hnswMs,
                  ram: scaleEst.hnswRamGB,
                  note: 'Sub-millisecond O(log N) queries, graph RAM overhead',
                },
                {
                  name: 'IVF-PQ (48 subspaces)',
                  color: '#4aaa80',
                  checks: scaleEst.ivfChecks,
                  ms: scaleEst.ivfMs * 0.25,
                  ram: scaleEst.ivfPqRamGB,
                  note: `${scaleEst.compressionRatioPq}x RAM compression via byte codes`,
                },
              ].map((row) => (
                <div
                  key={row.name}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-xs"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="h-2 w-2 rounded-full" style={{ background: row.color }} aria-hidden="true" />
                      <strong className="text-[var(--color-text)]">{row.name}</strong>
                    </div>
                    <span className="mt-0.5 block text-[11px] text-[var(--color-text-subtle)]">
                      {row.note}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px]">
                    <span className="text-[var(--color-text-muted)]" title="Distance checks per query">
                      {formatCount(row.checks)} chk
                    </span>
                    <span className="font-bold text-[var(--color-text)]">{formatMs(row.ms)}</span>
                    <span className="rounded bg-[var(--color-bg-elevated)] px-1.5 py-0.5 text-[var(--color-accent-text)]">
                      {formatGb(row.ram)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-accent)]/30 bg-[var(--color-accent-subtle)]/40 px-3 py-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
            At <strong>{scalePreset.label} vectors</strong>, HNSW cuts distance checks from{' '}
            <strong className="font-mono text-[var(--color-text)]">{formatCount(scaleEst.flatChecks)}</strong> down to{' '}
            <strong className="font-mono text-[var(--color-text)]">{formatCount(scaleEst.hnswChecks)}</strong>{' '}
            (<strong>{Math.round(scaleEst.flatChecks / Math.max(1, scaleEst.hnswChecks)).toLocaleString()}x fewer dot products</strong>), yet keeping raw float32 vectors + HNSW edges in RAM still costs{' '}
            <strong className="font-mono text-[var(--color-text)]">{formatGb(scaleEst.hnswRamGB)}</strong>.
          </div>
        </div>
      </div>
    </div>
  );
}
