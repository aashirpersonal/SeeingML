import { useMemo, useState } from 'react';
import { GUIDE_INTERCONNECT_TIERS, GUIDE_REFERENCE_MODELS } from '@lib/data/localLlmGuideData';

type Mode = 'pp' | 'tp';
type CableId = 'fast' | 'mid' | 'slow';

interface CableSpec {
  readonly id: CableId;
  readonly label: string;
  readonly shortName: string;
  readonly bwBadge: string;
  readonly tierId: string;
  readonly thickness: number;
  readonly kernelMs: number;
}

const CABLES: readonly CableSpec[] = [
  { id: 'fast', label: 'NVLink / 200G RDMA', shortName: 'NVLink / 200G', bwBadge: '22-450 GB/s', tierId: 'nvlink', thickness: 16, kernelMs: 2.5 },
  { id: 'mid', label: 'PCIe 4 / TB5', shortName: 'PCIe 4 / TB5', bwBadge: '10.5-26 GB/s', tierId: 'tb5', thickness: 9, kernelMs: 4.5 },
  { id: 'slow', label: 'Home 1GbE LAN', shortName: '1GbE LAN', bwBadge: '0.11 GB/s', tierId: 'eth-1g', thickness: 3.5, kernelMs: 3.5 },
];

const MODES: readonly { id: Mode; label: string }[] = [
  { id: 'pp', label: 'Pipeline (PP)' },
  { id: 'tp', label: 'Tensor (TP)' },
];

const DESKS = [
  { id: 'A', x: 24, name: 'Node A', ppRange: 'Layers 1-40', ppActive: true },
  { id: 'B', x: 502, name: 'Node B', ppRange: 'Layers 41-80', ppActive: false },
] as const;

const NODE_BW_GBS = 936;
const EFF = 0.78;
const round1 = (n: number) => Math.round(n * 10) / 10;

export function TpVsPpWireTrafficLab() {
  const [mode, setMode] = useState<Mode>('tp');
  const [cableId, setCableId] = useState<CableId>('fast');

  const data = useMemo(() => {
    const model = GUIDE_REFERENCE_MODELS.find((m) => m.id === 'llama-3.3-70b');
    const layers = model?.layers ?? 80;
    const activeReadGB = (model?.q4WeightGB ?? 42.8) + 2.56;
    const cable = CABLES.find((c) => c.id === cableId) ?? CABLES[0];
    const tier = GUIDE_INTERCONNECT_TIERS.find((t) => t.id === cable.tierId);
    const bw = tier?.effectiveBwGBs ?? 450;
    const latUs = tier?.latencyUsPerHop ?? 1.5;

    const singleReadMs = (activeReadGB / (NODE_BW_GBS * EFF)) * 1000;
    const ppWireMs = latUs / 1000 + ((16 * 1024) / 1e9 / bw) * 1000;
    const ppTotalMs = singleReadMs + ppWireMs;
    const ppTok = round1(1000 / ppTotalMs);

    const tpReadMs = singleReadMs / 2;
    const tpWireMs = 2 * layers * 1.5 * (latUs / 1000 + ((64 * 1024) / 1e9 / bw) * 1000);
    const tpTotalMs = tpReadMs + tpWireMs + cable.kernelMs;
    const tpTok = round1(1000 / tpTotalMs);

    const activeTok = mode === 'tp' ? tpTok : ppTok;
    const wireTrips = mode === 'tp' ? layers * 2 : 1;
    const stallPct = Math.round(((mode === 'tp' ? tpWireMs : ppWireMs) / (mode === 'tp' ? tpTotalMs : ppTotalMs)) * 100);
    const ratio = round1(tpTok / Math.max(0.1, ppTok));
    const isChoked = mode === 'tp' && cableId === 'slow';

    const wireBadge =
      mode === 'pp' ? '1 calm handoff / word' : isChoked ? `${stallPct}% wire stall!` : `${ratio}x faster than PP!`;

    const caption =
      mode === 'pp'
        ? `Pipeline (PP) hands off 1 tiny activation note across ${cable.shortName}, holding steady 1-card pace (~${ppTok} tok/s) even on slow home Ethernet.`
        : isChoked
          ? `Tensor (TP) fires 160 sync pulses per word over narrow 1GbE LAN, spending ${stallPct}% of every word stalled on the wire (~${tpTok} tok/s vs ${ppTok} tok/s in PP)!`
          : `Tensor (TP) lets both desks read half the weights in parallel over ${cable.shortName}, reaching ${tpTok} tok/s (${ratio}x faster than PP) while 160 syncs fly cleanly across.`;

    return { cable, activeTok, wireTrips, isChoked, wireBadge, caption };
  }, [mode, cableId]);

  const accent = data.isChoked ? 'var(--color-domain-6)' : mode === 'tp' ? 'var(--color-domain-4)' : 'var(--color-domain-5)';
  const dur = data.isChoked ? 2.4 : cableId === 'fast' ? 0.75 : 1.15;

  return (
    <section
      aria-label="Tensor Parallelism vs Pipeline Parallelism Wire Traffic Simulator"
      className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Lab 2: 2-Desk Hallway Traffic (PP vs. TP)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums">
          <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-[var(--color-text-muted)]">
            Wire Trips / Word: <strong className="text-[var(--color-text)]">{data.wireTrips}</strong>
          </span>
          <span
            className="rounded-full border px-2.5 py-1 font-bold"
            style={{
              borderColor: `color-mix(in srgb, ${accent} 50%, transparent)`,
              background: `color-mix(in srgb, ${accent} 14%, var(--color-bg))`,
              color: accent,
            }}
          >
            ~{data.activeTok.toFixed(1)} tok/s
          </span>
        </div>
      </div>

      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Flip Pipeline (PP) vs.
          Tensor (TP) across three cables to see why 160 sync pulses per word crush slow home
          Ethernet while NVLink flies.
        </p>

        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div role="group" aria-label="Parallelism strategy" className="inline-flex gap-1.5">
            {MODES.map((opt) => (
              <button
                key={opt.id}
                type="button"
                aria-pressed={mode === opt.id}
                onClick={() => setMode(opt.id)}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  mode === opt.id
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div role="group" aria-label="Cable speed between nodes" className="flex flex-wrap gap-1.5">
            {CABLES.map((c) => (
              <button
                key={c.id}
                type="button"
                aria-pressed={c.id === cableId}
                onClick={() => setCableId(c.id)}
                className={`min-h-[34px] cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                  c.id === cableId
                    ? 'border-[var(--color-text)] bg-[var(--color-bg-elevated)] font-semibold text-[var(--color-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>
        </div>

        <svg
          viewBox="0 0 720 220"
          className="block h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Two GPU desks linked by ${data.cable.label} in ${mode === 'tp' ? 'Tensor Parallelism' : 'Pipeline Parallelism'} mode: ${data.wireTrips} wire trips per word at ${data.activeTok} tokens per second.`}
        >
          <style>{`
            .tp-pp { transform: translateX(106px); }
            .tp-r1 { transform: translateX(52px); }
            .tp-r2 { transform: translateX(158px); }
            .tp-l1 { transform: translateX(-52px); }
            .tp-l2 { transform: translateX(-158px); }
            @media (prefers-reduced-motion: no-preference) {
              .tp-pp { animation: tp-rt 2.2s ease-in-out infinite; }
              .tp-r1 { animation: tp-rt ${dur}s linear infinite; }
              .tp-r2 { animation: tp-rt ${dur}s linear infinite -${(dur * 0.5).toFixed(2)}s; }
              .tp-l1 { animation: tp-lt ${dur}s linear infinite; }
              .tp-l2 { animation: tp-lt ${dur}s linear infinite -${(dur * 0.5).toFixed(2)}s; }
            }
            @keyframes tp-rt { 0% { transform: translateX(0); opacity: 0.25; } 15%, 85% { opacity: 1; } 100% { transform: translateX(218px); opacity: 0.25; } }
            @keyframes tp-lt { 0% { transform: translateX(0); opacity: 0.25; } 15%, 85% { opacity: 1; } 100% { transform: translateX(-218px); opacity: 0.25; } }
          `}</style>

          {/* Center Cable scaled visually by link bandwidth */}
          <g>
            <rect x="218" y={106 - data.cable.thickness / 2} width="14" height={data.cable.thickness + 8} rx="3" fill="var(--color-bg-elevated)" stroke={accent} strokeWidth="1.5" />
            <rect x="488" y={106 - data.cable.thickness / 2} width="14" height={data.cable.thickness + 8} rx="3" fill="var(--color-bg-elevated)" stroke={accent} strokeWidth="1.5" />
            <line x1="232" y1="110" x2="488" y2="110" stroke={accent} strokeWidth={data.cable.thickness} strokeOpacity="0.24" strokeLinecap="round" />
            <line x1="232" y1="110" x2="488" y2="110" stroke={accent} strokeWidth={Math.max(2, data.cable.thickness * 0.35)} strokeDasharray={mode === 'tp' ? '6 5' : undefined} strokeOpacity="0.85" />
            <text x="360" y="60" textAnchor="middle" fontSize="11.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
              {data.cable.shortName} · {data.cable.bwBadge}
            </text>

            {mode === 'pp' ? (
              <g className="tp-pp">
                <rect x="240" y="99" width="28" height="22" rx="6" fill="var(--color-domain-5)" />
                <path d="M 248 110 H 260 M 256 105 L 261 110 L 256 115" fill="none" stroke="#ffffff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
              </g>
            ) : (
              <g>
                <g className="tp-r1"><polygon points="242,89 256,95 242,101 245,95" fill={accent} /></g>
                <g className="tp-r2"><polygon points="242,89 256,95 242,101 245,95" fill={accent} /></g>
                <g className="tp-l1"><polygon points="478,119 464,125 478,131 475,125" fill={accent} /></g>
                <g className="tp-l2"><polygon points="478,119 464,125 478,131 475,125" fill={accent} /></g>
              </g>
            )}

            <rect x="278" y="148" width="164" height="26" rx="13" fill="var(--color-bg-subtle)" stroke={accent} strokeWidth="1.4" />
            <text x="360" y="165" textAnchor="middle" fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill={accent}>
              {data.wireBadge}
            </text>
          </g>

          {/* Two Illustrated GPU / Box Desks: Node A & Node B */}
          {DESKS.map((desk) => {
            const isWorking = mode === 'tp' || desk.ppActive;
            return (
              <g key={desk.id}>
                <rect x={desk.x + 16} y="182" width="10" height="16" rx="2" fill="var(--color-border)" opacity="0.6" />
                <rect x={desk.x + 168} y="182" width="10" height="16" rx="2" fill="var(--color-border)" opacity="0.6" />
                <rect x={desk.x} y="28" width="194" height="156" rx="14" fill="var(--color-bg-subtle)" stroke={isWorking ? accent : 'var(--color-border)'} strokeWidth={isWorking ? '2.2' : '1.4'} />
                <circle cx={desk.x + 22} cy="52" r="5" fill={isWorking ? accent : 'var(--color-border)'} />
                <text x={desk.x + 35} y="56" fontSize="13.5" fontWeight="800" fill="var(--color-text)">{desk.name}</text>

                {[0, 1, 2, 3].map((row) => (
                  <g key={row}>
                    <rect x={desk.x + 18} y={74 + row * 18} width={mode === 'tp' ? 76 : 158} height="12" rx="4" fill={isWorking ? accent : 'var(--color-bg-elevated)'} opacity={isWorking ? 0.82 - row * 0.1 : 0.55} />
                    {mode === 'tp' && <rect x={desk.x + 100} y={74 + row * 18} width="76" height="12" rx="4" fill="var(--color-bg-elevated)" stroke="var(--color-border-subtle)" strokeDasharray="3 3" />}
                  </g>
                ))}

                <text x={desk.x + 97} y="160" textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill={isWorking ? accent : 'var(--color-text-subtle)'}>
                  {mode === 'tp' ? (data.isChoked ? 'Stalled on Wire' : '50% Parallel') : desk.ppActive ? desk.ppRange : 'Waits Turn'}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Fixed-Height Caption Footer (Zero CLS) */}
      <div className="flex min-h-[64px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3 sm:min-h-[52px] sm:px-5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {data.caption}
        </div>
      </div>
    </section>
  );
}
