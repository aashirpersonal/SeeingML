import { useId, useMemo, useState } from 'react';
import {
  GUIDE_HARDWARE_TIERS,
  GUIDE_INTERCONNECT_TIERS,
  GUIDE_REFERENCE_MODELS,
} from '@lib/data/localLlmGuideData';

type OffloadMode = 'dense' | 'moe';

const EFF = 0.78;
const BRICKS = 20;
const PINS = [56, 86, 116, 146, 176] as const;
const MODES: readonly { id: OffloadMode; label: string }[] = [
  { id: 'dense', label: 'Dense 70B (-ngl)' },
  { id: 'moe', label: 'MoE 35B (--n-cpu-moe)' },
];

const round1 = (n: number) => Math.round(n * 10) / 10;

function BrickGrid({
  x0,
  y0,
  rowStep,
  h,
  filledCount,
  fillColor,
  strokeColor,
}: {
  x0: number;
  y0: number;
  rowStep: number;
  h: number;
  filledCount: number;
  fillColor: string;
  strokeColor: string;
}) {
  return (
    <>
      {Array.from({ length: BRICKS }, (_, i) => {
        const filled = i < filledCount;
        return (
          <rect
            key={i}
            x={x0 + (i % 5) * 37.5}
            y={y0 + Math.floor(i / 5) * rowStep}
            width="33"
            height={h}
            rx="4"
            fill={filled ? fillColor : 'var(--color-bg-elevated)'}
            stroke={filled ? strokeColor : 'var(--color-border-subtle)'}
            strokeWidth="1"
            opacity={filled ? 0.9 : 0.38}
          />
        );
      })}
    </>
  );
}

export function LayerOffloadCliffLab() {
  const [mode, setMode] = useState<OffloadMode>('dense');
  const [gpuPct, setGpuPct] = useState<number>(75);
  const sliderId = useId();

  const hw = useMemo(() => {
    const gpu = GUIDE_HARDWARE_TIERS.find((h) => h.id === 'rtx-4090-24');
    const ram = GUIDE_HARDWARE_TIERS.find((h) => h.id === 'cpu-ddr5');
    const pcie = GUIDE_INTERCONNECT_TIERS.find((i) => i.id === 'pcie4');
    const dense = GUIDE_REFERENCE_MODELS.find((m) => m.id === 'llama-3.3-70b');
    const moe = GUIDE_REFERENCE_MODELS.find((m) => m.id === 'qwen-4-35b-a3b');
    return {
      gpuBw: gpu?.bandwidthGBs ?? 1008,
      ramBw: ram?.bandwidthGBs ?? 75,
      pcieBw: pcie?.effectiveBwGBs ?? 26,
      denseLayers: dense?.layers ?? 80,
      denseReadGB: (dense?.q4WeightGB ?? 42.8) + 2.56,
      moeLayers: moe?.layers ?? 40,
    };
  }, []);

  const stats = useMemo(() => {
    const fracGpu = gpuPct / 100;
    const fracRam = 1 - fracGpu;
    const totalLayers = mode === 'dense' ? hw.denseLayers : hw.moeLayers;
    const gpuLayers = Math.round(totalLayers * fracGpu);
    const ramLayers = totalLayers - gpuLayers;
    const hasSpill = ramLayers > 0;

    if (mode === 'dense') {
      const gpuMs = ((hw.denseReadGB * fracGpu) / (hw.gpuBw * EFF)) * 1000;
      const ramMs = ((hw.denseReadGB * fracRam) / (hw.ramBw * EFF)) * 1000;
      const pcieMs = hasSpill && gpuLayers > 0 ? 4.0 : 0;
      const totalMs = Math.max(1, gpuMs + ramMs + pcieMs);
      const tokPerSec = round1(1000 / totalMs);
      const fullGpuTok = round1(1000 / ((hw.denseReadGB / (hw.gpuBw * EFF)) * 1000));
      const dropX = round1(fullGpuTok / Math.max(0.1, tokPerSec));

      return {
        totalLayers,
        gpuLayers,
        ramLayers,
        hasSpill,
        tokPerSec,
        ramSharePct: Math.round((ramMs / totalMs) * 100),
        badge: !hasSpill ? 'All in VRAM' : `${dropX}x slower cliff`,
        caption: !hasSpill
          ? `100% of Dense 70B layers stay on the fast GPU island (${tokPerSec} tok/s) with zero PCIe bridge traffic.`
          : gpuLayers === 0
            ? `All 80 layers live on CPU RAM (${hw.ramBw} GB/s), dragging Dense 70B down to ${tokPerSec} tok/s.`
            : `Spilling ${100 - gpuPct}% (${ramLayers}/80 layers) into DDR5 makes the GPU wait ${Math.round(ramMs)} ms per word, slashing speed ${dropX}x to ${tokPerSec} tok/s!`,
      };
    }

    // MoE 35B (--n-cpu-moe): attention + KV stay pinned in GPU VRAM (1.8 GB/tok);
    // only active routed experts (1.18 GB/tok) split across GPU and RAM.
    const gpuRead = 1.8 + 1.18 * fracGpu;
    const ramRead = 1.18 * fracRam;
    const gpuMs = (gpuRead / (hw.gpuBw * EFF)) * 1000 + 0.45;
    const ramMs = (ramRead / (hw.ramBw * EFF)) * 1000;
    const pcieMs = hasSpill ? 1.5 + fracRam * 2.0 : 0;
    const totalMs = Math.max(1, gpuMs + ramMs + pcieMs);
    const tokPerSec = round1(1000 / totalMs);

    return {
      totalLayers,
      gpuLayers,
      ramLayers,
      hasSpill,
      tokPerSec,
      ramSharePct: Math.round((ramMs / totalMs) * 100),
      badge: !hasSpill ? 'All in VRAM' : 'Smooth MoE glide',
      caption: !hasSpill
        ? `All 40 MoE layers live on GPU (${tokPerSec} tok/s). Drag down to 0% to see why --n-cpu-moe stays smooth!`
        : `Attention + KV stay pinned in VRAM while only ~${round1(ramRead)} GB of active experts cross PCIe per word, holding ${tokPerSec} tok/s!`,
    };
  }, [mode, gpuPct, hw]);

  const gpuBricks = Math.round((gpuPct / 100) * BRICKS);
  const ramBricks = BRICKS - gpuBricks;
  const speedColor =
    stats.tokPerSec >= 30
      ? 'var(--color-domain-4)'
      : stats.tokPerSec >= 10
        ? 'var(--color-domain-3)'
        : stats.tokPerSec >= 5
          ? 'var(--color-domain-5)'
          : 'var(--color-domain-6)';
  const bridgeColor = !stats.hasSpill
    ? 'var(--color-domain-4)'
    : mode === 'dense'
      ? 'var(--color-domain-6)'
      : 'var(--color-domain-5)';
  const dur = !stats.hasSpill ? 1.2 : mode === 'dense' ? 3.2 : 1.3;

  return (
    <section
      aria-label="GPU Offloading Cliff Interactive Visualizer"
      className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Lab 1: GPU Island vs. PCIe Bridge Offload Cliff
          </span>
        </div>

        <span
          className="inline-flex items-center gap-2 rounded-full border px-3 py-1 font-mono text-xs font-bold tabular-nums"
          style={{
            borderColor: `color-mix(in srgb, ${speedColor} 50%, transparent)`,
            background: `color-mix(in srgb, ${speedColor} 14%, var(--color-bg))`,
            color: speedColor,
          }}
        >
          <span>{stats.tokPerSec.toFixed(1)} tok/s</span>
          <span className="opacity-60">·</span>
          <span className="font-sans text-[11px] font-semibold">{stats.badge}</span>
        </span>
      </div>

      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Drag the GPU Layers slider
          (and compare Dense vs. MoE Offload) to watch packets jam at the narrow PCIe bridge the
          moment layers spill into CPU RAM.
        </p>

        <div className="mb-3.5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div role="group" aria-label="Model offload mode" className="inline-flex flex-wrap gap-1.5">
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

          <div className="flex flex-1 items-center gap-3 sm:max-w-[320px]">
            <label htmlFor={sliderId} className="shrink-0 font-mono text-xs font-semibold tabular-nums text-[var(--color-text)]">
              GPU: {gpuPct}%
            </label>
            <input
              id={sliderId}
              type="range"
              min={0}
              max={100}
              step={5}
              value={gpuPct}
              onChange={(e) => setGpuPct(Number(e.target.value))}
              aria-label="Percentage of model layers kept on GPU"
              className="h-2 w-full cursor-pointer accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <svg
          viewBox="0 0 720 220"
          className="block h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`GPU island holds ${stats.gpuLayers} of ${stats.totalLayers} ${mode === 'moe' ? 'MoE expert' : 'dense'} layers and CPU RAM holds ${stats.ramLayers}, running at ${stats.tokPerSec} tokens per second.`}
        >
          <style>{`
            .loc-d1 { transform: translateX(28px); }
            .loc-d2 { transform: translateX(94px); }
            .loc-d3 { transform: translateX(160px); }
            .loc-gl { transform: translateX(80px); }
            @media (prefers-reduced-motion: no-preference) {
              .loc-d1 { animation: loc-mv ${dur}s linear infinite; }
              .loc-d2 { animation: loc-mv ${dur}s linear infinite -${(dur * 0.33).toFixed(2)}s; }
              .loc-d3 { animation: loc-mv ${dur}s linear infinite -${(dur * 0.66).toFixed(2)}s; }
              .loc-gl { animation: loc-g 1.1s linear infinite; }
            }
            @keyframes loc-mv { 0% { transform: translateX(0); opacity: 0.25; } 15%, 85% { opacity: 1; } 100% { transform: translateX(188px); opacity: 0.25; } }
            @keyframes loc-g { 0% { transform: translateX(0); opacity: 0.35; } 50% { opacity: 1; } 100% { transform: translateX(156px); opacity: 0.35; } }
          `}</style>

          {/* Left: Glowing GPU Island */}
          <g>
            {PINS.map((y) => <rect key={y} x="10" y={y} width="8" height="4" rx="1.5" fill="var(--color-domain-4)" opacity="0.55" />)}
            <rect x="18" y="22" width="216" height="176" rx="14" fill="var(--color-bg-subtle)" stroke="var(--color-domain-4)" strokeWidth="2" />
            <text x="34" y="45" fontSize="13" fontWeight="800" fill="var(--color-text)">GPU Island</text>
            <text x="218" y="45" textAnchor="end" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">{hw.gpuBw.toLocaleString()} GB/s</text>
            {mode === 'moe' && (
              <g>
                <rect x="34" y="54" width="184" height="16" rx="5" fill="var(--color-accent)" opacity="0.92" />
                <text x="126" y="65" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#ffffff">Attn + KV Pinned in VRAM</text>
              </g>
            )}
            <BrickGrid x0={34} y0={mode === 'moe' ? 76 : 58} rowStep={mode === 'moe' ? 20 : 22} h={mode === 'moe' ? 14 : 16} filledCount={gpuBricks} fillColor="var(--color-domain-3)" strokeColor="var(--color-domain-4)" />
            {!stats.hasSpill && (
              <g>
                <line x1="40" y1="164" x2="206" y2="164" stroke="var(--color-domain-4)" strokeWidth="2.5" strokeDasharray="5 4" opacity="0.55" />
                <circle cx="44" cy="164" r="4.5" fill="var(--color-domain-4)" className="loc-gl" />
              </g>
            )}
            <text x="126" y="185" textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
              {stats.gpuLayers}/{stats.totalLayers} {mode === 'moe' ? 'experts' : 'layers'} on GPU
            </text>
          </g>

          {/* Center: Narrow PCIe Bridge */}
          <g>
            <rect x="256" y="132" width="12" height="58" rx="3" fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
            <rect x="452" y="132" width="12" height="58" rx="3" fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
            <text x="360" y="64" textAnchor="middle" fontSize="11.5" fontWeight="700" fontFamily="var(--font-mono)" fill={bridgeColor}>PCIe Bridge · {hw.pcieBw} GB/s</text>
            <rect x="234" y="88" width="252" height="44" rx="6" fill="var(--color-bg-elevated)" stroke={bridgeColor} strokeWidth={stats.hasSpill ? '2.2' : '1.4'} strokeDasharray={stats.hasSpill ? undefined : '6 5'} />
            <line x1="250" y1="110" x2="470" y2="110" stroke={bridgeColor} strokeWidth="2" strokeDasharray="7 6" opacity="0.45" />
            {stats.hasSpill ? (
              <g>
                <circle cx="262" cy="110" r={mode === 'dense' ? 6.5 : 4.5} fill={bridgeColor} className="loc-d1" />
                <circle cx="262" cy="110" r={mode === 'dense' ? 6.5 : 4.5} fill={bridgeColor} className="loc-d2" />
                {mode === 'dense' && <circle cx="262" cy="110" r="6.5" fill="var(--color-domain-5)" className="loc-d3" />}
              </g>
            ) : (
              <text x="360" y="114" textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">Quiet · Zero Spill</text>
            )}
            <rect x="294" y="148" width="132" height="24" rx="12" fill="var(--color-bg-subtle)" stroke={bridgeColor} strokeWidth="1.2" />
            <text x="360" y="164" textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill={bridgeColor}>
              {!stats.hasSpill ? '100% Fast GPU' : mode === 'dense' ? `JAM! ${stats.ramSharePct}% wait` : 'Light MoE Stream'}
            </text>
          </g>

          {/* Right: System RAM Island */}
          <g>
            {PINS.map((y) => <rect key={y} x="702" y={y} width="8" height="4" rx="1.5" fill={stats.hasSpill ? bridgeColor : 'var(--color-border)'} opacity="0.55" />)}
            <rect x="486" y="22" width="216" height="176" rx="14" fill="var(--color-bg-subtle)" stroke={stats.hasSpill ? bridgeColor : 'var(--color-border)'} strokeWidth={stats.hasSpill ? '2' : '1.4'} />
            <text x="502" y="45" fontSize="13" fontWeight="800" fill="var(--color-text)">System RAM</text>
            <text x="686" y="45" textAnchor="end" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill={stats.hasSpill ? bridgeColor : 'var(--color-text-subtle)'}>{hw.ramBw} GB/s</text>
            <BrickGrid x0={502} y0={58} rowStep={22} h={16} filledCount={ramBricks} fillColor={bridgeColor} strokeColor={bridgeColor} />
            <text x="594" y="185" textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill={stats.hasSpill ? bridgeColor : 'var(--color-text-subtle)'}>
              {stats.ramLayers} {mode === 'moe' ? 'experts' : 'layers'} in RAM
            </text>
          </g>
        </svg>
      </div>

      {/* Fixed-Height Caption Footer (Zero CLS) */}
      <div className="flex min-h-[64px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3 sm:min-h-[52px] sm:px-5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {stats.caption}
        </div>
      </div>
    </section>
  );
}
