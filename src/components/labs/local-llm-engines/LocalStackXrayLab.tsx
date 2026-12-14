import { useMemo, useState } from 'react';
import {
  GUIDE_ENGINE_PROFILES,
  type GuideEngineProfile,
} from '@lib/data/localLlmGuideData';

const ENGINE_IDS = [
  'ollama',
  'lmstudio',
  'llamacpp',
  'ik_llamacpp',
  'mlx',
  'exllamav3',
  'strata',
  'basalt',
  'ktransformers',
] as const;

type LocalEngineId = (typeof ENGINE_IDS)[number];
type SiliconId = 'cuda' | 'metal' | 'vulkan' | 'rocm' | 'cpu';

interface EngineStackSpec {
  readonly label: string;
  readonly appTitle?: string;
  readonly appSub: string;
  readonly wrapBadge?: string;
  readonly coreEngine: string;
  readonly format: string;
  readonly pill: string;
  readonly silicon: readonly SiliconId[];
}

const SILICON_CHIPS: readonly { id: SiliconId; label: string; sub: string }[] = [
  { id: 'cuda', label: 'CUDA', sub: 'NVIDIA GPU' },
  { id: 'metal', label: 'Metal', sub: 'Apple Mac' },
  { id: 'vulkan', label: 'Vulkan', sub: 'Cross-GPU' },
  { id: 'rocm', label: 'ROCm', sub: 'AMD GPU' },
  { id: 'cpu', label: 'CPU / AMX', sub: 'Host RAM' },
];

const STACK_SPECS: Record<LocalEngineId, EngineStackSpec> = {
  ollama: {
    label: 'Ollama',
    appTitle: 'Ollama CLI & Local API (:11434)',
    appSub: 'Friendly 1-command wrapper daemon',
    wrapBadge: 'WRAPS llama.cpp',
    coreEngine: 'llama.cpp (Embedded GGML)',
    format: 'GGUF Registry',
    pill: '1-Command Wrapper',
    silicon: ['cuda', 'metal', 'vulkan', 'rocm', 'cpu'],
  },
  lmstudio: {
    label: 'LM Studio',
    appTitle: 'LM Studio Desktop GUI & lms CLI',
    appSub: 'Visual chat workbench + VRAM fit meter',
    wrapBadge: 'WRAPS llama.cpp + MLX',
    coreEngine: 'llama.cpp + Apple MLX',
    format: 'GGUF & MLX',
    pill: 'Dual Backend GUI',
    silicon: ['cuda', 'metal', 'vulkan', 'rocm', 'cpu'],
  },
  llamacpp: {
    label: 'llama.cpp',
    appSub: 'Zero wrapper layer (llama-server + web UI)',
    coreEngine: 'llama.cpp (GGML Core)',
    format: 'GGUF / MXFP4',
    pill: 'ClassLRU + RPC',
    silicon: ['cuda', 'metal', 'vulkan', 'rocm', 'cpu'],
  },
  ik_llamacpp: {
    label: 'ik_llama.cpp',
    appSub: 'Performance fork with -ot regex routing',
    coreEngine: 'ik_llama.cpp (SIMD Fork)',
    format: 'Custom IQ GGUF',
    pill: 'AVX-512 Hybrid',
    silicon: ['cuda', 'cpu'],
  },
  mlx: {
    label: 'Apple MLX',
    appSub: 'Native macOS Python & Swift server',
    coreEngine: 'Apple MLX (Metal Shaders)',
    format: 'MLX 4/6/8-bit',
    pill: 'Zero-Copy Unified',
    silicon: ['metal'],
  },
  exllamav3: {
    label: 'ExLlamaV3',
    appSub: 'Served via TabbyAPI with zero CPU baggage',
    coreEngine: 'ExLlamaV3 (CUDA Core)',
    format: 'EXL3 Trellis',
    pill: '100% VRAM Speed',
    silicon: ['cuda'],
  },
  strata: {
    label: 'Strata',
    appSub: 'Auto-tunes VRAM, DDR5 & PCIe streaming',
    coreEngine: 'Strata (Async DMA Engine)',
    format: 'GGUF / Safetensors',
    pill: '3-Tier MoE Cache',
    silicon: ['cuda', 'rocm'],
  },
  basalt: {
    label: 'Basalt',
    appSub: 'Speculative-first Blackwell local server',
    coreEngine: 'Basalt (Blackwell Core)',
    format: 'NVFP4 / MXFP4',
    pill: 'NVFP4 + DFlash2',
    silicon: ['cuda'],
  },
  ktransformers: {
    label: 'KTransformers',
    appSub: 'Splits GPU attention + server CPU experts',
    coreEngine: 'KTransformers (NUMA Core)',
    format: 'GGUF + Safetensors',
    pill: 'NUMA AMX 671B',
    silicon: ['cuda', 'cpu'],
  },
};

const LAYER_LABELS = [
  { y: 38, num: 'LAYER 1', name: 'App / UI' },
  { y: 118, num: 'LAYER 2', name: 'Engine' },
  { y: 190, num: 'LAYER 3', name: 'Silicon' },
] as const;

export function LocalStackXrayLab() {
  const [selectedId, setSelectedId] = useState<LocalEngineId>('ollama');

  const profileMap = useMemo(() => {
    const map = new Map<string, GuideEngineProfile>();
    for (const p of GUIDE_ENGINE_PROFILES) map.set(p.id, p);
    return map;
  }, []);

  const profile = profileMap.get(selectedId) ?? GUIDE_ENGINE_PROFILES[0];
  const spec = STACK_SPECS[selectedId];
  const isWrapper = Boolean(spec.wrapBadge);
  const accent = profile.accent;
  const topTitle = spec.appTitle ?? 'Direct Engine CLI / Server';

  return (
    <section
      aria-label="Interactive Local LLM 3-Layer Stack X-Ray"
      className="not-prose my-7 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: accent }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab: Local LLM 3-Layer Stack X-Ray
          </span>
        </div>
        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Stack:{' '}
          <strong style={{ color: accent }}>
            {isWrapper ? `Wrapper -> ${profile.wrapsEngine}` : 'Direct Native Engine'}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Click any local runner below
          to X-ray its 3-layer stack and see whether it wraps{' '}
          <span className="font-mono text-[var(--color-text)]">llama.cpp</span> or runs its own
          native engine.
        </p>

        <div className="mb-3.5 flex flex-wrap gap-1.5" role="group" aria-label="Choose a local LLM engine">
          {ENGINE_IDS.map((id) => {
            const active = id === selectedId;
            const itemAccent = profileMap.get(id)?.accent ?? 'var(--color-accent)';
            return (
              <button
                key={id}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedId(id)}
                className={`inline-flex min-h-[32px] cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold transition-colors motion-reduce:transition-none focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  active
                    ? 'border-transparent text-white shadow-sm'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
                style={active ? { backgroundColor: itemAccent } : undefined}
              >
                <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: active ? '#ffffff' : itemAccent }} aria-hidden="true" />
                {STACK_SPECS[id].label}
              </button>
            );
          })}
        </div>

        <svg
          viewBox="0 0 720 230"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Three-layer stack for ${spec.label}: ${topTitle} running ${spec.coreEngine} on ${spec.silicon.join(', ')} hardware.`}
        >
          {/* Left Layer Guide Rail */}
          <line x1={104} y1={38} x2={104} y2={190} stroke="var(--color-border)" strokeWidth={1.5} strokeDasharray="3 3" />
          {LAYER_LABELS.map((row, idx) => (
            <g key={row.num}>
              <circle cx={104} cy={row.y} r={4} fill={idx > 0 || isWrapper ? accent : 'var(--color-border)'} />
              <text x={92} y={row.y - 3} textAnchor="end" fontSize="9" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{row.num}</text>
              <text x={92} y={row.y + 10} textAnchor="end" fontSize="11" fontWeight="700" fill="var(--color-text)">{row.name}</text>
            </g>
          ))}

          {/* LAYER 1: Interface / App */}
          <rect
            x={118} y={12} width={586} height={52} rx={11}
            fill={isWrapper ? `color-mix(in srgb, ${accent} 11%, var(--color-bg-subtle))` : 'var(--color-bg-subtle)'}
            stroke={isWrapper ? accent : 'var(--color-border)'} strokeWidth={isWrapper ? 1.8 : 1.2}
            strokeDasharray={isWrapper ? '6 3' : undefined}
          />
          <rect
            x={132} y={24} width={28} height={28} rx={7}
            fill={isWrapper ? `color-mix(in srgb, ${accent} 18%, var(--color-bg))` : 'var(--color-bg-elevated)'}
            stroke={isWrapper ? accent : 'var(--color-border)'} strokeWidth={1.2}
          />
          {isWrapper ? (
            <g stroke={accent} strokeWidth={1.7} fill="none" strokeLinecap="round" strokeLinejoin="round">
              <rect x={139} y={31} width={14} height={14} rx={2.5} />
              <path d="M139 36h14" />
            </g>
          ) : (
            <g stroke="var(--color-text-muted)" strokeWidth={1.7} fill="none" strokeLinecap="round" strokeLinejoin="round">
              <path d="M141 34l4 4-4 4M147 42h5" />
            </g>
          )}
          <text x={170} y={35} fontSize="13.5" fontWeight="700" fill="var(--color-text)">{topTitle}</text>
          <text x={170} y={51} fontSize="10.5" fill="var(--color-text-muted)">{spec.appSub}</text>
          <rect
            x={522} y={26} width={168} height={24} rx={12}
            fill={isWrapper ? `color-mix(in srgb, ${accent} 18%, var(--color-bg))` : 'var(--color-bg-elevated)'}
            stroke={isWrapper ? accent : 'var(--color-border)'} strokeWidth={1.1}
          />
          <text x={606} y={41.5} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill={isWrapper ? accent : 'var(--color-text-subtle)'}>
            {spec.wrapBadge ?? 'DIRECT EXECUTION'}
          </text>

          {/* Delegation Arrow: Layer 1 -> Layer 2 */}
          {isWrapper && <line x1={411} y1={64} x2={411} y2={84} stroke={accent} strokeWidth={6} strokeOpacity={0.22} />}
          <line x1={411} y1={64} x2={411} y2={84} stroke={accent} strokeWidth={isWrapper ? 2.2 : 1.6} strokeDasharray={isWrapper ? '4 2.5' : undefined} />
          <polygon points="405,82 417,82 411,90" fill={accent} />
          <rect x={424} y={69} width={128} height={16} rx={8} fill="var(--color-bg-elevated)" stroke={isWrapper ? accent : 'var(--color-border)'} strokeWidth={1} />
          <text x={488} y={80} textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill={isWrapper ? accent : 'var(--color-text-subtle)'}>
            {isWrapper ? 'delegates math' : 'direct call'}
          </text>

          {/* LAYER 2: Core Inference Engine */}
          <rect x={118} y={90} width={586} height={56} rx={11} fill={`color-mix(in srgb, ${accent} 13%, var(--color-bg-subtle))`} stroke={accent} strokeWidth={2} />
          <rect x={118} y={90} width={6} height={56} rx={3} fill={accent} />
          <rect x={135} y={104} width={28} height={28} rx={7} fill={`color-mix(in srgb, ${accent} 20%, var(--color-bg))`} stroke={accent} strokeWidth={1.3} />
          <g stroke={accent} strokeWidth={1.6} fill="none" strokeLinecap="round">
            <rect x={143} y={112} width={12} height={12} rx={2} />
            <path d="M146 109v3M152 109v3M146 124v3M152 124v3M140 115h3M140 121h3M155 115h3M155 121h3" />
          </g>
          <text x={174} y={115} fontSize="15" fontWeight="800" fill="var(--color-text)">{spec.coreEngine}</text>
          <text x={174} y={133} fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">Format: {spec.format}</text>
          <rect x={516} y={105} width={174} height={26} rx={13} fill={accent} />
          <text x={603} y={121.5} textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#ffffff">{spec.pill}</text>

          {/* LAYER 3: Hardware Silicon Chips */}
          {SILICON_CHIPS.map((chip, idx) => {
            const x = Number((118 + idx * 119.25).toFixed(1));
            const cx = Number((x + 54.5).toFixed(1));
            const supported = spec.silicon.includes(chip.id);
            return (
              <g key={chip.id} className="transition-opacity duration-200 motion-reduce:transition-none" style={{ opacity: supported ? 1 : 0.3 }}>
                <line x1={cx} y1={146} x2={cx} y2={164} stroke={supported ? accent : 'var(--color-border)'} strokeWidth={supported ? 2 : 1.2} />
                {supported && <circle cx={cx} cy={155} r={2.5} fill={accent} />}
                {[cx - 18, cx, cx + 18].map((px) => (
                  <g key={px}>
                    <rect x={px - 1.5} y={161} width={3} height={3} rx={0.8} fill={supported ? accent : 'var(--color-border)'} />
                    <rect x={px - 1.5} y={216} width={3} height={3} rx={0.8} fill={supported ? accent : 'var(--color-border)'} />
                  </g>
                ))}
                <rect
                  x={x} y={164} width={109} height={52} rx={9}
                  fill={supported ? `color-mix(in srgb, ${accent} 13%, var(--color-bg-subtle))` : 'var(--color-bg-subtle)'}
                  stroke={supported ? accent : 'var(--color-border)'} strokeWidth={supported ? 1.7 : 1}
                  strokeDasharray={supported ? undefined : '3 3'}
                />
                <circle cx={x + 13} cy={183} r={3.5} fill={supported ? accent : 'var(--color-border)'} />
                <text x={x + 22} y={187} fontSize="11.5" fontWeight="700" fill="var(--color-text)">{chip.label}</text>
                <text x={x + 13} y={204} fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">{chip.sub}</text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Fixed-Height Takeaway Footer (CLS = 0) */}
      <div className="flex min-h-[56px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3 sm:min-h-[46px] sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Best for:</strong> {profile.bestFor}.
        </p>
      </div>
    </section>
  );
}
