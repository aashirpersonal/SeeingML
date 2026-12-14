import { useEffect, useMemo, useState } from 'react';
import {
  GUIDE_QUANT_VARIANTS,
  estimateWeightGB,
  type GuideQuantVariant,
  type QuantFamily,
} from '@lib/data/localLlmGuideData';

const BADGES: readonly (readonly [string, string])[] = [
  ['q4_k_m', 'Q4_K_M'],
  ['q8_0', 'Q8_0'],
  ['q5_k_m', 'Q5_K_M'],
  ['q6_k', 'Q6_K'],
  ['iq4_xs', 'IQ4_XS'],
  ['iq2_s', 'IQ2_S'],
  ['fp8', 'FP8'],
  ['nvfp4', 'NVFP4'],
  ['mxfp4', 'MXFP4'],
  ['awq', 'AWQ'],
  ['exl3_4bpw', 'EXL3 4bpw'],
  ['mlx_4bit', 'MLX 4-bit'],
];

const FAMILY_ACCENT: Record<QuantFamily, string> = {
  float: 'var(--color-domain-1)',
  'microscaling-fp4': 'var(--color-domain-4)',
  'gguf-k': 'var(--color-domain-5)',
  'gguf-i': 'var(--color-domain-8)',
  'gpu-serving': 'var(--color-domain-3)',
  'engine-native': 'var(--color-domain-7)',
};

const TILE_ACCENTS = ['var(--color-domain-1)', 'var(--color-domain-8)', 'var(--color-domain-5)'] as const;
const FP16_70B_GB = estimateWeightGB(70.6, 16.0);

function fitNote70B(gb: number): string {
  if (gb <= 24) return 'Fits 1x 32 GB GPU / 32 GB Mac';
  if (gb <= 45) return 'Fits 2x 24 GB GPU / 64 GB Mac';
  if (gb <= 62) return 'Fits 2x 32 GB GPU / 96 GB Mac';
  return 'Fits 128 GB Unified / 2x 48 GB';
}

function TileIcon({ index, color }: { index: number; color: string }) {
  const props = {
    width: 15,
    height: 15,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: color,
    strokeWidth: 2,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  };

  if (index === 0) {
    return (
      <svg {...props}>
        <rect x="3" y="7" width="18" height="10" rx="2" />
        <path d="M7 7v4M12 7v5M17 7v4" />
      </svg>
    );
  }
  if (index === 1) {
    return (
      <svg {...props}>
        <path d="M12 3l8 4-8 4-8-4 8-4z" />
        <path d="M4 12l8 4 8-4" />
        <path d="M4 17l8 4 8-4" />
      </svg>
    );
  }
  return (
    <svg {...props}>
      <path d="M12 3l7 3v5c0 5-3.2 8.4-7 10-3.8-1.6-7-5-7-10V6l7-3z" />
      <path d="M9 12l2 2 4-4" />
    </svg>
  );
}

export function QuantNameDecoderLab() {
  const variants = useMemo(() => {
    const byId = new Map(GUIDE_QUANT_VARIANTS.map((v) => [v.id, v]));
    return BADGES.map(([id, pill]) => {
      const v = byId.get(id);
      return v ? { ...v, pill } : null;
    }).filter((v): v is GuideQuantVariant & { pill: string } => Boolean(v));
  }, []);

  const [selectedId, setSelectedId] = useState<string>('q4_k_m');
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const selected = useMemo(
    () => variants.find((v) => v.id === selectedId) ?? variants[0],
    [variants, selectedId],
  );

  const familyColor = FAMILY_ACCENT[selected.family];
  const size70B = estimateWeightGB(70.6, selected.bpw);
  const barPct = Number(Math.min(100, Math.max(15, (size70B / FP16_70B_GB) * 100)).toFixed(1));
  const savedPct = Math.round(((FP16_70B_GB - size70B) / FP16_70B_GB) * 100);

  return (
    <div className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Compact Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Quant Name Badge Exploder
          </span>
        </div>
        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Container: <strong className="text-[var(--color-accent-text)]">{selected.container}</strong>
        </span>
      </div>

      {/* Try It + Single Badge Row */}
      <div className="px-4 pb-4 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Click any mysterious filename tag below to explode what every letter means and see how big a 70B model becomes.
        </p>

        <div
          role="group"
          aria-label="Choose a quantization tag to decode"
          className="mb-4 flex flex-wrap gap-1.5"
        >
          {variants.map((v) => {
            const active = v.id === selected.id;
            const dot = FAMILY_ACCENT[v.family];
            return (
              <button
                key={v.id}
                type="button"
                aria-pressed={active}
                onClick={() => setSelectedId(v.id)}
                className={`inline-flex min-h-[34px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: active ? '#ffffff' : dot }}
                  aria-hidden="true"
                />
                {v.pill}
              </button>
            );
          })}
        </div>

        {/* Visual Stage: Fixed Min-Height Exploded Puzzle Tiles + 70B Size Bar */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          {/* Top Identity Strip */}
          <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
            <span
              className="rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider"
              style={{
                color: familyColor,
                backgroundColor: `color-mix(in srgb, ${familyColor} 16%, var(--color-bg))`,
              }}
            >
              {selected.familyLabel}
            </span>
            <div className="flex items-center gap-3 font-mono text-xs">
              <span className="text-[var(--color-text-muted)]">
                Avg: <strong className="text-[var(--color-text)]">{selected.bpw} bpw</strong>
              </span>
              <span className="text-[var(--color-text-muted)]">
                Quality: <strong style={{ color: familyColor }}>{selected.qualityRetentionPct}%</strong>
              </span>
            </div>
          </div>

          {/* Exploded Puzzle Tiles (fixed min-height prevents CLS) */}
          <div className="flex min-h-[144px] flex-col items-stretch justify-center gap-2.5 sm:flex-row sm:items-center">
            {selected.suffixBreakdown.map((seg, idx) => {
              const color = TILE_ACCENTS[idx % TILE_ACCENTS.length];
              return (
                <div key={`${selected.id}-${seg.part}-${idx}`} className="flex flex-1 items-center gap-2.5">
                  <div
                    className="flex min-h-[118px] w-full flex-col justify-between rounded-[var(--radius-lg)] border-2 p-3.5"
                    style={{
                      borderColor: `color-mix(in srgb, ${color} 55%, var(--color-border))`,
                      backgroundColor: `color-mix(in srgb, ${color} 9%, var(--color-bg-subtle))`,
                    }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="font-mono text-xl font-extrabold tracking-tight"
                        style={{ color }}
                      >
                        {seg.part}
                      </span>
                      <span
                        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-[var(--radius-sm)]"
                        style={{ backgroundColor: `color-mix(in srgb, ${color} 16%, var(--color-bg))` }}
                      >
                        <TileIcon index={idx} color={color} />
                      </span>
                    </div>
                    <p className="m-0 mt-2 text-xs leading-snug text-[var(--color-text-muted)]">
                      {seg.meaning}
                    </p>
                  </div>

                  {idx < selected.suffixBreakdown.length - 1 && (
                    <span
                      aria-hidden="true"
                      className="hidden h-6 w-6 shrink-0 items-center justify-center rounded-full border border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-xs font-bold text-[var(--color-text-subtle)] sm:flex"
                    >
                      +
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          {/* 70B Model Size Horizontal Bar vs 141 GB FP16 Baseline */}
          <div className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <div className="mb-1.5 flex flex-wrap items-baseline justify-between gap-2">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                70B Model Weight Size
              </span>
              <span className="font-mono text-sm font-extrabold text-[var(--color-text)]">
                {size70B.toFixed(1)} GB{' '}
                <span className="text-xs font-medium text-[var(--color-text-subtle)]">
                  / {FP16_70B_GB.toFixed(1)} GB FP16
                </span>
              </span>
            </div>

            <div className="relative h-6 w-full overflow-hidden rounded-[var(--radius-sm)] border border-dashed border-[var(--color-border)] bg-[var(--color-bg)]">
              <div
                className="flex h-full items-center rounded-[var(--radius-sm)] px-2 font-mono text-[11px] font-bold text-white"
                style={{
                  width: `${barPct}%`,
                  backgroundColor: familyColor,
                  transition: reducedMotion ? 'none' : 'width 300ms cubic-bezier(0.22, 1, 0.36, 1)',
                }}
              >
                -{savedPct}%
              </div>
            </div>

            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--color-text-subtle)]">
              <span>{fitNote70B(size70B)}</span>
              <span className="font-mono text-[var(--color-text-muted)]">
                Engines: {selected.engines.slice(0, 3).join(', ')}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Fixed-Height Single-Line Best-For Footer (CLS = 0) */}
      <div className="flex min-h-[52px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3">
        <p aria-live="polite" className="m-0 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Best for:</strong> {selected.bestFor}
        </p>
      </div>
    </div>
  );
}
