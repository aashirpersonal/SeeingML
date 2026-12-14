import { useEffect, useState } from 'react';
import { GUIDE_REFERENCE_MODELS } from '@lib/data/localLlmGuideData';

type ArchId = 'mha' | 'gqa' | 'swa' | 'mla' | 'ssm';

interface ArchSpec {
  readonly id: ArchId;
  readonly pill: string;
  readonly title: string;
  readonly model: string;
  readonly accent: string;
  readonly kvFp16GB: number;
  readonly fixedStateGB: number;
  readonly summary: string;
}

const getKv128k = (id: string, fallback: number): number => {
  const mb = GUIDE_REFERENCE_MODELS.find((m) => m.id === id)?.kvMbPer1kTokensFp16;
  return mb ? (mb * 128) / 1024 : fallback;
};

const ARCHS: readonly ArchSpec[] = [
  {
    id: 'mha',
    pill: 'MHA',
    title: 'MHA · 8:8 FULL PIPES',
    model: 'Llama 2 13B',
    accent: 'var(--color-domain-6)',
    kvFp16GB: 100.0,
    fixedStateGB: 0,
    summary: 'Every Query head stores its own private Key and Value cache, blowing past 24 GB even on a 13B model.',
  },
  {
    id: 'gqa',
    pill: 'GQA',
    title: 'GQA · 8:1 SHARED FUNNEL',
    model: 'Qwen 3 32B',
    accent: 'var(--color-domain-5)',
    kvFp16GB: getKv128k('qwen-3-32b', 32.0),
    fixedStateGB: 0,
    summary: '8 Query heads share 1 Key/Value head (8x savings vs. MHA). Flipping to Q4 KV drops 32.0 GB down to 9.0 GB!',
  },
  {
    id: 'swa',
    pill: 'Sliding Window',
    title: 'SLIDING WINDOW · 5:1 ROLLING CAP',
    model: 'Gemma 3 27B',
    accent: 'var(--color-domain-3)',
    kvFp16GB: 10.41,
    fixedStateGB: 0,
    summary: '5 out of 6 layers forget notes past a 1,024-token rolling frame while 1 global layer tracks the full document.',
  },
  {
    id: 'mla',
    pill: 'DeepSeek MLA',
    title: 'DEEPSEEK MLA · LATENT CAPSULE',
    model: 'DeepSeek R1 671B',
    accent: 'var(--color-domain-1)',
    kvFp16GB: getKv128k('deepseek-r1-671b', 8.625),
    fixedStateGB: 0,
    summary: 'Compresses all Keys and Values into one 512-dim latent capsule before saving, cutting 671B KV memory by >93%.',
  },
  {
    id: 'ssm',
    pill: 'Hybrid SSM',
    title: 'HYBRID SSM · CONSTANT STATE BOX',
    model: 'Qwen 4 35B-A3B',
    accent: 'var(--color-domain-4)',
    kvFp16GB: getKv128k('qwen-4-35b-a3b', 2.5) + 0.15,
    fixedStateGB: 0.15,
    summary: '75% of layers fold history into a constant O(1) memory box that never grows, hitting 0.85 GB at 128K with Q4 KV!',
  },
];

const Q4_FACTOR = 0.5625 / 2;

function formatGB(gb: number): string {
  return gb >= 10 ? `${gb.toFixed(1)} GB` : `${gb.toFixed(2)} GB`;
}

function towerHeight(gb: number): number {
  if (gb <= 24) return Math.max(8, (gb / 24) * 90);
  return 90 + Math.min(76, Math.sqrt((gb - 24) / 76) * 76);
}

export function AttentionCompressionLab() {
  const [archId, setArchId] = useState<ArchId>('mha');
  const [useQ4, setUseQ4] = useState<boolean>(false);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const arch = ARCHS.find((a) => a.id === archId) ?? ARCHS[0];
  const kvGB = useQ4
    ? arch.fixedStateGB + (arch.kvFp16GB - arch.fixedStateGB) * Q4_FACTOR
    : arch.kvFp16GB;
  const fits24 = kvGB <= 24;
  const ratio = 100 / Math.max(0.01, kvGB);
  const ratioText =
    ratio <= 1.05 ? '1.0x baseline' : `${ratio >= 10 ? Math.round(ratio) : ratio.toFixed(1)}x smaller`;

  const barH = towerHeight(kvGB);
  const barBottom = 194;
  const gpuLineY = barBottom - 90;
  const barFill = fits24 ? arch.accent : 'var(--color-domain-6)';
  const anim = reducedMotion ? undefined : { transition: 'all 0.26s ease' };

  return (
    <section
      aria-label="128K Attention Architecture KV Compression Lab"
      className="not-prose my-6 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: arch.accent }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Shrinking the 128K KV Tower
          </span>
        </div>
        <span className="font-mono text-xs tabular-nums text-[var(--color-text-muted)]">
          128K KV:{' '}
          <strong style={{ color: fits24 ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}>
            {formatGB(kvGB)}
          </strong>{' '}
          ({ratioText})
        </span>
      </div>

      {/* Try It + 2 Controls */}
      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Switch attention architectures
          (and flip FP16 to Q4 KV) to watch a 128K-token KV cache tower shrink from 100 GB down to under 1 GB.
        </p>

        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Choose attention architecture">
            {ARCHS.map((item) => {
              const active = item.id === archId;
              return (
                <button
                  key={item.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setArchId(item.id)}
                  className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors"
                  style={{
                    borderColor: active ? item.accent : 'var(--color-border)',
                    backgroundColor: active
                      ? `color-mix(in srgb, ${item.accent} 20%, var(--color-bg-elevated))`
                      : 'var(--color-bg)',
                    color: active ? 'var(--color-text)' : 'var(--color-text-muted)',
                  }}
                >
                  {item.pill}
                </button>
              );
            })}
          </div>

          <div role="group" aria-label="KV cache precision" className="inline-flex shrink-0 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5">
            <button
              type="button"
              aria-pressed={!useQ4}
              onClick={() => setUseQ4(false)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-mono text-xs font-semibold transition-colors ${
                !useQ4 ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              FP16 KV
            </button>
            <button
              type="button"
              aria-pressed={useQ4}
              onClick={() => setUseQ4(true)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-mono text-xs font-semibold transition-colors ${
                useQ4 ? 'bg-[var(--color-domain-4)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Q4 KV (~3.6x)
            </button>
          </div>
        </div>

        {/* Illustrated SVG (720 x 225) */}
        <svg
          viewBox="0 0 720 225"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`${arch.pill} (${arch.model}) uses ${formatGB(kvGB)} of ${useQ4 ? 'Q4' : 'FP16'} KV cache at 128K context`}
        >
          {/* Left Panel: Active Trick Blueprint */}
          <rect x="14" y="14" width="410" height="197" rx="10" fill="var(--color-bg-subtle)" stroke="var(--color-border-subtle)" />
          <text x="28" y="34" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill={arch.accent}>
            {arch.title}
          </text>

          {archId === 'mha' && (
            <g>
              {[0, 1, 2, 3, 4, 5].map((i) => {
                const y = 50 + i * 24;
                return (
                  <g key={`mha-${i}`}>
                    <rect x="28" y={y} width="46" height="16" rx="4" fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
                    <text x="51" y={y + 11.5} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text)">Q{i + 1}</text>
                    <line x1="74" y1={y + 8} x2="218" y2={y + 8} stroke="var(--color-domain-6)" strokeWidth="2.2" opacity="0.8" />
                    <rect x="218" y={y} width="186" height="16" rx="4" fill="color-mix(in srgb, var(--color-domain-6) 24%, var(--color-bg-elevated))" stroke="var(--color-domain-6)" />
                    <text x="311" y={y + 11.5} textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">Private K{i + 1} + V{i + 1}</text>
                  </g>
                );
              })}
            </g>
          )}

          {archId === 'gqa' && (
            <g>
              {[0, 1, 2, 3, 4, 5].map((i) => {
                const y = 50 + i * 24;
                return (
                  <g key={`gqa-${i}`}>
                    <rect x="28" y={y} width="46" height="16" rx="4" fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
                    <text x="51" y={y + 11.5} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text)">Q{i + 1}</text>
                    <path d={`M 74 ${y + 8} C 142 ${y + 8}, 162 120, 232 120`} fill="none" stroke="var(--color-domain-5)" strokeWidth="2" opacity="0.8" />
                  </g>
                );
              })}
              <rect x="232" y="84" width="172" height="72" rx="10" fill="color-mix(in srgb, var(--color-domain-5) 22%, var(--color-bg-elevated))" stroke="var(--color-domain-5)" strokeWidth="2" />
              <text x="318" y="116" textAnchor="middle" fontSize="13" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">1 SHARED KV</text>
              <text x="318" y="136" textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-domain-5)">8x less VRAM</text>
            </g>
          )}

          {archId === 'swa' && (
            <g>
              {[0, 1, 2, 3, 4, 5, 6].map((i) => {
                const x = 30 + i * 54;
                const kept = i >= 3;
                return (
                  <g key={`swa-${i}`} opacity={kept ? 1 : 0.34}>
                    <rect x={x} y="60" width="46" height="44" rx="7" fill={kept ? 'color-mix(in srgb, var(--color-domain-3) 26%, var(--color-bg-elevated))' : 'var(--color-bg-elevated)'} stroke={kept ? 'var(--color-domain-3)' : 'var(--color-border)'} strokeWidth={kept ? '1.8' : '1'} />
                    <text x={x + 23} y="80" textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">T{i + 1}</text>
                    <text x={x + 23} y="95" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill={kept ? 'var(--color-domain-3)' : 'var(--color-domain-6)'}>{kept ? 'KEPT' : 'DROP'}</text>
                  </g>
                );
              })}
              <rect x="186" y="52" width="220" height="60" rx="10" fill="none" stroke="var(--color-domain-3)" strokeWidth="2.2" strokeDasharray="6 3" />
              <text x="296" y="129" textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-3)">ROLLING 1K WINDOW SLIDES RIGHT →</text>
              <rect x="30" y="148" width="374" height="36" rx="7" fill="color-mix(in srgb, var(--color-domain-8) 18%, var(--color-bg-elevated))" stroke="var(--color-domain-8)" strokeWidth="1.4" />
              <text x="217" y="170" textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">1 GLOBAL LAYER · FULL 128K RECALL</text>
            </g>
          )}

          {archId === 'mla' && (
            <g>
              <rect x="28" y="54" width="60" height="134" rx="7" fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
              <text x="58" y="118" textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">RAW</text>
              <text x="58" y="133" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">K + V</text>
              <polygon points="90,58 164,92 164,150 90,184" fill="color-mix(in srgb, var(--color-domain-1) 18%, var(--color-bg-elevated))" stroke="var(--color-domain-1)" strokeWidth="1.5" />
              <rect x="166" y="84" width="96" height="74" rx="16" fill="color-mix(in srgb, var(--color-domain-1) 30%, var(--color-bg-elevated))" stroke="var(--color-domain-1)" strokeWidth="2.2" />
              <text x="214" y="117" textAnchor="middle" fontSize="12" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">512-DIM</text>
              <text x="214" y="135" textAnchor="middle" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">CACHED</text>
              <polygon points="264,92 332,58 332,184 264,150" fill="color-mix(in srgb, var(--color-domain-8) 14%, var(--color-bg-elevated))" stroke="var(--color-domain-8)" strokeWidth="1.5" strokeDasharray="4 3" />
              <rect x="334" y="54" width="72" height="134" rx="7" fill="var(--color-bg-elevated)" stroke="var(--color-domain-8)" />
              <text x="370" y="117" textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">128</text>
              <text x="370" y="133" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">HEADS</text>
            </g>
          )}

          {archId === 'ssm' && (
            <g>
              {[0, 1, 2].map((r) => {
                const y = 52 + r * 32;
                return (
                  <g key={`ssm-${r}`}>
                    <rect x="28" y={y} width="134" height="24" rx="6" fill="color-mix(in srgb, var(--color-domain-4) 20%, var(--color-bg-elevated))" stroke="var(--color-domain-4)" />
                    <text x="95" y={y + 15.5} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">SSM Layer {r + 1}</text>
                    <line x1="162" y1={y + 12} x2="218" y2="96" stroke="var(--color-domain-4)" strokeWidth="1.8" opacity="0.8" />
                  </g>
                );
              })}
              <rect x="218" y="52" width="186" height="88" rx="10" fill="color-mix(in srgb, var(--color-domain-4) 24%, var(--color-bg-elevated))" stroke="var(--color-domain-4)" strokeWidth="2.2" />
              <text x="311" y="92" textAnchor="middle" fontSize="13" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text)">FIXED STATE BOX</text>
              <text x="311" y="112" textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">O(1) · NEVER GROWS</text>
              <rect x="28" y="158" width="134" height="26" rx="6" fill="color-mix(in srgb, var(--color-domain-5) 20%, var(--color-bg-elevated))" stroke="var(--color-domain-5)" />
              <text x="95" y="175" textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">GQA Layer 4</text>
              <line x1="162" y1="171" x2="218" y2="171" stroke="var(--color-domain-5)" strokeWidth="1.8" />
              <rect x="218" y="158" width="116" height="26" rx="6" fill="color-mix(in srgb, var(--color-domain-5) 18%, var(--color-bg-elevated))" stroke="var(--color-domain-5)" />
              <text x="276" y="175" textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">TINY KV NOTES</text>
            </g>
          )}

          {/* Right Panel: Vertical Shrinking Memory Tower + Big GB Readout */}
          <rect x="456" y="24" width="76" height="172" rx="8" fill="var(--color-bg-subtle)" stroke="var(--color-border)" strokeWidth="1.2" />
          <rect x="460" y={barBottom - barH} width="68" height={barH} rx="5" fill={barFill} style={anim} />
          <line x1="446" y1={gpuLineY} x2="544" y2={gpuLineY} stroke="var(--color-domain-6)" strokeWidth="2" strokeDasharray="5 3" />
          <rect x="462" y={gpuLineY - 9} width="64" height="17" rx="8.5" fill="var(--color-bg)" stroke="var(--color-domain-6)" strokeWidth="1.2" />
          <text x="494" y={gpuLineY + 3} textAnchor="middle" fontSize="9" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">24 GB GPU</text>

          {/* Big Readout Column */}
          <text x="556" y="46" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">128K KV TOWER</text>
          <text x="556" y="84" fontSize="27" fontWeight="800" fontFamily="var(--font-mono)" fill={fits24 ? 'var(--color-text)' : 'var(--color-domain-6)'}>
            {formatGB(kvGB)}
          </text>
          <text x="556" y="106" fontSize="11.5" fontWeight="600" fill="var(--color-text-muted)">{arch.model}</text>
          <rect
            x="556" y="122" width="134" height="24" rx="12"
            fill={fits24 ? 'color-mix(in srgb, var(--color-domain-4) 20%, var(--color-bg))' : 'color-mix(in srgb, var(--color-domain-6) 20%, var(--color-bg))'}
            stroke={fits24 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
          />
          <text x="623" y="138" textAnchor="middle" fontSize="10" fontWeight="800" fontFamily="var(--font-mono)" fill={fits24 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}>
            {fits24 ? 'FITS 24 GB GPU' : 'OVER 24 GB GPU'}
          </text>
          <text x="556" y="170" fontSize="12" fontWeight="700" fontFamily="var(--font-mono)" fill={arch.accent}>{ratioText}</text>
          <text x="556" y="188" fontSize="10" fill="var(--color-text-subtle)">{useQ4 ? 'Q4 KV quantized' : 'FP16 uncompressed'}</text>
        </svg>
      </div>

      {/* Fixed-Height Bottom 1-Line Takeaway (Zero CLS) */}
      <div className="flex min-h-[50px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">{arch.summary}</p>
      </div>
    </section>
  );
}
