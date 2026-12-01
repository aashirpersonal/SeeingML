import { useState } from 'react';

const D = 4096;
const FULL_PARAMS = D * D; // 16,777,216 weights in ONE 4096x4096 layer!

export function LoraMatrixLab() {
  const [rank, setRank] = useState<4 | 8 | 16 | 64>(16);

  const loraParams = 2 * D * rank;
  const pct = Number(((loraParams / FULL_PARAMS) * 100).toFixed(2));
  const reduction = Math.round(FULL_PARAMS / loraParams);

  // Visual thickness of skinny strips (proportional cleanly without overflowing)
  const stripThick = rank === 4 ? 10 : rank === 8 ? 16 : rank === 16 ? 24 : 44;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Low-Rank Adaptation (LoRA) Matrix Compression
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose LoRA rank r">
          {([4, 8, 16, 64] as const).map((r) => (
            <button
              key={r}
              type="button"
              aria-pressed={rank === r}
              onClick={() => setRank(r)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-mono font-medium transition-colors ${
                rank === r ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              Rank r = {r}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox="0 0 680 185" className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`LoRA matrix decomposition at rank ${rank}`}>
          {/* Frozen Giant W matrix */}
          <rect x={48} y={32} width={120} height={120} rx={8} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.8" />
          <text x={108} y={84} textAnchor="middle" fontSize="13" fontWeight="800" fill="var(--color-text-muted)">Frozen W₀</text>
          <text x={108} y={104} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">4096 × 4096</text>
          <text x={108} y={120} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">16.78M locked</text>

          <text x={208} y={98} textAnchor="middle" fontSize="22" fontWeight="700" fill="var(--color-text-muted)">+</text>

          {/* Trainable skinny B (4096 x r) */}
          <rect
            x={Number((290 - stripThick / 2).toFixed(1))}
            y={32}
            width={stripThick}
            height={120}
            rx={5}
            fill="var(--color-accent)"
            fillOpacity={0.28}
            stroke="var(--color-accent)"
            strokeWidth="2"
          />
          <text x={290} y={170} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
            B (4096 × {rank})
          </text>

          <text x={358} y={98} textAnchor="middle" fontSize="18" fontWeight="700" fill="var(--color-text-muted)">×</text>

          {/* Trainable skinny A (r x 4096) */}
          <rect
            x={404}
            y={Number((92 - stripThick / 2).toFixed(1))}
            width={120}
            height={stripThick}
            rx={5}
            fill="#4aaa80"
            fillOpacity={0.28}
            stroke="#4aaa80"
            strokeWidth="2"
          />
          <text x={464} y={170} textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
            A ({rank} × 4096)
          </text>

          {/* Summary callout box on right */}
          <rect x={548} y={42} width={114} height={96} rx={8} fill="var(--color-bg-subtle)" stroke="var(--color-domain-4)" strokeWidth="1.5" />
          <text x={605} y={70} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">Trainable Share</text>
          <text x={605} y={98} textAnchor="middle" fontSize="18" fontWeight="800" fontFamily="var(--font-mono)" fill="#4aaa80">{pct}%</text>
          <text x={605} y={120} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">{reduction}× smaller!</text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-3 gap-2.5 text-center font-mono text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2">
            <span className="block text-[10px] text-[var(--color-text-subtle)]">Full Layer Weights</span>
            <strong className="text-[var(--color-text)]">{FULL_PARAMS.toLocaleString()}</strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2">
            <span className="block text-[10px] text-[var(--color-text-subtle)]">LoRA Adapter (r={rank})</span>
            <strong className="text-[var(--color-domain-4)]">{loraParams.toLocaleString()}</strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2">
            <span className="block text-[10px] text-[var(--color-text-subtle)]">Inference Overhead</span>
            <strong className="text-[var(--color-accent-text)]">0 ms (Merged!)</strong>
          </div>
        </div>

        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          Instead of updating all <strong>16.78 million</strong> weights in a giant frozen layer, LoRA (Hu et al., 2021) freezes W₀ and learns just two skinny strips B and A (<strong>{loraParams.toLocaleString()} weights = {pct}%</strong>!). Even better: after training finishes, you simply add W_final = W₀ + B·A once, giving <strong>zero extra latency</strong> in production!
        </p>
      </div>
    </div>
  );
}
