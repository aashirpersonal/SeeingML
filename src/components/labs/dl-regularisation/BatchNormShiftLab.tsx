import { useState } from 'react';

const W = 680;
const H = 200;
const PAD = { top: 24, right: 24, bottom: 36, left: 50 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const RAW_BARS = [
  { z: -4, h: 4 }, { z: -3, h: 6 }, { z: -2, h: 8 }, { z: -1, h: 10 },
  { z: 0, h: 12 }, { z: 1, h: 18 }, { z: 2, h: 32 }, { z: 3, h: 52 },
  { z: 4, h: 76 }, { z: 5, h: 90 }, { z: 6, h: 64 }, { z: 7, h: 30 },
];

const BN_BARS = [
  { z: -4, h: 2 }, { z: -3, h: 8 }, { z: -2, h: 24 }, { z: -1, h: 64 },
  { z: 0, h: 94 }, { z: 1, h: 64 }, { z: 2, h: 24 }, { z: 3, h: 8 },
  { z: 4, h: 2 }, { z: 5, h: 0 }, { z: 6, h: 0 }, { z: 7, h: 0 },
];

export function BatchNormShiftLab() {
  const [normOn, setNormOn] = useState(false);
  const [variant, setVariant] = useState<'bn' | 'ln'>('bn');

  const bars = normOn ? BN_BARS : RAW_BARS;
  const sx = (z: number) => Number((PAD.left + ((z + 4.5) / 12.5) * PW).toFixed(1));
  const sy = (h: number) => Number((PAD.top + (1 - h / 100) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Re-Centering Drifting Activations With BatchNorm &amp; LayerNorm
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle normalization layer">
          <button
            type="button"
            aria-pressed={!normOn}
            onClick={() => setNormOn(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !normOn ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Raw Drifting Layer
          </button>
          <button
            type="button"
            aria-pressed={normOn}
            onClick={() => setNormOn(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              normOn ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Normalization ON (μ=0, σ=1)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Histogram of hidden layer activations before and after normalization">
          {/* Sweet active zone around z = -2..+2 */}
          <rect x={sx(-2)} y={PAD.top} width={Number((sx(2) - sx(-2)).toFixed(1))} height={PH} fill="#4aaa80" fillOpacity={0.11} />
          <text x={sx(0)} y={PAD.top + 13} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#4aaa80">
            Sweet Spot Zone (Healthy Gradients)
          </text>

          {/* Saturation danger zone */}
          <rect x={sx(3.2)} y={PAD.top} width={Number((PAD.left + PW - sx(3.2)).toFixed(1))} height={PH} fill="#c45c5c" fillOpacity={0.09} />
          <text x={sx(5.4)} y={PAD.top + 13} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#c45c5c">
            Saturated / Exploding Zone
          </text>

          <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

          {bars.map((b) => {
            const bh = Number(((b.h / 100) * PH).toFixed(1));
            return (
              <g key={b.z}>
                {b.h > 0 && (
                  <rect
                    x={Number((sx(b.z) - 16).toFixed(1))}
                    y={sy(b.h)}
                    width={32}
                    height={bh}
                    rx={3}
                    fill={normOn ? '#4aaa80' : '#c45c5c'}
                    fillOpacity={0.82}
                  />
                )}
                <text x={sx(b.z)} y={H - 12} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {b.z > 0 ? `+${b.z}` : b.z}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-[var(--color-text)]">Compare norm direction:</span>
          <button
            type="button"
            aria-pressed={variant === 'bn'}
            onClick={() => setVariant('bn')}
            className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 font-medium ${
              variant === 'bn'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] text-[var(--color-text-muted)]'
            }`}
          >
            BatchNorm (CNNs / Vision)
          </button>
          <button
            type="button"
            aria-pressed={variant === 'ln'}
            onClick={() => setVariant('ln')}
            className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 font-medium ${
              variant === 'ln'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] text-[var(--color-text-muted)]'
            }`}
          >
            LayerNorm / RMSNorm (Transformers &amp; LLMs)
          </button>
        </div>

        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {!normOn
            ? 'Without normalization, tiny weight shifts in Layer 1 snowball into massive skewed activations in Layer 5 (mean +4.4!), pushing signals into unstable or flat zones and forcing tiny learning rates.'
            : variant === 'bn'
              ? 'BatchNorm re-centers each feature channel across the mini-batch to mean = 0, std = 1 (then applies learnable scale γ and shift β), letting CNNs train 5x faster with higher learning rates! At test time it uses saved running averages.'
              : 'LayerNorm (and faster RMSNorm used in Llama & Gemma) normalizes across features INSIDE each single token independently! Because it never depends on batch size, it works identically for batch size 1 and variable-length LLM sentences.'}
        </p>
      </div>
    </div>
  );
}
