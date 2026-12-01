import { useMemo, useState } from 'react';
import { softmax } from '@lib/utils/attention';

const BASE_UNIT_DOTS = [0.6, 1.35, 0.25, -0.4] as const;
const LABELS = ['The', 'tired', 'cat', 'slept'] as const;

export function SqrtDkScalingLab() {
  const [dk, setDk] = useState<4 | 16 | 64 | 256>(64);
  const scale = Number(Math.sqrt(dk).toFixed(1));

  const { unscaledW, scaledW } = useMemo(() => {
    // Dot product variance grows linearly with d_k, so typical magnitude scales with sqrt(d_k)
    const raw = BASE_UNIT_DOTS.map((u) => Number((u * Math.sqrt(dk)).toFixed(2)));
    const scaled = raw.map((r) => Number((r / Math.sqrt(dk)).toFixed(2)));
    return {
      unscaledW: softmax(raw),
      scaledW: softmax(scaled),
    };
  }, [dk]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why We Divide by √d_k Before Softmax
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose head dimension d_k">
          {([4, 16, 64, 256] as const).map((d) => (
            <button
              key={d}
              type="button"
              aria-pressed={dk === d}
              onClick={() => setDk(d)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-mono font-medium transition-colors ${
                dk === d ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              d_k = {d}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {/* Unscaled */}
          <div className="rounded-[var(--radius-lg)] border border-[#c45c5c]/40 bg-[var(--color-bg)] p-4">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[#c45c5c]">
              Unscaled Softmax(Q · K) at d_k = {dk}
            </span>
            <div className="mt-3 flex flex-col gap-2">
              {LABELS.map((w, i) => {
                const pct = Number((unscaledW[i] * 100).toFixed(1));
                return (
                  <div key={w}>
                    <div className="mb-0.5 flex justify-between font-mono text-xs">
                      <span className="text-[var(--color-text)]">{w}</span>
                      <span className="font-bold text-[#c45c5c]">{pct}%</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                      <div className="h-full rounded-full bg-[#c45c5c] transition-all duration-300" style={{ width: `${Math.max(1.5, pct)}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Scaled */}
          <div className="rounded-[var(--radius-lg)] border border-[#4aaa80]/40 bg-[var(--color-bg)] p-4">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              Scaled Softmax(Q · K / √{dk} = ÷ {scale})
            </span>
            <div className="mt-3 flex flex-col gap-2">
              {LABELS.map((w, i) => {
                const pct = Number((scaledW[i] * 100).toFixed(1));
                return (
                  <div key={w}>
                    <div className="mb-0.5 flex justify-between font-mono text-xs">
                      <span className="text-[var(--color-text)]">{w}</span>
                      <span className="font-bold text-[var(--color-domain-4)]">{pct}%</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                      <div className="h-full rounded-full bg-[#4aaa80] transition-all duration-300" style={{ width: `${Math.max(1.5, pct)}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {dk >= 64
            ? `Look at the left panel at d_k = ${dk}: summing ${dk} products makes raw dot products huge, collapsing Softmax into a rigid 99.9% / 0% spike where gradients vanish to zero! Dividing by √${dk} = ${scale} restores variance back to 1.0 so Softmax stays smooth and trainable.`
            : `At tiny d_k = ${dk}, unscaled and scaled look close, yet real Transformers use d_k = 64 or 128! Click d_k = 64 or 256 to watch unscaled Softmax collapse instantly!`}
        </p>
      </div>
    </div>
  );
}
