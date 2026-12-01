import { useId, useState } from 'react';

export function ChainRuleMultiplierLab() {
  const [scaleInt, setScaleInt] = useState(22); // 3..25 -> /10 => 0.3..2.5 per layer
  const [clip, setClip] = useState(false);
  const sliderId = useId();

  const scale = scaleInt / 10;
  const rawSteps = [1, 2, 3, 4].map((d) => Number(Math.pow(scale, d).toFixed(3)));
  const finalRaw = rawSteps[3];
  const finalDisplay = clip ? Number(Math.min(5.0, finalRaw).toFixed(3)) : finalRaw;

  const status =
    finalRaw < 0.1
      ? { label: 'Vanishing Gradient (< 0.1)', color: '#d4904a' }
      : finalRaw > 5.0
        ? clip
          ? { label: 'Exploding Caught & Clipped to 5.0!', color: '#4aaa80' }
          : { label: 'Exploding Gradient (> 5.0 -> NaN risk!)', color: '#c45c5c' }
        : { label: 'Healthy Gradient Flow (~1.0)', color: '#4aaa80' };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: status.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: The Chain Rule Multiplier (Vanishing vs. Exploding Gradients)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold" style={{ color: status.color }}>
          {status.label}
        </span>
      </div>

      <div className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose weight scale preset">
            <button type="button" onClick={() => setScaleInt(3)} className="min-h-[30px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]">
              Tiny Weights (0.3×)
            </button>
            <button type="button" onClick={() => setScaleInt(10)} className="min-h-[30px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]">
              He / Xavier Init (1.0×)
            </button>
            <button type="button" onClick={() => setScaleInt(22)} className="min-h-[30px] cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]">
              Huge Weights (2.2×)
            </button>
          </div>

          <button
            type="button"
            aria-pressed={clip}
            onClick={() => setClip((c) => !c)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
              clip
                ? 'border-[#4aaa80] bg-[#4aaa80] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            {clip ? 'Gradient Clipping: ON (max 5.0)' : 'Gradient Clipping: OFF'}
          </button>
        </div>

        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4 font-mono text-xs">
          {rawSteps.map((v, idx) => {
            const shown = clip ? Number(Math.min(5.0, v).toFixed(3)) : v;
            const barPct = Number(Math.min(100, Math.max(3, (shown / 25) * 100)).toFixed(1));
            return (
              <div key={idx} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                <span className="text-[10px] text-[var(--color-text-subtle)]">After {idx + 1} Layer{idx > 0 ? 's' : ''}</span>
                <p className="mt-1 text-base font-bold text-[var(--color-text)]">{shown}×</p>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div className="h-full rounded-full transition-all duration-200" style={{ width: `${barPct}%`, background: status.color }} />
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-4">
          <div className="mb-1 flex justify-between text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
              Per-Layer Slope Multiplier ({scale.toFixed(1)}× per layer → {finalDisplay}× after 4 layers)
            </label>
          </div>
          <input id={sliderId} type="range" min={3} max={25} step={1} value={scaleInt} onChange={(e) => setScaleInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Because Backpropagation multiplies local derivatives across every layer, values below 1 shrink exponentially to 0 (Vanishing), while values above 1 snowball exponentially (Exploding). Proper initialization (He/Xavier), Residual Skip Connections, and Gradient Clipping (`clip_grad_norm_`) keep deep networks stable!
        </p>
      </div>
    </div>
  );
}
