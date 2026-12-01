import { useState } from 'react';

const MODES = {
  sigmoid: {
    name: 'Sigmoid (Max Slope = 0.25)',
    factor: 0.25,
    color: '#c45c5c',
    note: 'Every backward step through Sigmoid multiplies the learning signal by at most 0.25! After just 6 layers, Layer 1 receives 0.25⁶ = 0.00024 (0.02%) of the gradient: early weights freeze completely (Vanishing Gradient).',
  },
  tanh: {
    name: 'Tanh (Typical Saturated Slope = 0.42)',
    factor: 0.42,
    color: '#d4904a',
    note: 'Tanh peaks at slope 1.0 near zero, yet typical activations sit partially in the curved tails (~0.42). Across 6 layers the signal still shrinks to 0.5%, slowing deep training.',
  },
  relu: {
    name: 'ReLU / GELU (Active Slope = 1.00)',
    factor: 1.0,
    color: '#4aaa80',
    note: 'For active neurons (z > 0), ReLU passes gradients backward with slope 1.00! Multiplying by 1.0 across 6 (or 50!) layers keeps the learning signal crisp all the way back to Layer 1.',
  },
} as const;

type ModeKey = keyof typeof MODES;

export function VanishingGradientLab() {
  const [mode, setMode] = useState<ModeKey>('sigmoid');
  const active = MODES[mode];

  // Backward flow from Layer 6 -> Layer 1
  const layers = [6, 5, 4, 3, 2, 1].map((layerNum, idx) => {
    const strength = Number(Math.pow(active.factor, idx + 1).toFixed(5));
    const pct = Number(Math.min(100, strength * 100).toFixed(2));
    return { layerNum, strength, pct };
  });

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Watching the Vanishing Gradient Across 6 Layers
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose layer activation">
          {(['sigmoid', 'tanh', 'relu'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={mode === k}
              onClick={() => setMode(k)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                mode === k
                  ? k === 'relu'
                    ? 'bg-[#4aaa80] text-white'
                    : k === 'tanh'
                      ? 'bg-[#d4904a] text-[#1c1714]'
                      : 'bg-[#c45c5c] text-white'
                  : 'text-[var(--color-text-muted)]'
              }`}
            >
              {k === 'sigmoid' ? 'Sigmoid' : k === 'tanh' ? 'Tanh' : 'ReLU'}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5">
        <p className="mb-3 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
          Backward Learning Signal Travelling Output → Layer 6 → Layer 1 ({active.name})
        </p>

        <div className="flex flex-col gap-2.5">
          {layers.map((l) => (
            <div key={l.layerNum} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--color-text)]">
                  Layer {l.layerNum} {l.layerNum === 6 ? '(Closest to Output)' : l.layerNum === 1 ? '(Earliest Input Layer)' : ''}
                </span>
                <span className="font-mono font-bold" style={{ color: active.color }}>
                  {l.pct >= 1 ? `${l.pct}%` : `${l.pct}% (${l.strength})`}
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${Math.max(1.5, l.pct)}%`, background: active.color }}
                />
              </div>
            </div>
          ))}
        </div>

        <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
