import { useId, useState } from 'react';
import { ACTIVATIONS } from '@lib/utils/activations';

const SAMPLE_INPUTS = [-1.2, -0.4, 0.3, 0.9, 1.5, 2.1] as const;

export function DyingReluLab() {
  const [kind, setKind] = useState<'relu' | 'leaky' | 'gelu'>('relu');
  const [biasInt, setBiasInt] = useState(-28); // -35..10 -> /10 => -3.5..+1.0
  const sliderId = useId();
  const bias = biasInt / 10;

  const spec = ACTIVATIONS.find((a) => a.id === kind) ?? ACTIVATIONS[0];
  const rows = SAMPLE_INPUTS.map((x) => {
    const z = Number((x + bias).toFixed(2));
    const out = spec.fn(z);
    const slope = spec.deriv(z);
    return { x, z, out, slope };
  });

  const avgGrad = Number((rows.reduce((a, r) => a + Math.abs(r.slope), 0) / rows.length).toFixed(3));
  const isDead = avgGrad === 0;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className={`h-2 w-2 rounded-full ${isDead ? 'bg-[#c45c5c]' : 'bg-[#4aaa80]'}`} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: The Dying ReLU Trap (and How Leaky ReLU / GELU Save It)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose ReLU variant">
          {([
            { id: 'relu' as const, label: 'Standard ReLU' },
            { id: 'leaky' as const, label: 'Leaky ReLU' },
            { id: 'gelu' as const, label: 'GELU' },
          ]).map((o) => (
            <button
              key={o.id}
              type="button"
              aria-pressed={kind === o.id}
              onClick={() => setKind(o.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                kind === o.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-6">
          {rows.map((r, i) => {
            const zeroGrad = Math.abs(r.slope) < 0.001;
            return (
              <div
                key={i}
                className={`rounded-[var(--radius-md)] border p-2.5 text-center font-mono text-xs ${
                  zeroGrad
                    ? 'border-[#c45c5c]/50 bg-[#c45c5c]/10'
                    : 'border-[var(--color-domain-4)]/40 bg-[#4aaa80]/10'
                }`}
              >
                <span className="block text-[10px] text-[var(--color-text-subtle)]">z = {r.z.toFixed(1)}</span>
                <span className="mt-1 block font-bold text-[var(--color-text)]">out {r.out.toFixed(2)}</span>
                <span className={`mt-0.5 block text-[10px] font-semibold ${zeroGrad ? 'text-[#c45c5c]' : 'text-[var(--color-domain-4)]'}`}>
                  grad {r.slope.toFixed(2)}
                </span>
              </div>
            );
          })}
        </div>

        <div className="mt-4">
          <div className="mb-1 flex items-center justify-between text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
              Neuron Bias Shift (simulating a big negative update during training)
            </label>
            <span className="font-mono text-[var(--color-accent-text)]">
              b = {bias.toFixed(1)} · Avg |Gradient| = {avgGrad.toFixed(3)}
            </span>
          </div>
          <input id={sliderId} type="range" min={-35} max={10} step={1} value={biasInt} onChange={(e) => setBiasInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isDead
            ? 'DEAD NEURON! With Standard ReLU and bias = -2.8, every single input falls below zero (z < 0). Output is 0 AND gradient is 0.00 on every sample, so Backpropagation can NEVER update or revive this neuron again! Click Leaky ReLU or GELU to watch the gradient wake right back up.'
            : kind === 'relu'
              ? 'Neuron alive! As long as some inputs stay positive (z > 0), Standard ReLU carries crisp slope = 1.0 gradients. Slide bias down past -2.2 to trigger a Dying ReLU!'
              : `${spec.name} alive even at negative bias (avg |grad| = ${avgGrad.toFixed(3)})! Because negative inputs retain a gentle non-zero slope, weights keep receiving updates and can climb back out of negative territory.`}
        </p>
      </div>
    </div>
  );
}
