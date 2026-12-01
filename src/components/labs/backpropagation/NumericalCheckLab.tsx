import { useState } from 'react';
import { numericalGradW1, traceTinyNet } from '@lib/utils/backprop';

const EPS_OPTIONS = [
  { label: 'ε = 0.50 (Coarse)', eps: 0.5 },
  { label: 'ε = 0.10 (Close)', eps: 0.1 },
  { label: 'ε = 0.001 (Exact Match!)', eps: 0.001 },
] as const;

export function NumericalCheckLab() {
  const [epsIdx, setEpsIdx] = useState(2);
  const active = EPS_OPTIONS[epsIdx];

  const exact = traceTinyNet(2.0, 1.0, 0.5, 1.5, 8.0).dW1;
  const approx = numericalGradW1(2.0, 1.0, 0.5, 1.5, 8.0, active.eps);
  const diff = Number(Math.abs(exact - approx).toFixed(4));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Sanity-Checking Backprop by Wiggling w₁ (Finite Differences)
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose wiggle epsilon">
          {EPS_OPTIONS.map((opt, idx) => (
            <button
              key={opt.label}
              type="button"
              aria-pressed={epsIdx === idx}
              onClick={() => setEpsIdx(idx)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                epsIdx === idx ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 font-mono text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Exact Backprop (Chain Rule)</span>
            <p className="mt-1 text-lg font-bold text-[var(--color-accent-text)]">{exact.toFixed(4)}</p>
            <span className="text-[10px] text-[var(--color-text-muted)]">1 backward pass for ALL weights</span>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Manual Wiggle (L(w+ε) - L(w-ε)) / 2ε</span>
            <p className="mt-1 text-lg font-bold text-[var(--color-domain-4)]">{approx.toFixed(4)}</p>
            <span className="text-[10px] text-[var(--color-text-muted)]">Needs 2 passes PER weight!</span>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/40 bg-[#4aaa80]/10 p-3.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-domain-4)]">Absolute Difference</span>
            <p className="mt-1 text-lg font-bold text-[var(--color-text)]">{diff.toFixed(4)}</p>
            <span className="text-[10px] text-[var(--color-text-muted)]">
              {diff === 0 ? 'Exact mathematical agreement!' : 'Shrink ε to match!'}
            </span>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Both methods measure the exact same slope (-12.7500). Why does PyTorch use Backpropagation instead of wiggling weights? Because wiggling 1 billion LLM weights would require <strong>2 billion</strong> forward passes per training step, whereas Reverse-Mode Backpropagation computes ALL 1 billion gradients in a <strong>single</strong> backward sweep!
        </p>
      </div>
    </div>
  );
}
