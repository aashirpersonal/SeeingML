import { useState } from 'react';

interface ScalePreset {
  id: string;
  label: string;
  params: string;
  forwardPasses: string;
  reversePasses: string;
  speedup: string;
  note: string;
}

const SCALES: ScalePreset[] = [
  {
    id: 'tiny',
    label: 'Toy MLP (10 weights)',
    params: '10',
    forwardPasses: '10 passes',
    reversePasses: '1 backward pass',
    speedup: '10× faster',
    note: 'Even on a tiny 10-weight model, walking backward from the single scalar Loss computes all 10 weight gradients in one shared sweep.',
  },
  {
    id: 'resnet',
    label: 'ResNet-50 (25M weights)',
    params: '25,000,000',
    forwardPasses: '25,000,000 passes',
    reversePasses: '1 backward pass',
    speedup: '25,000,000× faster',
    note: 'Training ResNet-50 with forward-mode differentiation would take centuries. Reverse-mode Chain Rule (Backpropagation) computes all 25 million gradients in milliseconds!',
  },
  {
    id: 'llm',
    label: 'Frontier LLM (175B weights)',
    params: '175,000,000,000',
    forwardPasses: '175 Billion passes!',
    reversePasses: '1 backward pass',
    speedup: '175 Billion × faster',
    note: 'Modern AI literally exists because ML maps BILLIONS of weights down to ONE single scalar Loss: reverse-mode Chain Rule shares every upstream derivative across all 175 billion weights simultaneously.',
  },
];

export function BackpropBridgeLab() {
  const [scaleId, setScaleId] = useState<string>('llm');
  const active = SCALES.find((s) => s.id === scaleId) ?? SCALES[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Why Backpropagation = Reverse-Mode Chain Rule
          </span>
        </div>

        <span className="rounded-full bg-[var(--color-domain-4)]/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-domain-4)]">
          {active.speedup}
        </span>
      </div>

      <div className="px-5 py-4">
        <div className="mb-4 flex flex-wrap gap-2">
          {SCALES.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => setScaleId(s.id)}
              className={`rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors ${
                s.id === active.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {s.label}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {/* Forward-Mode */}
          <div className="rounded-[var(--radius-lg)] border border-[#e06c60]/40 bg-[#e06c60]/5 p-4">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[#e06c60]">
              Forward-Mode Chain Rule (Left → Right)
            </span>
            <span className="mt-2 block font-mono text-lg font-bold text-[var(--color-text)]">
              {active.forwardPasses}
            </span>
            <span className="mt-1 block text-xs leading-relaxed text-[var(--color-text-muted)]">
              Nudges 1 weight at a time forward through the network to see how Loss changes. Must repeat separately for every single one of the {active.params} weights!
            </span>
          </div>

          {/* Reverse-Mode (Backprop) */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/10 p-4">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              Reverse-Mode Chain Rule = Backpropagation
            </span>
            <span className="mt-2 block font-mono text-lg font-bold text-[var(--color-domain-4)]">
              {active.reversePasses}
            </span>
            <span className="mt-1 block text-xs leading-relaxed text-[var(--color-text-muted)]">
              Starts at the single scalar Loss (dL/dL = 1) and multiplies local gear ratios backward once, delivering exact gradients for ALL {active.params} weights together!
            </span>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
