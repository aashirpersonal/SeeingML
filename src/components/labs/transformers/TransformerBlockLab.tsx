import { useState } from 'react';

const BLOCKS = [
  {
    id: 'norm',
    step: 'Step 1',
    name: 'Pre-Norm (RMSNorm)',
    role: 'Stabilizes Scale Before Attention',
    shape: '(Batch, SeqLen, d_model)',
    detail: 'Modern LLMs (Llama, Gemma, GPT) apply RMSNorm BEFORE Attention and BEFORE the MLP ("Pre-Norm") instead of after, keeping residual skip highways completely clean so 96-layer models train stably without diverging.',
  },
  {
    id: 'attn',
    step: 'Step 2',
    name: 'Multi-Head Self-Attention',
    role: 'Mixes Information ACROSS Tokens',
    shape: '(Batch, SeqLen, d_model)',
    detail: 'The ONLY layer where different words talk to each other! Parallel heads scan past tokens to resolve pronouns, gather facts from earlier paragraphs, and track syntax.',
  },
  {
    id: 'skip',
    step: 'Step 3',
    name: 'Residual Skip Highway (+)',
    role: 'Adds Update Onto Original Stream',
    shape: 'x = x + Sublayer(Norm(x))',
    detail: 'Instead of overwriting the token vector from scratch, each block gently ADDS a small refinement onto the main residual stream. During Backpropagation, gradients zoom straight back to Layer 1 with zero vanishing!',
  },
  {
    id: 'mlp',
    step: 'Step 4',
    name: 'Feed-Forward MLP (SwiGLU)',
    role: 'Thinks & Recalls Facts INSIDE Each Token',
    shape: 'd_model → 4·d_model → d_model',
    detail: 'Runs independently on every single token (zero cross-token mixing!) by expanding 4x wider through SwiGLU/GELU and projecting back. Roughly two-thirds of an LLM\'s weights (and much of its factual memory!) live right inside these MLP layers!',
  },
] as const;

export function TransformerBlockLab() {
  const [selected, setSelected] = useState<string>('attn');
  const active = BLOCKS.find((b) => b.id === selected) ?? BLOCKS[1];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Click Inside One Modern Transformer Block (Repeated × N Layers)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-accent-text)]">
          {active.shape}
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-4" role="group" aria-label="Select Transformer block component">
          {BLOCKS.map((b) => (
            <button
              key={b.id}
              type="button"
              aria-pressed={b.id === selected}
              onClick={() => setSelected(b.id)}
              className={`min-h-[54px] cursor-pointer rounded-[var(--radius-md)] border p-3 text-left text-xs transition-colors ${
                b.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              <span className="block font-mono text-[10px] opacity-80">{b.step}</span>
              <span className="mt-0.5 block font-bold">{b.name}</span>
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <strong className="text-sm text-[var(--color-text)]">{active.name}: {active.role}</strong>
            <span className="rounded-full bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">
              Repeated 32 to 96× deep
            </span>
          </div>
          <p className="mt-2.5 text-[var(--color-text-muted)]">{active.detail}</p>
        </div>
      </div>
    </div>
  );
}
