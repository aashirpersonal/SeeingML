import { useState } from 'react';

const NORMS = [
  {
    id: 'l2',
    name: 'L2 Norm (Euclidean Length)',
    formula: '‖v‖₂ = √(3² + 4²) = 5.00',
    scaledFormula: '‖2v‖₂ = √(6² + 8²) = 10.00',
    where: 'KNN distance, K-Means Inertia, Ridge / AdamW Weight Decay',
    why: 'Measures straight-line ruler length. Squaring components penalises huge outlier weights harshly while keeping smooth round gradients everywhere.',
  },
  {
    id: 'l1',
    name: 'L1 Norm (Manhattan Taxicab)',
    formula: '‖v‖₁ = |3| + |4| = 7.00',
    scaledFormula: '‖2v‖₁ = |6| + |8| = 14.00',
    where: 'Lasso Feature Selection, Robust MAE Loss',
    why: 'Adds absolute city-block steps along each axis. Because its sharp diamond corners sit right on coordinate axes, L1 regularisation drives useless model weights to exact 0.0!',
  },
  {
    id: 'cos',
    name: 'Unit Normalisation (Cosine Direction)',
    formula: 'v / ‖v‖₂ = [0.60, 0.80] (length 1.0)',
    scaledFormula: '2v / ‖2v‖₂ = [0.60, 0.80] (IDENTICAL!)',
    where: 'Self-Attention, LLM Semantic Embeddings, RAG Vector Databases',
    why: 'Dividing any vector by its L2 length strips away magnitude and keeps PURE direction: a short tweet and a long essay on the same topic share Cosine Similarity = 1.00!',
  },
] as const;

export function VectorNormsMlLab() {
  const [selected, setSelected] = useState<string>('l2');
  const active = NORMS.find((n) => n.id === selected) ?? NORMS[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aadbd]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: How Vector Norms Power Real Machine Learning (v = [3, 4])
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose vector norm">
          {NORMS.map((n) => (
            <button
              key={n.id}
              type="button"
              aria-pressed={n.id === selected}
              onClick={() => setSelected(n.id)}
              className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                n.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
              }`}
            >
              {n.name}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 font-mono">
            <div className="rounded bg-[var(--color-bg-subtle)] p-2.5">
              <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">On v = [3, 4]</span>
              <strong className="text-[var(--color-accent-text)]">{active.formula}</strong>
            </div>
            <div className="rounded bg-[var(--color-bg-subtle)] p-2.5">
              <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">On doubled 2v = [6, 8]</span>
              <strong className="text-[var(--color-domain-4)]">{active.scaledFormula}</strong>
            </div>
          </div>
          <p className="mt-3 text-[var(--color-text)]">
            <strong>Used in ML for:</strong> {active.where}
          </p>
          <p className="mt-1.5 text-[var(--color-text-muted)]">{active.why}</p>
        </div>
      </div>
    </div>
  );
}
