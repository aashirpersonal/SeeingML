import { useState } from 'react';

const LAYERS = [
  {
    id: 'input',
    step: 'Layer 0',
    title: 'Raw Inputs (Pixels)',
    what: 'Millions of raw brightness numbers (0 to 255). A single pixel by itself has zero clue whether it belongs to a bicycle or a cat.',
    analogy: 'Individual alphabet letters scattered on a table.',
    reuse: '0% abstraction (raw measurements)',
    widthPct: 18,
  },
  {
    id: 'edges',
    step: 'Layer 1',
    title: 'Simple Edges & Slants',
    what: 'First hidden neurons combine neighbouring pixels to detect horizontal lines, vertical stripes, and bright-to-dark corners.',
    analogy: 'Basic syllables ("wh-", "ee-", "l").',
    reuse: 'Shared across almost every object in the visual world!',
    widthPct: 45,
  },
  {
    id: 'parts',
    step: 'Layer 2',
    title: 'Reusable Parts & Textures',
    what: 'Mid-level neurons assemble simple edges into curves, circular spokes, triangular frames, eyes, or windows.',
    analogy: 'Meaningful words ("wheel", "handlebar", "window").',
    reuse: 'A "wheel" detector helps recognise bikes, cars, AND buses.',
    widthPct: 74,
  },
  {
    id: 'object',
    step: 'Output',
    title: 'Whole Concepts (Decision)',
    what: 'The final layer simply checks which high-level parts lit up together ("2 wheels + handlebars + seat = Bicycle: 97% confident!").',
    analogy: 'Full sentence comprehension.',
    reuse: 'Linearly separable at the very top!',
    widthPct: 100,
  },
] as const;

export function DeepFeaturesLab() {
  const [selected, setSelected] = useState<string>('edges');
  const active = LAYERS.find((l) => l.id === selected) ?? LAYERS[1];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Why "Deep" Beats "Wide" (Feature Hierarchies)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Choose neural network depth layer">
          {LAYERS.map((l) => (
            <button
              key={l.id}
              type="button"
              aria-pressed={l.id === selected}
              onClick={() => setSelected(l.id)}
              className={`min-h-[44px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-left text-xs transition-colors ${
                l.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              <span className="block font-mono text-[10px] opacity-80">{l.step}</span>
              <span className="font-semibold">{l.title}</span>
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <p className="text-[var(--color-text)]">
            <strong>What this layer learns:</strong> {active.what}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-accent-text)]">Everyday analogy:</strong> {active.analogy}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-domain-4)]">Why stacking layers wins:</strong> {active.reuse}
          </p>

          <div className="mt-4 border-t border-[var(--color-border-subtle)] pt-3">
            <div className="mb-1 flex justify-between text-[11px]">
              <span className="text-[var(--color-text-subtle)]">Semantic Abstraction Level</span>
              <span className="font-mono font-semibold text-[var(--color-accent-text)]">{active.widthPct}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
              <div className="h-full rounded-full bg-[var(--color-accent)] transition-all duration-300" style={{ width: `${active.widthPct}%` }} />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
