import { useState } from 'react';

type RungId = 'prompt' | 'rag' | 'lora';

interface GoalScenario {
  id: string;
  title: string;
  activeRungs: readonly RungId[];
  winnerLabel: string;
  winnerColorVar: string;
  why: string;
  wrongToolTrap: string;
}

const LADDER_RUNGS: readonly {
  id: RungId;
  step: string;
  title: string;
  costTag: string;
  role: string;
  colorVar: string;
  effortLevel: number;
}[] = [
  {
    id: 'prompt',
    step: 'Rung 1',
    title: 'Prompting',
    costTag: 'No training step',
    role: 'Instructions and examples',
    colorVar: 'var(--color-domain-3)',
    effortLevel: 1,
  },
  {
    id: 'rag',
    step: 'Rung 2',
    title: 'Open-Book Docs (RAG)',
    costTag: 'Fresh facts & citations',
    role: 'Look up live files right before answering',
    colorVar: 'var(--color-domain-4)',
    effortLevel: 2,
  },
  {
    id: 'lora',
    step: 'Rung 3',
    title: 'LoRA Fine-Tuning',
    costTag: 'Style and format',
    role: 'Bake steady habits into model weights',
    colorVar: 'var(--color-accent)',
    effortLevel: 3,
  },
];

const GOALS: readonly GoalScenario[] = [
  {
    id: 'docs',
    title: '1. Answer from daily-updated company PDFs',
    activeRungs: ['rag'],
    winnerLabel: 'Rung 2: Open-Book Docs (RAG)',
    winnerColorVar: 'var(--color-domain-4)',
    why: 'Retrieve passages from the updated documents at request time. Keep source links so a reader can check that the answer follows from the passages.',
    wrongToolTrap: 'If you fine-tune on company PDFs instead, those facts freeze inside the weights, go stale the moment a policy changes, and the model can still invent wrong numbers.',
  },
  {
    id: 'mvp',
    title: '2. Ship a working prototype this afternoon',
    activeRungs: ['prompt'],
    winnerLabel: 'Rung 1: Prompting + Examples',
    winnerColorVar: 'var(--color-domain-3)',
    why: 'Start with clear instructions and a few examples. Test them on requests outside the prompt. This avoids a training run, though serving the prompt can still cost money.',
    wrongToolTrap: 'Without a baseline, you cannot tell whether collecting training data was worth the effort.',
  },
  {
    id: 'style',
    title: '3. Improve a recurring style after prompting falls short',
    activeRungs: ['lora'],
    winnerLabel: 'Rung 3: LoRA Fine-Tuning',
    winnerColorVar: 'var(--color-accent)',
    why: 'A LoRA adapter can learn recurring style choices from consistent demonstrations. Compare it with the original prompt on held-out requests and validate any required output structure.',
    wrongToolTrap: 'A large style guide can add input cost. Fine-tuning can also fail to follow an exact format. Measure the failure rate for each approach.',
  },
  {
    id: 'jargon',
    title: '4. Use team jargon and current product rules',
    activeRungs: ['rag', 'lora'],
    winnerLabel: 'Rung 2 + Rung 3 Combo: RAG + LoRA',
    winnerColorVar: 'var(--color-domain-5)',
    why: 'Use retrieval for changing product rules. If examples in the prompt still leave gaps in terminology, try a LoRA adapter and compare results on fresh support requests.',
    wrongToolTrap: 'Using LoRA alone risks citing outdated rules from last year, while using RAG alone can still feel awkward if the model struggles with dense domain shorthand.',
  },
];

export function PromptRagFinetuneLab() {
  const [selected, setSelected] = useState<string>('docs');
  const active = GOALS.find((g) => g.id === selected) ?? GOALS[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: active.winnerColorVar }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Pick Your Situation -&gt; Recommended Tool
          </span>
        </div>
        <span className="text-[11px] font-medium text-[var(--color-text-muted)]">
          Click a scenario to light up the right rung
        </span>
      </div>

      <div className="p-4 sm:p-5">
        {/* Scenario Picker */}
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-2" role="group" aria-label="Choose your real-world AI situation">
          {GOALS.map((g) => {
            const isSelected = g.id === selected;
            return (
              <button
                key={g.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelected(g.id)}
                className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-left text-xs font-semibold transition-colors ${
                  isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {g.title}
              </button>
            );
          })}
        </div>

        {/* Visual 3-Step Decision Ladder */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
              The 3-Step Customization Ladder (Start Simple, Climb Only When Needed)
            </span>
            <span
              className="rounded-full px-2.5 py-0.5 font-semibold text-[var(--color-bg)]"
              style={{ background: active.winnerColorVar }}
            >
              Match: {active.winnerLabel}
            </span>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            {LADDER_RUNGS.map((rung) => {
              const isLit = active.activeRungs.includes(rung.id);
              const isCombo = active.activeRungs.length > 1;
              return (
                <div
                  key={rung.id}
                  className="relative flex flex-col justify-between rounded-[var(--radius-md)] border p-3 transition-all"
                  style={{
                    borderColor: isLit ? rung.colorVar : 'var(--color-border-subtle)',
                    borderWidth: isLit ? '2px' : '1px',
                    background: isLit ? 'var(--color-bg-elevated)' : 'var(--color-bg-subtle)',
                  }}
                >
                  <div>
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="font-mono text-[10px] font-bold uppercase" style={{ color: isLit ? rung.colorVar : 'var(--color-text-muted)' }}>
                        {rung.step}
                      </span>
                      {isLit ? (
                        <span
                          className="rounded-full px-2 py-0.5 text-[10px] font-bold text-[var(--color-bg)]"
                          style={{ background: rung.colorVar }}
                        >
                          {isCombo ? 'Combo ✓' : 'Best Fit ✓'}
                        </span>
                      ) : (
                        <span className="text-[10px] text-[var(--color-text-muted)]">Skip for now</span>
                      )}
                    </div>

                    <div className="mt-1 text-sm font-bold text-[var(--color-text)]">{rung.title}</div>
                    <div className="mt-0.5 font-mono text-[11px] font-semibold" style={{ color: rung.colorVar }}>
                      {rung.costTag}
                    </div>
                    <div className="mt-1.5 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                      {rung.role}
                    </div>
                  </div>

                  {/* Effort / Setup Height Bars */}
                  <div className="mt-3 flex items-center gap-1.5 pt-2 border-t border-[var(--color-border-subtle)]">
                    <span className="text-[10px] text-[var(--color-text-muted)]">Setup effort:</span>
                    <div className="flex gap-1" aria-hidden="true">
                      {[1, 2, 3].map((lvl) => (
                        <span
                          key={lvl}
                          className="h-2 w-4 rounded-sm"
                          style={{
                            background: lvl <= rung.effortLevel ? rung.colorVar : 'var(--color-border)',
                          }}
                        />
                      ))}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Why It Wins vs Common Trap */}
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs leading-relaxed">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              Why This Tool Wins
            </span>
            <span className="mt-1 block text-[var(--color-text-muted)]">{active.why}</span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs leading-relaxed">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-5)]">
              Common Trap to Avoid
            </span>
            <span className="mt-1 block text-[var(--color-text-muted)]">{active.wrongToolTrap}</span>
          </div>
        </div>
      </div>

      {/* Reactive Bottom Takeaway */}
      <div
        aria-live="polite"
        className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
      >
        <strong className="text-[var(--color-text)]">Rule of Thumb for &quot;{active.title.slice(3)}&quot;: </strong>
        Choose <strong className="text-[var(--color-text)]">{active.winnerLabel}</strong>. Remember: use Prompting for quick ideas, RAG for fresh facts, and LoRA Fine-Tuning for consistent behavior, format, or speed!
      </div>
    </div>
  );
}
