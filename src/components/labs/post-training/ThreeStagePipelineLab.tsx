import { useState } from 'react';

const STAGES = [
  {
    id: 'pretrain',
    step: 'Stage 1',
    name: 'Pretraining (Base Model)',
    data: '10+ Trillion web, book & code tokens (98% of total GPU budget!)',
    goal: 'Pure next-token prediction: absorb world knowledge, languages, logic, and coding syntax.',
    output: '2. Explain magnetism to a 10-year-old. 3. Explain friction to a 10-year-old. (Worksheet PDF, Page 4)',
    verdict: 'Smart yet raw: it acts like internet document autocomplete rather than a conversation partner!',
    color: '#d4904a',
  },
  {
    id: 'sft',
    step: 'Stage 2',
    name: 'Supervised Fine-Tuning (SFT)',
    data: '10k to 500k curated Human/Synthetic (Prompt -> Ideal Answer) pairs',
    goal: 'Teach conversational turn-taking, helpful formatting, refusal boundaries, and instruction following.',
    output: 'Gravity is a force of attraction between objects with mass. Earth has a very large mass, which pulls objects near its surface downward toward its centre.',
    verdict: 'Helpful and on-topic! SFT unlocks assistant behaviour, yet answers can still feel stiff, overly verbose, or occasionally invent shaky facts.',
    color: '#4aadbd',
  },
  {
    id: 'rlhf',
    step: 'Stage 3',
    name: 'RLHF / DPO / Reasoning RL',
    data: 'Human preference rankings (A > B) + verifiable math/code test suites',
    goal: 'Sharpen tone, honesty, safety, and multi-step problem solving by rewarding preferred or verified trajectories.',
    output: 'Imagine Earth is a giant invisible magnet for everything with weight! Just like a heavy bowling ball makes a trampoline dip so marbles roll toward it, Earth pulls you gently back down every time you jump.',
    verdict: 'Clear, vivid, tailored to a 10-year-old, and honest! Post-training turns raw pretrained knowledge into a genuinely useful AI assistant.',
    color: '#4aaa80',
  },
] as const;

export function ThreeStagePipelineLab() {
  const [selected, setSelected] = useState<string>('pretrain');
  const active = STAGES.find((s) => s.id === selected) ?? STAGES[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: active.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: How Raw Autocomplete Becomes an Assistant (3 Training Stages)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose LLM training stage">
          {STAGES.map((s) => (
            <button
              key={s.id}
              type="button"
              aria-pressed={s.id === selected}
              onClick={() => setSelected(s.id)}
              className={`min-h-[52px] cursor-pointer rounded-[var(--radius-md)] border p-3 text-left text-xs transition-colors ${
                s.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              <span className="block font-mono text-[10px] opacity-80">{s.step}</span>
              <span className="mt-0.5 block font-bold">{s.name}</span>
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="mb-3 rounded-[var(--radius-md)] bg-[var(--color-bg-subtle)] px-3 py-2 font-mono text-xs text-[var(--color-text)]">
            <strong>User Prompt:</strong> "Explain gravity to a 10-year-old."
          </div>

          <div className="rounded-[var(--radius-md)] border-l-4 bg-[var(--color-bg-elevated)] px-3.5 py-3" style={{ borderLeftColor: active.color }}>
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Model Output After {active.name}
            </span>
            <p className="mt-1 text-sm font-medium text-[var(--color-text)]">"{active.output}"</p>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="rounded bg-[var(--color-bg-subtle)] p-2.5">
              <span className="block text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">Training Data</span>
              <span className="text-[var(--color-text-muted)]">{active.data}</span>
            </div>
            <div className="rounded bg-[var(--color-bg-subtle)] p-2.5">
              <span className="block text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">Takeaway</span>
              <span className="text-[var(--color-text-muted)]">{active.verdict}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
