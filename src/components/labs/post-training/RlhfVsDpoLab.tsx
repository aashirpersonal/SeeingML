import { useState } from 'react';

const METHODS = [
  {
    id: 'rlhf',
    name: 'RLHF (Reward Model + PPO)',
    year: 'InstructGPT / ChatGPT (2022)',
    modelsInRam: '4 models simultaneously (Policy, Reference, Reward, Critic)',
    how: 'First trains a separate Reward Model on human preference rankings (Reply A > Reply B), then runs Reinforcement Learning (PPO) to push the LLM toward higher-reward replies while a KL penalty keeps it from drifting into gibberish.',
    strength: 'Explores brand-new responses on-policy and handles complex multi-turn human preferences.',
    tradeoff: 'Heavy GPU RAM and notoriously finicky RL hyperparameters.',
  },
  {
    id: 'dpo',
    name: 'DPO (Direct Preference Opt.)',
    year: 'Rafailov et al. (2023)',
    modelsInRam: 'Only 2 models (Policy + Frozen Reference): zero Reward Model!',
    how: 'Proves mathematically that you can skip training a separate Reward Model and PPO loop completely! Directly boosts the probability ratio of Chosen replies over Rejected replies using a clean supervised binary cross-entropy style loss.',
    strength: 'Simple, rock-solid stability, super cheap on open-weight fine-tuning runs.',
    tradeoff: 'Trains strictly on static offline preference pairs unless refreshed iteratively.',
  },
  {
    id: 'rlvr',
    name: 'Reasoning RL (GRPO / RLVR)',
    year: 'o1 / DeepSeek-R1 / Gemini Thinking (2024+)',
    modelsInRam: 'Policy + Reference + Automated Verifier (Unit Tests / Math Checker)',
    how: 'Generates a group of candidate chain-of-thought solutions, grades each objectively against a Python test suite or exact math answer (+1 Pass / 0 Fail), and reinforces reasoning paths that beat the group average!',
    strength: 'Spontaneously discovers self-verification, backtracking, and deep multi-step reasoning with zero human label bottleneck!',
    tradeoff: 'Requires tasks with objectively checkable ground-truth verifiers (code, math, logic).',
  },
] as const;

export function RlhfVsDpoLab() {
  const [selected, setSelected] = useState<string>('dpo');
  const active = METHODS.find((m) => m.id === selected) ?? METHODS[1];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Comparing RLHF (PPO) vs. DPO vs. Reasoning RL (GRPO)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose alignment method">
          {METHODS.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-pressed={m.id === selected}
              onClick={() => setSelected(m.id)}
              className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                m.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {m.name}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <strong className="text-sm text-[var(--color-text)]">{active.name}</strong>
            <span className="font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">{active.year}</span>
          </div>
          <p className="mt-2.5 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">How it works:</strong> {active.how}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Memory footprint:</strong> {active.modelsInRam}
          </p>
          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="rounded bg-[#4aaa80]/10 p-2.5">
              <span className="block text-[10px] font-semibold uppercase text-[var(--color-domain-4)]">Superpower</span>
              <span className="text-[var(--color-text-muted)]">{active.strength}</span>
            </div>
            <div className="rounded bg-[#d4904a]/10 p-2.5">
              <span className="block text-[10px] font-semibold uppercase text-[#d4904a]">Trade-Off</span>
              <span className="text-[var(--color-text-muted)]">{active.tradeoff}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
