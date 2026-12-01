import { useState } from 'react';

const GOALS = [
  {
    id: 'docs',
    title: '1. Answer From Daily-Updated Company PDFs',
    winner: 'Use RAG (Retrieval-Augmented Generation)',
    badgeColor: 'bg-[#4aaa80] text-white',
    why: 'Fine-tuning freezes stale facts into weights and still hallucinates exact policy numbers! RAG fetches today\'s live document paragraphs at query time with clickable source citations and zero retraining.',
  },
  {
    id: 'style',
    title: '2. Lock Strict Brand Tone & Tiny Fast Latency',
    winner: 'Use LoRA Fine-Tuning on a Compact Model',
    badgeColor: 'bg-[var(--color-accent)] text-white',
    why: 'Fine-tuning shines at teaching BEHAVIOUR and FORMAT (not memorizing changing facts): distilling a 5,000-example dataset into a small 8B LoRA model slashes prompt tokens, cuts latency, and nails exact JSON schema.',
  },
  {
    id: 'mvp',
    title: '3. Ship a Working Prototype This Afternoon',
    winner: 'Start With Prompting + Few-Shot Examples!',
    badgeColor: 'bg-[#4aadbd] text-white',
    why: '90% of teams jump to fine-tuning way too early! Putting 3 to 5 crisp input/output examples directly inside the prompt takes 10 minutes, costs zero GPU training, and gives you a rock-solid baseline to beat.',
  },
  {
    id: 'jargon',
    title: '4. Specialised Medical / Legal / Chip-Design Jargon',
    winner: 'Combine LoRA Fine-Tuning + RAG',
    badgeColor: 'bg-[#d4904a] text-[#1c1714]',
    why: 'Use LoRA to teach the model how your domain thinks and speaks, and plug RAG in beside it so every answer stays grounded in the exact latest clinical guideline or statute!',
  },
] as const;

export function PromptRagFinetuneLab() {
  const [selected, setSelected] = useState<string>('docs');
  const active = GOALS.find((g) => g.id === selected) ?? GOALS[0];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Prompting vs. RAG vs. LoRA Fine-Tuning (Pick Your Goal)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-2" role="group" aria-label="Choose engineering goal">
          {GOALS.map((g) => (
            <button
              key={g.id}
              type="button"
              aria-pressed={g.id === selected}
              onClick={() => setSelected(g.id)}
              className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-left text-xs font-semibold transition-colors ${
                g.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {g.title}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <span className={`inline-block rounded-full px-3 py-1 font-semibold ${active.badgeColor}`}>
            Recommendation: {active.winner}
          </span>
          <p className="mt-3 text-[var(--color-text-muted)]">{active.why}</p>
        </div>
      </div>
    </div>
  );
}
