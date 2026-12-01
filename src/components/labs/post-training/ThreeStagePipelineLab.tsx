import { useState } from 'react';

type StageId = 'pretrain' | 'sft' | 'rlhf';

interface StageConfig {
  id: StageId;
  stepNum: number;
  stepLabel: string;
  pillTitle: string;
  fullName: string;
  computeLabel: string;
  computeWidthPct: number;
  dataScale: string;
  statusBadge: string;
  goal: string;
  output: string;
  takeaway: string;
  colorVar: string;
  meters: {
    knowledge: number;
    followsPrompt: number;
    clarityTone: number;
  };
}

const STAGES: readonly StageConfig[] = [
  {
    id: 'pretrain',
    stepNum: 1,
    stepLabel: 'Stage 1 of 3',
    pillTitle: '1. Raw Autocomplete (Base)',
    fullName: 'Pretraining (Raw Base Model)',
    computeLabel: '98% compute',
    computeWidthPct: 82,
    dataScale: '10+ trillion words from books, websites, and code',
    statusBadge: 'Broken for Chat: Autocompletes a Worksheet!',
    goal: 'Predict the next word across the internet to absorb raw world knowledge and language.',
    output: '2. Explain magnetism to a 10-year-old. 3. Explain friction to a 10-year-old. (Science Worksheet, Page 4)',
    takeaway: 'Stage 1 builds deep knowledge using ~98% of the GPU budget, yet the model only knows how to continue text like a printed page. Click "Next Stage" to add Q&A coaching!',
    colorVar: 'var(--color-domain-5)',
    meters: { knowledge: 95, followsPrompt: 12, clarityTone: 8 },
  },
  {
    id: 'sft',
    stepNum: 2,
    stepLabel: 'Stage 2 of 3',
    pillTitle: '2. Q&A Coaching (SFT)',
    fullName: 'Supervised Fine-Tuning (SFT)',
    computeLabel: '~1% compute',
    computeWidthPct: 9,
    dataScale: '10k to 500k clean "User asks -> Helpful answer" examples',
    statusBadge: 'Answers the Prompt (Still Textbook-Stiff)',
    goal: 'Show clean question-and-answer examples so the model stops autocompleting worksheets and replies directly.',
    output: 'Gravity is a force of attraction between objects with mass. Earth has a very large mass, which pulls objects near its surface downward toward its center.',
    takeaway: 'With just ~1% more compute, Q&A coaching unlocks assistant behavior! It answers on topic, yet still sounds like a stiff textbook. Click "Next Stage" to polish tone and clarity!',
    colorVar: 'var(--color-domain-3)',
    meters: { knowledge: 95, followsPrompt: 86, clarityTone: 46 },
  },
  {
    id: 'rlhf',
    stepNum: 3,
    stepLabel: 'Stage 3 of 3',
    pillTitle: '3. Taste & Safety (Alignment)',
    fullName: 'Alignment (RLHF / DPO / Reasoning RL)',
    computeLabel: '~1% compute',
    computeWidthPct: 9,
    dataScale: 'Human preference pairs (Good > Bad) + auto-graded math/code tests',
    statusBadge: 'Helpful Assistant (Warm & Kid-Friendly!)',
    goal: 'Sharpen warmth, honesty, safety, and careful reasoning by rewarding better answers over weaker ones.',
    output: 'Imagine Earth is a giant invisible magnet for everything with weight! Just like a heavy bowling ball makes a trampoline dip so marbles roll toward it, Earth pulls you gently back down every time you jump.',
    takeaway: 'Same brain, tiny extra budget (~1% compute), huge leap in usefulness! Stage 3 alignment turns raw knowledge into a warm, vivid, age-appropriate explanation.',
    colorVar: 'var(--color-domain-4)',
    meters: { knowledge: 95, followsPrompt: 96, clarityTone: 95 },
  },
];

export function ThreeStagePipelineLab() {
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const active = STAGES[selectedIdx] ?? STAGES[0];
  const isLast = selectedIdx === STAGES.length - 1;
  const nextStage = isLast ? STAGES[0] : STAGES[selectedIdx + 1];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: active.colorVar }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: How Raw Autocomplete Becomes an Assistant
          </span>
        </div>

        <button
          type="button"
          onClick={() => setSelectedIdx((prev) => (prev + 1) % STAGES.length)}
          className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1.5 text-xs font-semibold text-white transition-opacity hover:opacity-90"
        >
          {isLast ? 'Replay From Stage 1' : `Next Stage: ${nextStage.pillTitle.slice(3)} ->`}
        </button>
      </div>

      <div className="p-4 sm:p-5">
        {/* Visual 3-stage pipeline compute scale bar */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Training Pipeline Share of Total GPU Compute
            </span>
            <span className="font-mono text-[var(--color-text-muted)]">
              98% Pretraining vs. ~2% Post-Training
            </span>
          </div>

          <div
            className="flex h-7 w-full overflow-hidden rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
            role="presentation"
          >
            {STAGES.map((stage, idx) => {
              const isSelected = idx === selectedIdx;
              const isCompleted = idx <= selectedIdx;
              return (
                <button
                  key={stage.id}
                  type="button"
                  onClick={() => setSelectedIdx(idx)}
                  aria-label={`Select ${stage.pillTitle} (${stage.computeLabel})`}
                  style={{
                    width: `${stage.computeWidthPct}%`,
                    background: stage.colorVar,
                    opacity: isSelected ? 1 : isCompleted ? 0.55 : 0.25,
                  }}
                  className={`flex h-full cursor-pointer items-center justify-center border-r border-[var(--color-bg)] text-[10px] font-bold text-white transition-all last:border-r-0 ${
                    isSelected ? 'ring-2 ring-inset ring-white/80' : ''
                  }`}
                >
                  <span className="truncate px-1">
                    {idx === 0 ? 'Stage 1: 98% Compute' : '~1%'}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--color-text-subtle)]">
            <span>Stage 1: 98% compute (raw reading)</span>
            <span>Stage 2: ~1% (Q&amp;A) + Stage 3: ~1% (Taste &amp; Safety)</span>
          </div>
        </div>

        {/* 3 Stage Selector Pills */}
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose LLM training stage">
          {STAGES.map((stage, idx) => {
            const isSelected = idx === selectedIdx;
            return (
              <button
                key={stage.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelectedIdx(idx)}
                className={`min-h-[54px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2.5 text-left text-xs transition-colors ${
                  isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                <span className="flex items-center justify-between gap-1 font-mono text-[10px] opacity-85">
                  <span>{stage.stepLabel}</span>
                  <span>{stage.computeLabel}</span>
                </span>
                <span className="mt-0.5 block font-bold">{stage.pillTitle}</span>
              </button>
            );
          })}
        </div>

        {/* Live Output Showcase */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] bg-[var(--color-bg-subtle)] px-3 py-2 font-mono text-xs text-[var(--color-text)]">
            <div>
              <strong>User Prompt:</strong> &quot;Explain gravity to a 10-year-old.&quot;
            </div>
            <span
              className="rounded-full px-2.5 py-0.5 font-sans text-[11px] font-semibold text-white"
              style={{ background: active.colorVar }}
            >
              {active.statusBadge}
            </span>
          </div>

          <div
            className="rounded-[var(--radius-md)] border-l-4 bg-[var(--color-bg-elevated)] px-3.5 py-3"
            style={{ borderLeftColor: active.colorVar }}
          >
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Model Output After {active.fullName}
            </div>
            <div className="mt-1.5 text-sm font-medium leading-relaxed text-[var(--color-text)]">
              &quot;{active.output}&quot;
            </div>
          </div>

          {/* Visual Capability Meters */}
          <div className="mt-3.5 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            {[
              { label: 'World Knowledge', value: active.meters.knowledge },
              { label: 'Answers Your Question', value: active.meters.followsPrompt },
              { label: 'Warm & Clear Tone', value: active.meters.clarityTone },
            ].map((meter) => (
              <div
                key={meter.label}
                className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5"
              >
                <div className="mb-1.5 flex items-center justify-between text-[11px]">
                  <span className="font-medium text-[var(--color-text-muted)]">{meter.label}</span>
                  <span className="font-mono font-bold text-[var(--color-text)]">{meter.value}%</span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-border)]">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{ width: `${meter.value}%`, background: active.colorVar }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="rounded-[var(--radius-md)] bg-[var(--color-bg-subtle)] p-2.5">
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                What It Trains On
              </span>
              <span className="mt-0.5 block text-[var(--color-text-muted)]">{active.dataScale}</span>
            </div>
            <div className="rounded-[var(--radius-md)] bg-[var(--color-bg-subtle)] p-2.5">
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Main Coaching Goal
              </span>
              <span className="mt-0.5 block text-[var(--color-text-muted)]">{active.goal}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Reactive Takeaway Banner */}
      <div
        aria-live="polite"
        className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
      >
        <strong className="text-[var(--color-text)]">Takeaway: </strong>
        {active.takeaway}
      </div>
    </div>
  );
}
