import { useState } from 'react';

type StageId = 'pretrain' | 'sft' | 'rlhf';

interface StageConfig {
  id: StageId;
  stepNum: number;
  stepLabel: string;
  pillTitle: string;
  fullName: string;
  dataScale: string;
  statusBadge: string;
  goal: string;
  output: string;
  takeaway: string;
  colorVar: string;
}

const STAGES: readonly StageConfig[] = [
  {
    id: 'pretrain',
    stepNum: 1,
    stepLabel: 'Stage 1 of 3',
    pillTitle: '1. Raw Autocomplete (Base)',
    fullName: 'Pretraining (Raw Base Model)',
    dataScale: 'Text and code split into tokens',
    statusBadge: 'Continues a worksheet',
    goal: 'Predict the next token across a large collection of examples.',
    output: '2. Explain magnetism to a 10-year-old. 3. Explain friction to a 10-year-old. (Science Worksheet, Page 4)',
    takeaway: 'Continuing a worksheet fits the pattern in the text but misses the request. What would an example of a helpful answer teach?',
    colorVar: 'var(--color-domain-5)',
  },
  {
    id: 'sft',
    stepNum: 2,
    stepLabel: 'Stage 2 of 3',
    pillTitle: '2. Q&A Coaching (SFT)',
    fullName: 'Supervised Fine-Tuning (SFT)',
    dataScale: 'Examples of instructions paired with useful replies',
    statusBadge: 'Answers the question',
    goal: 'Show clean question-and-answer examples so the model stops autocompleting worksheets and replies directly.',
    output: 'Gravity is a force of attraction between objects with mass. Earth has a very large mass, which pulls objects near its surface downward toward its center.',
    takeaway: 'The reply now addresses gravity directly. Which phrase would you change for a younger reader?',
    colorVar: 'var(--color-domain-3)',
  },
  {
    id: 'rlhf',
    stepNum: 3,
    stepLabel: 'Stage 3 of 3',
    pillTitle: '3. Taste & Safety (Alignment)',
    fullName: 'Alignment (RLHF / DPO / Reasoning RL)',
    dataScale: 'Human preference pairs (Good > Bad) + auto-graded math/code tests',
    statusBadge: 'Uses a familiar example',
    goal: 'Sharpen warmth, honesty, safety, and careful reasoning by rewarding better answers over weaker ones.',
    output: 'When you jump, what brings you back down? Gravity. You and Earth pull on each other. Earth has so much more mass than you that you can see yourself fall, but you cannot see Earth move toward you.',
    takeaway: 'Both replies explain attraction. The new reply starts with an experience a child can picture. Preference training can encourage that choice when reviewers favor it.',
    colorVar: 'var(--color-domain-4)',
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
          className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1.5 text-xs font-semibold text-[var(--color-bg)] transition-opacity hover:opacity-90"
        >
          {isLast ? 'Replay From Stage 1' : `Next Stage: ${nextStage.pillTitle.slice(3)} ->`}
        </button>
      </div>

      <div className="p-4 sm:p-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          One prompt, three illustrative replies. Compare what each example gets right about gravity and how well it speaks to a ten-year-old.
        </p>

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
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                <span className="flex items-center justify-between gap-1 font-mono text-[10px]">
                  <span>{stage.stepLabel}</span>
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
              className="rounded-full px-2.5 py-0.5 font-sans text-[11px] font-semibold text-[var(--color-bg)]"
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
              Example reply after {active.fullName}
            </div>
            <div className="mt-1.5 text-sm font-medium leading-relaxed text-[var(--color-text)]">
              &quot;{active.output}&quot;
            </div>
          </div>

          {selectedIdx > 0 && (
            <div className="mt-3 border-l-4 pl-3.5" style={{ borderColor: STAGES[selectedIdx - 1].colorVar }}>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Previous example · {STAGES[selectedIdx - 1].fullName}
              </div>
              <p className="m-0 mt-1 text-xs text-[var(--color-text-muted)]">“{STAGES[selectedIdx - 1].output}”</p>
            </div>
          )}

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
