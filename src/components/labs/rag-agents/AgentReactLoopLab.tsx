import { useState } from 'react';

const AGENT_STEPS = [
  {
    phase: 'Goal',
    badge: 'User Request',
    color: 'var(--color-accent)',
    content: '"Find the cheapest nonstop flight from London to Berlin next Tuesday if my calendar is free after 10am."',
    detail: 'Unlike a single chat turn, an AI Agent receives a goal AND a JSON menu of executable tools (check_calendar, search_flights, draft_booking) inside a loop.',
  },
  {
    phase: 'Turn 1: Thought + Action',
    badge: 'LLM Calls Tool #1',
    color: '#d4904a',
    content: 'Thought: First I must verify whether Tuesday has any conflicts after 10:00.\nTool Call: check_calendar(date="2026-12-08")',
    detail: 'The LLM does NOT guess your schedule! It emits a structured JSON tool call which your runtime app executes safely.',
  },
  {
    phase: 'Turn 1: Observation',
    badge: 'Tool Result Returned',
    color: '#4aadbd',
    content: 'Observation: {"busy": ["09:00-09:45 Standup"], "free_after": "10:00"}',
    detail: 'Your application feeds the real JSON observation right back into the LLM\'s prompt so it can reason about what to do next.',
  },
  {
    phase: 'Turn 2: Thought + Action',
    badge: 'LLM Calls Tool #2',
    color: '#d4904a',
    content: 'Thought: Calendar is clear after 10:00! Now search nonstop Tuesday flights departing >= 10:00.\nTool Call: search_flights(from="LON", to="BER", date="2026-12-08", nonstop=true)',
    detail: 'Notice how the agent dynamically used Tool #1\'s output ("free after 10:00") to construct the exact arguments for Tool #2!',
  },
  {
    phase: 'Turn 2: Final Grounded Answer',
    badge: 'Human Approval Gate',
    color: '#4aaa80',
    content: 'Observation: [{"airline": "EasyJet", "depart": "11:30", "price": "£89"}]\nFinal Reply: "You are free after 9:45am Standup. The cheapest nonstop flight is EasyJet 11:30 for £89. Would you like me to book it?"',
    detail: 'Read-only lookups ran autonomously, while charging a credit card pauses cleanly at a Human-in-the-Loop approval gate!',
  },
] as const;

export function AgentReactLoopLab() {
  const [step, setStep] = useState(0);
  const cur = AGENT_STEPS[step];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: cur.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Step Through a ReAct AI Agent Loop (Think → Act → Observe)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
          Step {step + 1} of {AGENT_STEPS.length}
        </span>
      </div>

      <div className="p-5">
        {/* Progress step pills */}
        <div className="mb-4 flex flex-wrap gap-1.5" role="group" aria-label="Jump to agent step">
          {AGENT_STEPS.map((s, idx) => (
            <button
              key={s.phase}
              type="button"
              aria-pressed={step === idx}
              onClick={() => setStep(idx)}
              className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 text-[11px] font-semibold transition-colors ${
                step === idx
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : idx < step
                    ? 'border-[#4aaa80]/50 bg-[#4aaa80]/15 text-[var(--color-domain-4)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
              }`}
            >
              {idx + 1}. {s.phase}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <span
            className="inline-block rounded-full px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white"
            style={{ background: cur.color }}
          >
            {cur.badge}
          </span>
          <pre className="mt-2.5 whitespace-pre-wrap rounded-[var(--radius-md)] bg-[var(--color-bg-elevated)] p-3 font-mono text-xs leading-relaxed text-[var(--color-text)]">
            {cur.content}
          </pre>
          <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
            {cur.detail}
          </p>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            disabled={step === 0}
            onClick={() => setStep((s) => Math.max(0, s - 1))}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
          >
            ← Back
          </button>
          <button
            type="button"
            onClick={() => setStep((s) => (s + 1) % AGENT_STEPS.length)}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
          >
            {step === AGENT_STEPS.length - 1 ? 'Restart Agent Loop' : 'Next Agent Step →'}
          </button>
        </div>
      </div>
    </div>
  );
}
