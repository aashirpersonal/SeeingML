import { useState } from 'react';

type ActiveNode = 'none' | 'think-act' | 'observe' | 'done';
type BookingDecision = 'pending' | 'approved' | 'canceled';

interface StepData {
  phase: string;
  badge: string;
  colorVar: string;
  activeNode: ActiveNode;
  thought?: string;
  cardTitle: string;
  cardSubtitle: string;
  cardItems: ReadonlyArray<{ label: string; value: string }>;
  finalReply?: string;
  rawJson: string;
  detail: string;
}

const AGENT_STEPS: ReadonlyArray<StepData> = [
  {
    phase: 'Goal',
    badge: 'User Request',
    colorVar: 'var(--color-accent)',
    activeNode: 'none',
    cardTitle: 'Goal Handed to the Agent',
    cardSubtitle: 'Tools on the menu: Calendar Check, Flight Search, Book Flight (Approval Required)',
    cardItems: [
      {
        label: 'Request',
        value:
          '"Find the cheapest nonstop flight from London to Berlin next Tuesday if my calendar is free after 10:00 AM."',
      },
      { label: 'Allowed Read Tools', value: 'Calendar Check, Flight Search' },
      { label: 'Locked Write Tool', value: 'Book Flight (requires human click)' },
    ],
    rawJson: `{
  "goal": "Find cheapest nonstop flight LON->BER next Tuesday if free after 10:00",
  "available_tools": ["check_calendar", "search_flights", "book_flight (approval_required)"]
}`,
    detail:
      'Unlike a normal chat turn, an AI Agent receives both a goal and a menu of approved tools inside a repeating loop.',
  },
  {
    phase: 'Turn 1: Think + Use Tool',
    badge: 'Agent Calls Tool #1',
    colorVar: 'var(--color-domain-5)',
    activeNode: 'think-act',
    thought:
      'First I must check whether Tuesday (Dec 8) has any meetings after 10:00 AM before searching for flights.',
    cardTitle: 'Tool Request · Calendar Check',
    cardSubtitle: 'LLM writes a structured request card; your app runs the real calendar tool',
    cardItems: [
      { label: 'Tool Requested', value: 'Calendar Check' },
      { label: 'Date', value: 'Tue, Dec 8, 2026' },
      { label: 'Permission Level', value: 'Read-only (auto-approved)' },
    ],
    rawJson: `{
  "thought": "Verify whether Tuesday has conflicts after 10:00 AM.",
  "tool_call": {
    "name": "check_calendar",
    "arguments": { "date": "2026-12-08" }
  }
}`,
    detail:
      'The AI does NOT guess your schedule! It fills out a clean tool request card and hands it to your application.',
  },
  {
    phase: 'Turn 1: Read Result',
    badge: 'Tool Result Returned',
    colorVar: 'var(--color-domain-3)',
    activeNode: 'observe',
    cardTitle: 'Calendar Result · Tue, Dec 8',
    cardSubtitle: 'Real live calendar data handed back into the agent loop',
    cardItems: [
      { label: 'Busy', value: '9:00 AM to 9:45 AM (Team Standup)' },
      { label: 'Status', value: 'Free after 10:00 AM' },
    ],
    rawJson: `{
  "tool_result": "check_calendar",
  "busy": ["09:00 to 09:45 Team Standup"],
  "free_after": "10:00"
}`,
    detail:
      'Your app feeds this real observation straight back to the AI, looping back to Step 1 (Think) with fresh facts.',
  },
  {
    phase: 'Turn 2: Think + Use Tool',
    badge: 'Agent Calls Tool #2',
    colorVar: 'var(--color-domain-5)',
    activeNode: 'think-act',
    thought:
      'The calendar is clear after 10:00 AM! Now I can search for nonstop London to Berlin flights departing at or after 10:00 AM.',
    cardTitle: 'Tool Request · Flight Search',
    cardSubtitle: 'Uses the verified calendar result to fill out the flight search',
    cardItems: [
      { label: 'Route', value: 'London (LON) → Berlin (BER)' },
      { label: 'Date & Window', value: 'Tue, Dec 8 · Depart 10:00 AM or later' },
      { label: 'Filter', value: 'Nonstop only' },
    ],
    rawJson: `{
  "thought": "Calendar is clear after 10:00 AM. Search nonstop flights.",
  "tool_call": {
    "name": "search_flights",
    "arguments": {
      "from": "LON",
      "to": "BER",
      "date": "2026-12-08",
      "depart_after": "10:00",
      "nonstop": true
    }
  }
}`,
    detail:
      'Notice how the agent dynamically chained Tool #1\'s result ("free after 10:00 AM") straight into Tool #2!',
  },
  {
    phase: 'Turn 2: Approval Gate',
    badge: 'Human Approval Gate',
    colorVar: 'var(--color-domain-4)',
    activeNode: 'done',
    cardTitle: 'Flight Search Result · Best Match Found',
    cardSubtitle: 'Read-only search finished; spending money pauses for your decision',
    cardItems: [
      { label: 'Airline', value: 'EasyJet (Nonstop)' },
      { label: 'Departure', value: 'Tue, Dec 8 at 11:30 AM' },
      { label: 'Total Price', value: '£89' },
    ],
    finalReply:
      'You are free right after your 9:45 AM Standup. The cheapest nonstop flight is EasyJet at 11:30 AM for £89. Would you like me to book it?',
    rawJson: `{
  "tool_result": "search_flights",
  "matches": [{ "airline": "EasyJet", "depart": "11:30", "nonstop": true, "price": "£89" }],
  "pending_write_tool": { "name": "book_flight", "requires_human_approval": true }
}`,
    detail:
      'Read-only lookups ran smoothly on their own, while charging a credit card pauses at a Human-in-the-Loop approval gate. Try clicking Approve or Cancel above!',
  },
];

export function AgentReactLoopLab() {
  const [step, setStep] = useState(0);
  const [showRawJson, setShowRawJson] = useState(false);
  const [bookingDecision, setBookingDecision] = useState<BookingDecision>('pending');

  const cur = AGENT_STEPS[step];

  const goToStep = (nextStep: number) => {
    setStep(nextStep);
    if (nextStep !== AGENT_STEPS.length - 1) {
      setBookingDecision('pending');
    }
  };

  const isThinkActive = cur.activeNode === 'think-act';
  const isToolActive = cur.activeNode === 'think-act';
  const isResultActive = cur.activeNode === 'observe' || cur.activeNode === 'done';

  const liveTakeaway =
    step === AGENT_STEPS.length - 1 && bookingDecision === 'approved'
      ? 'Approved! Your explicit click unlocked the write tool safely, booking EasyJet 11:30 AM for £89 with zero guesswork.'
      : step === AGENT_STEPS.length - 1 && bookingDecision === 'canceled'
        ? 'Canceled cleanly! No credit card was charged, proving why locking write tools behind human sign-off keeps real-world agents safe.'
        : cur.detail;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ background: cur.colorVar }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: ReAct AI Agent Loop (Think → Use Tool → Read Result)
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            aria-pressed={showRawJson}
            onClick={() => setShowRawJson((v) => !v)}
            className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-0.5 font-mono text-[11px] font-medium transition-colors ${
              showRawJson
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            {showRawJson ? 'Hide raw JSON' : 'Show raw JSON'}
          </button>
          <span className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
            Step {step + 1} / {AGENT_STEPS.length}
          </span>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {/* 3-Node Visual ReAct Loop Indicator */}
        <div
          className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3"
          aria-label="ReAct 3-step loop diagram"
        >
          <div className="grid grid-cols-3 items-center gap-1.5 sm:gap-2">
            {/* Node 1: Think */}
            <div
              className="rounded-[var(--radius-md)] border px-2 py-2 text-center transition-all"
              style={{
                borderColor: isThinkActive
                  ? 'var(--color-domain-5)'
                  : 'var(--color-border-subtle)',
                backgroundColor: isThinkActive
                  ? 'color-mix(in srgb, var(--color-domain-5) 16%, transparent)'
                  : 'var(--color-bg-elevated)',
              }}
            >
              <div
                className="text-[11px] font-bold"
                style={{
                  color: isThinkActive ? 'var(--color-domain-5)' : 'var(--color-text-muted)',
                }}
              >
                1. Think
              </div>
              <div className="mt-0.5 text-[10px] text-[var(--color-text-subtle)]">
                Plan next move
              </div>
            </div>

            {/* Node 2: Use Tool */}
            <div
              className="rounded-[var(--radius-md)] border px-2 py-2 text-center transition-all"
              style={{
                borderColor: isToolActive
                  ? 'var(--color-domain-5)'
                  : 'var(--color-border-subtle)',
                backgroundColor: isToolActive
                  ? 'color-mix(in srgb, var(--color-domain-5) 16%, transparent)'
                  : 'var(--color-bg-elevated)',
              }}
            >
              <div
                className="text-[11px] font-bold"
                style={{
                  color: isToolActive ? 'var(--color-domain-5)' : 'var(--color-text-muted)',
                }}
              >
                2. Use Tool
              </div>
              <div className="mt-0.5 text-[10px] text-[var(--color-text-subtle)]">
                App runs safely
              </div>
            </div>

            {/* Node 3: Read Result */}
            <div
              className="rounded-[var(--radius-md)] border px-2 py-2 text-center transition-all"
              style={{
                borderColor: isResultActive
                  ? cur.activeNode === 'done'
                    ? 'var(--color-domain-4)'
                    : 'var(--color-domain-3)'
                  : 'var(--color-border-subtle)',
                backgroundColor: isResultActive
                  ? cur.activeNode === 'done'
                    ? 'color-mix(in srgb, var(--color-domain-4) 16%, transparent)'
                    : 'color-mix(in srgb, var(--color-domain-3) 16%, transparent)'
                  : 'var(--color-bg-elevated)',
              }}
            >
              <div
                className="text-[11px] font-bold"
                style={{
                  color: isResultActive
                    ? cur.activeNode === 'done'
                      ? 'var(--color-domain-4)'
                      : 'var(--color-domain-3)'
                    : 'var(--color-text-muted)',
                }}
              >
                3. Read Result
              </div>
              <div className="mt-0.5 text-[10px] text-[var(--color-text-subtle)]">
                {cur.activeNode === 'done' ? 'Ready to reply!' : 'Feed facts back'}
              </div>
            </div>
          </div>

          <div className="mt-2 flex items-center justify-center gap-2 text-[10px] font-medium text-[var(--color-text-subtle)]">
            <span
              className="rounded-full px-2 py-0.5"
              style={{
                backgroundColor:
                  cur.activeNode === 'observe'
                    ? 'color-mix(in srgb, var(--color-domain-3) 18%, transparent)'
                    : 'var(--color-bg-elevated)',
                color:
                  cur.activeNode === 'observe'
                    ? 'var(--color-domain-3)'
                    : 'var(--color-text-subtle)',
              }}
            >
              {cur.activeNode === 'none'
                ? 'Waiting to start loop → Click "Next Agent Step"'
                : cur.activeNode === 'observe'
                  ? '↺ Loop feeds real Calendar Result back into Step 1 (Think)!'
                  : cur.activeNode === 'done'
                    ? '✓ Enough verified facts collected → Paused at Human Approval Gate'
                    : 'Think → Use Tool → Waiting for app to return live result...'}
            </span>
          </div>
        </div>

        {/* Step Navigation Pills */}
        <div className="mb-4 flex flex-wrap gap-1.5" role="group" aria-label="Jump to agent step">
          {AGENT_STEPS.map((s, idx) => (
            <button
              key={s.phase}
              type="button"
              aria-pressed={step === idx}
              onClick={() => goToStep(idx)}
              className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-0.5 text-[11px] font-semibold transition-colors ${
                step === idx
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : idx < step
                    ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {idx + 1}. {s.phase}
            </button>
          ))}
        </div>

        {/* Main Human-Readable Step Card */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span
              className="inline-block rounded-full px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-white"
              style={{ background: cur.colorVar }}
            >
              {cur.badge}
            </span>
            <span className="text-[11px] text-[var(--color-text-subtle)]">{cur.cardSubtitle}</span>
          </div>

          {/* Agent Thought Bubble (when present) */}
          {cur.thought && (
            <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3 py-2.5 text-xs">
              <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-domain-5)]">
                Agent Thought:
              </span>
              <div className="mt-1 italic leading-relaxed text-[var(--color-text)]">
                "{cur.thought}"
              </div>
            </div>
          )}

          {/* Clean Structured Card */}
          <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-3.5 text-xs">
            <div className="font-semibold text-[var(--color-text)]">{cur.cardTitle}</div>
            <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {cur.cardItems.map((item) => (
                <div
                  key={item.label}
                  className="rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2.5 py-2"
                >
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    {item.label}
                  </div>
                  <div className="mt-0.5 font-medium text-[var(--color-text)]">{item.value}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Step 5 Final Reply & Interactive Approval Gate */}
          {cur.finalReply && (
            <div
              className="mt-3 rounded-[var(--radius-md)] border p-3.5 text-xs"
              style={{
                borderColor: 'color-mix(in srgb, var(--color-domain-4) 55%, transparent)',
                backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 10%, transparent)',
              }}
            >
              <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
                Agent Reply to User
              </div>
              <div className="mt-1 text-sm font-medium leading-relaxed text-[var(--color-text)]">
                "{cur.finalReply}"
              </div>

              {/* Interactive Approval Controls */}
              <div className="mt-3 border-t border-[var(--color-border-subtle)] pt-3">
                {bookingDecision === 'pending' ? (
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setBookingDecision('approved')}
                      className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-domain-4)] px-3.5 py-1.5 text-xs font-semibold text-white transition-opacity hover:opacity-90"
                    >
                      Approve Booking (£89)
                    </button>
                    <button
                      type="button"
                      onClick={() => setBookingDecision('canceled')}
                      className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-6)] bg-[var(--color-bg)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-domain-6)] transition-colors hover:bg-[var(--color-bg-elevated)]"
                    >
                      Cancel
                    </button>
                    <span className="text-[11px] text-[var(--color-text-muted)]">
                      Action paused until you decide!
                    </span>
                  </div>
                ) : bookingDecision === 'approved' ? (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--color-domain-4)] bg-[var(--color-bg)] px-3 py-2">
                    <div className="font-semibold text-[var(--color-domain-4)]">
                      ✓ Booking Confirmed! EasyJet 11:30 AM (London → Berlin, Dec 8) booked for £89.
                    </div>
                    <button
                      type="button"
                      onClick={() => setBookingDecision('pending')}
                      className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] px-2 py-0.5 text-[11px] text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                    >
                      Try again
                    </button>
                  </div>
                ) : (
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--color-domain-5)] bg-[var(--color-bg)] px-3 py-2">
                    <div className="font-semibold text-[var(--color-domain-5)]">
                      Booking Canceled. No payment was made and the agent stopped safely.
                    </div>
                    <button
                      type="button"
                      onClick={() => setBookingDecision('pending')}
                      className="min-h-[28px] cursor-pointer rounded border border-[var(--color-border)] px-2 py-0.5 text-[11px] text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                    >
                      Try again
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Optional Raw JSON Drawer */}
          {showRawJson && (
            <div className="mt-3">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Under the hood (Raw JSON sent between LLM &amp; App)
              </div>
              <pre className="overflow-x-auto whitespace-pre-wrap rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] p-3 font-mono text-[11px] leading-relaxed text-[var(--color-text)]">
                {cur.rawJson}
              </pre>
            </div>
          )}

          {/* Reactive Takeaway */}
          <div
            aria-live="polite"
            className="mt-3 border-t border-[var(--color-border-subtle)] pt-3 text-xs leading-relaxed text-[var(--color-text-muted)]"
          >
            {liveTakeaway}
          </div>
        </div>

        {/* Bottom Prev/Next Navigation */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            disabled={step === 0}
            onClick={() => goToStep(Math.max(0, step - 1))}
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
          >
            ← Back
          </button>
          <button
            type="button"
            onClick={() => goToStep((step + 1) % AGENT_STEPS.length)}
            className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
          >
            {step === AGENT_STEPS.length - 1 ? 'Restart Agent Loop' : 'Next Agent Step →'}
          </button>
        </div>
      </div>
    </div>
  );
}
