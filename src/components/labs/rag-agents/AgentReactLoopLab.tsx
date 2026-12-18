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
    cardSubtitle: 'The agent can check the calendar and search flights. Booking requires approval.',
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
      'The agent starts with a goal and a set of permitted tools. Each result helps it choose the next action.',
  },
  {
    phase: 'Turn 1: Think + Use Tool',
    badge: 'Agent Calls Tool #1',
    colorVar: 'var(--color-domain-5)',
    activeNode: 'think-act',
    thought:
      'First I must check whether Tuesday (Dec 8) has any meetings after 10:00 AM before searching for flights.',
    cardTitle: 'Tool Request · Calendar Check',
    cardSubtitle: 'The model prepares a structured request for the app to run.',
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
    detail: 'The app checks the requested date and permissions before it runs the calendar tool.',
  },
  {
    phase: 'Turn 1: Read Result',
    badge: 'Tool Result Returned',
    colorVar: 'var(--color-domain-3)',
    activeNode: 'observe',
    cardTitle: 'Calendar Result · Tue, Dec 8',
    cardSubtitle: 'The app sends the calendar result back to the agent.',
    cardItems: [
      { label: 'Busy', value: '9:00 AM to 9:45 AM (Team Standup)' },
      { label: 'Status', value: 'Free after 10:00 AM' },
    ],
    rawJson: `{
  "tool_result": "check_calendar",
  "busy": ["09:00 to 09:45 Team Standup"],
  "free_after": "10:00"
}`,
    detail: 'The meeting ends at 9:45 AM, so the agent can now look for departures after 10:00 AM.',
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
      'The search uses the calendar result to set the earliest departure time. The nonstop filter comes from the original request.',
  },
  {
    phase: 'Turn 2: Approval Gate',
    badge: 'Human Approval Gate',
    colorVar: 'var(--color-domain-4)',
    activeNode: 'done',
    cardTitle: 'Flight Search Result · Best Match Found',
    cardSubtitle: 'The simulation pauses before calling the booking tool.',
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
      'The agent could run read-only searches on its own. Approve or cancel the simulated purchase to see what happens next.',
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

  const isThinking = cur.activeNode === 'think-act';
  const isDone = cur.activeNode === 'done';
  const nodes = [
    { label: '1. Think', hint: 'Plan next move', active: isThinking },
    { label: '2. Use Tool', hint: 'App runs tool', active: isThinking },
    {
      label: '3. Read Result',
      hint: isDone ? 'Ready to reply' : 'Feed facts back',
      active: isDone || cur.activeNode === 'observe',
    },
  ];

  const liveTakeaway =
    bookingDecision === 'approved'
      ? 'Your approval unlocked the booking tool in this simulation. The agent could read flight prices on its own, but only you could authorize the purchase.'
      : bookingDecision === 'canceled'
        ? 'The agent stopped before calling the booking tool. Canceling kept the search results available without making a payment.'
        : cur.detail;

  return (
    <div className="@container my-8 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[13px] leading-[1.45] text-[var(--color-text-muted)]">
      {/* Keep navigation in the same place while the step and JSON change. */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-t-[var(--radius-xl)] border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3 py-2">
        <div className="flex items-center gap-2">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ background: cur.colorVar }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: ReAct AI agent loop
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1 text-xs @min-[20rem]:gap-1.5">
          <span className="font-mono font-semibold text-[var(--color-accent-text)]">
            Step {step + 1}/{AGENT_STEPS.length}
          </span>
          <button
            type="button"
            disabled={step === 0}
            onClick={() => goToStep(Math.max(0, step - 1))}
            className="min-h-9 cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-1 py-1 font-medium text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40 @min-[20rem]:px-2"
          >
            ← Back
          </button>
          <button
            type="button"
            onClick={() => goToStep((step + 1) % AGENT_STEPS.length)}
            className="min-h-9 cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-1 py-1 font-semibold text-[var(--color-bg)] transition-opacity hover:opacity-90 @min-[20rem]:px-2.5"
          >
            {isDone ? 'Restart Agent Loop' : 'Next Agent Step →'}
          </button>
        </div>
      </div>

      <div className="grid gap-2 p-2 @min-[43rem]:px-3">
        <div
          className="grid grid-cols-2 gap-1.5 @min-[40rem]:grid-cols-[0.55fr_1.2fr_1fr_1.2fr_1.1fr]"
          role="group"
          aria-label="Jump to agent step"
        >
          {AGENT_STEPS.map((s, idx) => (
            <button
              key={s.phase}
              type="button"
              aria-pressed={step === idx}
              onClick={() => goToStep(idx)}
              className={`min-h-9 cursor-pointer rounded-[var(--radius-sm)] border px-1.5 py-1 text-xs font-semibold transition-colors last:col-span-2 @min-[40rem]:last:col-span-1 ${
                step === idx
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                  : idx < step
                    ? 'border-[var(--color-domain-4)]/50 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {idx + 1}. {s.phase}
            </button>
          ))}
        </div>

        <div role="group" aria-label="ReAct 3-step loop diagram">
          <div className="grid grid-cols-3 gap-1.5">
            {nodes.map(({ label, hint, active }) => (
              <div
                key={label}
                className="flex flex-col items-center justify-center gap-x-2 rounded-[var(--radius-md)] border px-1 py-1.5 text-center text-xs transition-colors @min-[46rem]:flex-row"
                style={{
                  borderColor: active ? cur.colorVar : 'var(--color-border-subtle)',
                  backgroundColor: active
                    ? `color-mix(in srgb, ${cur.colorVar} 16%, transparent)`
                    : 'var(--color-bg-elevated)',
                }}
              >
                <span
                  className="font-bold"
                  style={{ color: active ? cur.colorVar : 'var(--color-text)' }}
                >
                  {label}
                </span>
                <span>{hint}</span>
              </div>
            ))}
          </div>
          <div className="mt-1 text-center text-xs font-medium">
            {cur.activeNode === 'none'
              ? 'Select Next Agent Step to start the simulated booking.'
              : cur.activeNode === 'observe'
                ? '↺ The calendar result goes back to the agent for its next decision.'
                : isDone
                  ? bookingDecision === 'pending'
                    ? 'The agent has found a flight and needs your approval before booking.'
                    : 'The simulation has ended. Try again to change your decision.'
                  : 'The agent has requested a tool and is waiting for the app to return its result.'}
          </div>
        </div>

        <div className="grid min-w-0 gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2 @min-[43rem]:px-3">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="rounded-full px-2 py-1 text-xs font-semibold text-[var(--color-bg)]"
              style={{ background: cur.colorVar }}
            >
              {cur.badge}
            </span>
            <span className="order-last w-full font-semibold text-[var(--color-text)] @min-[36rem]:order-none @min-[36rem]:w-auto">
              {cur.cardTitle}
            </span>
            <button
              type="button"
              aria-expanded={showRawJson}
              onClick={() => setShowRawJson((v) => !v)}
              className={`ml-auto min-h-8 cursor-pointer rounded-[var(--radius-sm)] border px-2 py-1 font-mono text-xs font-medium transition-colors ${
                showRawJson
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {showRawJson ? 'Hide raw JSON' : 'Show raw JSON'}
            </button>
          </div>
          <div>{cur.cardSubtitle}</div>

          <div
            className={`grid min-w-0 items-start gap-2 ${
              showRawJson ? '@min-[40rem]:grid-cols-2' : ''
            }`}
          >
            <div className="grid min-w-0 gap-2">
              {cur.thought && (
                <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-2 py-2 text-[var(--color-text)]">
                  <strong className="text-[var(--color-domain-5)]">Agent thought</strong>{' '}
                  <em>“{cur.thought}”</em>
                </div>
              )}

              <div className="grid gap-1.5">
                {cur.cardItems.map((item) => (
                  <div
                    key={item.label}
                    className="flex flex-wrap items-baseline justify-between gap-x-2 rounded-[var(--radius-sm)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2 py-1.5"
                  >
                    <span className="text-xs font-semibold">{item.label}</span>
                    <span className="font-medium text-[var(--color-text)]">{item.value}</span>
                  </div>
                ))}
              </div>

              {cur.finalReply && (
                <div
                  className="grid gap-2 rounded-[var(--radius-md)] border p-2"
                  style={{
                    borderColor: 'color-mix(in srgb, var(--color-domain-4) 55%, transparent)',
                    backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 10%, transparent)',
                  }}
                >
                  <div className="text-[var(--color-text)]">
                    <strong className="text-[var(--color-domain-4)]">Agent reply</strong> “
                    {cur.finalReply}”
                  </div>

                  {bookingDecision === 'pending' ? (
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setBookingDecision('approved')}
                        className="min-h-9 cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-domain-4)] px-3 py-1.5 text-xs font-semibold text-[var(--color-bg)] transition-opacity hover:opacity-90"
                      >
                        Approve Booking (£89)
                      </button>
                      <button
                        type="button"
                        onClick={() => setBookingDecision('canceled')}
                        className="min-h-9 cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-6)] bg-[var(--color-bg)] px-3 py-1.5 text-xs font-semibold text-[var(--color-domain-6)] transition-colors hover:bg-[var(--color-bg-elevated)]"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center justify-between gap-2">
                      <strong
                        className={
                          bookingDecision === 'approved'
                            ? 'text-[var(--color-domain-4)]'
                            : 'text-[var(--color-domain-5)]'
                        }
                      >
                        {bookingDecision === 'approved'
                          ? 'Booking confirmed in the simulation. EasyJet, London to Berlin, Dec 8 at 11:30 AM for £89.'
                          : 'Booking canceled. No payment was made.'}
                      </strong>
                      <button
                        type="button"
                        onClick={() => setBookingDecision('pending')}
                        className="min-h-9 shrink-0 cursor-pointer rounded border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-1 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
                      >
                        Try again
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>

            {showRawJson && (
              <div className="min-w-0 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] p-2">
                <div className="mb-1 text-xs font-semibold">
                  Raw JSON between the model and the app
                </div>
                <pre className="m-0 whitespace-pre-wrap font-mono text-xs! leading-[1.45] text-[var(--color-text)] [overflow-wrap:anywhere]">
                  {cur.rawJson}
                </pre>
              </div>
            )}
          </div>

          <div aria-live="polite" className="border-t border-[var(--color-border-subtle)] pt-2">
            {liveTakeaway}
          </div>
        </div>
      </div>
    </div>
  );
}
