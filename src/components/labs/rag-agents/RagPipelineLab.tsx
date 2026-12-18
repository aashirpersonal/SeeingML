import { useState } from 'react';

const QUERIES = {
  refund: {
    shortLabel: 'Query 1: Q4 Refund Policy',
    question: 'What is our Q4 refund window for Pro plans?',
    closedBook:
      'Our Pro plan offers a standard 30-day money-back guarantee from your billing date.',
    closedWhy:
      'Confident guess, wrong policy! The AI guessed the generic internet average ("30 days") because it has never seen your private Q4 company handbook.',
    chunks: [
      {
        source: 'policy_q4_2026.pdf · p.4',
        match: '93% match',
        text: 'Effective Oct 1, 2026: Annual Pro subscriptions qualify for a 14-day full refund; monthly renewals are refundable within 48 hours.',
      },
      {
        source: 'billing_faq.md · Section 2',
        match: '86% match',
        text: 'Enterprise contracts follow custom terms; self-serve Pro refunds process automatically within 5 business days.',
      },
    ],
    ragAnswer:
      'Under our Q4 2026 policy (policy_q4_2026.pdf, p.4), Annual Pro plans have a 14-day full refund window, while monthly renewals are refundable within 48 hours.',
    ragTakeaway:
      'RAG fixed the hallucination without changing a single neural weight! Pasting those 2 handbook paragraphs into the prompt turned a guessing machine into an accurate, cited assistant.',
  },
  invoice: {
    shortLabel: 'Query 2: Invoice Error INV-402',
    question: 'What does Error Code INV-402 mean on a customer invoice?',
    closedBook:
      'Error Code INV-402 usually means a website payment timeout or a declined debit card. Ask the customer to refresh their browser.',
    closedWhy:
      'Confident fake advice! INV-402 is a private billing code from your own company handbook, completely absent from public internet training data.',
    chunks: [
      {
        source: 'billing_handbook.pdf · p.12',
        match: '96% match',
        text: 'Error Code INV-402: Shown when a customer invoice over $1,000 is missing a valid tax ID. Fix: ask the customer to add their tax ID in the Billing Portal and click Re-issue Invoice.',
      },
      {
        source: 'support_macros.md · Invoices',
        match: '84% match',
        text: 'Invoice codes INV-400 to INV-410 never require re-charging the customer card; clicking Re-issue updates the PDF automatically.',
      },
    ],
    ragAnswer:
      'According to billing_handbook.pdf (p.12), Error Code INV-402 means an invoice over $1,000 is missing a valid tax ID. Have the customer add their tax ID in the Billing Portal and click Re-issue Invoice (no card re-charge needed).',
    ragTakeaway:
      'Even for a private internal code the AI had never seen before, RAG pulled the exact handbook page and answered accurately with a verifiable citation.',
  },
} as const;

type QueryKey = keyof typeof QUERIES;

export function RagPipelineLab() {
  const [qKey, setQKey] = useState<QueryKey>('refund');
  const [ragOn, setRagOn] = useState(false);
  const active = QUERIES[qKey];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ background: ragOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Closed-Book Guessing vs. Open-Book RAG
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose Closed-Book or Open-Book RAG mode"
        >
          <button
            type="button"
            aria-pressed={!ragOn}
            onClick={() => setRagOn(false)}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-semibold transition-colors ${
              !ragOn
                ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Closed-Book (No RAG)
          </button>
          <button
            type="button"
            aria-pressed={ragOn}
            onClick={() => setRagOn(true)}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-semibold transition-colors ${
              ragOn
                ? 'bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            RAG (Open-Book)
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {/* Step 1: Pick question */}
        <div className="mb-4 flex flex-wrap items-center gap-2" role="group" aria-label="Choose a company question">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
            Ask:
          </span>
          {(['refund', 'invoice'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={qKey === k}
              onClick={() => setQKey(k)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                qKey === k
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {QUERIES[k].shortLabel}
            </button>
          ))}
        </div>

        {/* Visual Pipeline Strip */}
        <div
          className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3"
          aria-label="Live RAG pipeline status"
        >
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2.5 text-xs">
            <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]">
              1. User Question
            </div>
            <div className="mt-1 font-medium text-[var(--color-text)]">"{active.question}"</div>
          </div>

          <div
            className="rounded-[var(--radius-md)] border px-3 py-2.5 text-xs transition-colors"
            style={{
              borderColor: ragOn ? 'var(--color-accent)' : 'var(--color-border-subtle)',
              backgroundColor: ragOn
                ? 'var(--color-accent-subtle)'
                : 'var(--color-bg-elevated)',
            }}
          >
            <div
              className="text-[10px] font-bold uppercase tracking-wider"
              style={{ color: ragOn ? 'var(--color-accent-text)' : 'var(--color-text-muted)' }}
            >
              2. Handbook Search
            </div>
            <div className="mt-1 font-medium text-[var(--color-text)]">
              {ragOn
                ? 'Active: Found 2 matching policy cards'
                : 'Turned OFF: No company docs searched'}
            </div>
          </div>

          <div
            className="rounded-[var(--radius-md)] border px-3 py-2.5 text-xs transition-colors"
            style={{
              borderColor: ragOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
              backgroundColor: ragOn
                ? 'color-mix(in srgb, var(--color-domain-4) 12%, transparent)'
                : 'color-mix(in srgb, var(--color-domain-6) 12%, transparent)',
            }}
          >
            <div
              className="text-[10px] font-bold uppercase tracking-wider"
              style={{ color: ragOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              3. AI Response
            </div>
            <div className="mt-1 font-medium text-[var(--color-text)]">
              {ragOn ? 'Grounded + Cited from Handbook' : 'Guessing from Old Memory (Wrong!)'}
            </div>
          </div>
        </div>

        {/* Retrieved Chunks Panel (visible when RAG is ON; dimmed placeholder when OFF) */}
        {ragOn ? (
          <div className="mb-3 rounded-[var(--radius-lg)] border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] p-3.5 text-xs">
            <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--color-accent-text)]">
              Retrieved Evidence Pasted Into Prompt (Top 2 Handbook Paragraphs)
            </div>
            <div className="mt-2 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              {active.chunks.map((c) => (
                <div
                  key={c.source}
                  className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className="font-mono font-semibold text-[var(--color-accent-text)]">
                      {c.source}
                    </span>
                    <span
                      className="rounded-full px-2 py-0.5 text-[10px] font-bold"
                      style={{
                        backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 16%, transparent)',
                        color: 'var(--color-domain-4)',
                      }}
                    >
                      {c.match}
                    </span>
                  </div>
                  <div className="mt-1.5 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
                    {c.text}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-lg)] border border-dashed border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-3 text-xs">
            <div className="text-[var(--color-text-muted)]">
              <strong className="text-[var(--color-text)]">No documents attached.</strong> The AI is taking a closed-book test right now.
            </div>
            <button
              type="button"
              onClick={() => setRagOn(true)}
              className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-domain-4)] px-3 py-1 text-xs font-semibold text-[var(--color-bg)] transition-opacity hover:opacity-90"
            >
              Turn ON RAG (Open-Book) →
            </button>
          </div>
        )}

        {/* Answer Card */}
        <div
          className="rounded-[var(--radius-lg)] border p-4 text-xs leading-relaxed transition-colors"
          style={{
            borderColor: ragOn
              ? 'color-mix(in srgb, var(--color-domain-4) 55%, transparent)'
              : 'color-mix(in srgb, var(--color-domain-6) 55%, transparent)',
            backgroundColor: ragOn
              ? 'color-mix(in srgb, var(--color-domain-4) 10%, transparent)'
              : 'color-mix(in srgb, var(--color-domain-6) 10%, transparent)',
          }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span
              className="text-[10px] font-bold uppercase tracking-wider"
              style={{ color: ragOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              {ragOn
                ? 'Open-Book RAG Reply (Verified + Cited)'
                : 'Closed-Book Reply (Confident Hallucination!)'}
            </span>
            <span
              className="rounded-full px-2 py-0.5 text-[10px] font-bold text-[var(--color-bg)]"
              style={{ background: ragOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            >
              {ragOn ? 'Accurate' : 'Wrong Guess'}
            </span>
          </div>

          <div className="mt-2 text-sm font-medium leading-relaxed text-[var(--color-text)]">
            "{ragOn ? active.ragAnswer : active.closedBook}"
          </div>

          <div
            aria-live="polite"
            className="mt-2.5 border-t border-[var(--color-border-subtle)] pt-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
          >
            {ragOn ? active.ragTakeaway : active.closedWhy}
          </div>
        </div>
      </div>
    </div>
  );
}
