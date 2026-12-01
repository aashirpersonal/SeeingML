import { useState } from 'react';

const QUERIES = {
  refund: {
    label: 'Query 1: "What is our Q4 refund window for Pro plans?"',
    question: 'What is our Q4 refund window for Pro plans?',
    closedBook: 'Our Pro plan offers a standard 30-day money-back guarantee from your billing date.',
    closedWhy: 'Hallucinated! The LLM guessed the generic internet average ("30 days") because it has NEVER seen your private Q4 policy handbook!',
    chunks: [
      { source: 'policy_q4_2026.pdf · p.4', score: '0.93', text: 'Effective Oct 1, 2026: Annual Pro subscriptions qualify for a 14-day full refund; monthly renewals are refundable within 48 hours.' },
      { source: 'billing_faq.md · §2', score: '0.86', text: 'Enterprise contracts follow custom SLA terms; self-serve Pro refunds process automatically within 5 business days.' },
    ],
    ragAnswer: 'Under our Q4 2026 policy (policy_q4_2026.pdf, p.4), Annual Pro plans have a 14-day full refund window, while monthly renewals are refundable within 48 hours.',
  },
  err: {
    label: 'Query 2: "Why did Checkout throw Error ERR_5092?"',
    question: 'Why did Checkout throw Error ERR_5092?',
    closedBook: 'Error ERR_5092 usually indicates a temporary browser cache issue or an expired SSL certificate. Try clearing cookies.',
    closedWhy: 'Confident fake advice! ERR_5092 is an internal error code unique to your own microservice, completely absent from public internet pretraining!',
    chunks: [
      { source: 'runbook_payments.md · #err5092', score: '0.96', text: 'ERR_5092: Raised when Stripe idempotency_key expires (> 24h) during retry queue replay. Fix: rotate key and re-enqueue.' },
      { source: 'changelog_v4.2.md', score: '0.81', text: 'Added automatic alert on ERR_5092 spikes after webhook timeout increases.' },
    ],
    ragAnswer: 'ERR_5092 means the Stripe idempotency_key expired (> 24 hours) during retry replay (runbook_payments.md). Rotate the idempotency key and re-enqueue the job.',
  },
} as const;

export function RagPipelineLab() {
  const [qKey, setQKey] = useState<'refund' | 'err'>('refund');
  const [ragOn, setRagOn] = useState(true);
  const active = QUERIES[qKey];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className={`h-2 w-2 rounded-full ${ragOn ? 'bg-[#4aaa80]' : 'bg-[#c45c5c]'}`} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Closed-Book Guessing vs. Open-Book RAG Pipeline
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle RAG retrieval">
          <button
            type="button"
            aria-pressed={!ragOn}
            onClick={() => setRagOn(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !ragOn ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Closed-Book LLM
          </button>
          <button
            type="button"
            aria-pressed={ragOn}
            onClick={() => setRagOn(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              ragOn ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            RAG (Open-Book)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 flex flex-wrap gap-2" role="group" aria-label="Choose company question">
          {(['refund', 'err'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={qKey === k}
              onClick={() => setQKey(k)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                qKey === k
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
              }`}
            >
              {QUERIES[k].label}
            </button>
          ))}
        </div>

        {ragOn && (
          <div className="mb-3 rounded-[var(--radius-lg)] border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] p-3.5 text-xs">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
              Step 1: Top-2 Chunks Retrieved From Vector + Keyword Index &amp; Pasted Into Prompt
            </span>
            <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {active.chunks.map((c) => (
                <div key={c.source} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5">
                  <div className="flex justify-between font-mono text-[10px] text-[var(--color-accent-text)]">
                    <strong>{c.source}</strong>
                    <span>sim {c.score}</span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-[var(--color-text-muted)]">{c.text}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className={`rounded-[var(--radius-lg)] border p-4 text-xs leading-relaxed ${ragOn ? 'border-[#4aaa80]/50 bg-[#4aaa80]/10' : 'border-[#c45c5c]/50 bg-[#c45c5c]/10'}`}>
          <span className={`block text-[10px] font-semibold uppercase tracking-wider ${ragOn ? 'text-[var(--color-domain-4)]' : 'text-[#c45c5c]'}`}>
            {ragOn ? 'Step 2: Grounded RAG Reply (Verified + Cited!)' : 'Closed-Book Reply (Guessing From Pretraining Memory!)'}
          </span>
          <p className="mt-1.5 text-sm font-medium text-[var(--color-text)]">
            "{ragOn ? active.ragAnswer : active.closedBook}"
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            {ragOn
              ? 'Notice we did NOT change a single LLM weight! Simply pasting the 2 retrieved chunks into the prompt turned a guessing machine into an accurate, cited company assistant.'
              : active.closedWhy}
          </p>
        </div>
      </div>
    </div>
  );
}
