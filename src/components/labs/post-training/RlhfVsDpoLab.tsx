import { useState } from 'react';

type MethodId = 'rlhf' | 'dpo' | 'rlvr';

interface MethodConfig {
  id: MethodId;
  tabLabel: string;
  fullName: string;
  era: string;
  accentVar: string;
  roleCount: number;
  roles: string;
  bestFor: string;
  tradeoff: string;
  summaryIdle: string;
  summaryStepped: string;
}

const METHODS: readonly MethodConfig[] = [
  {
    id: 'rlhf',
    tabLabel: '1. Human-Judge RL (RLHF)',
    fullName: 'Human-Judge RL (RLHF / PPO)',
    era: 'ChatGPT era (2022)',
    accentVar: 'var(--color-domain-5)',
    roleCount: 4,
    roles: 'Policy, reference, reward model and value function.',
    bestFor: 'Human judgments about tone, clarity and helpfulness.',
    tradeoff: 'A reward model can favor shortcuts. Check new replies against human preferences.',
    summaryIdle: 'RLHF first trains a separate Judge model from human rankings, then uses that Judge to grade replies while coaching the AI. Click "Run 1 Coaching Step" to watch the Judge nudge Reply A up!',
    summaryStepped: 'The reward model favored A. The illustrated update increases its probability. A real update also depends on the training objective and learning rate.',
  },
  {
    id: 'dpo',
    tabLabel: '2. Direct Pair Nudge (DPO)',
    fullName: 'Direct Pair Nudge (DPO)',
    era: 'Simpler shortcut (2023)',
    accentVar: 'var(--color-domain-4)',
    roleCount: 2,
    roles: 'Policy and reference. Reference scores can be precomputed.',
    bestFor: 'Learning from an existing set of preferred and rejected replies.',
    tradeoff: 'Only learns from the fixed list of Good/Bad pairs you already collected unless you gather new pairs later.',
    summaryIdle: 'DPO throws away the separate Judge model completely! It shows Reply A (Good) and Reply B (Bad) side by side and nudges the AI directly. Click "Run 1 Coaching Step" to see the direct nudge!',
    summaryStepped: 'The preferred reply gains probability here too. DPO uses the relative likelihoods of the pair under the policy and its reference, without fitting a separate reward model.',
  },
  {
    id: 'rlvr',
    tabLabel: '3. Graded reasoning (GRPO)',
    fullName: 'Auto-Graded Practice (Reasoning RL / GRPO)',
    era: 'Thinking models (2024+)',
    accentVar: 'var(--color-accent)',
    roleCount: 2,
    roles: 'Policy and reference, with a separate answer checker.',
    bestFor: 'Math, coding, and logic problems where a computer test can verify the final answer, unlocking step-by-step double-checking.',
    tradeoff: 'An answer checker may miss flawed intermediate steps or fail to capture what people value.',
    summaryIdle: 'Check the four paths yourself first. The grader only checks whether the answer to 17 × 24 is 408. What could it miss?',
    summaryStepped: 'Paths 1 and 3 pass the final-answer check. They gain probability in this illustration. Passing alone would not prove that all the intermediate steps were correct.',
  },
];

const REASONING_PATHS = [
  {
    id: 'p1',
    label: 'Path 1',
    steps: '17 × 20 = 340, plus 17 × 4 = 68 -> 408',
    pass: true,
  },
  {
    id: 'p2',
    label: 'Path 2',
    steps: '17 × 24 = 388 (rushed mental guess)',
    pass: false,
  },
  {
    id: 'p3',
    label: 'Path 3',
    steps: '20 × 24 = 480, minus 3 × 24 (72) -> 408',
    pass: true,
  },
  {
    id: 'p4',
    label: 'Path 4',
    steps: '17 × 20 = 340, plus 24 -> 364',
    pass: false,
  },
] as const;

export function RlhfVsDpoLab() {
  const [selected, setSelected] = useState<MethodId>('rlhf');
  const [stepApplied, setStepApplied] = useState<boolean>(false);

  const active = METHODS.find((m) => m.id === selected) ?? METHODS[0];

  const handleSelect = (id: MethodId) => {
    setSelected(id);
    setStepApplied(false);
  };

  const preferredPct = stepApplied ? 84 : 50;
  const rejectedPct = stepApplied ? 16 : 50;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: active.accentVar }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Three ways to learn from feedback
          </span>
        </div>

        <button
          type="button"
          aria-pressed={stepApplied}
          onClick={() => setStepApplied((prev) => !prev)}
          className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1.5 text-xs font-semibold text-[var(--color-bg)] transition-opacity hover:opacity-90"
        >
          {stepApplied ? 'Reset Odds to Before Step' : 'Run 1 Coaching Step ->'}
        </button>
      </div>

      <div className="p-4 sm:p-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Scores and updates are illustrative. Roles can share weights, so their count alone cannot predict memory use.
        </p>
        {/* 3 Method Tabs */}
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose Stage 3 coaching method">
          {METHODS.map((m) => {
            const isSelected = m.id === selected;
            return (
              <button
                key={m.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => handleSelect(m.id)}
                className={`min-h-[48px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-left text-xs transition-colors ${
                  isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                <span className="block font-mono text-[10px]">{m.era}</span>
                <span className="mt-0.5 block font-bold">{m.tabLabel}</span>
              </button>
            );
          })}
        </div>

        {/* Visual Architecture Flow Diagram */}
        <div className="mb-4">
          <svg
            viewBox="0 0 680 186"
            className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
            role="img"
            aria-label={`Architecture diagram for ${active.fullName}`}
          >
            {selected === 'rlhf' && (
              <>
                <text x={340} y={20} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text-subtle)">
                  PPO example with four roles
                </text>

                {/* Dashed GPU container */}
                <rect
                  x={24}
                  y={32}
                  width={632}
                  height={98}
                  rx={10}
                  fill="var(--color-bg-subtle)"
                  stroke="var(--color-domain-5)"
                  strokeWidth="1.6"
                  strokeDasharray="6 4"
                />
                <text x={40} y={49} fontSize="10" fontWeight="700" fill="var(--color-domain-5)">
                  Policy, reference, reward and value
                </text>

                {/* Box 1: AI Being Trained */}
                <rect x={38} y={58} width={132} height={58} rx={7} fill="var(--color-accent)" fillOpacity={0.2} stroke="var(--color-accent)" strokeWidth="1.8" />
                <text x={104} y={83} textAnchor="middle" fontSize="11.5" fontWeight="800" fill="var(--color-text)">1. AI Model</text>
                <text x={104} y={101} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">Writes new reply</text>

                <text x={183} y={92} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-domain-5)">+</text>

                {/* Box 2: Frozen Copy */}
                <rect x={196} y={58} width={132} height={58} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.6" />
                <text x={262} y={83} textAnchor="middle" fontSize="11.5" fontWeight="800" fill="var(--color-text)">2. Frozen Copy</text>
                <text x={262} y={101} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">Stops wild drift</text>

                <text x={341} y={92} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-domain-5)">+</text>

                {/* Box 3: Judge Model */}
                <rect x={354} y={58} width={132} height={58} rx={7} fill="var(--color-domain-5)" fillOpacity={0.2} stroke="var(--color-domain-5)" strokeWidth="1.8" />
                <text x={420} y={83} textAnchor="middle" fontSize="11.5" fontWeight="800" fill="var(--color-text)">3. Judge Model</text>
                <text x={420} y={101} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">Scores like humans</text>

                <text x={499} y={92} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-domain-5)">+</text>

                {/* Box 4: Score Estimator */}
                <rect x={512} y={58} width={132} height={58} rx={7} fill="var(--color-domain-5)" fillOpacity={0.14} stroke="var(--color-domain-5)" strokeWidth="1.6" />
                <text x={578} y={83} textAnchor="middle" fontSize="11" fontWeight="800" fill="var(--color-text)">4. Score Estimator</text>
                <text x={578} y={101} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">Guides step size</text>

                {/* Bottom flow caption */}
                <rect x={24} y={142} width={632} height={30} rx={6} fill="var(--color-bg-elevated)" />
                <text x={340} y={161} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
                  Loop: Prompt -&gt; AI drafts reply -&gt; Judge grades reply -&gt; Coach updates AI (anchored by Frozen Copy)
                </text>
              </>
            )}

            {selected === 'dpo' && (
              <>
                <text x={340} y={20} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-4)">
                  DPO uses preference pairs directly
                </text>

                {/* Left: Pair Input */}
                <rect x={24} y={40} width={166} height={92} rx={8} fill="var(--color-bg-subtle)" stroke="var(--color-border)" strokeWidth="1.5" />
                <text x={107} y={60} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text)">Human Pair Example</text>
                <rect x={36} y={70} width={142} height={22} rx={4} fill="var(--color-domain-4)" fillOpacity={0.22} stroke="var(--color-domain-4)" strokeWidth="1.2" />
                <text x={107} y={85} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-4)">Reply A: Preferred ↑</text>
                <rect x={36} y={98} width={142} height={22} rx={4} fill="var(--color-domain-6)" fillOpacity={0.2} stroke="var(--color-domain-6)" strokeWidth="1.2" />
                <text x={107} y={113} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-6)">Reply B: Rejected ↓</text>

                {/* Arrow into GPU box */}
                <line x1={194} y1={86} x2={220} y2={86} stroke="var(--color-domain-4)" strokeWidth="2.2" />
                <polygon points="218,81 228,86 218,91" fill="var(--color-domain-4)" />

                {/* Middle: Lightweight 2-Model GPU Box */}
                <rect
                  x={232}
                  y={32}
                  width={266}
                  height={102}
                  rx={10}
                  fill="var(--color-bg-subtle)"
                  stroke="var(--color-domain-4)"
                  strokeWidth="1.8"
                />
                <text x={246} y={49} fontSize="10" fontWeight="700" fill="var(--color-domain-4)">
                  Policy and reference
                </text>

                <rect x={246} y={58} width={114} height={62} rx={7} fill="var(--color-domain-4)" fillOpacity={0.22} stroke="var(--color-domain-4)" strokeWidth="1.8" />
                <text x={303} y={84} textAnchor="middle" fontSize="11.5" fontWeight="800" fill="var(--color-text)">1. AI Model</text>
                <text x={303} y={102} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">Direct nudge!</text>

                <rect x={372} y={58} width={114} height={62} rx={7} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth="1.6" />
                <text x={429} y={84} textAnchor="middle" fontSize="11.5" fontWeight="800" fill="var(--color-text)">2. Frozen Copy</text>
                <text x={429} y={102} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">Keeps balance</text>

                {/* Right: Removed Judge Box */}
                <rect
                  x={516}
                  y={42}
                  width={140}
                  height={86}
                  rx={8}
                  fill="var(--color-bg-subtle)"
                  stroke="var(--color-border)"
                  strokeWidth="1.4"
                  strokeDasharray="4 4"
                  opacity={0.75}
                />
                <text x={586} y={74} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text-subtle)">
                  No Judge Model!
                </text>
                <text x={586} y={94} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                  No Score Estimator!
                </text>
                <text x={586} y={114} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-4)">
                  No reward model
                </text>

                {/* Bottom flow caption */}
                <rect x={24} y={144} width={632} height={28} rx={6} fill="var(--color-bg-elevated)" />
                <text x={340} y={162} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
                  Direct Update: Raise odds of Good Reply A ↑ and lower odds of Bad Reply B ↓ in one simple step
                </text>
              </>
            )}

            {selected === 'rlvr' && (
              <>
                <text x={340} y={20} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-accent-text)">
                  Reasoning RL (GRPO): Practice Multiple Paths -&gt; Automatic Test Grader -&gt; Reinforce Winners!
                </text>

                {/* Step 1: AI Model */}
                <rect x={24} y={44} width={132} height={84} rx={8} fill="var(--color-accent)" fillOpacity={0.22} stroke="var(--color-accent)" strokeWidth="1.8" />
                <text x={90} y={76} textAnchor="middle" fontSize="12" fontWeight="800" fill="var(--color-text)">AI Model</text>
                <text x={90} y={95} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">+ Frozen Copy</text>
                <text x={90} y={112} textAnchor="middle" fontSize="9.5" fill="var(--color-accent-text)">Tries 4 paths</text>

                {/* Arrow 1 */}
                <line x1={160} y1={86} x2={186} y2={86} stroke="var(--color-accent)" strokeWidth="2" />
                <polygon points="184,81 194,86 184,91" fill="var(--color-accent)" />

                {/* Step 2: 4 Candidate Paths */}
                <rect x={198} y={38} width={166} height={96} rx={8} fill="var(--color-bg-subtle)" stroke="var(--color-border)" strokeWidth="1.5" />
                <text x={281} y={56} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-text)">4 Thinking Attempts</text>
                <text x={214} y={74} fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">Path 1: ... = 408 ✓</text>
                <text x={214} y={91} fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">Path 2: ... = 388 ×</text>
                <text x={214} y={108} fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">Path 3: ... = 408 ✓</text>
                <text x={214} y={125} fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">Path 4: ... = 364 ×</text>

                {/* Arrow 2 */}
                <line x1={368} y1={86} x2={394} y2={86} stroke="var(--color-domain-4)" strokeWidth="2" />
                <polygon points="392,81 402,86 392,91" fill="var(--color-domain-4)" />

                {/* Step 3: Auto Checker */}
                <rect x={406} y={44} width={128} height={84} rx={8} fill="var(--color-domain-4)" fillOpacity={0.22} stroke="var(--color-domain-4)" strokeWidth="1.8" />
                <text x={470} y={73} textAnchor="middle" fontSize="11.5" fontWeight="800" fill="var(--color-text)">Auto Checker</text>
                <text x={470} y={92} textAnchor="middle" fontSize="9.5" fill="var(--color-text-muted)">Math / Code</text>
                <text x={470} y={109} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-4)">PASS ✓ / FAIL ×</text>

                {/* Arrow 3 */}
                <line x1={538} y1={86} x2={560} y2={86} stroke="var(--color-domain-4)" strokeWidth="2" />
                <polygon points="558,81 568,86 558,91" fill="var(--color-domain-4)" />

                {/* Step 4: Reinforce */}
                <rect x={570} y={44} width={88} height={84} rx={8} fill="var(--color-accent)" fillOpacity={0.18} stroke="var(--color-accent)" strokeWidth="1.6" />
                <text x={614} y={76} textAnchor="middle" fontSize="10.5" fontWeight="800" fill="var(--color-text)">Reinforce</text>
                <text x={614} y={94} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-4)">Winners ↑</text>
                <text x={614} y={111} textAnchor="middle" fontSize="9.5" fill="var(--color-domain-6)">Losers ↓</text>

                {/* Bottom flow caption */}
                <rect x={24} y={144} width={632} height={28} rx={6} fill="var(--color-bg-elevated)" />
                <text x={340} y={162} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
                  An exact-answer checker rewards the result. It may miss errors in how that result was reached.
                </text>
              </>
            )}
          </svg>
        </div>

        {/* Concrete Prompt & Live Example Showcase */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 lg:min-h-[160px] text-xs">
          {selected !== 'rlvr' ? (
            <>
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] bg-[var(--color-bg-subtle)] px-3 py-2 font-mono text-xs text-[var(--color-text)]">
                <div>
                  <strong>User Prompt:</strong> &quot;Write a polite decline to a weekend meeting.&quot;
                </div>
                <span className="font-sans text-[11px] font-semibold text-[var(--color-accent-text)]">
                  {stepApplied ? 'After 1 Coaching Update' : 'Before Coaching Update'}
                </span>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {/* Reply A: Preferred */}
                <div
                  className="rounded-[var(--radius-md)] border p-3 transition-all"
                  style={{
                    borderColor: 'var(--color-domain-4)',
                    background: 'var(--color-tip-subtle)',
                  }}
                >
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
                    <span className="font-bold text-[var(--color-domain-4)]">
                      Reply A · Preferred
                    </span>
                    <span className="rounded-full bg-[var(--color-domain-4)] px-2 py-0.5 font-mono text-[10px] font-bold text-[var(--color-bg)]">
                      {selected === 'rlhf' ? 'Judge +2.4' : 'Direct Nudge ↑'}
                    </span>
                  </div>
                  <div className="leading-relaxed text-[var(--color-text)]">
                    &quot;Thanks for inviting me. I’m with family this weekend. Could we meet on Monday?&quot;
                  </div>
                  <div className="mt-2.5">
                    <div className="mb-1 flex items-center justify-between text-[10.5px]">
                      <span className="text-[var(--color-text-muted)]">Model Chance of Picking Reply A</span>
                      <span className="font-mono font-bold text-[var(--color-domain-4)]">{preferredPct}%</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-border)]">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${preferredPct}%`, background: 'var(--color-domain-4)' }}
                      />
                    </div>
                  </div>
                </div>

                {/* Reply B: Rejected */}
                <div
                  className="rounded-[var(--radius-md)] border p-3 transition-all"
                  style={{
                    borderColor: 'var(--color-domain-6)',
                    background: 'var(--color-bg-subtle)',
                  }}
                >
                  <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5">
                    <span className="font-bold text-[var(--color-domain-6)]">
                      Reply B · Rejected
                    </span>
                    <span className="rounded-full bg-[var(--color-domain-6)] px-2 py-0.5 font-mono text-[10px] font-bold text-[var(--color-bg)]">
                      {selected === 'rlhf' ? 'Judge −1.8' : 'Direct Nudge ↓'}
                    </span>
                  </div>
                  <div className="leading-relaxed text-[var(--color-text-muted)]">
                    &quot;No way. This could have been an email. Stop scheduling things on Saturdays.&quot;
                  </div>
                  <div className="mt-2.5">
                    <div className="mb-1 flex items-center justify-between text-[10.5px]">
                      <span className="text-[var(--color-text-muted)]">Model Chance of Picking Reply B</span>
                      <span className="font-mono font-bold text-[var(--color-domain-6)]">{rejectedPct}%</span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--color-border)]">
                      <div
                        className="h-full rounded-full transition-all duration-300"
                        style={{ width: `${rejectedPct}%`, background: 'var(--color-domain-6)' }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <>
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] bg-[var(--color-bg-subtle)] px-3 py-2 font-mono text-xs text-[var(--color-text)]">
                <div>
                  <strong>Math Prompt:</strong> &quot;What is 17 × 24? Show your steps.&quot;
                </div>
                <span className="font-sans text-[11px] font-semibold text-[var(--color-domain-4)]">
                  Auto Checker Target: 408
                </span>
              </div>

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                {REASONING_PATHS.map((path) => {
                  const pct = stepApplied ? (path.pass ? 44 : 6) : 25;
                  return (
                    <div
                      key={path.id}
                      className="rounded-[var(--radius-md)] border px-2 py-1 transition-all"
                      style={{
                        borderColor: path.pass ? 'var(--color-domain-4)' : 'var(--color-border)',
                        background: path.pass && stepApplied ? 'var(--color-tip-subtle)' : 'var(--color-bg-subtle)',
                      }}
                    >
                      <div className="mb-1 flex items-center justify-between gap-2">
                        <span className="font-bold text-[var(--color-text)]">{path.label}</span>
                        <span
                          className="rounded-full px-2 py-0.5 font-mono text-[10px] font-bold text-[var(--color-bg)]"
                          style={{ background: path.pass ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
                        >
                          {path.pass ? 'PASS ✓ (+1)' : 'FAIL × (0)'}
                        </span>
                      </div>
                      <div className="font-mono text-[11px] text-[var(--color-text-muted)]">{path.steps}</div>
                      <div className="mt-1 flex items-center gap-2">
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--color-border)]">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${pct * 2}%`,
                              background: path.pass ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
                            }}
                          />
                        </div>
                        <span className="font-mono text-[10.5px] font-bold text-[var(--color-text)]">{pct}%</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>

        {/* Model roles + Best For + Trade-off */}
        <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3 lg:min-h-[92px]">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 text-xs">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Model roles shown
            </span>
            <div className="my-2 flex gap-1.5" aria-hidden="true">
              {[1, 2, 3, 4].map((slot) => (
                <div
                  key={slot}
                  className="h-2.5 flex-1 rounded-sm transition-colors"
                  style={{
                    background: slot <= active.roleCount ? active.accentVar : 'var(--color-border)',
                  }}
                />
              ))}
            </div>
            <span className="block leading-relaxed text-[var(--color-text-muted)]">{active.roles}</span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 text-xs">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              Best For
            </span>
            <span className="mt-1 block leading-relaxed text-[var(--color-text-muted)]">{active.bestFor}</span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 text-xs">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-5)]">
              Main Trade-Off
            </span>
            <span className="mt-1 block leading-relaxed text-[var(--color-text-muted)]">{active.tradeoff}</span>
          </div>
        </div>
      </div>

      {/* Reactive Bottom Takeaway */}
      <div
        aria-live="polite"
        className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
      >
        <strong className="text-[var(--color-text)]">Takeaway ({active.fullName}): </strong>
        {stepApplied ? active.summaryStepped : active.summaryIdle}
      </div>
    </div>
  );
}
