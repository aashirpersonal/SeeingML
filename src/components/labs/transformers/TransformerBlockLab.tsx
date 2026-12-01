import { useState } from 'react';

type StageId = 'norm' | 'attn' | 'skip' | 'mlp';

interface BlockStage {
  id: StageId;
  stepNum: number;
  pillLabel: string;
  plainTitle: string;
  techSubtitle: string;
  accent: string;
  whatHappens: string;
  bankBefore: string;
  bankAfter: string;
  takeaway: string;
}

const STAGES: readonly BlockStage[] = [
  {
    id: 'norm',
    stepNum: 1,
    pillLabel: '1. Level Volume (Norm)',
    plainTitle: 'Keep Signal Volume Steady',
    techSubtitle: 'Pre-Norm (RMSNorm)',
    accent: 'var(--color-domain-3)',
    whatHappens:
      'Before entering either desk, the model gently rescales each word\'s numbers so signals never spike too loud or fade to zero. Doing this before each desk keeps 32 to 96 stacked blocks calm and stable.',
    bankBefore: 'Raw bumpy signal: [0.1, 9.4, -6.2]',
    bankAfter: 'Steady balanced signal: [0.2, 1.3, -0.9]',
    takeaway:
      'Step 1 (Pre-Norm): Leveling each word\'s signal volume before both desks keeps deep Transformers stable from layer 1 to layer 96.',
  },
  {
    id: 'attn',
    stepNum: 2,
    pillLabel: '2. Talk to Others (Attention)',
    plainTitle: 'Desk 1: Compare Notes Across Words',
    techSubtitle: 'Multi-Head Self-Attention',
    accent: 'var(--color-accent)',
    whatHappens:
      'This is the ONLY place in the block where different words talk to each other. Every word scans the sentence for context clues so ambiguous words learn what they mean right here.',
    bankBefore: '"bank" alone (could mean money OR river)',
    bankAfter: '"bank" spots "river" + "flooded" -> muddy shoreline!',
    takeaway:
      'Step 2 (Self-Attention): Desk 1 mixes clues ACROSS words so "bank" grabs context from "river" and "flooded".',
  },
  {
    id: 'skip',
    stepNum: 3,
    pillLabel: '3. Keep Original (+ Skip)',
    plainTitle: 'Keep Your Original Notes',
    techSubtitle: 'Residual Skip Highway (+)',
    accent: 'var(--color-domain-4)',
    whatHappens:
      'Instead of erasing a word\'s old meaning and starting over, a bypass lane carries a clean copy of the original notes around the desk and simply ADDS the new insight with a + sign.',
    bankBefore: 'Original "bank" + new river clue from Desk 1',
    bankAfter: 'Blended "bank" (keeps base identity + new context)',
    takeaway:
      'Step 3 (Residual Skip): The glowing + highway protects original notes from getting overwritten and gives training signals a clean express lane back to Layer 1.',
  },
  {
    id: 'mlp',
    stepNum: 4,
    pillLabel: '4. Think Privately (MLP)',
    plainTitle: 'Desk 2: Think Alone & Recall Facts',
    techSubtitle: 'Feed-Forward MLP (SwiGLU)',
    accent: 'var(--color-domain-5)',
    whatHappens:
      'Each word steps into a private thinking booth with zero cross-word talking. Inside, a small neural network expands 4x wider to digest the new clues and pull up stored world facts from the model\'s weights.',
    bankBefore: '"bank" enters private booth alone with river context',
    bankAfter: 'Recalls facts: soil edges, water overflow, erosion',
    takeaway:
      'Step 4 (Feed-Forward MLP): Desk 2 processes each word independently inside a private booth where most of the model\'s learned factual memory lives.',
  },
];

export function TransformerBlockLab() {
  const [stageIdx, setStageIdx] = useState<number>(0);
  const active = STAGES[stageIdx] ?? STAGES[0];
  const activeId = active.id;

  const goNext = () => {
    setStageIdx((prev) => (prev + 1) % STAGES.length);
  };

  const isNorm = activeId === 'norm';
  const isAttn = activeId === 'attn';
  const isSkip = activeId === 'skip';
  const isMlp = activeId === 'mlp';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full transition-colors"
            style={{ background: active.accent }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Inside One Transformer Block
          </span>
        </div>

        <button
          type="button"
          onClick={goNext}
          className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
        >
          {stageIdx < STAGES.length - 1 ? `Next Step (${stageIdx + 2}/4) ->` : 'Restart at Step 1 ->'}
        </button>
      </div>

      <div className="p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
          <span>
            Follow the word <strong className="text-[var(--color-text)]">"bank"</strong> in{' '}
            <strong className="text-[var(--color-text)]">"The river bank flooded"</strong> across all 4 stages.
          </span>
          <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-0.5 font-mono text-[11px] text-[var(--color-text-subtle)]">
            Stacked 32 to 96x deep
          </span>
        </div>

        {/* 4 Clickable Stage Pills */}
        <div
          className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4"
          role="group"
          aria-label="Choose a stage inside the Transformer block"
        >
          {STAGES.map((stage, idx) => {
            const selected = idx === stageIdx;
            return (
              <button
                key={stage.id}
                type="button"
                aria-pressed={selected}
                onClick={() => setStageIdx(idx)}
                className={`min-h-[44px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-left text-xs font-semibold transition-colors ${
                  selected
                    ? 'border-transparent text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
                style={selected ? { background: stage.accent } : undefined}
              >
                <span className="block">{stage.pillLabel}</span>
                <span className={`mt-0.5 block font-mono text-[10px] ${selected ? 'text-white/90' : 'text-[var(--color-text-subtle)]'}`}>
                  {stage.techSubtitle}
                </span>
              </button>
            );
          })}
        </div>

        {/* Visual Interactive SVG Architecture Diagram */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2 sm:p-3">
          <svg
            viewBox="0 0 680 226"
            className="h-auto w-full select-none"
            role="img"
            aria-label={`Transformer block flow diagram highlighting Step ${active.stepNum}: ${active.plainTitle}`}
          >
            <defs>
              <marker id="tf-arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-text-subtle)" />
              </marker>
              <marker id="tf-arr-skip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-domain-4)" />
              </marker>
              <marker id="tf-arr-norm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-domain-3)" />
              </marker>
              <marker id="tf-arr-attn" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-accent)" />
              </marker>
              <marker id="tf-arr-mlp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-domain-5)" />
              </marker>
            </defs>

            {/* Residual Skip Highway 1 (over Norm 1 + Self-Attention) */}
            <path
              d="M 74 114 L 74 44 Q 74 34 84 34 L 306 34 Q 316 34 316 44 L 316 96"
              fill="none"
              stroke={isSkip ? 'var(--color-domain-4)' : 'var(--color-border)'}
              strokeWidth={isSkip ? 3.2 : 1.8}
              strokeDasharray={isSkip ? 'none' : '5 4'}
              markerEnd={isSkip ? 'url(#tf-arr-skip)' : 'url(#tf-arr-muted)'}
            />
            <text
              x={195}
              y={24}
              textAnchor="middle"
              fontSize="11"
              fontWeight={isSkip ? '700' : '500'}
              fill={isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
            >
              + Skip Highway (keep original notes)
            </text>

            {/* Residual Skip Highway 2 (over Norm 2 + MLP) */}
            <path
              d="M 344 114 L 344 44 Q 344 34 354 34 L 576 34 Q 586 34 586 44 L 586 96"
              fill="none"
              stroke={isSkip ? 'var(--color-domain-4)' : 'var(--color-border)'}
              strokeWidth={isSkip ? 3.2 : 1.8}
              strokeDasharray={isSkip ? 'none' : '5 4'}
              markerEnd={isSkip ? 'url(#tf-arr-skip)' : 'url(#tf-arr-muted)'}
            />
            <text
              x={465}
              y={24}
              textAnchor="middle"
              fontSize="11"
              fontWeight={isSkip ? '700' : '500'}
              fill={isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
            >
              + Skip Highway (keep updated notes)
            </text>

            {/* Input Badge */}
            <rect
              x={6}
              y={90}
              width={56}
              height={48}
              rx={10}
              fill="var(--color-bg-subtle)"
              stroke="var(--color-border)"
              strokeWidth="1.5"
            />
            <text x={34} y={110} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
              Words
            </text>
            <text x={34} y={126} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              In
            </text>

            {/* Main horizontal connectors */}
            <line
              x1={62}
              y1={114}
              x2={84}
              y2={114}
              stroke={isNorm ? 'var(--color-domain-3)' : isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
              strokeWidth={isNorm || isSkip ? 2.5 : 1.6}
              markerEnd={isNorm ? 'url(#tf-arr-norm)' : isSkip ? 'url(#tf-arr-skip)' : 'url(#tf-arr-muted)'}
            />
            <circle cx={74} cy={114} r={3.5} fill={isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'} />

            {/* Node 1: Pre-Norm 1 */}
            <g className="cursor-pointer" onClick={() => setStageIdx(0)}>
              <rect
                x={88}
                y={84}
                width={72}
                height={60}
                rx={10}
                fill={isNorm ? 'color-mix(in srgb, var(--color-domain-3) 18%, var(--color-bg))' : 'var(--color-bg-subtle)'}
                stroke={isNorm ? 'var(--color-domain-3)' : 'var(--color-border)'}
                strokeWidth={isNorm ? 2.8 : 1.5}
              />
              <text x={124} y={109} textAnchor="middle" fontSize="12" fontWeight="700" fill={isNorm ? 'var(--color-domain-3)' : 'var(--color-text)'}>
                Norm
              </text>
              <text x={124} y={126} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
                Level vol.
              </text>
            </g>

            <line
              x1={160}
              y1={114}
              x2={172}
              y2={114}
              stroke={isAttn ? 'var(--color-accent)' : 'var(--color-text-subtle)'}
              strokeWidth={isAttn ? 2.5 : 1.6}
              markerEnd={isAttn ? 'url(#tf-arr-attn)' : 'url(#tf-arr-muted)'}
            />

            {/* Node 2: Self-Attention */}
            <g className="cursor-pointer" onClick={() => setStageIdx(1)}>
              <rect
                x={176}
                y={78}
                width={114}
                height={72}
                rx={12}
                fill={isAttn ? 'color-mix(in srgb, var(--color-accent) 18%, var(--color-bg))' : 'var(--color-bg-subtle)'}
                stroke={isAttn ? 'var(--color-accent)' : 'var(--color-border)'}
                strokeWidth={isAttn ? 2.8 : 1.5}
              />
              <text x={233} y={104} textAnchor="middle" fontSize="12" fontWeight="700" fill={isAttn ? 'var(--color-accent-text)' : 'var(--color-text)'}>
                Self-Attention
              </text>
              <text x={233} y={121} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
                Talk to others
              </text>
              <text x={233} y={137} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill={isAttn ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}>
                Desk 1 (group)
              </text>
            </g>

            <line
              x1={290}
              y1={114}
              x2={300}
              y2={114}
              stroke={isAttn ? 'var(--color-accent)' : isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
              strokeWidth={isAttn || isSkip ? 2.5 : 1.6}
            />

            {/* Merge Circle 1 (+) */}
            <g className="cursor-pointer" onClick={() => setStageIdx(2)}>
              <circle
                cx={316}
                cy={114}
                r={15}
                fill={isSkip ? 'var(--color-domain-4)' : 'var(--color-bg-elevated)'}
                stroke={isSkip ? 'var(--color-domain-4)' : 'var(--color-border)'}
                strokeWidth={isSkip ? 2.5 : 1.6}
              />
              <text
                x={316}
                y={120}
                textAnchor="middle"
                fontSize="18"
                fontWeight="800"
                fill={isSkip ? '#ffffff' : 'var(--color-text)'}
              >
                +
              </text>
            </g>

            <line
              x1={331}
              y1={114}
              x2={354}
              y2={114}
              stroke={isNorm ? 'var(--color-domain-3)' : isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
              strokeWidth={isNorm || isSkip ? 2.5 : 1.6}
              markerEnd={isNorm ? 'url(#tf-arr-norm)' : isSkip ? 'url(#tf-arr-skip)' : 'url(#tf-arr-muted)'}
            />
            <circle cx={344} cy={114} r={3.5} fill={isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'} />

            {/* Node 1b: Pre-Norm 2 */}
            <g className="cursor-pointer" onClick={() => setStageIdx(0)}>
              <rect
                x={358}
                y={84}
                width={72}
                height={60}
                rx={10}
                fill={isNorm ? 'color-mix(in srgb, var(--color-domain-3) 18%, var(--color-bg))' : 'var(--color-bg-subtle)'}
                stroke={isNorm ? 'var(--color-domain-3)' : 'var(--color-border)'}
                strokeWidth={isNorm ? 2.8 : 1.5}
              />
              <text x={394} y={109} textAnchor="middle" fontSize="12" fontWeight="700" fill={isNorm ? 'var(--color-domain-3)' : 'var(--color-text)'}>
                Norm
              </text>
              <text x={394} y={126} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
                Level vol.
              </text>
            </g>

            <line
              x1={430}
              y1={114}
              x2={442}
              y2={114}
              stroke={isMlp ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}
              strokeWidth={isMlp ? 2.5 : 1.6}
              markerEnd={isMlp ? 'url(#tf-arr-mlp)' : 'url(#tf-arr-muted)'}
            />

            {/* Node 4: Private MLP Booth */}
            <g className="cursor-pointer" onClick={() => setStageIdx(3)}>
              <rect
                x={446}
                y={78}
                width={114}
                height={72}
                rx={12}
                fill={isMlp ? 'color-mix(in srgb, var(--color-domain-5) 18%, var(--color-bg))' : 'var(--color-bg-subtle)'}
                stroke={isMlp ? 'var(--color-domain-5)' : 'var(--color-border)'}
                strokeWidth={isMlp ? 2.8 : 1.5}
              />
              <text x={503} y={104} textAnchor="middle" fontSize="12" fontWeight="700" fill={isMlp ? 'var(--color-domain-5)' : 'var(--color-text)'}>
                Private MLP
              </text>
              <text x={503} y={121} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
                Think alone
              </text>
              <text x={503} y={137} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill={isMlp ? 'var(--color-domain-5)' : 'var(--color-text-subtle)'}>
                Desk 2 (1x-&gt;4x-&gt;1x)
              </text>
            </g>

            <line
              x1={560}
              y1={114}
              x2={570}
              y2={114}
              stroke={isMlp ? 'var(--color-domain-5)' : isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
              strokeWidth={isMlp || isSkip ? 2.5 : 1.6}
            />

            {/* Merge Circle 2 (+) */}
            <g className="cursor-pointer" onClick={() => setStageIdx(2)}>
              <circle
                cx={586}
                cy={114}
                r={15}
                fill={isSkip ? 'var(--color-domain-4)' : 'var(--color-bg-elevated)'}
                stroke={isSkip ? 'var(--color-domain-4)' : 'var(--color-border)'}
                strokeWidth={isSkip ? 2.5 : 1.6}
              />
              <text
                x={586}
                y={120}
                textAnchor="middle"
                fontSize="18"
                fontWeight="800"
                fill={isSkip ? '#ffffff' : 'var(--color-text)'}
              >
                +
              </text>
            </g>

            <line
              x1={601}
              y1={114}
              x2={613}
              y2={114}
              stroke={isSkip ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
              strokeWidth={isSkip ? 2.5 : 1.6}
              markerEnd={isSkip ? 'url(#tf-arr-skip)' : 'url(#tf-arr-muted)'}
            />

            {/* Output Badge */}
            <rect
              x={617}
              y={90}
              width={58}
              height={48}
              rx={10}
              fill="var(--color-bg-subtle)"
              stroke="var(--color-border)"
              strokeWidth="1.5"
            />
            <text x={646} y={110} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
              Smarter
            </text>
            <text x={646} y={126} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              Out
            </text>

            {/* Live Stage Micro-Illustration Strip at Bottom */}
            <rect
              x={22}
              y={168}
              width={636}
              height={46}
              rx={10}
              fill="var(--color-bg-subtle)"
              stroke={active.accent}
              strokeWidth="1.4"
            />

            {isNorm && (
              <g>
                <text x={42} y={195} fontSize="11.5" fontWeight="700" fill="var(--color-domain-3)">
                  Volume Check:
                </text>
                {/* Uneven bars */}
                <rect x={144} y={197} width={10} height={8} rx={2} fill="var(--color-domain-6)" />
                <rect x={158} y={177} width={10} height={28} rx={2} fill="var(--color-domain-6)" />
                <rect x={172} y={193} width={10} height={12} rx={2} fill="var(--color-domain-6)" />
                <text x={198} y={195} fontSize="12" fontWeight="700" fill="var(--color-text-subtle)">
                  -&gt;
                </text>
                {/* Balanced bars */}
                <rect x={222} y={187} width={10} height={18} rx={2} fill="var(--color-domain-3)" />
                <rect x={236} y={184} width={10} height={21} rx={2} fill="var(--color-domain-3)" />
                <rect x={250} y={188} width={10} height={17} rx={2} fill="var(--color-domain-3)" />
                <text x={278} y={195} fontSize="11.5" fill="var(--color-text-muted)">
                  Wild spikes smoothed before Desk 1 and Desk 2
                </text>
              </g>
            )}

            {isAttn && (
              <g>
                <text x={42} y={195} fontSize="11.5" fontWeight="700" fill="var(--color-accent-text)">
                  Group Meeting:
                </text>
                <rect x={152} y={179} width={64} height={24} rx={6} fill="var(--color-bg)" stroke="var(--color-accent)" strokeWidth="1.5" />
                <text x={184} y={195} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
                  "river"
                </text>
                <path d="M 218 191 L 254 191" stroke="var(--color-accent)" strokeWidth="2.2" markerEnd="url(#tf-arr-attn)" />
                <rect x={258} y={179} width={72} height={24} rx={6} fill="color-mix(in srgb, var(--color-accent) 20%, var(--color-bg))" stroke="var(--color-accent)" strokeWidth="2" />
                <text x={294} y={195} textAnchor="middle" fontSize="11" fontWeight="800" fill="var(--color-accent-text)">
                  "bank"
                </text>
                <path d="M 368 191 L 334 191" stroke="var(--color-accent)" strokeWidth="2.2" markerEnd="url(#tf-arr-attn)" />
                <rect x={372} y={179} width={76} height={24} rx={6} fill="var(--color-bg)" stroke="var(--color-accent)" strokeWidth="1.5" />
                <text x={410} y={195} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
                  "flooded"
                </text>
                <text x={464} y={195} fontSize="11" fill="var(--color-text-muted)">
                  Neighbors clarify meaning!
                </text>
              </g>
            )}

            {isSkip && (
              <g>
                <text x={42} y={195} fontSize="11.5" fontWeight="700" fill="var(--color-domain-4)">
                  Safe Addition:
                </text>
                <rect x={144} y={179} width={118} height={24} rx={6} fill="var(--color-bg)" stroke="var(--color-domain-4)" strokeWidth="1.5" />
                <text x={203} y={195} textAnchor="middle" fontSize="11" fill="var(--color-text)">
                  Original "bank"
                </text>
                <text x={276} y={196} textAnchor="middle" fontSize="15" fontWeight="800" fill="var(--color-domain-4)">
                  +
                </text>
                <rect x={290} y={179} width={114} height={24} rx={6} fill="var(--color-bg)" stroke="var(--color-accent)" strokeWidth="1.5" />
                <text x={347} y={195} textAnchor="middle" fontSize="11" fill="var(--color-text)">
                  New Desk Clue
                </text>
                <text x={418} y={196} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-text-subtle)">
                  =
                </text>
                <rect x={432} y={179} width={206} height={24} rx={6} fill="color-mix(in srgb, var(--color-domain-4) 18%, var(--color-bg))" stroke="var(--color-domain-4)" strokeWidth="1.8" />
                <text x={535} y={195} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-4)">
                  Richer "bank" (nothing erased!)
                </text>
              </g>
            )}

            {isMlp && (
              <g>
                <text x={42} y={195} fontSize="11.5" fontWeight="700" fill="var(--color-domain-5)">
                  Private Booth:
                </text>
                <rect x={148} y={179} width={76} height={24} rx={6} fill="var(--color-bg)" stroke="var(--color-domain-5)" strokeWidth="1.5" />
                <text x={186} y={195} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
                  "bank" (1x)
                </text>
                <text x={238} y={195} textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--color-domain-5)">
                  -&gt;
                </text>
                <rect x={252} y={176} width={170} height={30} rx={7} fill="color-mix(in srgb, var(--color-domain-5) 18%, var(--color-bg))" stroke="var(--color-domain-5)" strokeWidth="1.8" strokeDasharray="4 2" />
                <text x={337} y={195} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-5)">
                  4x Wider Fact Lookup
                </text>
                <text x={436} y={195} textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--color-domain-5)">
                  -&gt;
                </text>
                <rect x={450} y={179} width={186} height={24} rx={6} fill="var(--color-bg)" stroke="var(--color-domain-5)" strokeWidth="1.5" />
                <text x={543} y={195} textAnchor="middle" fontSize="10.5" fill="var(--color-text)">
                  "muddy river edge" (1x)
                </text>
              </g>
            )}
          </svg>
        </div>

        {/* Concrete Token Transformation Card */}
        <div className="mt-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <strong className="text-sm text-[var(--color-text)]">
              Step {active.stepNum}: {active.plainTitle}
            </strong>
            <span
              className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
              style={{
                background: `color-mix(in srgb, ${active.accent} 16%, var(--color-bg-subtle))`,
                color: active.accent,
              }}
            >
              {active.techSubtitle}
            </span>
          </div>

          <div className="mt-2 text-[var(--color-text-muted)]">{active.whatHappens}</div>

          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2">
              <span className="block text-[10px] font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                Before this step ("bank")
              </span>
              <span className="mt-0.5 block font-medium text-[var(--color-text)]">{active.bankBefore}</span>
            </div>
            <div
              className="rounded-[var(--radius-md)] border px-3 py-2"
              style={{
                borderColor: active.accent,
                background: `color-mix(in srgb, ${active.accent} 10%, var(--color-bg-subtle))`,
              }}
            >
              <span className="block text-[10px] font-semibold uppercase tracking-wide" style={{ color: active.accent }}>
                After this step ("bank")
              </span>
              <span className="mt-0.5 block font-semibold text-[var(--color-text)]">{active.bankAfter}</span>
            </div>
          </div>
        </div>

        {/* Reactive Takeaway Banner */}
        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">Takeaway: </strong>
          {active.takeaway}
        </div>
      </div>
    </div>
  );
}
