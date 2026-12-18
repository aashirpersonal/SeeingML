import { useState } from 'react';

type FamilyId = 'encoder' | 'encdec' | 'decoder';

interface FamilyInfo {
  id: FamilyId;
  tabLabel: string;
  plainRole: string;
  examples: string;
  howItLooks: string;
  bestFor: string;
  whyItWorks: string;
  takeaway: string;
  accent: string;
}

const FAMILIES: readonly FamilyInfo[] = [
  {
    id: 'encoder',
    tabLabel: 'Reader (Encoder)',
    plainRole: 'Reads the whole sentence in both directions at once',
    examples: 'BERT, RoBERTa, ModernBERT, Search Embedders',
    howItLooks: 'Bidirectional: every word looks freely at both left and right neighbors.',
    bestFor: 'Semantic search, sorting reviews by mood, spotting names and dates in documents, and ranking search results.',
    whyItWorks:
      'Seeing the full sentence from both sides builds deep understanding of meaning, though it is built to score and summarize rather than write long open-ended replies.',
    takeaway:
      'Choose a Reader (Encoder) when you want to understand, search, or classify existing text as fast and accurately as possible.',
    accent: 'var(--color-domain-3)',
  },
  {
    id: 'encdec',
    tabLabel: 'Translator (Encoder-Decoder)',
    plainRole: 'Reads the full input first, then writes out a converted version',
    examples: 'Original 2017 Transformer, T5, Whisper (Audio to Text)',
    howItLooks: 'Two halves: a bidirectional Reader analyzes the full input, and a Writer reads across a Cross-Attention bridge to output one word at a time.',
    bestFor: 'Language translation (English to French), speech-to-text transcription (Whisper), and structured summarization.',
    whyItWorks:
      'Separating reading from writing shines when the input and output look very different, such as turning a 30-second audio recording into clean text.',
    takeaway:
      'Choose a Translator (Encoder-Decoder) when converting one complete input (like speech or English) cleanly into another format (like text or French).',
    accent: 'var(--color-domain-5)',
  },
  {
    id: 'decoder',
    tabLabel: 'Writer (Decoder-Only)',
    plainRole: 'Only looks backward and predicts one next word at a time',
    examples: 'GPT, Claude, Gemini, Llama, DeepSeek, Qwen',
    howItLooks: 'Causal (left to right): each word only attends to earlier words while future slots stay strictly locked.',
    bestFor: 'General-purpose chat, writing code, step-by-step reasoning, and following brand-new instructions on the first try.',
    whyItWorks:
      'One clean uniform stack learns from trillions of web pages and code files simply by predicting the next word, turning almost any task into a plain text prompt.',
    takeaway:
      'Choose a Writer (Decoder-Only) for open-ended generation: predicting the next word over and over lets one model chat, code, and reason.',
    accent: 'var(--color-accent)',
  },
];

export function EncoderDecoderFamilyLab() {
  const [selected, setSelected] = useState<FamilyId>('encoder');
  const active = FAMILIES.find((f) => f.id === selected) ?? FAMILIES[0];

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
            Interactive Lab 3: Three Transformer Families (How Attention Arrows Flow)
          </span>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        <div className="mb-3 text-xs text-[var(--color-text-muted)]">
          Click each family to compare which words can look at which other words.
        </div>

        <div
          className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3"
          role="group"
          aria-label="Choose a Transformer family"
        >
          {FAMILIES.map((f) => {
            const isSelected = f.id === selected;
            return (
              <button
                key={f.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelected(f.id)}
                className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                  isSelected
                    ? 'border-transparent text-[var(--color-bg)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
                style={isSelected ? { background: f.accent } : undefined}
              >
                {f.tabLabel}
              </button>
            );
          })}
        </div>

        {/* Crisp Inline SVG Attention-Flow Diagram */}
        <div className="mb-4 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2 sm:p-3">
          <svg
            viewBox="0 0 680 192"
            className="h-auto w-full select-none"
            role="img"
            aria-label={`Attention arrow diagram for ${active.tabLabel}: ${active.plainRole}`}
          >
            <defs>
              <marker id="fam-arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-domain-3)" />
              </marker>
              <marker id="fam-arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-domain-5)" />
              </marker>
              <marker id="fam-arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 1 2 L 8 5 L 1 8 z" fill="var(--color-accent)" />
              </marker>
            </defs>

            {selected === 'encoder' && (
              <g>
                {/* All-to-all bidirectional top & bottom arcs */}
                <path d="M 88 76 Q 150 32 212 76" fill="none" stroke="var(--color-domain-3)" strokeWidth="2" markerStart="url(#fam-arr-teal)" markerEnd="url(#fam-arr-teal)" />
                <path d="M 212 76 Q 274 32 336 76" fill="none" stroke="var(--color-domain-3)" strokeWidth="2" markerStart="url(#fam-arr-teal)" markerEnd="url(#fam-arr-teal)" />
                <path d="M 336 76 Q 398 32 460 76" fill="none" stroke="var(--color-domain-3)" strokeWidth="2" markerStart="url(#fam-arr-teal)" markerEnd="url(#fam-arr-teal)" />
                {/* Long cross-sentence bidirectional arcs */}
                <path d="M 88 74 Q 274 8 460 74" fill="none" stroke="var(--color-domain-3)" strokeWidth="1.6" strokeDasharray="4 3" markerStart="url(#fam-arr-teal)" markerEnd="url(#fam-arr-teal)" opacity={0.8} />
                <path d="M 212 124 Q 336 156 460 124" fill="none" stroke="var(--color-domain-3)" strokeWidth="1.8" markerStart="url(#fam-arr-teal)" markerEnd="url(#fam-arr-teal)" />
                <path d="M 88 124 Q 212 156 336 124" fill="none" stroke="var(--color-domain-3)" strokeWidth="1.6" strokeDasharray="4 3" markerStart="url(#fam-arr-teal)" markerEnd="url(#fam-arr-teal)" opacity={0.75} />

                {/* 4 Words */}
                {['The', 'movie', 'was', 'great'].map((word, idx) => {
                  const cx = 88 + idx * 124;
                  return (
                    <g key={word}>
                      <rect
                        x={cx - 46}
                        y={78}
                        width={92}
                        height={44}
                        rx={10}
                        fill="var(--color-bg-subtle)"
                        stroke="var(--color-domain-3)"
                        strokeWidth="2"
                      />
                      <text x={cx} y={105} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-text)">
                        {word}
                      </text>
                    </g>
                  );
                })}

                {/* Output arrow -> Classification badge */}
                <line x1={512} y1={100} x2={542} y2={100} stroke="var(--color-domain-3)" strokeWidth="2.5" markerEnd="url(#fam-arr-teal)" />
                <rect
                  x={548}
                  y={68}
                  width={118}
                  height={64}
                  rx={12}
                  fill="color-mix(in srgb, var(--color-domain-3) 18%, var(--color-bg-subtle))"
                  stroke="var(--color-domain-3)"
                  strokeWidth="2"
                />
                <text x={607} y={96} textAnchor="middle" fontSize="12" fontWeight="800" fill="var(--color-domain-3)">
                  Positive
                </text>
                <text x={607} y={114} textAnchor="middle" fontSize="11" fill="var(--color-text-muted)">
                  Review (98%)
                </text>

                <text x={340} y={178} textAnchor="middle" fontSize="11.5" fontWeight="600" fill="var(--color-domain-3)">
                  All-to-all arrows: every word reads BOTH left and right neighbors at once
                </text>
              </g>
            )}

            {selected === 'encdec' && (
              <g>
                {/* Left Encoder Box */}
                <rect
                  x={18}
                  y={22}
                  width={236}
                  height={130}
                  rx={14}
                  fill="var(--color-bg-subtle)"
                  stroke="var(--color-domain-3)"
                  strokeWidth="1.6"
                  strokeDasharray="5 3"
                />
                <text x={136} y={42} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-3)">
                  1. Reader (English Input)
                </text>

                {/* Bidirectional arrow between Hello and world */}
                <path d="M 80 78 Q 136 48 192 78" fill="none" stroke="var(--color-domain-3)" strokeWidth="2" markerStart="url(#fam-arr-teal)" markerEnd="url(#fam-arr-teal)" />

                <rect x={34} y={82} width={90} height={42} rx={10} fill="var(--color-bg)" stroke="var(--color-domain-3)" strokeWidth="2" />
                <text x={79} y={108} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-text)">
                  Hello
                </text>

                <rect x={148} y={82} width={90} height={42} rx={10} fill="var(--color-bg)" stroke="var(--color-domain-3)" strokeWidth="2" />
                <text x={193} y={108} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-text)">
                  world
                </text>

                {/* Cross-Attention Bridge */}
                <path d="M 258 92 C 304 92 316 92 384 92" fill="none" stroke="var(--color-domain-5)" strokeWidth="2.6" markerEnd="url(#fam-arr-amber)" />
                <path d="M 258 114 C 304 114 316 114 384 114" fill="none" stroke="var(--color-domain-5)" strokeWidth="2" strokeDasharray="4 3" markerEnd="url(#fam-arr-amber)" />
                <rect x={264} y={56} width={116} height={24} rx={12} fill="color-mix(in srgb, var(--color-domain-5) 16%, var(--color-bg))" stroke="var(--color-domain-5)" strokeWidth="1.4" />
                <text x={322} y={72} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-5)">
                  Cross-Attention
                </text>

                {/* Right Decoder Box */}
                <rect
                  x={392}
                  y={22}
                  width={270}
                  height={130}
                  rx={14}
                  fill="var(--color-bg-subtle)"
                  stroke="var(--color-domain-5)"
                  strokeWidth="1.6"
                  strokeDasharray="5 3"
                />
                <text x={527} y={42} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-5)">
                  2. Writer (French Output)
                </text>

                {/* Causal left-to-right arrow Bonjour -> monde */}
                <path d="M 464 80 Q 526 52 586 80" fill="none" stroke="var(--color-domain-5)" strokeWidth="2" markerEnd="url(#fam-arr-amber)" />

                <rect x={410} y={82} width={104} height={42} rx={10} fill="var(--color-bg)" stroke="var(--color-domain-5)" strokeWidth="2" />
                <text x={462} y={108} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-text)">
                  Bonjour
                </text>

                <rect x={540} y={82} width={104} height={42} rx={10} fill="color-mix(in srgb, var(--color-domain-5) 16%, var(--color-bg))" stroke="var(--color-domain-5)" strokeWidth="2" />
                <text x={592} y={108} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-text)">
                  monde
                </text>

                <text x={340} y={178} textAnchor="middle" fontSize="11.5" fontWeight="600" fill="var(--color-domain-5)">
                  Reads the full English input first, then bridges across to write French word by word
                </text>
              </g>
            )}

            {selected === 'decoder' && (
              <g>
                {/* Strictly left-to-right causal arrows (no backward arrows!) */}
                <path d="M 78 82 Q 140 44 202 82" fill="none" stroke="var(--color-accent)" strokeWidth="2" markerEnd="url(#fam-arr-purple)" />
                <path d="M 202 82 Q 264 44 326 82" fill="none" stroke="var(--color-accent)" strokeWidth="2" markerEnd="url(#fam-arr-purple)" />
                <path d="M 326 82 Q 388 44 450 82" fill="none" stroke="var(--color-accent)" strokeWidth="2.4" markerEnd="url(#fam-arr-purple)" />
                <path d="M 78 80 Q 264 10 450 80" fill="none" stroke="var(--color-accent)" strokeWidth="1.6" strokeDasharray="4 3" markerEnd="url(#fam-arr-purple)" opacity={0.85} />
                <path d="M 202 80 Q 326 24 450 80" fill="none" stroke="var(--color-accent)" strokeWidth="1.6" strokeDasharray="4 3" markerEnd="url(#fam-arr-purple)" opacity={0.85} />

                {/* 3 Past Words */}
                {['The', 'cat', 'sat'].map((word, idx) => {
                  const cx = 78 + idx * 124;
                  return (
                    <g key={word}>
                      <rect
                        x={cx - 44}
                        y={84}
                        width={88}
                        height={44}
                        rx={10}
                        fill="var(--color-bg-subtle)"
                        stroke="var(--color-accent)"
                        strokeWidth="2"
                      />
                      <text x={cx} y={111} textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--color-text)">
                        {word}
                      </text>
                    </g>
                  );
                })}

                {/* Active Next Word Prediction Slot */}
                <rect
                  x={404}
                  y={84}
                  width={94}
                  height={44}
                  rx={10}
                  fill="color-mix(in srgb, var(--color-accent) 20%, var(--color-bg-subtle))"
                  stroke="var(--color-accent)"
                  strokeWidth="2.4"
                  strokeDasharray="5 3"
                />
                <text x={451} y={108} textAnchor="middle" fontSize="15" fontWeight="800" fill="var(--color-accent-text)">
                  [ ? ]
                </text>
                <text x={451} y={122} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-text-muted)">
                  Next word
                </text>

                {/* Future Blocked Wall */}
                <line x1={522} y1={52} x2={522} y2={146} stroke="var(--color-domain-6)" strokeWidth="2" strokeDasharray="4 4" />
                <text x={522} y={44} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-6)">
                  Blocked
                </text>

                {/* Locked Future Slot */}
                <rect
                  x={544}
                  y={84}
                  width={112}
                  height={44}
                  rx={10}
                  fill="var(--color-bg-subtle)"
                  stroke="var(--color-border)"
                  strokeWidth="1.6"
                  strokeDasharray="4 4"
                  opacity={0.75}
                />
                {/* Crisp Mini Padlock Icon */}
                <rect x={561} y={103} width={14} height={11} rx={2} fill="none" stroke="var(--color-text-subtle)" strokeWidth="1.6" />
                <path d="M 564 103 L 564 98 A 4 4 0 0 1 572 98 L 572 103" fill="none" stroke="var(--color-text-subtle)" strokeWidth="1.6" />
                <text x={614} y={110} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--color-text-subtle)">
                  Future
                </text>

                <text x={340} y={178} textAnchor="middle" fontSize="11.5" fontWeight="600" fill="var(--color-accent-text)">
                  Strictly left-to-right arrows: past words predict [ ? ], while future words stay locked
                </text>
              </g>
            )}
          </svg>
        </div>

        {/* Plain-English Role & Details Card */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <strong className="text-sm text-[var(--color-text)]">{active.tabLabel}</strong>
            <span className="font-mono text-[11px] font-semibold" style={{ color: active.accent }}>
              {active.examples}
            </span>
          </div>

          <div className="mt-2.5 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">How it looks at words: </strong>
            {active.howItLooks}
          </div>
          <div className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-domain-4)]">Best used for: </strong>
            {active.bestFor}
          </div>
          <div className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Why it shines: </strong>
            {active.whyItWorks}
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
