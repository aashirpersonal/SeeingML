import { useState } from 'react';

const CAUSAL_TOKENS = ['The', 'fast', 'fox', 'jumped', 'high'] as const;

const MH_W = 680;
const MH_H = 252;
const MH_PILL_Y = 128;
const MH_PILL_H = 30;
const MH_PILL_GAP = 34;

const MH_TOKENS = ['The', 'tired', 'fox', 'rested', 'after', 'it', 'ran'] as const;
const MH_PILL_WIDTHS = [48, 58, 48, 66, 58, 40, 48] as const;

function computeMhCenters(widths: readonly number[]): number[] {
  const totalWidth = widths.reduce((sum, w) => sum + w, 0) + MH_PILL_GAP * (widths.length - 1);
  let cursor = (MH_W - totalWidth) / 2;
  return widths.map((w) => {
    const center = Number((cursor + w / 2).toFixed(1));
    cursor += w + MH_PILL_GAP;
    return center;
  });
}

const MH_CENTERS = computeMhCenters(MH_PILL_WIDTHS);

interface SpecialistArc {
  readonly from: number;
  readonly to: number; // always strictly < from (causal left-to-right reading)
  readonly pct: number;
  readonly ctrlY: number;
  readonly labelY: number;
  readonly note: string;
}

const HEAD1_ARCS: readonly SpecialistArc[] = [
  { from: 3, to: 2, pct: 68, ctrlY: 74, labelY: 105, note: 'who rested' },
  { from: 5, to: 2, pct: 74, ctrlY: 18, labelY: 57, note: 'who "it" refers to' },
  { from: 6, to: 5, pct: 61, ctrlY: 74, labelY: 86, note: 'who ran' },
];

const HEAD2_ARCS: readonly SpecialistArc[] = [
  { from: 2, to: 1, pct: 72, ctrlY: 184, labelY: 156, note: 'what kind of fox' },
  { from: 3, to: 1, pct: 65, ctrlY: 238, labelY: 205, note: 'why it rested' },
  { from: 6, to: 4, pct: 63, ctrlY: 202, labelY: 187, note: 'when it ran' },
];

type HeadView = 'h1' | 'h2' | 'both';

export function MultiHeadCausalLab() {
  const [tab, setTab] = useState<'causal' | 'heads'>('causal');
  const [causalMask, setCausalMask] = useState(true);
  const [activeRow, setActiveRow] = useState(2); // default "fox"
  const [headView, setHeadView] = useState<HeadView>('h1');

  const activeWord = CAUSAL_TOKENS[activeRow];
  const visibleWords = causalMask ? CAUSAL_TOKENS.slice(0, activeRow + 1) : [...CAUSAL_TOKENS];
  const blockedWords = causalMask ? CAUSAL_TOKENS.slice(activeRow + 1) : [];

  const showH1 = headView === 'h1' || headView === 'both';
  const showH2 = headView === 'h2' || headView === 'both';

  const causalTakeaway = causalMask
    ? blockedWords.length > 0
      ? `No-Peeking Mask ON for "${activeWord}": it can read past and present words (${visibleWords.join(', ')}), while future words to its right (${blockedWords.join(', ')}) are Blocked (0%). That stops the model from cheating while practicing next-word prediction!`
      : `No-Peeking Mask ON for "${activeWord}": because "${activeWord}" is the final word in the sentence, every other word is already in the past, so it can safely read all 5 words!`
    : `No-Peeking Mask OFF for "${activeWord}": every word can look freely both left and right across all 5 words. That is great for search and reading tasks, but forbidden when practicing writing because "${activeWord}" would peek right at the answer!`;

  const headsTakeaway =
    headView === 'h1'
      ? 'Head 1 (Subject & Pronoun Specialist) focuses on who did what: linking "it" back to "fox" (74%), "rested" back to "fox" (68%), and "ran" back to "it" (61%). Switch to Head 2 or Both Heads Together to see what a second specialist catches!'
      : headView === 'h2'
        ? 'Head 2 (Description & Context Specialist) focuses on qualities and timing: linking "fox" and "rested" back to "tired", and linking "ran" back to "after". Every arc still reads strictly left-to-right (past words only)!'
        : 'Both Heads Together! At the exact same instant, Head 1 tracks who did the action (purple arcs above) while Head 2 tracks descriptions and timing (teal arcs below). Real LLMs run 32 to 128 specialist heads side by side in every layer and combine their notes!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: No-Peeking Mask &amp; Multi-Head Specialists
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose attention feature"
        >
          <button
            type="button"
            aria-pressed={tab === 'causal'}
            onClick={() => setTab('causal')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-semibold transition-colors ${
              tab === 'causal'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. No-Peeking Mask
          </button>
          <button
            type="button"
            aria-pressed={tab === 'heads'}
            onClick={() => setTab('heads')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-semibold transition-colors ${
              tab === 'heads'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Specialist Readers (Multi-Head)
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {tab === 'causal' ? (
          <>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
              <div className="text-xs text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">Try it:</strong> Click any word row to see what it can read!
              </div>

              <div
                className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
                role="group"
                aria-label="Toggle no-peeking causal mask"
              >
                <button
                  type="button"
                  aria-pressed={causalMask}
                  onClick={() => setCausalMask(true)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
                    causalMask
                      ? 'bg-[var(--color-accent)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  No-Peeking Mask (Writing)
                </button>
                <button
                  type="button"
                  aria-pressed={!causalMask}
                  onClick={() => setCausalMask(false)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
                    !causalMask
                      ? 'bg-[var(--color-domain-3)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  Full Sentence (Reading)
                </button>
              </div>
            </div>

            {/* Active word reading summary strip */}
            <div className="mb-3.5 flex flex-wrap items-center gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs">
              <span className="font-semibold text-[var(--color-text)]">
                Selected word <span className="font-mono text-[var(--color-accent-text)]">"{activeWord}"</span>:
              </span>
              <span className="inline-flex flex-wrap items-center gap-1 text-[var(--color-domain-4)]">
                <span className="font-semibold">Can read:</span>
                {visibleWords.map((w) => (
                  <span
                    key={`vis-${w}`}
                    className="rounded border border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/15 px-1.5 py-0.5 font-mono text-[11px] font-bold"
                  >
                    {w}
                  </span>
                ))}
              </span>
              {blockedWords.length > 0 && (
                <span className="inline-flex flex-wrap items-center gap-1 text-[var(--color-domain-6)]">
                  <span className="font-semibold">Hidden future:</span>
                  {blockedWords.map((w) => (
                    <span
                      key={`blk-${w}`}
                      className="rounded border border-dashed border-[var(--color-domain-6)]/45 bg-[var(--color-domain-6)]/10 px-1.5 py-0.5 font-mono text-[11px] font-bold"
                    >
                      {w}
                    </span>
                  ))}
                </span>
              )}
            </div>

            <div className="mb-2 text-center text-[11px] font-semibold text-[var(--color-text-subtle)]">
              Current Word (Row) -&gt; Words It Can See (Columns)
            </div>

            <div className="overflow-x-auto pb-1">
              <div className="mx-auto grid w-fit grid-cols-6 gap-1.5 text-center font-mono text-xs">
                <div className="flex items-end justify-end pr-2 text-[10px] font-semibold uppercase tracking-wide text-[var(--color-text-subtle)]">
                  Row
                </div>
                {CAUSAL_TOKENS.map((t) => (
                  <div key={`col-${t}`} className="py-1 font-bold text-[var(--color-text-muted)]">
                    {t}
                  </div>
                ))}

                {CAUSAL_TOKENS.map((rowTok, r) => {
                  const isActiveRow = r === activeRow;
                  return (
                    <div key={`row-${rowTok}`} className="contents">
                      <button
                        type="button"
                        aria-pressed={isActiveRow}
                        onClick={() => setActiveRow(r)}
                        className={`flex min-h-[42px] cursor-pointer items-center justify-end rounded-[var(--radius-sm)] border px-2.5 text-xs font-bold transition-colors ${
                          isActiveRow
                            ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                            : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                        }`}
                      >
                        {rowTok}
                      </button>

                      {CAUSAL_TOKENS.map((colTok, c) => {
                        const blocked = causalMask && c > r;
                        return (
                          <button
                            key={`${r}-${c}`}
                            type="button"
                            onClick={() => setActiveRow(r)}
                            aria-label={`Row ${rowTok}, column ${colTok}: ${blocked ? 'Blocked 0%' : 'Can see'}`}
                            className={`flex h-[42px] w-[70px] cursor-pointer flex-col items-center justify-center rounded-[var(--radius-sm)] text-[10.5px] font-semibold leading-tight transition-all ${
                              blocked
                                ? 'border border-dashed border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/12 text-[var(--color-domain-6)]'
                                : 'border border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
                            } ${
                              isActiveRow
                                ? 'ring-2 ring-[var(--color-accent)] ring-offset-1 ring-offset-[var(--color-bg-subtle)]'
                                : 'opacity-50 hover:opacity-85'
                            }`}
                          >
                            {blocked ? (
                              <>
                                <span>Blocked</span>
                                <span className="text-[9.5px] opacity-85">(0%)</span>
                              </>
                            ) : (
                              <span>✓ Sees</span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="mt-3 text-center text-[11px] text-[var(--color-text-subtle)]">
              Math note: Behind the scenes, each <strong className="text-[var(--color-domain-6)]">Blocked (0%)</strong>{' '}
              cell is set to negative infinity (<span className="font-mono">-∞</span>) right before Softmax so its spotlight percentage becomes exact <span className="font-mono">0%</span>.
            </div>
          </>
        ) : (
          <>
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2.5">
              <div className="text-xs text-[var(--color-text-muted)]">
                <strong className="text-[var(--color-text)]">Compare specialists:</strong> Switch between Head 1, Head 2, or both at once!
              </div>

              <div className="flex flex-wrap gap-1.5" role="group" aria-label="Choose attention head view">
                {(
                  [
                    { id: 'h1', label: 'Head 1: Subject & Pronoun' },
                    { id: 'h2', label: 'Head 2: Description & Context' },
                    { id: 'both', label: 'Both Heads Together' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={headView === opt.id}
                    onClick={() => setHeadView(opt.id)}
                    className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                      headView === opt.id
                        ? opt.id === 'h2'
                          ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
                          : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            <svg
              viewBox={`0 0 ${MH_W} ${MH_H}`}
              className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
              role="img"
              aria-label="Multi-head attention spotlight arcs across the sentence The tired fox rested after it ran, reading strictly left to right"
            >
              <defs>
                <marker
                  id="mh-arrow-h1"
                  viewBox="0 0 10 10"
                  refX="7"
                  refY="5"
                  markerWidth="5.5"
                  markerHeight="5.5"
                  orient="auto"
                >
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--color-accent)" />
                </marker>
                <marker
                  id="mh-arrow-h2"
                  viewBox="0 0 10 10"
                  refX="7"
                  refY="5"
                  markerWidth="5.5"
                  markerHeight="5.5"
                  orient="auto"
                >
                  <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="var(--color-domain-3)" />
                </marker>
              </defs>

              {/* Causal direction badge */}
              <text
                x={MH_W - 14}
                y={18}
                textAnchor="end"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-text-subtle)"
              >
                Left-to-right reading (past words only)
              </text>

              {/* Top lane title (Head 1) */}
              <text
                x={14}
                y={18}
                textAnchor="start"
                fontSize="10"
                fontWeight="700"
                fill={showH1 ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}
                opacity={showH1 ? 1 : 0.35}
              >
                Head 1 (above): Subject &amp; Pronoun links
              </text>

              {/* Bottom lane title (Head 2) */}
              <text
                x={14}
                y={MH_H - 10}
                textAnchor="start"
                fontSize="10"
                fontWeight="700"
                fill={showH2 ? 'var(--color-domain-3)' : 'var(--color-text-subtle)'}
                opacity={showH2 ? 1 : 0.35}
              >
                Head 2 (below): Description &amp; Context links
              </text>

              {/* Head 1 arcs (above pills) */}
              {showH1 &&
                HEAD1_ARCS.map((arc) => {
                  const x1 = MH_CENTERS[arc.from];
                  const x2 = MH_CENTERS[arc.to];
                  const midX = Number(((x1 + x2) / 2).toFixed(1));
                  const edgeY = MH_PILL_Y - MH_PILL_H / 2;
                  return (
                    <g key={`h1-${arc.from}-${arc.to}`}>
                      <path
                        d={`M ${x1} ${edgeY} Q ${midX} ${arc.ctrlY} ${x2} ${edgeY - 3}`}
                        fill="none"
                        stroke="var(--color-accent)"
                        strokeWidth={arc.pct >= 70 ? 3.2 : 2.5}
                        strokeLinecap="round"
                        markerEnd="url(#mh-arrow-h1)"
                      />
                      <rect
                        x={Number((midX - 17).toFixed(1))}
                        y={arc.labelY - 11}
                        width={34}
                        height={14}
                        rx={4}
                        fill="var(--color-bg)"
                        opacity={0.92}
                      />
                      <text
                        x={midX}
                        y={arc.labelY}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontWeight="800"
                        fontFamily="var(--font-mono)"
                        fill="var(--color-accent-text)"
                      >
                        {arc.pct}%
                      </text>
                    </g>
                  );
                })}

              {/* Head 2 arcs (below pills) */}
              {showH2 &&
                HEAD2_ARCS.map((arc) => {
                  const x1 = MH_CENTERS[arc.from];
                  const x2 = MH_CENTERS[arc.to];
                  const midX = Number(((x1 + x2) / 2).toFixed(1));
                  const edgeY = MH_PILL_Y + MH_PILL_H / 2;
                  return (
                    <g key={`h2-${arc.from}-${arc.to}`}>
                      <path
                        d={`M ${x1} ${edgeY} Q ${midX} ${arc.ctrlY} ${x2} ${edgeY + 3}`}
                        fill="none"
                        stroke="var(--color-domain-3)"
                        strokeWidth={arc.pct >= 70 ? 3.2 : 2.5}
                        strokeLinecap="round"
                        markerEnd="url(#mh-arrow-h2)"
                      />
                      <rect
                        x={Number((midX - 17).toFixed(1))}
                        y={arc.labelY - 11}
                        width={34}
                        height={14}
                        rx={4}
                        fill="var(--color-bg)"
                        opacity={0.92}
                      />
                      <text
                        x={midX}
                        y={arc.labelY}
                        textAnchor="middle"
                        fontSize="10.5"
                        fontWeight="800"
                        fontFamily="var(--font-mono)"
                        fill="var(--color-domain-3)"
                      >
                        {arc.pct}%
                      </text>
                    </g>
                  );
                })}

              {/* Sentence word pills */}
              {MH_TOKENS.map((tok, i) => {
                const pw = MH_PILL_WIDTHS[i];
                const isH1Key = showH1 && (i === 2 || i === 5);
                const isH2Key = showH2 && (i === 1 || i === 4);
                const stroke = isH1Key
                  ? 'var(--color-accent)'
                  : isH2Key
                    ? 'var(--color-domain-3)'
                    : 'var(--color-border)';
                const fill = isH1Key
                  ? 'var(--color-accent-subtle)'
                  : 'var(--color-bg-subtle)';
                return (
                  <g key={`mhtok-${tok}`}>
                    <rect
                      x={Number((MH_CENTERS[i] - pw / 2).toFixed(1))}
                      y={MH_PILL_Y - MH_PILL_H / 2}
                      width={pw}
                      height={MH_PILL_H}
                      rx={8}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={isH1Key || isH2Key ? '2' : '1.2'}
                    />
                    <text
                      x={MH_CENTERS[i]}
                      y={MH_PILL_Y + 4}
                      textAnchor="middle"
                      fontSize="12"
                      fontWeight={isH1Key || isH2Key ? '700' : '500'}
                      fill="var(--color-text)"
                    >
                      {tok}
                    </text>
                  </g>
                );
              })}
            </svg>

            {/* Plain-English breakdown pills */}
            <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
              {showH1 && (
                <div className="rounded-[var(--radius-md)] border border-[var(--color-accent)]/40 bg-[var(--color-bg)] p-3 text-xs">
                  <div className="mb-1.5 font-bold text-[var(--color-accent-text)]">
                    Head 1 finds (Subject &amp; Pronoun):
                  </div>
                  <div className="flex flex-col gap-1 text-[11.5px] text-[var(--color-text-muted)]">
                    {HEAD1_ARCS.map((arc) => (
                      <div key={`h1-txt-${arc.from}-${arc.to}`}>
                        <span className="font-mono font-semibold text-[var(--color-text)]">
                          "{MH_TOKENS[arc.from]}" -&gt; "{MH_TOKENS[arc.to]}"
                        </span>{' '}
                        ({arc.pct}%: {arc.note})
                      </div>
                    ))}
                  </div>
                </div>
              )}
              {showH2 && (
                <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-3)]/40 bg-[var(--color-bg)] p-3 text-xs">
                  <div className="mb-1.5 font-bold text-[var(--color-domain-3)]">
                    Head 2 finds (Description &amp; Context):
                  </div>
                  <div className="flex flex-col gap-1 text-[11.5px] text-[var(--color-text-muted)]">
                    {HEAD2_ARCS.map((arc) => (
                      <div key={`h2-txt-${arc.from}-${arc.to}`}>
                        <span className="font-mono font-semibold text-[var(--color-text)]">
                          "{MH_TOKENS[arc.from]}" -&gt; "{MH_TOKENS[arc.to]}"
                        </span>{' '}
                        ({arc.pct}%: {arc.note})
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {tab === 'causal' ? causalTakeaway : headsTakeaway}
        </div>
      </div>
    </div>
  );
}
