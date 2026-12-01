import { useState } from 'react';

const W = 680;
const H = 228;
const PAD = { top: 24, right: 24, bottom: 38, left: 40 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

interface AnchorWord {
  readonly word: string;
  readonly x: number;
  readonly y: number;
  readonly group: 'river' | 'money';
  readonly labelBelow?: boolean;
}

const ANCHORS: readonly AnchorWord[] = [
  { word: 'river', x: 13, y: 66, group: 'river' },
  { word: 'shore', x: 27, y: 68, group: 'river' },
  { word: 'water', x: 16, y: 26, group: 'river', labelBelow: true },
  { word: 'money', x: 85, y: 68, group: 'money' },
  { word: 'loan', x: 86, y: 36, group: 'money', labelBelow: true },
  { word: 'vault', x: 74, y: 24, group: 'money', labelBelow: true },
];

export function ContextShiftLab() {
  const [sentence, setSentence] = useState<'river' | 'money'>('river');
  const [contextual, setContextual] = useState(false);

  const sx = (x: number) => Number((PAD.left + (x / 100) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((100 - y) / 100) * PH).toFixed(1));

  // Position of "bank" stays frozen at center (50, 50) in Static mode,
  // and smoothly glides to the matching neighborhood in Contextual mode!
  const bankPos = !contextual
    ? { x: 50, y: 50 }
    : sentence === 'river'
      ? { x: 24, y: 46 }
      : { x: 74, y: 52 };

  const bx = sx(bankPos.x);
  const by = sy(bankPos.y);
  const cx = sx(50);
  const cy = sy(50);

  const takeawayText = !contextual
    ? sentence === 'river'
      ? 'Notice the trap: even though the sentence clearly mentions "river", this old frozen map pins "bank" at one permanent blurry midpoint halfway between water and money. Try clicking the cash sentence (it still will not budge!), then switch to Contextual (Reads Neighbors) above.'
      : 'Still stuck in the middle! Switching to "deposited cash" did not move "bank" at all because static dictionaries only store ONE frozen coordinate per spelling. Now click Contextual (Reads Neighbors) above to watch it glide to the right meaning!'
    : sentence === 'river'
      ? 'Watch it glide! Reading the nearby word "river" pulls "bank" smoothly out of the center and right into the River / Nature neighborhood beside "river", "shore", and "water". Switch to the cash sentence to watch it cross the map!'
      : 'Clean jump! Spotting "deposited cash" slides "bank" straight into the Money / Finance neighborhood next to "money", "vault", and "loan". Modern language models reshape every word coordinate using its surrounding words.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-3)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Frozen Map vs. Context-Aware Meaning (&quot;bank&quot;)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose static or contextual embedding mode"
        >
          <button
            type="button"
            aria-pressed={!contextual}
            onClick={() => setContextual(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              !contextual ? 'bg-[var(--color-domain-6)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Static (Old Frozen Map)
          </button>
          <button
            type="button"
            aria-pressed={contextual}
            onClick={() => setContextual(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              contextual ? 'bg-[var(--color-domain-4)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Contextual (Reads Neighbors)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 px-1 text-xs text-[var(--color-text-muted)]">
          Step 1: Switch sentences below while on the frozen map. Step 2: Turn on{' '}
          <strong className="text-[var(--color-text)]">Contextual (Reads Neighbors)</strong> above and watch &quot;bank&quot; glide!
        </div>

        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Choose sentence context">
          <button
            type="button"
            aria-pressed={sentence === 'river'}
            onClick={() => setSentence('river')}
            className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-left text-xs font-medium transition-colors ${
              sentence === 'river'
                ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)]/20 text-[var(--color-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            &quot;I sat peacefully by the <strong className="text-[var(--color-domain-3)]">river</strong>{' '}
            <strong>bank</strong>.&quot;
          </button>
          <button
            type="button"
            aria-pressed={sentence === 'money'}
            onClick={() => setSentence('money')}
            className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-left text-xs font-medium transition-colors ${
              sentence === 'money'
                ? 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)]/20 text-[var(--color-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            &quot;I deposited <strong className="text-[var(--color-domain-5)]">cash</strong> at the{' '}
            <strong>bank</strong>.&quot;
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Position of the word bank shifting smoothly between river and money neighborhoods"
        >
          {/* Left neighborhood zone: River / Nature */}
          <rect
            x={48}
            y={30}
            width={198}
            height={154}
            rx={14}
            fill="var(--color-domain-3)"
            fillOpacity={contextual && sentence === 'river' ? 0.14 : 0.05}
            stroke="var(--color-domain-3)"
            strokeOpacity={contextual && sentence === 'river' ? 0.65 : 0.25}
            strokeWidth={contextual && sentence === 'river' ? 1.8 : 1}
            className="transition-all duration-500 motion-reduce:transition-none"
          />
          <text
            x={147}
            y={46}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-3)"
            opacity={contextual && sentence === 'river' ? 1 : 0.75}
          >
            RIVER / NATURE
          </text>

          {/* Right neighborhood zone: Money / Finance */}
          <rect
            x={434}
            y={30}
            width={198}
            height={154}
            rx={14}
            fill="var(--color-domain-5)"
            fillOpacity={contextual && sentence === 'money' ? 0.14 : 0.05}
            stroke="var(--color-domain-5)"
            strokeOpacity={contextual && sentence === 'money' ? 0.65 : 0.25}
            strokeWidth={contextual && sentence === 'money' ? 1.8 : 1}
            className="transition-all duration-500 motion-reduce:transition-none"
          />
          <text
            x={533}
            y={46}
            textAnchor="middle"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-5)"
            opacity={contextual && sentence === 'money' ? 1 : 0.75}
          >
            MONEY / FINANCE
          </text>

          {/* Starting midpoint reference pin */}
          <circle cx={cx} cy={cy} r={3.5} fill="none" stroke="var(--color-text-subtle)" strokeWidth="1.2" opacity={0.6} />
          <text x={cx} y={cy + 27} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
            {contextual ? 'starting lookup spot' : 'stuck in the middle'}
          </text>

          {/* Static conflict lines (pulled weakly in both directions) */}
          {!contextual && (
            <g opacity={0.45}>
              <line x1={cx} y1={cy} x2={sx(24)} y2={sy(46)} stroke="var(--color-domain-3)" strokeDasharray="3 4" strokeWidth="1.4" />
              <line x1={cx} y1={cy} x2={sx(74)} y2={sy(52)} stroke="var(--color-domain-5)" strokeDasharray="3 4" strokeWidth="1.4" />
            </g>
          )}

          {/* Contextual travel trail from center to active neighborhood */}
          {contextual && (
            <line
              x1={cx}
              y1={cy}
              x2={bx}
              y2={by}
              stroke={sentence === 'river' ? 'var(--color-domain-3)' : 'var(--color-domain-5)'}
              strokeWidth="2"
              strokeDasharray="5 3"
              opacity={0.7}
            />
          )}

          {/* Contextual neighbor links */}
          {contextual &&
            ANCHORS.filter((a) => a.group === sentence).map((a) => (
              <line
                key={`link-${a.word}`}
                x1={bx}
                y1={by}
                x2={sx(a.x)}
                y2={sy(a.y)}
                stroke={a.group === 'river' ? 'var(--color-domain-3)' : 'var(--color-domain-5)'}
                strokeWidth="1.5"
                strokeDasharray="3 3"
                opacity={0.65}
              />
            ))}

          {/* Neighborhood anchor words */}
          {ANCHORS.map((a) => {
            const col = a.group === 'river' ? 'var(--color-domain-3)' : 'var(--color-domain-5)';
            const isActiveGroup = contextual && a.group === sentence;
            const textY = Number((sy(a.y) + (a.labelBelow ? 16 : -10)).toFixed(1));
            return (
              <g key={a.word}>
                <circle
                  cx={sx(a.x)}
                  cy={sy(a.y)}
                  r={isActiveGroup ? 6 : 5}
                  fill={col}
                  stroke="var(--color-bg)"
                  strokeWidth="1.6"
                />
                <text
                  x={sx(a.x)}
                  y={textY}
                  textAnchor="middle"
                  fontSize="10.5"
                  fontWeight={isActiveGroup ? '700' : '600'}
                  fill={isActiveGroup ? 'var(--color-text)' : 'var(--color-text-muted)'}
                >
                  {a.word}
                </text>
              </g>
            );
          })}

          {/* Smoothly gliding "bank" dot group */}
          <g
            style={{ transform: `translate(${bx}px, ${by}px)` }}
            className="transition-all duration-500 ease-out motion-reduce:transition-none"
          >
            <circle
              cx={0}
              cy={0}
              r={15}
              fill={contextual ? 'var(--color-accent)' : 'var(--color-domain-6)'}
              fillOpacity={0.18}
              stroke={contextual ? 'var(--color-accent)' : 'var(--color-domain-6)'}
              strokeWidth="2"
              strokeDasharray="3 2"
            />
            <circle
              cx={0}
              cy={0}
              r={7.5}
              fill={contextual ? 'var(--color-accent)' : 'var(--color-domain-6)'}
              stroke="var(--color-bg)"
              strokeWidth="2"
            />
            <text
              x={0}
              y={-19}
              textAnchor="middle"
              fontSize="12"
              fontWeight="800"
              fill={contextual ? 'var(--color-accent-text)' : 'var(--color-domain-6)'}
            >
              &quot;bank&quot;
            </text>
          </g>

          <text x={PAD.left + PW / 2} y={H - 10} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {!contextual
              ? 'Frozen map: "bank" stays trapped at one blurry midpoint no matter which sentence you pick.'
              : sentence === 'river'
                ? 'Context-aware: spotting "river" glides "bank" cleanly into the River / Nature neighborhood!'
                : 'Context-aware: spotting "cash" glides "bank" cleanly into the Money / Finance neighborhood!'}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Takeaway: </strong>
          {takeawayText}
        </div>
      </div>
    </div>
  );
}
