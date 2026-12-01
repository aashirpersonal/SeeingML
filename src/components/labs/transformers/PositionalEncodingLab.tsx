import { useState } from 'react';

const W = 680;
const H = 232;

const CLOCK_SLOTS = [
  { slot: 'Slot 1 (1st)', angleDeg: 0, label: 'Clock: 0 deg' },
  { slot: 'Slot 2 (2nd)', angleDeg: 60, label: 'Clock: 60 deg' },
  { slot: 'Slot 3 (3rd)', angleDeg: 120, label: 'Clock: 120 deg' },
] as const;

// Fixed unordered bag positions so swapping words literally changes NOTHING when Position Info is OFF
const BAG_WORDS = [
  { word: 'bites', x: 200, y: 122 },
  { word: 'dog', x: 340, y: 84 },
  { word: 'man', x: 480, y: 122 },
] as const;

export function PositionalEncodingLab() {
  const [posOn, setPosOn] = useState(false);
  const [swapped, setSwapped] = useState(false);
  const [swappedWhileOff, setSwappedWhileOff] = useState(false);
  const [swappedWhileOn, setSwappedWhileOn] = useState(false);

  const tokens = swapped ? ['Man', 'bites', 'dog'] : ['Dog', 'bites', 'man'];

  const handleSwap = () => {
    setSwapped((prev) => !prev);
    if (!posOn) {
      setSwappedWhileOff(true);
    } else {
      setSwappedWhileOn(true);
    }
  };

  const takeaway = !posOn
    ? swappedWhileOff
      ? `Aha! You flipped the human sentence to "${tokens.join(' ')}", yet the Model's Word Bag stayed 100% identical ({bites, dog, man}). Bare Self-Attention cannot tell who bit whom! Now switch Position Info ON.`
      : 'Position Info is OFF right now. Click "Swap Words" above and watch what happens inside the Model\'s Word Bag below.'
    : swappedWhileOn
      ? `Fixed! Swapping now moves "${tokens[0]}" into Slot 1 (0 deg clock stamp) and "${tokens[2]}" into Slot 3 (120 deg clock stamp). Each word gets a unique wave and rotation stamp (RoPE), so the model immediately knows "${tokens[0]}" did the biting!`
      : `Position Info is ON! "${tokens[0]}" now wears Slot 1 (0 deg) and "${tokens[2]}" wears Slot 3 (120 deg). Click "Swap Words" to watch them trade clock-hand stamps!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full transition-colors"
            style={{ background: posOn ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Position Info &amp; RoPE Clock Stamps
          </span>
        </div>

        <div
          className="grid w-full grid-cols-2 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs sm:inline-flex sm:w-auto"
          role="group"
          aria-label="Toggle Position Info"
        >
          <button
            type="button"
            aria-pressed={!posOn}
            onClick={() => setPosOn(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              !posOn ? 'bg-[var(--color-domain-6)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Position Info: OFF
          </button>
          <button
            type="button"
            aria-pressed={posOn}
            onClick={() => setPosOn(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-semibold transition-colors ${
              posOn ? 'bg-[var(--color-domain-4)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Position Info: ON
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {/* Guided 2-Step Prompt */}
        <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`rounded-full border px-2.5 py-1 font-medium ${
              swappedWhileOff
                ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                : !posOn
                  ? 'border-[var(--color-domain-6)] bg-[var(--color-bg)] text-[var(--color-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)]'
            }`}
          >
            {swappedWhileOff ? 'Done: ' : 'Step 1: '}Click Swap Words while OFF
          </span>
          <span className="text-[var(--color-text-subtle)]" aria-hidden="true">
            -&gt;
          </span>
          <span
            className={`rounded-full border px-2.5 py-1 font-medium ${
              swappedWhileOn
                ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                : posOn
                  ? 'border-[var(--color-domain-4)] bg-[var(--color-bg)] text-[var(--color-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-subtle)]'
            }`}
          >
            {swappedWhileOn ? 'Done: ' : 'Step 2: '}Turn Position Info ON &amp; Swap again
          </span>
        </div>

        {/* Human Sentence + Swap Button */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
          <div className="text-xs sm:text-sm">
            <span className="text-[var(--color-text-subtle)]">Human sentence: </span>
            <strong className="font-mono text-[var(--color-text)]">"{tokens.join(' ')}"</strong>
          </div>
          <button
            type="button"
            onClick={handleSwap}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
          >
            Swap Words ("{swapped ? 'Dog bites man' : 'Man bites dog'}")
          </button>
        </div>

        {/* Visual Comparison SVG */}
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={
            posOn
              ? `Ordered slots with clock-hand stamps showing ${tokens.join(' ')}`
              : 'Unordered word bag containing bites, dog, and man with no word order'
          }
        >
          {!posOn ? (
            <g>
              {/* Unordered Word Bag Container */}
              <rect
                x={86}
                y={24}
                width={508}
                height={150}
                rx={28}
                fill="color-mix(in srgb, var(--color-domain-6) 7%, var(--color-bg-subtle))"
                stroke="var(--color-domain-6)"
                strokeWidth="2"
                strokeDasharray="7 5"
              />
              <rect
                x={172}
                y={12}
                width={336}
                height={24}
                rx={12}
                fill="var(--color-bg)"
                stroke="var(--color-domain-6)"
                strokeWidth="1.4"
              />
              <text x={340} y={28} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--color-domain-6)">
                Model&apos;s Unordered Word Bag (No Slot Numbers!)
              </text>

              {/* All-to-all orderless links inside the bag */}
              <line x1={200} y1={122} x2={340} y2={84} stroke="var(--color-domain-6)" strokeWidth="1.4" strokeDasharray="3 3" opacity={0.55} />
              <line x1={340} y1={84} x2={480} y2={122} stroke="var(--color-domain-6)" strokeWidth="1.4" strokeDasharray="3 3" opacity={0.55} />
              <line x1={200} y1={122} x2={480} y2={122} stroke="var(--color-domain-6)" strokeWidth="1.4" strokeDasharray="3 3" opacity={0.55} />

              {/* Floating Unordered Bag Chips (strictly identical before & after Swap!) */}
              {BAG_WORDS.map((item) => (
                <g key={item.word}>
                  <rect
                    x={item.x - 52}
                    y={item.y - 22}
                    width={104}
                    height={44}
                    rx={22}
                    fill="var(--color-bg)"
                    stroke="var(--color-domain-6)"
                    strokeWidth="2"
                  />
                  <text x={item.x} y={item.y + 5} textAnchor="middle" fontSize="15" fontWeight="800" fill="var(--color-text)">
                    {item.word}
                  </text>
                </g>
              ))}

              <text x={340} y={160} textAnchor="middle" fontSize="11" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Bag set: &#123; bites, dog, man &#125; (alphabetical soup, zero order!)
              </text>

              {/* Verdict strip */}
              <text x={340} y={208} textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--color-domain-6)">
                {swappedWhileOff
                  ? 'Bug caught! You swapped the sentence, yet the bag stayed 100% IDENTICAL!'
                  : 'Who bit whom? Model cannot tell! Click "Swap Words" above to prove it.'}
              </text>
            </g>
          ) : (
            <g>
              {/* Smooth wave backdrop symbolizing positional wave patterns */}
              <path
                d="M 32 146 Q 186 86 340 146 T 648 146"
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2"
                strokeDasharray="5 4"
                opacity={0.45}
              />
              <path
                d="M 32 146 Q 109 108 186 146 T 340 146 T 494 146 T 648 146"
                fill="none"
                stroke="var(--color-accent)"
                strokeWidth="1.6"
                opacity={0.35}
              />

              {/* Ordered Slot Cards with Mini SVG Clock-Hand Dials */}
              {tokens.map((tok, i) => {
                const cx = 134 + i * 206;
                const slotMeta = CLOCK_SLOTS[i];
                const rad = ((slotMeta.angleDeg - 90) * Math.PI) / 180;
                const clockCx = cx - 44;
                const clockCy = 120;
                const handX = clockCx + Math.cos(rad) * 14;
                const handY = clockCy + Math.sin(rad) * 14;

                return (
                  <g key={`slot-${i}`}>
                    <rect
                      x={cx - 84}
                      y={28}
                      width={168}
                      height={128}
                      rx={14}
                      fill="var(--color-bg-subtle)"
                      stroke="var(--color-domain-4)"
                      strokeWidth="2"
                    />

                    {/* Slot Header Pill */}
                    <rect
                      x={cx - 54}
                      y={18}
                      width={108}
                      height={22}
                      rx={11}
                      fill="var(--color-domain-4)"
                    />
                    <text x={cx} y={33} textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff">
                      {slotMeta.slot}
                    </text>

                    {/* Word */}
                    <text x={cx} y={76} textAnchor="middle" fontSize="18" fontWeight="800" fill="var(--color-text)">
                      "{tok}"
                    </text>

                    {/* Mini RoPE Clock-Hand Dial */}
                    <circle
                      cx={clockCx}
                      cy={clockCy}
                      r={19}
                      fill="var(--color-bg)"
                      stroke="var(--color-domain-4)"
                      strokeWidth="1.8"
                    />
                    {/* 12 / 3 / 6 / 9 tick marks */}
                    <line x1={clockCx} y1={clockCy - 17} x2={clockCx} y2={clockCy - 13} stroke="var(--color-text-subtle)" strokeWidth="1.4" />
                    <line x1={clockCx + 17} y1={clockCy} x2={clockCx + 13} y2={clockCy} stroke="var(--color-text-subtle)" strokeWidth="1.4" />
                    <line x1={clockCx} y1={clockCy + 17} x2={clockCx} y2={clockCy + 13} stroke="var(--color-text-subtle)" strokeWidth="1.4" />
                    <line x1={clockCx - 17} y1={clockCy} x2={clockCx - 13} y2={clockCy} stroke="var(--color-text-subtle)" strokeWidth="1.4" />
                    {/* Clock Hand */}
                    <line
                      x1={clockCx}
                      y1={clockCy}
                      x2={handX}
                      y2={handY}
                      stroke="var(--color-domain-4)"
                      strokeWidth="2.8"
                      strokeLinecap="round"
                    />
                    <circle cx={clockCx} cy={clockCy} r={2.8} fill="var(--color-domain-4)" />

                    {/* Clock Label */}
                    <text x={cx + 28} y={116} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-4)">
                      {slotMeta.label}
                    </text>
                    <text x={cx + 28} y={132} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
                      RoPE angle
                    </text>
                  </g>
                );
              })}

              {/* Verdict strip */}
              <text x={340} y={200} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--color-domain-4)">
                Order saved! "{tokens[0]}" = Slot 1 (0 deg) and "{tokens[2]}" = Slot 3 (120 deg) -&gt; Who bit whom? {tokens[0]}!
              </text>
            </g>
          )}
        </svg>

        {/* Reactive Takeaway Banner */}
        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">Takeaway: </strong>
          {takeaway}
        </div>
      </div>
    </div>
  );
}
