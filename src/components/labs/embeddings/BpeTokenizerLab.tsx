import { useState } from 'react';

interface TokenChip {
  readonly text: string;
  readonly id: number;
  readonly isByte?: boolean;
  readonly sliceIndex: number;
}

interface TokenizerSample {
  readonly label: string;
  readonly raw: string;
  readonly slices: readonly string[];
  readonly tokens: readonly TokenChip[];
  readonly byteNote?: string;
  readonly lesson: string;
}

const EXAMPLES: Record<string, TokenizerSample> = {
  everyday: {
    label: '1. Everyday Sentence',
    raw: 'Unbelievable coffee prices!',
    slices: ['Un', 'believ', 'able', ' coffee', ' prices', '!'],
    tokens: [
      { text: 'Un', id: 1844, sliceIndex: 0 },
      { text: 'believ', id: 42910, sliceIndex: 1 },
      { text: 'able', id: 489, sliceIndex: 2 },
      { text: ' coffee', id: 6891, sliceIndex: 3 },
      { text: ' prices', id: 7609, sliceIndex: 4 },
      { text: '!', id: 0, sliceIndex: 5 },
    ],
    lesson:
      'Common words like " coffee" stay whole as 1 piece (including their leading space), while rarer words like "Unbelievable" snap cleanly into reusable Lego-like pieces ("Un" + "believ" + "able") so the model never gets stuck on an unfamiliar word.',
  },
  strawberry: {
    label: '2. The "Strawberry" Riddle',
    raw: 'How many r in strawberry?',
    slices: ['How', ' many', ' r', ' in', ' straw', 'berry', '?'],
    tokens: [
      { text: 'How', id: 4438, sliceIndex: 0 },
      { text: ' many', id: 1690, sliceIndex: 1 },
      { text: ' r', id: 436, sliceIndex: 2 },
      { text: ' in', id: 304, sliceIndex: 3 },
      { text: ' straw', id: 34276, sliceIndex: 4 },
      { text: 'berry', id: 17118, sliceIndex: 5 },
      { text: '?', id: 30, sliceIndex: 6 },
    ],
    lesson:
      'Aha! Now you see why AI models historically struggled to count the 3 "r"s in "strawberry": the model NEVER sees individual letters s-t-r-a-w-b-e-r-r-y. It receives just TWO numbered IDs: [34276, 17118].',
  },
  code: {
    label: '3. Numbers & Code',
    raw: 'total = 2026 + 48192',
    slices: ['total', ' =', ' 202', '6', ' +', ' 481', '92'],
    tokens: [
      { text: 'total', id: 2860, sliceIndex: 0 },
      { text: ' =', id: 284, sliceIndex: 1 },
      { text: ' 202', id: 1049, sliceIndex: 2 },
      { text: '6', id: 21, sliceIndex: 3 },
      { text: ' +', id: 1343, sliceIndex: 4 },
      { text: ' 481', id: 24107, sliceIndex: 5 },
      { text: '92', id: 4994, sliceIndex: 6 },
    ],
    lesson:
      'Multi-digit numbers get chopped into uneven 2- or 3-digit chunks ("202" + "6" and "481" + "92") depending on how often they appeared during training, which is a big reason raw language models used to slip on mental arithmetic until they gained calculator and code tools.',
  },
  multilingual: {
    label: '4. Non-English & Emoji',
    raw: 'Bonjour 🚀',
    slices: ['Bon', 'jour', ' ', '🚀'],
    tokens: [
      { text: 'Bon', id: 33288, sliceIndex: 0 },
      { text: 'jour', id: 22195, sliceIndex: 1 },
      { text: ' ', id: 220, sliceIndex: 2 },
      { text: 'piece 1/4 (F0)', id: 9468, isByte: true, sliceIndex: 3 },
      { text: 'piece 2/4 (9F)', id: 248, isByte: true, sliceIndex: 3 },
      { text: 'piece 3/4 (9A)', id: 222, isByte: true, sliceIndex: 3 },
      { text: 'piece 4/4 (80)', id: 128, isByte: true, sliceIndex: 3 },
    ],
    byteNote:
      'Unfamiliar emoji fallback: the single rocket emoji 🚀 breaks down into 4 raw byte pieces (piece 1/4 through piece 4/4) so no unknown symbol can ever crash the model!',
    lesson:
      'When the tokenizer meets an unfamiliar emoji or less common script, it falls back safely to raw byte pieces so nothing ever crashes. The trade-off is cost: emojis and non-English languages often use 2x to 4x more tokens per sentence than English.',
  },
};

const CHIP_PALETTE = [
  'border-[var(--color-accent)]/50 bg-[var(--color-accent)]/15 text-[var(--color-accent-text)]',
  'border-[var(--color-domain-4)]/50 bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]',
  'border-[var(--color-domain-5)]/50 bg-[var(--color-domain-5)]/15 text-[var(--color-domain-5)]',
  'border-[var(--color-domain-3)]/50 bg-[var(--color-domain-3)]/15 text-[var(--color-domain-3)]',
];

const SLICE_PALETTE = [
  'bg-[var(--color-accent)]/20 border-b-2 border-[var(--color-accent)]',
  'bg-[var(--color-domain-4)]/20 border-b-2 border-[var(--color-domain-4)]',
  'bg-[var(--color-domain-5)]/20 border-b-2 border-[var(--color-domain-5)]',
  'bg-[var(--color-domain-3)]/20 border-b-2 border-[var(--color-domain-3)]',
];

export function BpeTokenizerLab() {
  const [key, setKey] = useState<string>('everyday');
  const [activeSlice, setActiveSlice] = useState<number | null>(null);
  const active = EXAMPLES[key];

  const handleSelectSample = (sampleKey: string) => {
    setKey(sampleKey);
    setActiveSlice(null);
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Inside a BPE Subword Tokenizer (Text to IDs)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {Array.from(active.raw).length} chars -&gt;{' '}
          <strong className="text-[var(--color-accent-text)]">{active.tokens.length} tokens</strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-2.5 text-xs text-[var(--color-text-muted)]">
          Step 1: Pick a sample sentence below. Step 2: Click or hover any token chip to highlight where it came from!
        </div>

        <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Choose text sample">
          {Object.entries(EXAMPLES).map(([k, ex]) => (
            <button
              key={k}
              type="button"
              aria-pressed={key === k}
              onClick={() => handleSelectSample(k)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-xs font-semibold leading-snug transition-colors ${
                key === k
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {ex.label}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Raw Input String (Color-Sliced Into Reusable Pieces)
          </span>

          <div className="mt-2 flex flex-wrap items-baseline gap-y-1 font-mono text-sm font-semibold text-[var(--color-text)]">
            <span className="mr-0.5 text-[var(--color-text-subtle)]">"</span>
            {active.slices.map((slice, idx) => {
              const isHighlighted = activeSlice === idx;
              const isDimmed = activeSlice !== null && !isHighlighted;
              return (
                <span
                  key={`${key}-slice-${idx}`}
                  onMouseEnter={() => setActiveSlice(idx)}
                  onMouseLeave={() => setActiveSlice(null)}
                  className={`rounded-t px-0.5 py-0.5 whitespace-pre transition-opacity ${
                    SLICE_PALETTE[idx % SLICE_PALETTE.length]
                  } ${isHighlighted ? 'ring-2 ring-[var(--color-accent)]' : ''} ${
                    isDimmed ? 'opacity-40' : 'opacity-100'
                  }`}
                >
                  {slice}
                </span>
              );
            })}
            <span className="ml-0.5 text-[var(--color-text-subtle)]">"</span>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Subword Token Chips &amp; Vocabulary IDs Seen by the Model
            </span>
            <span className="inline-flex items-center gap-1.5 text-[11px] text-[var(--color-text-muted)]">
              <span
                className="inline-flex items-center justify-center rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-bold text-[var(--color-text)]"
                aria-hidden="true"
              >
                ␣
              </span>
              <span>= leading space attached to word</span>
            </span>
          </div>

          <div className="mt-2.5 flex flex-wrap gap-2" role="group" aria-label="Inspect individual token chips">
            {active.tokens.map((tok, i) => {
              const paletteIdx = tok.isByte ? 3 : tok.sliceIndex % CHIP_PALETTE.length;
              const isHighlighted = activeSlice === tok.sliceIndex;
              const isDimmed = activeSlice !== null && !isHighlighted;
              const displayLabel = tok.isByte ? tok.text : tok.text.replace(/^ /, '␣');
              return (
                <button
                  key={`${key}-${tok.text}-${i}`}
                  type="button"
                  aria-pressed={isHighlighted}
                  onClick={() => setActiveSlice(isHighlighted ? null : tok.sliceIndex)}
                  onMouseEnter={() => setActiveSlice(tok.sliceIndex)}
                  onMouseLeave={() => setActiveSlice(null)}
                  className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-left font-mono text-xs transition-all ${
                    CHIP_PALETTE[paletteIdx]
                  } ${tok.isByte ? 'border-dashed' : ''} ${
                    isHighlighted ? 'ring-2 ring-[var(--color-accent)] ring-offset-1 ring-offset-[var(--color-bg)]' : ''
                  } ${isDimmed ? 'opacity-45' : 'opacity-100'}`}
                >
                  <span className="block font-bold">{displayLabel}</span>
                  <span className="block text-[10px] opacity-85">ID {tok.id}</span>
                </button>
              );
            })}
          </div>

          {active.byteNote && (
            <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-domain-3)]/40 bg-[var(--color-domain-3)]/10 px-3 py-2 text-xs text-[var(--color-text)]">
              {active.byteNote}
            </div>
          )}
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">Takeaway: </strong>
          {active.lesson}
        </div>
      </div>
    </div>
  );
}
