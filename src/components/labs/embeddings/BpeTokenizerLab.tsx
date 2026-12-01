import { useState } from 'react';

interface TokenChip {
  readonly text: string;
  readonly id: number;
}

const EXAMPLES: Record<
  string,
  {
    label: string;
    raw: string;
    tokens: readonly TokenChip[];
    lesson: string;
  }
> = {
  everyday: {
    label: '1. Everyday Sentence',
    raw: 'Unbelievable coffee prices!',
    tokens: [
      { text: 'Un', id: 1844 },
      { text: 'believ', id: 42910 },
      { text: 'able', id: 489 },
      { text: ' coffee', id: 6891 },
      { text: ' prices', id: 7609 },
      { text: '!', id: 0 },
    ],
    lesson: 'Notice how common words like " coffee" get 1 single token ID (including their leading space!), while rarer compound words like "Unbelievable" snap cleanly into reusable BPE subword Lego bricks ("Un" + "believ" + "able") so the model never hits an "unknown word" wall.',
  },
  strawberry: {
    label: '2. The "Strawberry" Riddle',
    raw: 'How many r in strawberry?',
    tokens: [
      { text: 'How', id: 4438 },
      { text: ' many', id: 1690 },
      { text: ' r', id: 436 },
      { text: ' in', id: 304 },
      { text: ' straw', id: 34276 },
      { text: 'berry', id: 17118 },
      { text: '?', id: 30 },
    ],
    lesson: 'Aha! Now you see why LLMs historically fumbled counting the 3 "r"s in "strawberry": the model NEVER sees individual characters s-t-r-a-w-b-e-r-r-y! It sees just TWO integer IDs: [34276, 17118].',
  },
  code: {
    label: '3. Numbers & Code',
    raw: 'total = 2026 + 48192',
    tokens: [
      { text: 'total', id: 2860 },
      { text: ' =', id: 284 },
      { text: ' 202', id: 1049 },
      { text: '6', id: 21 },
      { text: ' +', id: 489 },
      { text: ' 481', id: 24107 },
      { text: '92', id: 4994 },
    ],
    lesson: 'Arbitrary multi-digit numbers get chopped into 2- or 3-digit chunks ("481" + "92") depending on training frequency, which is one reason raw LLMs used to slip on multi-digit mental arithmetic until they gained calculator / Python tools!',
  },
  multilingual: {
    label: '4. Non-English & Emoji',
    raw: 'Bonjour 🚀',
    tokens: [
      { text: 'Bon', id: 33288 },
      { text: 'jour', id: 22195 },
      { text: ' ', id: 220 },
      { text: 'byte(F0)', id: 9468 },
      { text: 'byte(9F)', id: 248 },
      { text: 'byte(9A)', id: 222 },
      { text: 'byte(80)', id: 128 },
    ],
    lesson: 'Byte-level BPE falls back safely to raw UTF-8 bytes for rare emojis or underrepresented languages: nothing ever crashes, though rarer languages consume 2x to 4x more tokens (and API cost!) per sentence than English.',
  },
};

const CHIP_PALETTE = [
  'border-[var(--color-accent)]/50 bg-[var(--color-accent)]/15 text-[var(--color-accent-text)]',
  'border-[#4aaa80]/50 bg-[#4aaa80]/15 text-[var(--color-domain-4)]',
  'border-[#d4904a]/50 bg-[#d4904a]/15 text-[#d4904a]',
  'border-[#4aadbd]/50 bg-[#4aadbd]/15 text-[#4aadbd]',
];

export function BpeTokenizerLab() {
  const [key, setKey] = useState<string>('everyday');
  const active = EXAMPLES[key];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Inside a BPE Subword Tokeniser (Text → Integer IDs)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {active.raw.length} chars → <strong className="text-[var(--color-accent-text)]">{active.tokens.length} tokens</strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="Choose text sample">
          {Object.entries(EXAMPLES).map(([k, ex]) => (
            <button
              key={k}
              type="button"
              aria-pressed={key === k}
              onClick={() => setKey(k)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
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
            Raw Input String
          </span>
          <p className="mt-1 font-mono text-sm font-semibold text-[var(--color-text)]">"{active.raw}"</p>

          <span className="mt-4 block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Subword Token Chips &amp; Vocabulary IDs Seen by the LLM
          </span>
          <div className="mt-2 flex flex-wrap gap-2">
            {active.tokens.map((tok, i) => (
              <div
                key={`${tok.text}-${i}`}
                className={`rounded-[var(--radius-md)] border px-2.5 py-1.5 font-mono text-xs ${CHIP_PALETTE[i % CHIP_PALETTE.length]}`}
              >
                <span className="block font-bold">{tok.text.replace(/^ /, '␣')}</span>
                <span className="block text-[10px] opacity-80">ID {tok.id}</span>
              </div>
            ))}
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.lesson}
        </p>
      </div>
    </div>
  );
}
