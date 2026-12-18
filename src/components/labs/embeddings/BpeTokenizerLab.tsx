import { useState } from 'react';
import capture from './tokenizer-examples.json';

const { encodings } = capture;
type Encoding = keyof typeof encodings;
type Sample = keyof typeof encodings.cl100k_base;

const EXAMPLES: Record<Sample, { label: string; lesson: string }> = {
  everyday: {
    label: 'Coffee prices',
    lesson:
      'Switch the vocabulary. “Unbelievable” takes three tokens in each, but the boundary in the middle moves. Even the identical piece “ coffee” gets a different ID.',
  },
  strawberry: {
    label: 'Strawberry',
    lesson:
      'All three r’s in “strawberry” sit inside a single token, together with the space before the word. One token can contain many letters.',
  },
  code: {
    label: 'Numbers',
    lesson:
      'The digits of 2026 split into 202 and 6. Now look at the spaces. The one before the equals sign belongs to its token, but the one before 202 is a token of its own.',
  },
  multilingual: {
    label: 'Text and emoji',
    lesson:
      'The same nine characters take four tokens in cl100k_base and three in o200k_base. The first byte group includes the space before the rocket.',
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
  const [key, setKey] = useState<Sample>('everyday');
  const [encoding, setEncoding] = useState<Encoding>('cl100k_base');
  const [pinnedSlice, setPinnedSlice] = useState<number | null>(null);
  const [previewSlice, setPreviewSlice] = useState<number | null>(null);
  const activeSlice = previewSlice ?? pinnedSlice;
  const active = encodings[encoding][key];

  const select = (sample: Sample, vocabulary: Encoding) => {
    setKey(sample);
    setEncoding(vocabulary);
    setPinnedSlice(null);
    setPreviewSlice(null);
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Compare two token vocabularies
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {Array.from(active.raw).length} chars -&gt;{' '}
          <strong className="text-[var(--color-accent-text)]">{active.tokens.length} tokens</strong>
        </span>
      </div>

      <div className="p-5">
        <div className="mb-2.5 text-xs text-[var(--color-text-muted)]">
          Recorded with tiktoken {capture.version}. Pick a sample and switch the encoding to see
          where the same text splits.
        </div>

        <div
          className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-4"
          role="group"
          aria-label="Choose text sample"
        >
          {(Object.keys(EXAMPLES) as Sample[]).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={key === k}
              onClick={() => select(k, encoding)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-xs font-semibold leading-snug transition-colors ${
                key === k
                  ? 'border-[var(--color-accent)] bg-[var(--ink-accent)] text-[var(--action-ink)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {EXAMPLES[k].label}
            </button>
          ))}
        </div>

        <div
          className="mb-4 flex flex-wrap items-center gap-2 font-mono text-xs"
          role="group"
          aria-label="Choose vocabulary"
        >
          {(Object.keys(encodings) as Encoding[]).map((name) => (
            <button
              key={name}
              type="button"
              aria-pressed={encoding === name}
              onClick={() => select(key, name)}
              className="min-h-10 cursor-pointer border-b-2 border-transparent px-1 text-[var(--color-text-muted)] aria-pressed:border-[var(--ink-accent)] aria-pressed:text-[var(--ink-accent)]"
            >
              {name} ({encodings[name][key].tokens.length})
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Original text
          </span>

          <div className="mt-2 flex flex-wrap items-baseline gap-y-1 font-mono text-sm font-semibold text-[var(--color-text)]">
            {active.slices.map((slice, idx) => {
              const isHighlighted = activeSlice === idx;
              const isDimmed = activeSlice !== null && !isHighlighted;
              return (
                <span
                  key={`${key}-slice-${idx}`}
                  onMouseEnter={() => setPreviewSlice(idx)}
                  onMouseLeave={() => setPreviewSlice(null)}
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
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Tokens and IDs · {encoding}
            </span>
            <span className="inline-flex items-center gap-1.5 text-[11px] text-[var(--color-text-muted)]">
              <span
                className="inline-flex items-center justify-center rounded border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-1.5 py-0.5 font-mono text-[11px] font-bold text-[var(--color-text)]"
                aria-hidden="true"
              >
                ␣
              </span>
              <span>= space</span>
            </span>
          </div>

          <div
            className="mt-2.5 flex flex-wrap gap-2"
            role="group"
            aria-label="Inspect individual token chips"
          >
            {active.tokens.map((tok, i) => {
              const paletteIdx = tok.isByte ? 3 : tok.sliceIndex % CHIP_PALETTE.length;
              const isHighlighted = activeSlice === tok.sliceIndex;
              const isDimmed = activeSlice !== null && !isHighlighted;
              const displayLabel = tok.isByte ? tok.text : tok.text.replace(/^ /, '␣');
              return (
                <button
                  key={`${key}-${tok.text}-${i}`}
                  type="button"
                  aria-pressed={pinnedSlice === tok.sliceIndex}
                  onClick={() => {
                    setPreviewSlice(null);
                    setPinnedSlice((prev) => (prev === tok.sliceIndex ? null : tok.sliceIndex));
                  }}
                  onFocus={() => setPreviewSlice(tok.sliceIndex)}
                  onBlur={() => setPreviewSlice(null)}
                  onMouseEnter={() => setPreviewSlice(tok.sliceIndex)}
                  onMouseLeave={() => setPreviewSlice(null)}
                  className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-left font-mono text-xs transition-all ${
                    CHIP_PALETTE[paletteIdx]
                  } ${tok.isByte ? 'border-dashed' : ''} ${
                    isHighlighted
                      ? 'ring-2 ring-[var(--color-accent)] ring-offset-1 ring-offset-[var(--color-bg)]'
                      : ''
                  } ${isDimmed ? 'opacity-45' : 'opacity-100'}`}
                >
                  <span className="block font-bold">{displayLabel}</span>
                  <span className="block text-[10px]">ID {tok.id}</span>
                </button>
              );
            })}
          </div>

          {key === 'multilingual' && (
            <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-domain-3)]/40 bg-[var(--color-domain-3)]/10 px-3 py-2 text-xs text-[var(--color-text)]">
              Dashed chips show bytes in hexadecimal. 20 is the space. F0 9F 9A 80 forms 🚀. Select
              a chip to highlight the span it helps encode.
            </div>
          )}
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {EXAMPLES[key].lesson}
        </div>
      </div>
    </div>
  );
}
