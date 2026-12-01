import { useState } from 'react';

const FAMILIES = [
  {
    id: 'encoder',
    name: 'Encoder-Only',
    examples: 'BERT, RoBERTa, ModernBERT, Text Embedders',
    attention: 'Bidirectional (every word sees BOTH left and right context)',
    bestFor: 'Semantic search embeddings (RAG), sentiment classification, named-entity extraction, reranking.',
    why: 'Reading the whole sentence in both directions builds ultra-rich representations for understanding, though it cannot stream open-ended answers token by token.',
    accent: '#4aadbd',
  },
  {
    id: 'encdec',
    name: 'Encoder-Decoder',
    examples: 'Original 2017 Transformer, T5, Whisper (Audio → Text)',
    attention: 'Bidirectional Encoder + Cross-Attention + Causal Decoder',
    bestFor: 'Language translation, speech-to-text transcription (Whisper), structured summarisation.',
    why: 'First reads the entire input (like a 30-second audio clip) with full bidirectional attention, then streams out the target translation word by word using Cross-Attention.',
    accent: '#d4904a',
  },
  {
    id: 'decoder',
    name: 'Decoder-Only (Modern LLMs)',
    examples: 'GPT-4/5, Claude, Gemini, Llama, DeepSeek, Qwen',
    attention: 'Causal Masked Self-Attention (left-to-right only)',
    bestFor: 'General-purpose chat, coding, reasoning, agents, and zero-shot instruction following.',
    why: 'Won the scaling race! One clean uniform stack predicts the next token across trillions of web/code tokens, turns ANY task into a text prompt, and scales smoothly with KV Caching.',
    accent: 'var(--color-accent)',
  },
] as const;

export function EncoderDecoderFamilyLab() {
  const [selected, setSelected] = useState<string>('decoder');
  const active = FAMILIES.find((f) => f.id === selected) ?? FAMILIES[2];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: active.accent }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: The Three Transformer Families (BERT vs. T5 vs. GPT/Gemini)
          </span>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose Transformer family">
          {FAMILIES.map((f) => (
            <button
              key={f.id}
              type="button"
              aria-pressed={f.id === selected}
              onClick={() => setSelected(f.id)}
              className={`min-h-[42px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                f.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {f.name}
            </button>
          ))}
        </div>

        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <strong className="text-sm text-[var(--color-text)]">{active.name}</strong>
            <span className="font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">{active.examples}</span>
          </div>
          <p className="mt-2.5 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Attention pattern:</strong> {active.attention}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-domain-4)]">Best used for:</strong> {active.bestFor}
          </p>
          <p className="mt-2 text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Why it works:</strong> {active.why}
          </p>
        </div>
      </div>
    </div>
  );
}
