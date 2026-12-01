import { useState } from 'react';

const W = 680;
const H = 200;
const PAD = { top: 20, right: 24, bottom: 32, left: 46 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function ContextShiftLab() {
  const [sentence, setSentence] = useState<'river' | 'money'>('river');
  const [contextual, setContextual] = useState(true);

  const sx = (x: number) => Number((PAD.left + (x / 100) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((100 - y) / 100) * PH).toFixed(1));

  // Position of "bank" jumps based on whether embeddings are static vs contextual!
  const bankPos = !contextual
    ? { x: 50, y: 50 }
    : sentence === 'river'
      ? { x: 24, y: 60 }
      : { x: 76, y: 44 };

  const anchors = [
    { word: 'river', x: 16, y: 74, col: '#4aadbd' },
    { word: 'water', x: 20, y: 36, col: '#4aadbd' },
    { word: 'shore', x: 30, y: 76, col: '#4aadbd' },
    { word: 'money', x: 84, y: 72, col: '#d4904a' },
    { word: 'vault', x: 78, y: 24, col: '#d4904a' },
    { word: 'loan', x: 86, y: 44, col: '#d4904a' },
  ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aadbd]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Static Word2Vec vs. Contextual Transformer Embeddings ("bank")
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose embedding type">
          <button
            type="button"
            aria-pressed={!contextual}
            onClick={() => setContextual(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !contextual ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Static (Word2Vec 2013)
          </button>
          <button
            type="button"
            aria-pressed={contextual}
            onClick={() => setContextual(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              contextual ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Contextual (Transformer)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Choose sentence context">
          <button
            type="button"
            aria-pressed={sentence === 'river'}
            onClick={() => setSentence('river')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium ${
              sentence === 'river'
                ? 'border-[#4aadbd] bg-[#4aadbd]/20 text-[var(--color-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            "I sat peacefully by the river <strong>bank</strong>."
          </button>
          <button
            type="button"
            aria-pressed={sentence === 'money'}
            onClick={() => setSentence('money')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium ${
              sentence === 'money'
                ? 'border-[#d4904a] bg-[#d4904a]/20 text-[var(--color-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
            }`}
          >
            "I deposited cash at the <strong>bank</strong>."
          </button>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Position of the word bank shifting dynamically between river and finance meanings">
          {anchors.map((a) => (
            <g key={a.word}>
              <circle cx={sx(a.x)} cy={sy(a.y)} r={5.5} fill={a.col} stroke="var(--color-bg)" strokeWidth="1.6" />
              <text x={sx(a.x)} y={Number((sy(a.y) - 9).toFixed(1))} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
                {a.word}
              </text>
            </g>
          ))}

          {/* Dynamic "bank" token dot */}
          <circle cx={sx(bankPos.x)} cy={sy(bankPos.y)} r={14} fill="var(--color-accent)" fillOpacity={0.18} stroke="var(--color-accent)" strokeWidth="2" strokeDasharray="3 2" />
          <circle cx={sx(bankPos.x)} cy={sy(bankPos.y)} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(bankPos.x)} y={Number((sy(bankPos.y) - 17).toFixed(1))} textAnchor="middle" fontSize="12" fontWeight="800" fill="var(--color-accent-text)">
            "bank"
          </text>

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {contextual
              ? 'Contextual Transformer: Self-Attention pulls "bank" straight into the matching neighbourhood!'
              : 'Static Word2Vec: "bank" is frozen forever at ONE blurry midpoint regardless of sentence!'}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {contextual
            ? 'In modern LLMs, the embedding table is only the starting lookup coordinate. Inside the Transformer layers, Self-Attention inspects surrounding words ("river" vs. "cash") and dynamically shifts "bank" to the exact right meaning!'
            : 'Classic static embeddings (Word2Vec / GloVe) store only ONE fixed vector per word in the dictionary, forcing ambiguous words like "bank", "apple", or "bat" to sit awkwardly halfway between unrelated meanings.'}
        </p>
      </div>
    </div>
  );
}
