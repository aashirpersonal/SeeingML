import { useState } from 'react';

const W = 680;
const H = 196;

export function PositionalEncodingLab() {
  const [posOn, setPosOn] = useState(false);
  const [swapped, setSwapped] = useState(false);

  const tokens = swapped ? ['Man', 'bites', 'dog'] : ['Dog', 'bites', 'man'];

  // Clean 3-slot positional fingerprints (sinusoidal / RoPE angle phase)
  const posTags = ['Pos #1 (+0.00, +1.00)', 'Pos #2 (+0.84, +0.54)', 'Pos #3 (+0.91, -0.42)'];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Why Attention Needs Positional Encoding / RoPE
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle positional encoding">
          <button
            type="button"
            aria-pressed={!posOn}
            onClick={() => setPosOn(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !posOn ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            No Position Info
          </button>
          <button
            type="button"
            aria-pressed={posOn}
            onClick={() => setPosOn(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              posOn ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Positional / RoPE ON
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <span className="font-mono text-sm font-bold text-[var(--color-text)]">
            Sentence: "{tokens.join(' ')}"
          </span>
          <button
            type="button"
            onClick={() => setSwapped((s) => !s)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
          >
            Swap Subject &amp; Object ("{swapped ? 'Dog bites man' : 'Man bites dog'}")
          </button>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Comparison of token representations with and without positional encoding">
          {/* Sinusoidal wave backdrop when Pos ON */}
          {posOn && (
            <>
              <path
                d="M 40 135 Q 190 75 340 135 T 640 135"
                fill="none"
                stroke="#4aaa80"
                strokeWidth="1.8"
                strokeDasharray="4 3"
                opacity={0.55}
              />
              <path
                d="M 40 135 Q 115 95 190 135 T 340 135 T 490 135 T 640 135"
                fill="none"
                stroke="var(--color-accent)"
                strokeWidth="1.5"
                opacity={0.45}
              />
            </>
          )}

          {tokens.map((tok, i) => {
            const cx = 130 + i * 210;
            return (
              <g key={`${tok}-${i}`}>
                <rect
                  x={cx - 76}
                  y={36}
                  width={152}
                  height={66}
                  rx={10}
                  fill="var(--color-bg-subtle)"
                  stroke={posOn ? '#4aaa80' : '#c45c5c'}
                  strokeWidth="1.8"
                />
                <text x={cx} y={62} textAnchor="middle" fontSize="15" fontWeight="800" fill="var(--color-text)">
                  "{tok}"
                </text>
                <text x={cx} y={84} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill={posOn ? '#4aaa80' : '#c45c5c'}>
                  {posOn ? posTags[i] : 'No slot stamp (bag of words!)'}
                </text>
              </g>
            );
          })}

          <text x={W / 2} y={176} textAnchor="middle" fontSize="10.5" fontWeight="600" fill={posOn ? '#4aaa80' : '#c45c5c'}>
            {posOn
              ? `Result: "${tokens[0]}" gets Pos #1 rotation and "${tokens[2]}" gets Pos #3 rotation -> completely distinct meaning!`
              : 'Bug! Without position stamps, dot products treat "Dog bites man" and "Man bites dog" as 100% IDENTICAL!'}
          </text>
        </svg>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Because Self-Attention compares every word against every other word simultaneously without a left-to-right loop, it is naturally blind to word order. Classic Transformers added smooth sine/cosine waves to input embeddings; modern LLMs (Llama, Gemma, Mistral) use <strong>RoPE (Rotary Position Embedding)</strong> to rotate Query and Key vectors cleanly by their exact token index so relative distance (5 tokens apart) pops straight out of Q · K!
        </p>
      </div>
    </div>
  );
}
