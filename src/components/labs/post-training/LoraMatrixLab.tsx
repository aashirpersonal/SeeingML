import { useState } from 'react';

const D = 4096;
const FULL_PARAMS = D * D; // 16,777,216 weights in ONE 4096x4096 layer

type RankValue = 4 | 8 | 16 | 64;

const RANK_OPTIONS: readonly {
  r: RankValue;
  label: string;
  hint: string;
  stripThick: number;
}[] = [
  { r: 4, label: 'Thin (r=4)', hint: 'tiny nudge for simple style or JSON formatting', stripThick: 10 },
  { r: 8, label: 'Small (r=8)', hint: 'focused habit tweak for a narrow workflow', stripThick: 16 },
  { r: 16, label: 'Balanced (r=16)', hint: 'everyday sweet spot for most fine-tunes', stripThick: 24 },
  { r: 64, label: 'Wide (r=64)', hint: 'wider room for heavier domain vocabulary', stripThick: 44 },
];

export function LoraMatrixLab() {
  const [rank, setRank] = useState<RankValue>(16);
  const [merged, setMerged] = useState<boolean>(false);

  const activeOpt = RANK_OPTIONS.find((opt) => opt.r === rank) ?? RANK_OPTIONS[2];
  const loraParams = 2 * D * rank;
  const pct = Number(((loraParams / FULL_PARAMS) * 100).toFixed(2));
  const reduction = Math.round(FULL_PARAMS / loraParams);
  const stripThick = activeOpt.stripThick;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ background: merged ? 'var(--color-domain-4)' : 'var(--color-accent)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: LoRA Sticky-Note Adapter &amp; Zero-Delay Merge
          </span>
        </div>

        <button
          type="button"
          aria-pressed={merged}
          onClick={() => setMerged((prev) => !prev)}
          className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
            merged
              ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
              : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
          }`}
        >
          {merged ? 'Show Separate Training Strips' : 'Merge Adapter Into Base (0 ms delay)'}
        </button>
      </div>

      {/* Rank Selector Row */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5">
        <span className="text-xs font-medium text-[var(--color-text-muted)]">
          Step 1: Choose strip thickness (rank)
        </span>
        <div
          className="inline-flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-1 text-xs"
          role="group"
          aria-label="Choose LoRA adapter thickness"
        >
          {RANK_OPTIONS.map((opt) => (
            <button
              key={opt.r}
              type="button"
              aria-pressed={rank === opt.r}
              onClick={() => setRank(opt.r)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                rank === opt.r
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Visual Matrix SVG */}
      <div className="px-4 pb-3 pt-3">
        <svg
          viewBox="0 0 680 205"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={
            merged
              ? `Merged LoRA matrix W_final combining Frozen W0 and rank ${rank} adapter for 0 ms delay`
              : `LoRA adapter at ${activeOpt.label}: frozen 4096 by 4096 matrix plus skinny trainable strips B and A`
          }
        >
          {!merged ? (
            <>
              <text x={340} y={20} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text-subtle)">
                During Training: Lock W₀ and train only the 2 skinny side strips ({activeOpt.label})
              </text>

              {/* Frozen Giant W0 matrix */}
              <rect
                x={42}
                y={40}
                width={122}
                height={122}
                rx={8}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-border)"
                strokeWidth="2"
              />
              <text x={103} y={88} textAnchor="middle" fontSize="13" fontWeight="800" fill="var(--color-text)">
                Frozen W₀
              </text>
              <text x={103} y={108} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                4,096 × 4,096
              </text>
              <text x={103} y={126} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                16.78M locked
              </text>

              <text x={198} y={108} textAnchor="middle" fontSize="22" fontWeight="700" fill="var(--color-text-muted)">
                +
              </text>

              {/* Trainable skinny B (4096 x r) */}
              <rect
                x={Number((274 - stripThick / 2).toFixed(1))}
                y={40}
                width={stripThick}
                height={122}
                rx={5}
                fill="var(--color-accent)"
                fillOpacity={0.28}
                stroke="var(--color-accent)"
                strokeWidth="2"
              />
              <text x={274} y={182} textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
                B (4096 × {rank})
              </text>

              <text x={342} y={108} textAnchor="middle" fontSize="18" fontWeight="700" fill="var(--color-text-muted)">
                ×
              </text>

              {/* Trainable skinny A (r x 4096) */}
              <rect
                x={386}
                y={Number((101 - stripThick / 2).toFixed(1))}
                width={122}
                height={stripThick}
                rx={5}
                fill="var(--color-domain-4)"
                fillOpacity={0.28}
                stroke="var(--color-domain-4)"
                strokeWidth="2"
              />
              <text x={447} y={182} textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
                A ({rank} × 4096)
              </text>

              {/* Summary callout box on right */}
              <rect
                x={536}
                y={48}
                width={126}
                height={106}
                rx={8}
                fill="var(--color-bg-subtle)"
                stroke="var(--color-domain-4)"
                strokeWidth="1.8"
              />
              <text x={599} y={76} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text-subtle)">
                Trainable Weights
              </text>
              <text x={599} y={108} textAnchor="middle" fontSize="20" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
                {pct}%
              </text>
              <text x={599} y={132} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                {reduction}× smaller!
              </text>
            </>
          ) : (
            <>
              <text x={340} y={20} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-4)">
                Deployed Mode: B × A collapses straight into W₀ once, leaving ONE normal grid!
              </text>

              {/* Left mini formula box showing merge */}
              <rect
                x={38}
                y={58}
                width={176}
                height={86}
                rx={8}
                fill="var(--color-bg-subtle)"
                stroke="var(--color-border)"
                strokeWidth="1.5"
                strokeDasharray="5 4"
              />
              <text x={126} y={86} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text-muted)">
                One-Time Pre-Launch Merge
              </text>
              <text x={126} y={110} textAnchor="middle" fontSize="12" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
                W₀ + (B × A)
              </text>
              <text x={126} y={130} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
                Exact same 4,096 × 4,096 shape
              </text>

              {/* Arrow */}
              <line x1={226} y1={101} x2={284} y2={101} stroke="var(--color-domain-4)" strokeWidth="2.5" />
              <polygon points="282,95 294,101 282,107" fill="var(--color-domain-4)" />
              <text x={256} y={88} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
                MERGE
              </text>

              {/* Single Merged W_final Matrix */}
              <rect
                x={308}
                y={40}
                width={142}
                height={122}
                rx={10}
                fill="var(--color-domain-4)"
                fillOpacity={0.18}
                stroke="var(--color-domain-4)"
                strokeWidth="2.5"
              />
              <text x={379} y={86} textAnchor="middle" fontSize="14" fontWeight="800" fill="var(--color-text)">
                Merged W_final
              </text>
              <text x={379} y={108} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
                4,096 × 4,096
              </text>
              <text x={379} y={128} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
                1 standard weight grid
              </text>
              <text x={379} y={182} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-4)">
                Adapter absorbed! No side strips left at runtime.
              </text>

              {/* Summary callout box on right */}
              <rect
                x={496}
                y={48}
                width={154}
                height={106}
                rx={8}
                fill="var(--color-bg-subtle)"
                stroke="var(--color-domain-4)"
                strokeWidth="2"
              />
              <text x={573} y={76} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text-subtle)">
                Extra Runtime Delay
              </text>
              <text x={573} y={110} textAnchor="middle" fontSize="22" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
                0 ms
              </text>
              <text x={573} y={132} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
                Identical speed to base!
              </text>
            </>
          )}
        </svg>
      </div>

      {/* Live Numeric Readouts + Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-1 gap-2.5 text-center font-mono text-xs sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="block font-sans text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">
              Frozen Base Layer
            </span>
            <strong className="mt-0.5 block text-[var(--color-text)]">{FULL_PARAMS.toLocaleString()}</strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="block font-sans text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">
              Trainable Adapter ({activeOpt.label})
            </span>
            <strong className="mt-0.5 block text-[var(--color-domain-4)]">
              {loraParams.toLocaleString()} ({pct}%)
            </strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="block font-sans text-[10px] font-semibold uppercase text-[var(--color-text-subtle)]">
              Serving Speed Impact
            </span>
            <strong
              className="mt-0.5 block"
              style={{ color: merged ? 'var(--color-domain-4)' : 'var(--color-domain-5)' }}
            >
              {merged ? '0 ms (Merged!)' : '+1 tiny extra step (Unmerged)'}
            </strong>
          </div>
        </div>

        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {!merged ? (
            <>
              <strong className="text-[var(--color-text)]">Training view ({activeOpt.label}): </strong>
              Instead of updating all <strong>16.78 million</strong> frozen weights in one layer, LoRA trains just{' '}
              <strong>{loraParams.toLocaleString()}</strong> numbers ({pct}%, a <strong>{reduction}×</strong> drop) inside two skinny strips: ideal for a {activeOpt.hint}. Click{' '}
              <strong>Merge Adapter Into Base</strong> above to see what happens before launch!
            </>
          ) : (
            <>
              <strong className="text-[var(--color-text)]">Merged for launch ({activeOpt.label}): </strong>
              Multiplying skinny strip <strong>B</strong> by skinny strip <strong>A</strong> produces a{' '}
              <strong>4,096 × 4,096</strong> correction grid that adds directly into frozen <strong>W₀</strong> once. At serve time, the GPU runs one single normal grid, giving you{' '}
              <strong>0 ms extra latency</strong>!
            </>
          )}
        </div>
      </div>
    </div>
  );
}
