import { useMemo, useState } from 'react';
import { buildCltHistogram } from '@lib/utils/probDistributions';

const W = 680;
const H = 205;
const PAD = { top: 24, right: 24, bottom: 40, left: 32 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function CentralLimitLab() {
  const [parent, setParent] = useState<'dice' | 'skewed'>('skewed');
  const [sampleSize, setSampleSize] = useState<1 | 3 | 10 | 30>(1);

  const hist = useMemo(() => buildCltHistogram(parent, sampleSize, 400), [parent, sampleSize]);
  const maxBin = Math.max(1, ...hist.bins);
  const slot = PW / hist.bins.length;
  const bw = Number((slot - 4).toFixed(1));

  const reaction =
    sampleSize === 1
      ? `At n = 1 (single draws), you see the raw ${parent === 'dice' ? 'flat uniform dice roll' : 'lopsided right-skewed spend'} shape, nowhere close to a bell curve. Now click n = 10 or n = 30!`
      : `Magic of the Central Limit Theorem! Even though single ${parent === 'dice' ? 'dice rolls are flat' : 'orders are heavily skewed'}, averaging ${sampleSize} of them at a time turns the distribution of sample averages into a tight bell curve centred at ${hist.mean} with SD shrunk down to ${hist.sd}!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Watch the Central Limit Theorem Build a Bell Curve
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose starting population shape">
          <button
            type="button"
            aria-pressed={parent === 'skewed'}
            onClick={() => setParent('skewed')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              parent === 'skewed'
                ? 'bg-[#d4904a] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Lopsided Skewed World
          </button>
          <button
            type="button"
            aria-pressed={parent === 'dice'}
            onClick={() => setParent('dice')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              parent === 'dice'
                ? 'bg-[#d4904a] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Flat 6-Sided Die
          </button>
        </div>
      </div>

      {/* Histogram */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Histogram of 400 sample averages morphing into a Normal bell curve as sample size n grows"
        >
          <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

          {hist.bins.map((cnt, i) => {
            const x = Number((PAD.left + i * slot + 2).toFixed(1));
            const h = Number(((cnt / maxBin) * (PH - 12)).toFixed(1));
            const y = Number((PAD.top + PH - h).toFixed(1));
            return (
              <rect
                key={i}
                x={x}
                y={y}
                width={bw}
                height={h}
                rx={4}
                fill={sampleSize >= 10 ? 'var(--color-accent)' : '#d4904a'}
                fillOpacity={cnt > 0 ? 0.8 : 0.08}
              />
            );
          })}

          {[1, 2, 3, 4, 5, 6].map((v) => {
            const x = Number((PAD.left + ((v - 1) / 5) * PW).toFixed(1));
            return (
              <text key={v} x={x} y={H - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            );
          })}
          <text x={W / 2} y={H - 3} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Distribution of 400 Sample Averages (Each Averaging n = {sampleSize} Draws)
          </text>
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Choose sample size n">
            <span className="text-xs font-medium text-[var(--color-text)]">Average how many draws?</span>
            {([1, 3, 10, 30] as const).map((n) => (
              <button
                key={n}
                type="button"
                aria-pressed={sampleSize === n}
                onClick={() => setSampleSize(n)}
                className={`min-h-[34px] cursor-pointer rounded-full border px-3.5 py-1 text-xs font-semibold transition-colors ${
                  sampleSize === n
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                n = {n}
              </button>
            ))}
          </div>

          <span className="font-mono text-xs text-[var(--color-text-muted)]">
            Spread of averages (SD): <strong className="text-[var(--color-text)]">{hist.sd}</strong>
          </span>
        </div>

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
