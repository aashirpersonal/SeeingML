import { useMemo, useState } from 'react';
import { softmax } from '@lib/utils/attention';

type VectorWidth = 4 | 16 | 64 | 256;

const BASE_UNIT_DOTS = [0.6, 1.35, 0.25, -0.4] as const;
const LABELS = ['The', 'tired', 'cat', 'slept'] as const;
const WIDTH_OPTIONS: readonly VectorWidth[] = [4, 16, 64, 256];
const MAX_RAW_TOP = 1.35 * Math.sqrt(256); // 21.6

function fmtSigned(n: number, decimals = 1): string {
  return `${n >= 0 ? '+' : ''}${n.toFixed(decimals)}`;
}

export function SqrtDkScalingLab() {
  const [dk, setDk] = useState<VectorWidth>(4);
  const scale = Math.round(Math.sqrt(dk));

  const { rawScores, scaledScores, unscaledW, scaledW, topRaw, topScaled, topUnscaledPct, runnerUpUnscaledPct } =
    useMemo(() => {
      const sqrtDk = Math.sqrt(dk);
      const raw = BASE_UNIT_DOTS.map((u) => Number((u * sqrtDk).toFixed(2)));
      const scaled = raw.map((r) => Number((r / sqrtDk).toFixed(2)));
      const uw = softmax(raw);
      const sw = softmax(scaled);
      const sortedUnscaled = [...uw].sort((a, b) => b - a);
      return {
        rawScores: raw,
        scaledScores: scaled,
        unscaledW: uw,
        scaledW: sw,
        topRaw: Math.max(...raw),
        topScaled: Math.max(...scaled),
        topUnscaledPct: Number((sortedUnscaled[0] * 100).toFixed(1)),
        runnerUpUnscaledPct: Number((sortedUnscaled[1] * 100).toFixed(1)),
      };
    }, [dk]);

  const rawStatus =
    dk === 4
      ? { label: 'Mild scores', tone: 'var(--color-domain-5)' }
      : dk === 16
        ? { label: 'Getting loud', tone: 'var(--color-domain-5)' }
        : dk === 64
          ? { label: 'Too loud (Freezing!)', tone: 'var(--color-domain-6)' }
          : { label: 'Overloaded (Frozen!)', tone: 'var(--color-domain-6)' };

  const rawMeterPct = Math.min(100, Math.max(10, Math.round((topRaw / MAX_RAW_TOP) * 100)));
  const scaledMeterPct = Math.max(8, Math.round((topScaled / MAX_RAW_TOP) * 100));

  const takeaway =
    dk === 4
      ? `At a tiny vector width of 4 numbers, the raw top score (${fmtSigned(topRaw)}) is still mild, so unscaled Softmax stays spread out (${topUnscaledPct}% vs ${runnerUpUnscaledPct}%). Now click 16, 64, and 256 to see what happens inside real AI models!`
      : dk === 16
        ? `At 16 numbers wide, summing 16 pairs already pushes the raw top score up to ${fmtSigned(topRaw)}, squeezing the runner-up word down to just ${runnerUpUnscaledPct}%. Keep clicking up to 64 and 256!`
        : dk === 64
          ? `At 64 numbers wide (a real Transformer size!), raw match scores explode to ${fmtSigned(topRaw)}. Unscaled Softmax slams one word to ${topUnscaledPct}% and crushes the rest near 0%, freezing learning! Dividing by √64 (= ${scale}) turns the score volume right back down to a calm ${fmtSigned(topScaled, 2)}.`
          : `Total Softmax freeze! Multiplying and adding 256 pairs explodes the raw top score to ${fmtSigned(topRaw)}, slamming one word to ${topUnscaledPct}% and flattening every other word to 0.0% so the model can no longer learn smoothly. Dividing by √256 (= ${scale}) keeps the top score calm at ${fmtSigned(topScaled, 2)}!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why We Divide by √d_k Before Softmax
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Vector width: <strong className="text-[var(--color-accent-text)]">{dk} numbers</strong> (÷ √{dk} = ÷ {scale})
        </span>
      </div>

      <div className="p-4 sm:p-5">
        <div className="mb-3 flex flex-col gap-2">
          <div className="text-xs text-[var(--color-text-muted)]">
            <strong className="text-[var(--color-text)]">Guided experiment:</strong> Click{' '}
            <span className="font-mono font-semibold text-[var(--color-text)]">4 -&gt; 16 -&gt; 64 -&gt; 256</span>{' '}
            to watch raw match scores explode and freeze Softmax!
          </div>

          <div
            className="grid grid-cols-2 gap-1.5 sm:inline-flex sm:w-fit sm:flex-wrap"
            role="group"
            aria-label="Choose vector width d_k"
          >
            {WIDTH_OPTIONS.map((d) => (
              <button
                key={d}
                type="button"
                aria-pressed={dk === d}
                onClick={() => setDk(d)}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 font-mono text-xs font-semibold transition-colors ${
                  dk === d
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {d} nums (d_k={d})
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {/* Unscaled Panel */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-domain-6)]/45 bg-[var(--color-bg)] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--color-domain-6)]">
                Unscaled (Raw Q · K)
              </span>
              <span
                className="rounded px-2 py-0.5 font-mono text-[10.5px] font-bold text-white"
                style={{ backgroundColor: rawStatus.tone }}
              >
                {rawStatus.label}
              </span>
            </div>

            {/* Raw Score Volume Meter */}
            <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
              <div className="flex items-center justify-between font-mono text-xs">
                <span className="text-[var(--color-text-muted)]">Raw top score:</span>
                <strong className="text-sm text-[var(--color-domain-6)]">
                  {fmtSigned(topRaw)}
                </strong>
              </div>
              <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${rawMeterPct}%`, backgroundColor: rawStatus.tone }}
                />
              </div>
              <div className="mt-1 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
                <span>Calm (+1.4)</span>
                <span>Exploding (+21.6)</span>
              </div>
            </div>

            {/* Word Softmax % bars */}
            <div className="mt-3.5 flex flex-col gap-2.5">
              {LABELS.map((word, i) => {
                const pct = Number((unscaledW[i] * 100).toFixed(1));
                return (
                  <div key={word}>
                    <div className="mb-1 flex items-center justify-between gap-2 font-mono text-xs">
                      <span className="font-semibold text-[var(--color-text)]">"{word}"</span>
                      <span className="text-[11px] text-[var(--color-text-muted)]">
                        raw {fmtSigned(rawScores[i])} -&gt;{' '}
                        <strong className="text-[var(--color-domain-6)]">{pct.toFixed(1)}%</strong>
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                      <div
                        className="h-full rounded-full bg-[var(--color-domain-6)] transition-all duration-300"
                        style={{ width: `${Math.max(1.5, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Scaled Panel */}
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-domain-4)]/45 bg-[var(--color-bg)] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--color-domain-4)]">
                Scaled (Divided by √{dk} = ÷ {scale})
              </span>
              <span className="rounded bg-[var(--color-domain-4)] px-2 py-0.5 font-mono text-[10.5px] font-bold text-white">
                Calm &amp; learnable
              </span>
            </div>

            {/* Scaled Score Volume Meter */}
            <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
              <div className="flex items-center justify-between font-mono text-xs">
                <span className="text-[var(--color-text-muted)]">Scaled top score:</span>
                <strong className="text-sm text-[var(--color-domain-4)]">
                  {fmtSigned(topScaled, 2)}
                </strong>
              </div>
              <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-300"
                  style={{ width: `${scaledMeterPct}%` }}
                />
              </div>
              <div className="mt-1 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
                <span>Always steady!</span>
                <span>Never explodes</span>
              </div>
            </div>

            {/* Word Softmax % bars */}
            <div className="mt-3.5 flex flex-col gap-2.5">
              {LABELS.map((word, i) => {
                const pct = Number((scaledW[i] * 100).toFixed(1));
                return (
                  <div key={word}>
                    <div className="mb-1 flex items-center justify-between gap-2 font-mono text-xs">
                      <span className="font-semibold text-[var(--color-text)]">"{word}"</span>
                      <span className="text-[11px] text-[var(--color-text-muted)]">
                        scaled {fmtSigned(scaledScores[i], 2)} -&gt;{' '}
                        <strong className="text-[var(--color-domain-4)]">{pct.toFixed(1)}%</strong>
                      </span>
                    </div>
                    <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                      <div
                        className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-300"
                        style={{ width: `${Math.max(1.5, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {takeaway}
        </div>
      </div>
    </div>
  );
}
