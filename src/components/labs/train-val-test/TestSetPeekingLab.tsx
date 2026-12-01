import { useMemo, useState } from 'react';
import { buildPeekingCurve } from '@lib/utils/dataSplits';

const W = 680;
const H = 260;
const PAD = { top: 26, right: 28, bottom: 44, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function TestSetPeekingLab() {
  const fullCurve = useMemo(() => buildPeekingCurve(25, 42), []);
  const [trialsTried, setTrialsTried] = useState(1);
  const [vaultOpened, setVaultOpened] = useState(false);

  const visible = fullCurve.slice(0, trialsTried);
  const latest = visible[visible.length - 1];

  const sx = (t: number) => PAD.left + ((t - 1) / 24) * PW;
  const sy = (acc: number) => PAD.top + ((0.98 - acc) / (0.98 - 0.7)) * PH;

  const holdoutBestPath = visible
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${sx(d.trial).toFixed(1)},${sy(d.bestSoFarOnHoldout).toFixed(1)}`)
    .join(' ');

  const truePath = visible
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${sx(d.trial).toFixed(1)},${sy(d.trueProdScore).toFixed(1)}`)
    .join(' ');

  const fakePct = Math.round(latest.bestSoFarOnHoldout * 100);
  const realPct = Math.round(latest.trueProdScore * 100);
  const illusionGap = fakePct - realPct;

  const reaction =
    trialsTried === 1
      ? `After 1 model try, your holdout score (${fakePct}%) matches reality (${realPct}%). Now click "Try +5 Tweaks" to watch what happens when you keep tuning against the same exam.`
      : vaultOpened
        ? `Vault unlocked! Your best tuned model scored ${fakePct}% on the reused validation set, but the untouched Test Vault tells the honest truth: ${realPct}% (matching real production!).`
        : `After ${trialsTried} tries, picking the highest score on the same set makes your model look like ${fakePct}%, an illusion +${illusionGap}% above its real production performance (${realPct}%).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Why Reusing the Test Set Creates a Mirage
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Models tried: <strong className="text-[var(--color-text)]">{trialsTried}/25</strong>
        </span>
      </div>

      {/* SVG chart */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Chart showing reused validation score climbing artificially while true unseen performance stays flat"
        >
          {/* Y grid */}
          {[0.75, 0.8, 0.85, 0.9, 0.95].map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke="var(--color-border-subtle)"
              />
              <text
                x={PAD.left - 10}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {Math.round(v * 100)}%
              </text>
            </g>
          ))}

          {/* X ticks */}
          {[1, 5, 10, 15, 20, 25].map((t) => (
            <text
              key={t}
              x={sx(t)}
              y={H - 22}
              textAnchor="middle"
              fontSize="11"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              #{t}
            </text>
          ))}
          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="11"
            fill="var(--color-text-muted)"
          >
            Number of Model Tweaks Evaluated on the Same Set
          </text>

          {/* Individual noisy trial dots */}
          {visible.map((d) => (
            <circle
              key={d.trial}
              cx={sx(d.trial)}
              cy={sy(d.valScore)}
              r={3}
              fill="#d4904a"
              opacity={0.35}
            />
          ))}

          {/* Illusion gap fill between best-on-reused-set and true production */}
          {visible.length > 1 && (
            <path
              d={`${holdoutBestPath} ${visible
                .slice()
                .reverse()
                .map((d) => `L ${sx(d.trial).toFixed(1)},${sy(d.trueProdScore).toFixed(1)}`)
                .join(' ')} Z`}
              fill="#c45c5c"
              fillOpacity={0.12}
            />
          )}

          {/* Best score on reused set */}
          <path d={holdoutBestPath} fill="none" stroke="#d4904a" strokeWidth="2.8" />
          <circle
            cx={sx(latest.trial)}
            cy={sy(latest.bestSoFarOnHoldout)}
            r={5.5}
            fill="#d4904a"
            stroke="var(--color-bg)"
            strokeWidth="2"
          />

          {/* True performance on brand-new unseen data */}
          <path
            d={truePath}
            fill="none"
            stroke="#4aaa80"
            strokeWidth="2.6"
            strokeDasharray="6 4"
          />
          <circle
            cx={sx(latest.trial)}
            cy={sy(latest.trueProdScore)}
            r={5.5}
            fill="#4aaa80"
            stroke="var(--color-bg)"
            strokeWidth="2"
          />

          {/* Sealed Test Vault marker when unlocked */}
          {vaultOpened && (
            <g>
              <circle
                cx={sx(latest.trial)}
                cy={sy(latest.trueProdScore)}
                r={10}
                fill="none"
                stroke="#4aaa80"
                strokeWidth="2"
              />
              <text
                x={Math.min(PAD.left + PW - 10, sx(latest.trial) + 12)}
                y={sy(latest.trueProdScore) + 18}
                textAnchor={latest.trial > 18 ? 'end' : 'start'}
                fontSize="10.5"
                fontWeight="700"
                fill="#4aaa80"
              >
                Sealed Test Vault: {realPct}%
              </text>
            </g>
          )}

          {/* Legend */}
          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10.5" fontWeight="600" fill="#d4904a">
            Amber line: Best score on reused exam ({fakePct}%)
          </text>
          <text x={PAD.left + 10} y={PAD.top + 30} fontSize="10.5" fontWeight="600" fill="#4aaa80">
            Green dashed: Real accuracy on fresh unseen users ({realPct}%)
          </text>
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={trialsTried >= 25}
            onClick={() => {
              setVaultOpened(false);
              setTrialsTried((t) => Math.min(25, t + 1));
            }}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            Try +1 Tweak
          </button>

          <button
            type="button"
            disabled={trialsTried >= 25}
            onClick={() => {
              setVaultOpened(false);
              setTrialsTried((t) => Math.min(25, t + 5));
            }}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            Try +5 Tweaks
          </button>

          <button
            type="button"
            onClick={() => setVaultOpened(true)}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[#4aaa80]/60 bg-[#4aaa80]/12 px-3.5 py-1.5 text-xs font-semibold text-[var(--color-domain-4)] hover:bg-[#4aaa80]/20"
          >
            Unlock Sealed Test Vault Once
          </button>

          <button
            type="button"
            onClick={() => {
              setTrialsTried(1);
              setVaultOpened(false);
            }}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
          >
            Reset
          </button>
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
