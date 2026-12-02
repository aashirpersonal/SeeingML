import { useMemo, useState } from 'react';
import { buildPeekingCurve } from '@lib/utils/dataSplits';

const W = 680;
const H = 264;
const PAD = { top: 24, right: 28, bottom: 44, left: 56 };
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

  const reusedBestPath = visible
    .map(
      (d, i) =>
        `${i === 0 ? 'M' : 'L'} ${sx(d.trial).toFixed(1)},${sy(d.bestSoFarOnHoldout).toFixed(1)}`,
    )
    .join(' ');

  const truePath = visible
    .map(
      (d, i) =>
        `${i === 0 ? 'M' : 'L'} ${sx(d.trial).toFixed(1)},${sy(d.trueProdScore).toFixed(1)}`,
    )
    .join(' ');

  // Only shade the red illusion region where the reused exam score rises above real accuracy
  const illusionTopPath = visible
    .map(
      (d, i) =>
        `${i === 0 ? 'M' : 'L'} ${sx(d.trial).toFixed(1)},${sy(Math.max(d.bestSoFarOnHoldout, d.trueProdScore)).toFixed(1)}`,
    )
    .join(' ');
  const illusionFillPath = `${illusionTopPath} ${visible
    .slice()
    .reverse()
    .map((d) => `L ${sx(d.trial).toFixed(1)},${sy(d.trueProdScore).toFixed(1)}`)
    .join(' ')} Z`;

  const fakePct = Math.round(latest.bestSoFarOnHoldout * 100);
  const realPct = Math.round(latest.trueProdScore * 100);
  const illusionGap = fakePct - realPct;
  const canUnlockVault = trialsTried > 1;

  const latestX = sx(latest.trial);
  const bestY = sy(latest.bestSoFarOnHoldout);
  const trueY = sy(latest.trueProdScore);
  const midGapY = (bestY + trueY) / 2;
  const labelOnLeft = latest.trial >= 16;

  const reaction =
    trialsTried === 1
      ? `After 1 model try, your reused exam score (${fakePct}%) sits right near real unseen accuracy (${realPct}%). Step 1: Click "Try +5 Tweaks" to watch what happens when you keep tuning against the same practice exam.`
      : vaultOpened
        ? `Vault unlocked! Your best tuned setup boasted ${fakePct}% on the reused practice exam, but the untouched Test Vault tells the honest truth: ${realPct}% (matching real unseen users).`
        : illusionGap <= 0
          ? `After ${trialsTried} tries, you have not hit a lucky spike yet (reused exam score: ${fakePct}%, real unseen accuracy: ${realPct}%). Click "Try +5 Tweaks" to see how quickly repeated guessing inflates the score.`
          : `After ${trialsTried} tries, picking whichever lucky tweak scored highest on the same reused exam makes your model look like ${fakePct}%, opening a +${illusionGap}% illusion gap above its real accuracy (${realPct}%). Now click "Unlock Sealed Test Vault Once".`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Why Reusing the Test Set Creates a Mirage
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Models tried: <strong className="text-[var(--color-text)]">{trialsTried}/25</strong>
        </span>
      </div>

      {/* Inline Legend above SVG */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-[11px] text-[var(--color-text-muted)]">
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
          <span
            className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-domain-5)]"
            aria-hidden="true"
          />
          Best reused exam score ({fakePct}%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)] opacity-45"
            aria-hidden="true"
          />
          Each individual tweak&apos;s noisy score
        </span>
        <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
          <span
            className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          Real unseen accuracy ({realPct}%)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-3 w-3 rounded-[2px] border border-[var(--color-domain-6)]"
            style={{ backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 24%, transparent)' }}
            aria-hidden="true"
          />
          Illusion gap ({illusionGap > 0 ? `+${illusionGap}%` : '0%'})
        </span>
      </div>

      {/* SVG chart */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label="Line chart showing best reused practice-exam score climbing artificially while real unseen performance stays flat near 80 percent"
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
            Number of Model Tweaks Checked on the Same Reused Exam
          </text>

          {/* Individual noisy trial dots */}
          {visible.map((d) => (
            <circle
              key={d.trial}
              cx={sx(d.trial)}
              cy={sy(d.valScore)}
              r={3.2}
              fill="var(--color-domain-5)"
              opacity={0.42}
            />
          ))}

          {/* Red Illusion gap fill */}
          {visible.length > 1 && illusionGap > 0 && (
            <path d={illusionFillPath} fill="var(--color-domain-6)" fillOpacity={0.18} />
          )}

          {/* Best score on reused exam */}
          <path d={reusedBestPath} fill="none" stroke="var(--color-domain-5)" strokeWidth="2.8" />
          <circle
            cx={latestX}
            cy={bestY}
            r={5.5}
            fill="var(--color-domain-5)"
            stroke="var(--color-bg)"
            strokeWidth="2"
          />

          {/* True performance on brand-new unseen users */}
          <path
            d={truePath}
            fill="none"
            stroke="var(--color-domain-4)"
            strokeWidth="2.6"
            strokeDasharray="6 4"
          />
          <circle
            cx={latestX}
            cy={trueY}
            r={5.5}
            fill="var(--color-domain-4)"
            stroke="var(--color-bg)"
            strokeWidth="2"
          />

          {/* Red Illusion gap bracket + clear callout label */}
          {visible.length > 1 && illusionGap > 0 && (
            <g>
              <line
                x1={latestX}
                x2={latestX}
                y1={bestY + 6}
                y2={trueY - 6}
                stroke="var(--color-domain-6)"
                strokeWidth="2"
                strokeDasharray="3 2"
              />
              <rect
                x={labelOnLeft ? latestX - 134 : latestX + 10}
                y={midGapY - 12}
                width={124}
                height={24}
                rx={6}
                fill="var(--color-bg)"
                stroke="var(--color-domain-6)"
                strokeWidth="1.2"
              />
              <text
                x={labelOnLeft ? latestX - 72 : latestX + 72}
                y={midGapY + 4}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                Illusion gap: +{illusionGap}%
              </text>
            </g>
          )}

          {/* Sealed Test Vault marker when unlocked */}
          {vaultOpened && (
            <g>
              <circle
                cx={latestX}
                cy={trueY}
                r={10.5}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2.2"
              />
              <text
                x={labelOnLeft ? latestX - 14 : Math.min(PAD.left + PW - 8, latestX + 14)}
                y={trueY + 22}
                textAnchor={labelOnLeft ? 'end' : 'start'}
                fontSize="11"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                Sealed Test Vault: {realPct}%
              </text>
            </g>
          )}
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2.5 text-[11px] text-[var(--color-text-subtle)]">
          <strong className="text-[var(--color-text-muted)]">Step 1:</strong> Try several tweaks on the reused exam.{' '}
          <strong className="text-[var(--color-text-muted)]">Step 2:</strong> Unlock the Sealed Test Vault once to check reality.
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={trialsTried >= 25}
            onClick={() => {
              setVaultOpened(false);
              setTrialsTried((t) => Math.min(25, t + 1));
            }}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:opacity-45"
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
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            Try +5 Tweaks
          </button>

          <button
            type="button"
            disabled={!canUnlockVault}
            title={
              canUnlockVault
                ? 'Open the sealed Test Vault once to check real accuracy'
                : 'Try at least one tweak first before opening the Sealed Test Vault'
            }
            onClick={() => setVaultOpened(true)}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-4)] px-3.5 py-1.5 text-xs font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[color-mix(in_srgb,var(--color-domain-4)_14%,transparent)] disabled:cursor-not-allowed disabled:opacity-45"
            style={{
              backgroundColor: vaultOpened
                ? 'color-mix(in srgb, var(--color-domain-4) 20%, transparent)'
                : 'color-mix(in srgb, var(--color-domain-4) 10%, transparent)',
            }}
          >
            {vaultOpened ? 'Sealed Test Vault Unlocked' : 'Unlock Sealed Test Vault Once'}
          </button>

          <button
            type="button"
            onClick={() => {
              setTrialsTried(1);
              setVaultOpened(false);
            }}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)]"
          >
            Reset
          </button>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
