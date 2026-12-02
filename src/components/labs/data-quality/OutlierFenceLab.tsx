import { useMemo, useState } from 'react';
import { BASE_DAILY_SALES, evaluateOutlierFences } from '@lib/utils/dataQuality';

const W = 680;
const H = 220;
const PAD = { top: 44, right: 28, bottom: 48, left: 28 };
const PW = W - PAD.left - PAD.right;

export function OutlierFenceLab() {
  const [extraMode, setExtraMode] = useState<'none' | 'moderate' | 'giant-typo'>('moderate');
  const [detector, setDetector] = useState<'iqr' | 'zscore'>('zscore');

  const values = useMemo(() => {
    if (extraMode === 'none') return [...BASE_DAILY_SALES];
    if (extraMode === 'moderate') return [...BASE_DAILY_SALES, 760];
    return [...BASE_DAILY_SALES, 760, 2900];
  }, [extraMode]);

  const xMax = extraMode === 'giant-typo' ? 3050 : 900;
  const evals = useMemo(() => evaluateOutlierFences(values), [values]);

  const sx = (v: number) =>
    Number((PAD.left + (Math.max(0, Math.min(xMax, v)) / xMax) * PW).toFixed(1));
  const fenceLo = detector === 'iqr' ? evals.iqrLo : evals.zLo;
  const fenceHi = detector === 'iqr' ? evals.iqrHi : evals.zHi;
  const flagged = detector === 'iqr' ? evals.iqrFlagged : evals.zFlagged;
  const isMasked = extraMode === 'giant-typo' && detector === 'zscore';

  const axisY = 128;
  const fenceColor = detector === 'iqr' ? 'var(--color-domain-4)' : 'var(--color-domain-5)';

  const step1Done = extraMode === 'giant-typo';
  const step2Done = extraMode === 'giant-typo' && detector === 'iqr';

  const reaction = isMasked
    ? `Masking trap triggered! Adding the £2,900 scanner typo inflated the average to £${Math.round(evals.summary.mean)} and stretched the standard deviation (σ) all the way up to £${Math.round(evals.summary.sd)}. That pushed the Average ± 2.5 SD fence out to £${Math.round(fenceHi)}, completely hiding the suspicious £760 spike right inside the "normal" zone! Now click Middle-Half Fence (1.5× IQR) above.`
    : extraMode === 'giant-typo' && detector === 'iqr'
      ? `Middle-Half Fence (1.5× IQR) stays rock-solid! Because the 25% mark (Q1 = £${Math.round(evals.summary.q1)}) and 75% mark (Q3 = £${Math.round(evals.summary.q3)}) ignore the extreme outer tails, the fence stays calmly at £${Math.round(fenceHi)} and cleanly flags BOTH £760 and £2,900.`
      : extraMode === 'none'
        ? `All 14 everyday bakery days sit neatly inside the normal ${detector === 'iqr' ? 'Middle-Half (IQR)' : 'Average ± 2.5 SD'} fence (upper limit £${Math.round(fenceHi)}). Click "+ £760 & £2,900 Typo" below to watch how one huge typo breaks the Average/SD ruler.`
        : detector === 'zscore'
          ? `With only one £760 spike, the Average ± 2.5 SD fence (upper limit £${Math.round(fenceHi)}) catches £760 just fine. Now try Step 1: click "+ £760 & £2,900 Typo" below to see what happens when one giant scanner typo enters the same column!`
          : `Middle-Half Fence (1.5× IQR, upper limit £${Math.round(fenceHi)}) cleanly catches the £760 spike. Try Step 1: click "+ £760 & £2,900 Typo" below and compare both fences!`;

  const fenceX = sx(Math.min(xMax, fenceHi));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Average/SD Fence vs. Middle-Half (IQR) Fence
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose outlier fence rule"
        >
          <button
            type="button"
            aria-pressed={detector === 'zscore'}
            onClick={() => setDetector('zscore')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              detector === 'zscore'
                ? 'bg-[#d4904a] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Average ± 2.5 SD Fence
          </button>
          <button
            type="button"
            aria-pressed={detector === 'iqr'}
            onClick={() => setDetector('iqr')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              detector === 'iqr'
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Middle-Half Fence (1.5× IQR)
          </button>
        </div>
      </div>

      {/* Guided 2-step prompt */}
      <div className="flex flex-wrap items-center gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-xs">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium ${
            step1Done
              ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
              : 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
          }`}
        >
          <span>{step1Done ? '✓' : 'Step 1:'}</span>
          <span>Add the £2,900 Typo</span>
        </span>
        <span className="text-[var(--color-text-subtle)]" aria-hidden="true">
          →
        </span>
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium ${
            step2Done
              ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
              : step1Done
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
          }`}
        >
          <span>{step2Done ? '✓' : 'Step 2:'}</span>
          <span>Compare Average/SD Fence vs. Middle-Half (IQR) Fence</span>
        </span>
      </div>

      {/* Number Line SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Daily bakery sales showing normal zone and flagged outliers under Average plus or minus 2.5 SD versus Middle-Half IQR fence"
        >
          {/* Normal safe band */}
          <rect
            x={sx(Math.max(0, fenceLo))}
            y={54}
            width={Math.max(4, Number((fenceX - sx(Math.max(0, fenceLo))).toFixed(1)))}
            height={98}
            rx={6}
            fill={fenceColor}
            fillOpacity={0.13}
          />

          {/* Middle 50% (Q1 to Q3) highlight box when IQR active */}
          {detector === 'iqr' && (
            <g>
              <rect
                x={sx(evals.summary.q1)}
                y={104}
                width={Math.max(6, Number((sx(evals.summary.q3) - sx(evals.summary.q1)).toFixed(1)))}
                height={48}
                rx={4}
                fill="var(--color-domain-4)"
                fillOpacity={0.22}
                stroke="var(--color-domain-4)"
                strokeWidth="1.5"
              />
              <text
                x={(sx(evals.summary.q1) + sx(evals.summary.q3)) / 2}
                y={166}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-domain-4)"
              >
                Middle 50% (Q1 to Q3)
              </text>
            </g>
          )}

          {/* Upper fence dashed vertical line */}
          <line
            x1={fenceX}
            x2={fenceX}
            y1={42}
            y2={156}
            stroke={fenceColor}
            strokeWidth="2.4"
            strokeDasharray="5 3"
          />
          <text
            x={fenceX > W - 155 ? fenceX - 6 : fenceX + 6}
            y={34}
            textAnchor={fenceX > W - 155 ? 'end' : 'start'}
            fontSize="11"
            fontWeight="700"
            fill={fenceColor}
          >
            Upper Fence: £{Math.round(fenceHi)}
          </text>

          {/* Main horizontal number line */}
          <line x1={PAD.left} x2={PAD.left + PW} y1={axisY} y2={axisY} stroke="var(--color-border)" strokeWidth="2" />

          {/* Axis ticks */}
          {(extraMode === 'giant-typo' ? [0, 500, 1000, 1500, 2000, 2500, 3000] : [0, 200, 400, 600, 800]).map(
            (v) => (
              <text
                key={v}
                x={sx(v)}
                y={H - 22}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                £{v}
              </text>
            ),
          )}
          <text x={W / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Daily Bakery Sales (£) · Red Ring = Flagged Outlier · Shaded Band = Considered Normal
          </text>

          {/* Data dots */}
          {values.map((v, i) => {
            const isOut = v < fenceLo || v > fenceHi;
            const isHidden760 = isMasked && v === 760;
            const cx = sx(v);
            return (
              <g key={i}>
                {isOut && (
                  <circle cx={cx} cy={axisY} r={11} fill="none" stroke="var(--color-domain-6)" strokeWidth="2.2" />
                )}
                {isHidden760 && (
                  <circle
                    cx={cx}
                    cy={axisY}
                    r={12}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2"
                    strokeDasharray="3 2"
                  />
                )}
                <circle
                  cx={cx}
                  cy={axisY}
                  r={isOut || isHidden760 ? 6.5 : 5}
                  fill={
                    isOut
                      ? 'var(--color-domain-6)'
                      : isHidden760
                        ? 'var(--color-domain-5)'
                        : 'var(--color-accent)'
                  }
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
                {v >= 700 && (
                  <text
                    x={cx}
                    y={axisY - 18}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontFamily="var(--font-mono)"
                    fontWeight="700"
                    fill={
                      isOut
                        ? 'var(--color-domain-6)'
                        : isHidden760
                          ? 'var(--color-domain-5)'
                          : 'var(--color-text)'
                    }
                  >
                    {isHidden760 ? '£760 (MASKED!)' : `£${v}`}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Live ruler readout strip */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-2.5">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11px] text-[var(--color-text-muted)]">
          {detector === 'zscore' ? (
            <>
              <span>
                Average (Mean):{' '}
                <strong className="text-[var(--color-text)]">£{Math.round(evals.summary.mean)}</strong>
              </span>
              <span>
                Average Spread (SD, σ):{' '}
                <strong className={isMasked ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-5)]'}>
                  £{Math.round(evals.summary.sd)}
                </strong>
              </span>
              <span>
                Upper Fence:{' '}
                <strong className="text-[var(--color-domain-5)]">£{Math.round(fenceHi)}</strong>
              </span>
            </>
          ) : (
            <>
              <span>
                25% Mark (Q1): <strong className="text-[var(--color-text)]">£{Math.round(evals.summary.q1)}</strong>
              </span>
              <span>
                75% Mark (Q3): <strong className="text-[var(--color-text)]">£{Math.round(evals.summary.q3)}</strong>
              </span>
              <span>
                Middle Spread (IQR):{' '}
                <strong className="text-[var(--color-domain-4)]">£{Math.round(evals.summary.iqr)}</strong>
              </span>
              <span>
                Upper Fence:{' '}
                <strong className="text-[var(--color-domain-4)]">£{Math.round(fenceHi)}</strong>
              </span>
            </>
          )}
          <span>
            Flagged:{' '}
            <strong className={isMasked ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-text)]'}>
              {flagged.length === 0 ? 'None' : flagged.map((v) => `£${v}`).join(', ')}
              {isMasked ? ' (£760 missed!)' : ''}
            </strong>
          </span>
        </div>
      </div>

      {/* Controls + Live Explanation */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Choose bakery dataset scenario">
          <span className="text-xs font-medium text-[var(--color-text)]">Dataset scenario:</span>
          {[
            { id: 'none' as const, label: 'Clean 14 Days' },
            { id: 'moderate' as const, label: '+ £760 Spike' },
            { id: 'giant-typo' as const, label: '+ £760 & £2,900 Typo' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={extraMode === opt.id}
              onClick={() => setExtraMode(opt.id)}
              className={`min-h-[32px] cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                extraMode === opt.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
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
