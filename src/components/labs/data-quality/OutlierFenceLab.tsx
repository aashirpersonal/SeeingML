import { useMemo, useState } from 'react';
import { BASE_DAILY_SALES, evaluateOutlierFences } from '@lib/utils/dataQuality';

const W = 680;
const H = 195;
const PAD = { top: 36, right: 24, bottom: 42, left: 24 };
const PW = W - PAD.left - PAD.right;

export function OutlierFenceLab() {
  const [extraMode, setExtraMode] = useState<'none' | 'moderate' | 'giant-typo'>('moderate');
  const [detector, setDetector] = useState<'iqr' | 'zscore'>('iqr');

  const values = useMemo(() => {
    if (extraMode === 'none') return [...BASE_DAILY_SALES];
    if (extraMode === 'moderate') return [...BASE_DAILY_SALES, 760];
    return [...BASE_DAILY_SALES, 760, 2900];
  }, [extraMode]);

  const xMax = extraMode === 'giant-typo' ? 3050 : 900;
  const evals = useMemo(() => evaluateOutlierFences(values), [values]);

  const sx = (v: number) => Number((PAD.left + (Math.max(0, Math.min(xMax, v)) / xMax) * PW).toFixed(1));
  const fenceLo = detector === 'iqr' ? evals.iqrLo : evals.zLo;
  const fenceHi = detector === 'iqr' ? evals.iqrHi : evals.zHi;
  const flagged = detector === 'iqr' ? evals.iqrFlagged : evals.zFlagged;

  const axisY = 115;

  const reaction =
    extraMode === 'giant-typo' && detector === 'zscore'
      ? `Watch the Z-Score masking trap! Adding the £2,900 scanner typo inflated Standard Deviation to £${evals.summary.sd.toFixed(0)}, stretching the Z-Score fence all the way out to £${Math.round(fenceHi)}. Now it completely misses the suspicious £760 day!`
      : extraMode === 'giant-typo' && detector === 'iqr'
        ? `IQR stays unbothered! Because Q1 and Q3 ignore extremes, the 1.5x IQR fence stays calmly at £${Math.round(fenceHi)} and cleanly catches BOTH £760 and £2,900.`
        : flagged.length === 0
          ? `All 14 daily bakery sales sit cleanly inside the normal ${detector === 'iqr' ? 'IQR' : 'Z-Score'} fence (up to £${Math.round(fenceHi)}). Try adding the £760 day or the £2,900 scanner typo!`
          : `${detector === 'iqr' ? 'IQR fence' : 'Z-Score fence'} (upper cut £${Math.round(fenceHi)}) flagged ${flagged.length} extreme day${flagged.length > 1 ? 's' : ''}: ${flagged.map((v) => `£${v}`).join(', ')}.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Z-Score vs. IQR Outlier Detection (and the Masking Trap)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose outlier detector">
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
            IQR Fence (1.5× IQR)
          </button>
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
            Z-Score (±2.5σ)
          </button>
        </div>
      </div>

      {/* Number Line SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Daily bakery sales showing normal zone and flagged outliers under IQR versus Z-Score"
        >
          {/* Normal safe band */}
          <rect
            x={sx(Math.max(0, fenceLo))}
            y={50}
            width={Math.max(4, Number((sx(Math.min(xMax, fenceHi)) - sx(Math.max(0, fenceLo))).toFixed(1)))}
            height={90}
            rx={6}
            fill={detector === 'iqr' ? '#4aaa80' : '#d4904a'}
            fillOpacity={0.14}
          />
          <line
            x1={sx(Math.min(xMax, fenceHi))}
            x2={sx(Math.min(xMax, fenceHi))}
            y1={42}
            y2={145}
            stroke={detector === 'iqr' ? '#4aaa80' : '#d4904a'}
            strokeWidth="2.4"
            strokeDasharray="5 3"
          />
          <text
            x={Math.min(W - 12, sx(Math.min(xMax, fenceHi)) + 6)}
            y={40}
            textAnchor={sx(Math.min(xMax, fenceHi)) > W - 130 ? 'end' : 'start'}
            fontSize="10.5"
            fontWeight="700"
            fill={detector === 'iqr' ? '#4aaa80' : '#d4904a'}
          >
            Upper Fence: £{Math.round(fenceHi)}
          </text>

          <line x1={PAD.left} x2={PAD.left + PW} y1={axisY} y2={axisY} stroke="var(--color-border)" strokeWidth="2" />

          {(extraMode === 'giant-typo' ? [0, 500, 1000, 1500, 2000, 2500, 3000] : [0, 200, 400, 600, 800]).map(
            (v) => (
              <text key={v} x={sx(v)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                £{v}
              </text>
            ),
          )}
          <text x={W / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Daily Bakery Sales (£) · Red Dots Flagged as Outliers
          </text>

          {values.map((v, i) => {
            const isOut = v < fenceLo || v > fenceHi;
            return (
              <g key={i}>
                {isOut && <circle cx={sx(v)} cy={axisY} r={11} fill="none" stroke="#c45c5c" strokeWidth="2" />}
                <circle
                  cx={sx(v)}
                  cy={axisY}
                  r={isOut ? 6.5 : 5}
                  fill={isOut ? '#c45c5c' : 'var(--color-accent)'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
                {v >= 700 && (
                  <text x={sx(v)} y={axisY - 16} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fontWeight="700" fill={isOut ? '#c45c5c' : 'var(--color-text)'}>
                    £{v}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Choose dataset scenario">
          <span className="text-xs font-medium text-[var(--color-text)]">Inject extremes:</span>
          {[
            { id: 'none' as const, label: 'Clean 14 Days' },
            { id: 'moderate' as const, label: '+ £760 Spike' },
            { id: 'giant-typo' as const, label: '+ £760 Spike & £2,900 Typo' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={extraMode === opt.id}
              onClick={() => setExtraMode(opt.id)}
              className={`min-h-[32px] cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                extraMode === opt.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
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
