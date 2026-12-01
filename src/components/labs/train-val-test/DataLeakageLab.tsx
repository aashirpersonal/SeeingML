import { useMemo, useState } from 'react';
import { CAFE_MONTHLY_SALES } from '@lib/utils/dataSplits';

const W = 680;
const H = 260;
const PAD = { top: 28, right: 24, bottom: 44, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

// Indices picked as test points in the broken random time-series split
const RANDOM_TEST_INDICES = new Set([2, 6, 10, 14, 18, 21]);
const CHRONO_SPLIT_AT = 18; // first 18 months train, last 6 months test

export function DataLeakageLab() {
  const [tab, setTab] = useState<'time' | 'scaler'>('time');
  const [leakActive, setLeakActive] = useState(true);

  const sx = (idx: number) => PAD.left + (idx / 23) * PW;
  const sy = (val: number) => PAD.top + ((62 - val) / (62 - 14)) * PH;

  const salesPath = useMemo(
    () =>
      CAFE_MONTHLY_SALES.map(
        (p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.monthIndex).toFixed(1)},${sy(p.salesK).toFixed(1)}`,
      ).join(' '),
    [],
  );

  // Predicted path:
  // - If random leak is active: interpolates smoothly between past AND future neighbours (cheating!)
  // - If chronological honest split: extends past trend forward into unseen future months
  const predPoints = useMemo(() => {
    return CAFE_MONTHLY_SALES.map((pt, i) => {
      if (leakActive) {
        if (!RANDOM_TEST_INDICES.has(i)) return pt.salesK;
        const prev = CAFE_MONTHLY_SALES[Math.max(0, i - 1)].salesK;
        const next = CAFE_MONTHLY_SALES[Math.min(23, i + 1)].salesK;
        return Number(((prev + next) / 2).toFixed(1));
      }
      if (i < CHRONO_SPLIT_AT) return pt.salesK;
      // Honest forecast using only first 18 months (slightly misses sudden Y2 summer jump)
      return Number((22 + i * 0.92 + Math.sin(((i - 2) / 12) * Math.PI * 2) * 5.2).toFixed(1));
    });
  }, [leakActive]);

  const reaction =
    tab === 'time'
      ? leakActive
        ? 'Cheating with time travel! Because test months (amber) sit between training months from both the past AND the future, the model simply averages yesterday and tomorrow to score a fake 96%. It has no idea how to forecast next quarter.'
        : 'Honest chronological split: the model only trains on Months 1 to 18 and must truly predict unseen future Months 19 to 24. The score drops from a fake 96% to an honest 83%, which actually matches production.'
      : leakActive
        ? 'Preprocessing leak! Computing the average and standard deviation across ALL rows before splitting lets test-set extremes sneak into the training features. Your test score looks artificially rosy, then drops on brand-new users.'
        : 'Leak-free pipeline! Fit every scaler, imputer, and encoder on the Training Set ONLY, then apply those frozen numbers to Validation and Test.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Catch the Two Sneakiest Data Leaks
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose leakage scenario"
        >
          <button
            type="button"
            aria-pressed={tab === 'time'}
            onClick={() => setTab('time')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'time'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Time-Travel Leak
          </button>
          <button
            type="button"
            aria-pressed={tab === 'scaler'}
            onClick={() => setTab('scaler')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'scaler'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Scaler-Before-Split Leak
          </button>
        </div>
      </div>

      {/* Main visual area */}
      <div className="p-4">
        {/* Toggle Broken vs Honest */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div
            className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
            role="group"
            aria-label="Toggle leaky versus honest workflow"
          >
            <button
              type="button"
              aria-pressed={leakActive}
              onClick={() => setLeakActive(true)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                leakActive
                  ? 'bg-[#c45c5c] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {tab === 'time' ? 'Broken: Random Shuffle Split' : 'Broken: Scale All Data First'}
            </button>
            <button
              type="button"
              aria-pressed={!leakActive}
              onClick={() => setLeakActive(false)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                !leakActive
                  ? 'bg-[#4aaa80] text-[#1c1714]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {tab === 'time' ? 'Honest: Past Train → Future Test' : 'Safe: Fit Scaler on Train Only'}
            </button>
          </div>

          <span className="font-mono text-xs">
            Reported score:{' '}
            <strong className={leakActive ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
              {tab === 'time' ? (leakActive ? '96% (Mirage!)' : '83% (Honest)') : leakActive ? '91% (Leaked!)' : '84% (Honest)'}
            </strong>
          </span>
        </div>

        {tab === 'time' ? (
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
            aria-label="24 months of bakery revenue comparing broken random time split against honest chronological split"
          >
            {/* Future test region shading when honest */}
            {!leakActive && (
              <rect
                x={sx(CHRONO_SPLIT_AT - 0.5)}
                y={PAD.top}
                width={PAD.left + PW - sx(CHRONO_SPLIT_AT - 0.5)}
                height={PH}
                fill="#4aaa80"
                fillOpacity={0.09}
              />
            )}

            {/* Y grid */}
            {[20, 30, 40, 50, 60].map((v) => (
              <g key={v}>
                <line
                  x1={PAD.left}
                  x2={PAD.left + PW}
                  y1={sy(v)}
                  y2={sy(v)}
                  stroke="var(--color-border-subtle)"
                />
                <text
                  x={PAD.left - 8}
                  y={sy(v) + 4}
                  textAnchor="end"
                  fontSize="10.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  £{v}k
                </text>
              </g>
            ))}

            {/* X ticks */}
            {[0, 5, 11, 17, 23].map((idx) => (
              <text
                key={idx}
                x={sx(idx)}
                y={H - 20}
                textAnchor="middle"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {CAFE_MONTHLY_SALES[idx].label}
              </text>
            ))}
            <text
              x={PAD.left + PW / 2}
              y={H - 4}
              textAnchor="middle"
              fontSize="10.5"
              fill="var(--color-text-muted)"
            >
              24 Months of Café Monthly Revenue
            </text>

            {/* Chronological divider */}
            {!leakActive && (
              <g>
                <line
                  x1={sx(CHRONO_SPLIT_AT - 0.5)}
                  x2={sx(CHRONO_SPLIT_AT - 0.5)}
                  y1={PAD.top}
                  y2={PAD.top + PH}
                  stroke="#4aaa80"
                  strokeWidth="2"
                  strokeDasharray="5 4"
                />
                <text
                  x={sx(CHRONO_SPLIT_AT - 0.5) + 8}
                  y={PAD.top + 16}
                  fontSize="10.5"
                  fontWeight="700"
                  fill="#4aaa80"
                >
                  Unseen Future Test
                </text>
              </g>
            )}

            {/* Actual revenue line */}
            <path d={salesPath} fill="none" stroke="var(--color-border)" strokeWidth="2" />

            {/* Forecast line for test months in honest mode */}
            {!leakActive && (
              <path
                d={CAFE_MONTHLY_SALES.slice(CHRONO_SPLIT_AT - 1)
                  .map(
                    (pt, idx) =>
                      `${idx === 0 ? 'M' : 'L'} ${sx(pt.monthIndex).toFixed(1)},${sy(predPoints[pt.monthIndex]).toFixed(1)}`,
                  )
                  .join(' ')}
                fill="none"
                stroke="#d4904a"
                strokeWidth="2.4"
                strokeDasharray="5 3"
              />
            )}

            {/* Points */}
            {CAFE_MONTHLY_SALES.map((pt, i) => {
              const isTest = leakActive ? RANDOM_TEST_INDICES.has(i) : i >= CHRONO_SPLIT_AT;
              return (
                <g key={pt.monthIndex}>
                  {leakActive && isTest && (
                    <>
                      <line
                        x1={sx(i - 1)}
                        y1={sy(CAFE_MONTHLY_SALES[i - 1].salesK)}
                        x2={sx(i)}
                        y2={sy(pt.salesK)}
                        stroke="#c45c5c"
                        strokeWidth="1.5"
                        strokeDasharray="3 2"
                      />
                      <line
                        x1={sx(i + 1)}
                        y1={sy(CAFE_MONTHLY_SALES[i + 1].salesK)}
                        x2={sx(i)}
                        y2={sy(pt.salesK)}
                        stroke="#c45c5c"
                        strokeWidth="1.5"
                        strokeDasharray="3 2"
                      />
                    </>
                  )}
                  <circle
                    cx={sx(i)}
                    cy={sy(pt.salesK)}
                    r={isTest ? 6 : 4.5}
                    fill={isTest ? (leakActive ? '#d4904a' : '#4aaa80') : 'var(--color-accent)'}
                    stroke="var(--color-bg)"
                    strokeWidth="1.8"
                  />
                </g>
              );
            })}
          </svg>
        ) : (
          /* Visual pipeline flow for Scaler-Before-Split vs Safe Pipeline */
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-5">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-3.5">
                <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Step 1
                </p>
                <p className="mt-1 text-sm font-semibold text-[var(--color-text)]">
                  {leakActive ? 'Fit Scaler on ALL 1,000 Rows' : 'Split Into Train (800) & Test (200)'}
                </p>
                <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                  {leakActive
                    ? 'Computes mean income £58k using BOTH training and hidden test applicants.'
                    : 'Locks the 200 test applicants inside a sealed vault untouched.'}
                </p>
              </div>

              <div
                className={`rounded-[var(--radius-md)] border p-3.5 ${
                  leakActive
                    ? 'border-[#c45c5c]/60 bg-[#c45c5c]/8'
                    : 'border-[#4aaa80]/60 bg-[#4aaa80]/8'
                }`}
              >
                <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Step 2
                </p>
                <p className="mt-1 text-sm font-semibold text-[var(--color-text)]">
                  {leakActive ? 'Split After Scaling (LEAK!)' : 'Fit Scaler on Train ONLY'}
                </p>
                <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                  {leakActive
                    ? 'Training features already carry hidden hints about test-set averages and extremes.'
                    : 'Computes mean income £52k strictly from training rows. Zero peeking.'}
                </p>
              </div>

              <div className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-3.5">
                <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                  Step 3
                </p>
                <p className="mt-1 text-sm font-semibold text-[var(--color-text)]">
                  {leakActive ? 'Inflated Test Score (91% → 83% live)' : 'Transform Test With Frozen Scaler'}
                </p>
                <p className="mt-1 text-xs text-[var(--color-text-muted)]">
                  {leakActive
                    ? 'Stakeholders celebrate 91%, then watch the live model stumble on fresh applicants.'
                    : 'Test rows pass through the exact same frozen pipeline as live users (84% → 84% live).'}
                </p>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Live explanation */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
