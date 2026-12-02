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

interface IncomeApplicant {
  readonly id: string;
  readonly name: string;
  readonly pile: 'Train' | 'Test';
  readonly incomeK: number;
  readonly isVip?: boolean;
}

const APPLICANTS: readonly IncomeApplicant[] = [
  { id: 'a', name: 'Applicant A', pile: 'Train', incomeK: 42 },
  { id: 'b', name: 'Applicant B', pile: 'Train', incomeK: 48 },
  { id: 'c', name: 'Applicant C', pile: 'Train', incomeK: 51 },
  { id: 'd', name: 'Applicant D', pile: 'Test', incomeK: 45 },
  { id: 'e', name: 'Applicant E', pile: 'Test', incomeK: 260, isVip: true },
];

function computeMeanAndStd(values: readonly number[]): { mean: number; std: number } {
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  const variance = values.reduce((sum, v) => sum + (v - mean) ** 2, 0) / values.length;
  return { mean, std: Math.sqrt(variance) };
}

export function DataLeakageLab() {
  const [tab, setTab] = useState<'time' | 'scaler'>('time');
  const [leakActive, setLeakActive] = useState(true);

  function handleTabChange(nextTab: 'time' | 'scaler') {
    setTab(nextTab);
    // Start each scenario in its broken/leaky state so students trigger the fix themselves
    setLeakActive(true);
  }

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
  // - If random leak is active: interpolates smoothly between past AND future neighbors (cheating!)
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
      // Honest forecast using only first 18 months
      return Number((22 + i * 0.92 + Math.sin(((i - 2) / 12) * Math.PI * 2) * 5.2).toFixed(1));
    });
  }, [leakActive]);

  const scalingStats = useMemo(() => {
    const trainIncomes = APPLICANTS.filter((a) => a.pile === 'Train').map((a) => a.incomeK);
    const allIncomes = APPLICANTS.map((a) => a.incomeK);
    const clean = computeMeanAndStd(trainIncomes);
    const leaky = computeMeanAndStd(allIncomes);
    const active = leakActive ? leaky : clean;

    const rows = APPLICANTS.map((app) => {
      const z = (app.incomeK - active.mean) / active.std;
      return {
        ...app,
        scaled: z,
      };
    });

    return {
      clean,
      leaky,
      active,
      rows,
    };
  }, [leakActive]);

  const reaction =
    tab === 'time'
      ? leakActive
        ? 'Cheating with time travel! Because test months (amber) sit between training months from both the past and the future, the model simply averages yesterday and tomorrow to score a fake 96%. Click "Honest: Past Train → Future Test" to fix the leak.'
        : 'Honest chronological split: the model trains strictly on past Months 1 to 18 and must truly forecast unseen future Months 19 to 24. The score drops from a fake 96% to an honest 83%, matching real production.'
      : leakActive
        ? `Scaler leak in action! Peeking at the hidden $260k Test VIP drags the scaling average from $47.0k up to $89.2k (and blows the spread from $3.7k to $85.5k). That crushes every Training applicant ($42k, $48k, $51k) below zero (-0.55 to -0.45)! Switch to "Clean (Fit on Train Only)" to seal the Test Vault.`
        : 'Clean pipeline! Fitting the scaler on Training rows only keeps the average at $47.0k and spread at $3.7k. Training incomes spread cleanly from -1.34 to +1.07, while the frozen ruler honestly flags the unseen $260k Test VIP at +56.9 without corrupting Training.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Catch the Two Sneakiest Data Leaks
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose leakage scenario"
        >
          <button
            type="button"
            aria-pressed={tab === 'time'}
            onClick={() => handleTabChange('time')}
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
            onClick={() => handleTabChange('scaler')}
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
            className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
            role="group"
            aria-label="Toggle leaky versus honest workflow"
          >
            <button
              type="button"
              aria-pressed={leakActive}
              onClick={() => setLeakActive(true)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                leakActive
                  ? 'bg-[var(--color-domain-6)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {tab === 'time' ? 'Broken: Random Shuffle Split' : 'Leaky (Scale Before Split)'}
            </button>
            <button
              type="button"
              aria-pressed={!leakActive}
              onClick={() => setLeakActive(false)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                !leakActive
                  ? 'text-[var(--color-domain-4)] ring-1 ring-inset ring-[var(--color-domain-4)]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
              style={
                !leakActive
                  ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 18%, transparent)' }
                  : undefined
              }
            >
              {tab === 'time' ? 'Honest: Past Train → Future Test' : 'Clean (Fit on Train Only)'}
            </button>
          </div>

          <span className="font-mono text-xs text-[var(--color-text-muted)]">
            {tab === 'time' ? 'Reported score: ' : 'Scaling average: '}
            <strong
              className={
                leakActive ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }
            >
              {tab === 'time'
                ? leakActive
                  ? '96% (Mirage!)'
                  : '83% (Honest)'
                : leakActive
                  ? `$${scalingStats.leaky.mean.toFixed(1)}k (Leaked!)`
                  : `$${scalingStats.clean.mean.toFixed(1)}k (Train only)`}
            </strong>
          </span>
        </div>

        {tab === 'time' ? (
          <div>
            {/* Inline Legend for Tab 1 */}
            <div className="mb-2.5 flex flex-wrap items-center gap-x-4 gap-y-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2 text-[11px] text-[var(--color-text-muted)]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]"
                  aria-hidden="true"
                />
                {leakActive ? 'Training months' : 'Past Training months (Jan Y1 to Jun Y2)'}
              </span>

              {leakActive ? (
                <>
                  <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
                    <span
                      className="inline-block h-3 w-3 rounded-full bg-[var(--color-domain-5)]"
                      aria-hidden="true"
                    />
                    Test months (trapped between past &amp; future)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-6)]"
                      aria-hidden="true"
                    />
                    Time-travel peek at neighboring future month
                  </span>
                </>
              ) : (
                <>
                  <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
                    <span
                      className="inline-block h-3 w-3 rounded-full bg-[var(--color-domain-4)]"
                      aria-hidden="true"
                    />
                    Unseen Future Test months (Jul Y2 to Dec Y2)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-5)]"
                      aria-hidden="true"
                    />
                    Honest forward forecast
                  </span>
                </>
              )}
            </div>

            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
              role="img"
              aria-label="24 months of cafe revenue comparing broken random time split against honest chronological split"
            >
              {/* Future test region shading when honest */}
              {!leakActive && (
                <rect
                  x={sx(CHRONO_SPLIT_AT - 0.5)}
                  y={PAD.top}
                  width={PAD.left + PW - sx(CHRONO_SPLIT_AT - 0.5)}
                  height={PH}
                  fill="var(--color-domain-4)"
                  fillOpacity={0.1}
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
                    ${v}k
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
                24 Months of Cafe Monthly Revenue
              </text>

              {/* Chronological divider */}
              {!leakActive && (
                <g>
                  <line
                    x1={sx(CHRONO_SPLIT_AT - 0.5)}
                    x2={sx(CHRONO_SPLIT_AT - 0.5)}
                    y1={PAD.top}
                    y2={PAD.top + PH}
                    stroke="var(--color-domain-4)"
                    strokeWidth="2"
                    strokeDasharray="5 4"
                  />
                  <text
                    x={sx(CHRONO_SPLIT_AT - 0.5) + 8}
                    y={PAD.top + 16}
                    fontSize="10.5"
                    fontWeight="700"
                    fill="var(--color-domain-4)"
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
                  stroke="var(--color-domain-5)"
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
                          stroke="var(--color-domain-6)"
                          strokeWidth="1.6"
                          strokeDasharray="3 2"
                        />
                        <line
                          x1={sx(i + 1)}
                          y1={sy(CAFE_MONTHLY_SALES[i + 1].salesK)}
                          x2={sx(i)}
                          y2={sy(pt.salesK)}
                          stroke="var(--color-domain-6)"
                          strokeWidth="1.6"
                          strokeDasharray="3 2"
                        />
                      </>
                    )}
                    <circle
                      cx={sx(i)}
                      cy={sy(pt.salesK)}
                      r={isTest ? 6 : 4.5}
                      fill={
                        isTest
                          ? leakActive
                            ? 'var(--color-domain-5)'
                            : 'var(--color-domain-4)'
                          : 'var(--color-accent)'
                      }
                      stroke="var(--color-bg)"
                      strokeWidth="1.8"
                    />
                  </g>
                );
              })}
            </svg>
          </div>
        ) : (
          /* Tab 2: Concrete 5-Applicant Income Table showing the Scaler-Before-Split Leak */
          <div className="space-y-3">
            {/* Scaling ruler comparison strip */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div
                className="rounded-[var(--radius-md)] border p-3 transition-colors"
                style={{
                  borderColor: leakActive ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                  backgroundColor: leakActive
                    ? 'color-mix(in srgb, var(--color-domain-6) 10%, var(--color-bg))'
                    : 'color-mix(in srgb, var(--color-domain-4) 10%, var(--color-bg))',
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    Average Income Used to Rescale
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      leakActive
                        ? 'bg-[var(--color-domain-6)] text-white'
                        : 'text-[var(--color-domain-4)]'
                    }`}
                    style={
                      !leakActive
                        ? {
                            backgroundColor:
                              'color-mix(in srgb, var(--color-domain-4) 18%, transparent)',
                          }
                        : undefined
                    }
                  >
                    {leakActive ? 'Shifted +$42.2k by Test VIP!' : 'Train rows only'}
                  </span>
                </div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span
                    className={`font-mono text-xl font-bold ${
                      leakActive ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
                    }`}
                  >
                    ${scalingStats.active.mean.toFixed(1)}k
                  </span>
                  <span className="text-[11px] text-[var(--color-text-muted)]">
                    {leakActive
                      ? '(True Train average is $47.0k)'
                      : '(Exact average of $42k, $48k, $51k)'}
                  </span>
                </div>
              </div>

              <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                    Spread Used to Rescale
                  </span>
                  <span className="text-[10px] font-medium text-[var(--color-text-subtle)]">
                    {leakActive ? 'All 5 rows mixed together' : '3 Training rows only'}
                  </span>
                </div>
                <div className="mt-1 flex items-baseline gap-2">
                  <span className="font-mono text-xl font-bold text-[var(--color-text)]">
                    ${scalingStats.active.std.toFixed(1)}k
                  </span>
                  <span className="text-[11px] text-[var(--color-text-muted)]">
                    {leakActive
                      ? '(23x wider because of $260k VIP!)'
                      : '(Frozen and reused on Test rows)'}
                  </span>
                </div>
              </div>
            </div>

            {/* Concrete 5-Applicant Table */}
            <div className="overflow-x-auto rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
              <table className="w-full min-w-[520px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                    <th className="px-3.5 py-2.5 font-semibold">Applicant</th>
                    <th className="px-3 py-2.5 font-semibold">Split Pile</th>
                    <th className="px-3 py-2.5 text-right font-semibold">Raw Income</th>
                    <th className="px-3 py-2.5 text-right font-semibold">Scaled Score</th>
                    <th className="px-3.5 py-2.5 font-semibold">Visual Position (0 = Average)</th>
                  </tr>
                </thead>
                <tbody>
                  {scalingStats.rows.map((row) => {
                    const isTrain = row.pile === 'Train';
                    const clampedBar = Math.max(-2, Math.min(2, row.scaled));
                    const halfPct = (Math.abs(clampedBar) / 2) * 50;
                    const isPositive = row.scaled >= 0;
                    const isOffChart = Math.abs(row.scaled) > 2.2;
                    const formattedScore = `${row.scaled >= 0 ? '+' : ''}${
                      Math.abs(row.scaled) >= 10 ? row.scaled.toFixed(1) : row.scaled.toFixed(2)
                    }`;

                    return (
                      <tr
                        key={row.id}
                        className="border-b border-[var(--color-border-subtle)] last:border-b-0"
                        style={
                          row.isVip
                            ? {
                                backgroundColor: leakActive
                                  ? 'color-mix(in srgb, var(--color-domain-6) 10%, transparent)'
                                  : 'color-mix(in srgb, var(--color-domain-4) 8%, transparent)',
                              }
                            : undefined
                        }
                      >
                        <td className="px-3.5 py-2.5 font-medium text-[var(--color-text)]">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span>{row.name}</span>
                            {row.isVip && (
                              <span
                                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                  leakActive
                                    ? 'bg-[var(--color-domain-6)] text-white'
                                    : 'text-[var(--color-domain-4)]'
                                }`}
                                style={
                                  !leakActive
                                    ? {
                                        backgroundColor:
                                          'color-mix(in srgb, var(--color-domain-4) 18%, transparent)',
                                      }
                                    : undefined
                                }
                              >
                                {leakActive ? 'VIP outlier (leaking!)' : 'VIP outlier (sealed)'}
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="px-3 py-2.5">
                          <span
                            className="inline-flex items-center rounded-full px-2 py-0.5 text-[10px] font-semibold"
                            style={{
                              backgroundColor: isTrain
                                ? 'var(--color-accent-subtle)'
                                : 'color-mix(in srgb, var(--color-domain-4) 18%, transparent)',
                              color: isTrain
                                ? 'var(--color-accent-text)'
                                : 'var(--color-domain-4)',
                            }}
                          >
                            {row.pile}
                          </span>
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono font-semibold text-[var(--color-text)]">
                          ${row.incomeK}k
                        </td>
                        <td
                          className={`px-3 py-2.5 text-right font-mono font-bold ${
                            leakActive && isTrain
                              ? 'text-[var(--color-domain-6)]'
                              : isPositive
                                ? 'text-[var(--color-domain-4)]'
                                : 'text-[var(--color-text-muted)]'
                          }`}
                        >
                          {formattedScore}
                        </td>
                        <td className="px-3.5 py-2.5">
                          <div className="flex items-center gap-2">
                            <div className="relative h-3 w-32 shrink-0 rounded-full bg-[var(--color-bg-elevated)]">
                              {/* Center zero marker */}
                              <span
                                className="absolute left-1/2 top-0 h-full w-px -translate-x-1/2 bg-[var(--color-border)]"
                                aria-hidden="true"
                              />
                              {/* Bar from center (50%) left or right */}
                              <span
                                className="absolute top-0.5 h-2 rounded-full transition-all duration-200"
                                style={{
                                  left: isPositive ? '50%' : `${50 - halfPct}%`,
                                  width: `${Math.max(3, halfPct)}%`,
                                  backgroundColor:
                                    leakActive && isTrain
                                      ? 'var(--color-domain-6)'
                                      : row.isVip
                                        ? 'var(--color-domain-5)'
                                        : isTrain
                                          ? 'var(--color-accent)'
                                          : 'var(--color-domain-4)',
                                }}
                              />
                            </div>
                            <span className="text-[10px] text-[var(--color-text-subtle)]">
                              {isOffChart
                                ? 'Off chart (+56.9)'
                                : leakActive && isTrain && row.incomeK >= 48
                                  ? 'Squashed negative!'
                                  : isPositive
                                    ? 'Above avg'
                                    : 'Below avg'}
                            </span>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Live explanation */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
