import { useMemo, useState } from 'react';
import { runKFoldCV, runSplitRoulette } from '@lib/utils/crossValidation';

const W = 680;
const H = 205;
const PAD = { top: 36, right: 24, bottom: 44, left: 58 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function SplitRouletteLab() {
  const allDraws = useMemo(() => runSplitRoulette(12), []);
  const fiveFold = useMemo(() => runKFoldCV(5, 17), []);
  const [drawnCount, setDrawnCount] = useState(1);

  const visible = allDraws.slice(0, drawnCount);
  const minSeen = Math.min(...visible);
  const maxSeen = Math.max(...visible);
  const latest = visible[visible.length - 1];

  const fiveFoldPct = Math.round(fiveFold.mean * 100);
  const latestPct = latest * 100;
  const minPct = minSeen * 100;
  const maxPct = maxSeen * 100;
  const swingPts = maxPct - minPct;

  const sx = (idx: number) => PAD.left + (idx / 11) * PW;
  const sy = (acc: number) => PAD.top + ((1.06 - acc) / (1.06 - 0.5)) * PH;

  const reaction =
    drawnCount === 1
      ? `The first split scores ${latestPct}% on eight patients. Try another split. The same fitting method learns a fresh threshold from the new training group.`
      : `Split #${drawnCount} scores ${latestPct}%. Across ${drawnCount} splits, scores range from ${minPct}% to ${maxPct}%, a gap of ${swingPts} percentage points. Both the fitted threshold and the patients held out can change.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1 · Split the same 40 patients
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Spread so far:{' '}
          <strong className="text-[var(--color-text)]">
            {minPct}% to {maxPct}%
          </strong>
        </span>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-xs text-[var(--color-text-muted)]">
        <span className="inline-flex items-center gap-1.5">
          <span
            className="h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]"
            aria-hidden="true"
          />
          <span>Less than 10 points from the mean</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]"
            aria-hidden="true"
          />
          <span>10 or more points from the mean</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <span>
            Five-fold mean:{' '}
            <strong className="font-mono text-[var(--color-domain-4)]">{fiveFoldPct}%</strong>
          </span>
        </span>
      </div>

      {/* SVG Dot Plot */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label={`Dot plot showing single 80/20 split accuracy swinging between ${minPct}% and ${maxPct}% across ${drawnCount} random shuffles compared to the five-fold mean of ${fiveFoldPct}% across all 40 patients`}
        >
          {/* Top axis title and five-fold mean callout */}
          <text
            x={PAD.left}
            y={18}
            textAnchor="start"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Validation Score (%)
          </text>
          <text
            x={PAD.left + PW}
            y={18}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            Five-fold mean: {fiveFoldPct}%
          </text>

          {/* Horizontal gridlines */}
          {[0.55, 0.7, 0.85, 1.0].map((v) => (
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
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {Math.round(v * 100)}%
              </text>
            </g>
          ))}

          {/* Stable average reference line */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={sy(fiveFold.mean)}
            y2={sy(fiveFold.mean)}
            stroke="var(--color-domain-4)"
            strokeWidth="2"
            strokeDasharray="6 4"
          />

          {/* X ticks */}
          {Array.from({ length: 12 }, (_, i) => (
            <text
              key={i}
              x={sx(i)}
              y={H - 20}
              textAnchor="middle"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill={i < drawnCount ? 'var(--color-text-muted)' : 'var(--color-text-subtle)'}
            >
              #{i + 1}
            </text>
          ))}
          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            Refit on each split (32 train, 8 validation)
          </text>

          {/* Stems and dots */}
          {visible.map((acc, i) => {
            const x = sx(i);
            const y = sy(acc);
            const isLatest = i === visible.length - 1;
            const highDiff = Math.abs(acc - fiveFold.mean) >= 0.1;
            return (
              <g key={i}>
                <line
                  x1={x}
                  x2={x}
                  y1={sy(fiveFold.mean)}
                  y2={y}
                  stroke="var(--color-domain-5)"
                  strokeWidth="1.8"
                  opacity={0.6}
                />
                <circle
                  cx={x}
                  cy={y}
                  r={isLatest ? 7 : 5.5}
                  fill={highDiff ? 'var(--color-domain-6)' : 'var(--color-accent)'}
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
                <text
                  x={x}
                  y={y - 11}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fontWeight={isLatest ? '700' : '500'}
                  fill="var(--color-text)"
                >
                  {acc * 100}%
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2.5 text-xs text-[var(--color-text-muted)]">
          Compare the first three splits. How many patients separate the highest and lowest scores?
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={drawnCount >= 12}
            onClick={() => setDrawnCount((c) => Math.min(12, c + 1))}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-[var(--color-bg)] transition-colors hover:bg-[var(--color-accent-hover)] disabled:cursor-not-allowed disabled:text-[var(--color-text-subtle)]"
          >
            Try Another Random 80/20 Split ({drawnCount}/12)
          </button>
          <button
            type="button"
            onClick={() => setDrawnCount(12)}
            disabled={drawnCount >= 12}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:text-[var(--color-text-subtle)]"
          >
            Run All 12 Splits
          </button>
          <button
            type="button"
            onClick={() => setDrawnCount(1)}
            disabled={drawnCount === 1}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:text-[var(--color-text-subtle)]"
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
