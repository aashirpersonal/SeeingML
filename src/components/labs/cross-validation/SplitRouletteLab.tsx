import { useMemo, useState } from 'react';
import { runKFoldCV, runSplitRoulette } from '@lib/utils/crossValidation';

const W = 680;
const H = 185;
const PAD = { top: 28, right: 24, bottom: 42, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function SplitRouletteLab() {
  const allDraws = useMemo(() => runSplitRoulette(12), []);
  const cv5 = useMemo(() => runKFoldCV(5, 17), []);
  const [drawnCount, setDrawnCount] = useState(1);

  const visible = allDraws.slice(0, drawnCount);
  const minSeen = Math.min(...visible);
  const maxSeen = Math.max(...visible);
  const latest = visible[visible.length - 1];

  const sx = (idx: number) => PAD.left + (idx / 11) * PW;
  const sy = (acc: number) => PAD.top + ((1.04 - acc) / (1.04 - 0.5)) * PH;

  const reaction =
    drawnCount === 1
      ? `Split #1 happened to score ${Math.round(latest * 100)}%. Click "Try Another Random 80/20 Split" to see how wildly the exact same model's score swings when different patients land in the 8-patient exam.`
      : `Same 40 patients, exact same model: across ${drawnCount} random 80/20 splits, the score bounced all the way from ${Math.round(minSeen * 100)}% to ${Math.round(maxSeen * 100)}%! Relying on one single split on a small dataset is pure roulette.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Lucky Split Roulette (40 Clinical Patients)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Spread so far:{' '}
          <strong className="text-[var(--color-text)]">
            {Math.round(minSeen * 100)}% to {Math.round(maxSeen * 100)}%
          </strong>
        </span>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Dot plot showing single 80/20 split accuracy swinging wildly across random seeds compared to stable 5-fold cross-validation"
        >
          {[0.55, 0.7, 0.85, 1.0].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 10} y={sy(v) + 4} textAnchor="end" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {Math.round(v * 100)}%
              </text>
            </g>
          ))}

          {/* 5-Fold CV True Average reference line */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={sy(cv5.mean)}
            y2={sy(cv5.mean)}
            stroke="#4aaa80"
            strokeWidth="2"
            strokeDasharray="6 4"
          />
          <text x={PAD.left + PW - 4} y={sy(cv5.mean) - 7} textAnchor="end" fontSize="10.5" fontWeight="700" fill="#4aaa80">
            5-Fold CV Average: {Math.round(cv5.mean * 100)}%
          </text>

          {/* X ticks */}
          {Array.from({ length: 12 }, (_, i) => (
            <text
              key={i}
              x={sx(i)}
              y={H - 18}
              textAnchor="middle"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill={i < drawnCount ? 'var(--color-text-muted)' : 'var(--color-text-subtle)'}
            >
              #{i + 1}
            </text>
          ))}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Different Random 80/20 Splits of the Exact Same Model
          </text>

          {/* Stems & dots */}
          {visible.map((acc, i) => {
            const x = sx(i);
            const y = sy(acc);
            const isLatest = i === visible.length - 1;
            const highDiff = Math.abs(acc - cv5.mean) >= 0.1;
            return (
              <g key={i}>
                <line x1={x} x2={x} y1={sy(cv5.mean)} y2={y} stroke="#d4904a" strokeWidth="1.8" opacity={0.55} />
                <circle
                  cx={x}
                  cy={y}
                  r={isLatest ? 7 : 5.5}
                  fill={highDiff ? '#c45c5c' : 'var(--color-accent)'}
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
                <text
                  x={x}
                  y={y - 10}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fontWeight={isLatest ? '700' : '500'}
                  fill="var(--color-text)"
                >
                  {Math.round(acc * 100)}%
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            disabled={drawnCount >= 12}
            onClick={() => setDrawnCount((c) => Math.min(12, c + 1))}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)] disabled:cursor-not-allowed disabled:opacity-45"
          >
            Try Another Random 80/20 Split ({drawnCount}/12)
          </button>
          <button
            type="button"
            onClick={() => setDrawnCount(12)}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)]"
          >
            Run All 12 Splits
          </button>
          <button
            type="button"
            onClick={() => setDrawnCount(1)}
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
