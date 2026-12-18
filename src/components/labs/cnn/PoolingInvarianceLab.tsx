import { useMemo, useState } from 'react';
import { pool2x2 } from '@lib/utils/cnn';

// Original 4x4 feature map where strong detections (9 and 7) sit on the left of their 2x2 zones
const BASE_MAP = [
  [9, 2, 1, 0],
  [1, 3, 2, 1],
  [0, 1, 7, 2],
  [1, 0, 1, 3],
] as const;

// Same strong detections shifted 1 pixel to the right inside their 2x2 zones
const SHIFTED_MAP = [
  [2, 9, 1, 0],
  [1, 3, 2, 1],
  [0, 1, 2, 7],
  [1, 0, 1, 3],
] as const;

// One more adjacent swap moves the 9 across the patch boundary.
const CROSSED_MAP = [
  [2, 1, 9, 0],
  SHIFTED_MAP[1],
  SHIFTED_MAP[2],
  SHIFTED_MAP[3],
] as const;

const POSITIONS = [
  { label: 'Original', map: BASE_MAP, note: '9 starts in column 1, 7 in column 3.' },
  { label: 'Shift peaks right', map: SHIFTED_MAP, note: '9 and 7 each move one cell inside their own patch.' },
  { label: 'Cross the boundary', map: CROSSED_MAP, note: '9 swaps with 1 and enters the top-right patch.' },
] as const;

const ZONE_TOKENS = [
  'var(--color-accent)',
  'var(--color-domain-4)',
  'var(--color-domain-5)',
  'var(--color-domain-3)',
] as const;

export function PoolingInvarianceLab() {
  const [poolMode, setPoolMode] = useState<'max' | 'avg'>('max');
  const [position, setPosition] = useState(0);

  const grid = POSITIONS[position].map;
  const pooled = useMemo(() => pool2x2(grid, poolMode), [grid, poolMode]);

  const topLeftNums = [grid[0][0], grid[0][1], grid[1][0], grid[1][1]];
  const topLeftOut = pooled[0][0];
  const original = pool2x2(BASE_MAP, poolMode);
  const unchanged = pooled.every((row, r) => row.every((value, c) => value === original[r][c]));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full"
            style={{ background: 'var(--color-domain-5)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: 2×2 Max Pooling vs. Average Pooling
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose pooling mode"
        >
          <button
            type="button"
            aria-pressed={poolMode === 'max'}
            onClick={() => setPoolMode('max')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              poolMode === 'max'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Max Pooling (2×2)
          </button>
          <button
            type="button"
            aria-pressed={poolMode === 'avg'}
            onClick={() => setPoolMode('avg')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              poolMode === 'avg'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Average Pooling (2×2)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-[var(--color-text-muted)]">
            Predict what happens to the top two outputs when 9 moves within a patch, then crosses into another.
          </span>
          <div role="group" aria-label="Peak position" className="flex flex-wrap gap-2">
            {POSITIONS.map(({ label }, index) => (
              <button
                key={label}
                type="button"
                aria-pressed={position === index}
                onClick={() => setPosition(index)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${position === index
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'}`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 items-center gap-6 sm:grid-cols-2">
          {/* 4x4 Input Feature Map */}
          <div className="flex flex-col items-center">
            <span className="mb-2 text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              4×4 Feature Map (4 Colored 2×2 Zones, 16 Cells)
            </span>
            <div className="grid grid-cols-4 gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5">
              {grid.map((row, r) =>
                row.map((val, c) => {
                  const q = (r >= 2 ? 2 : 0) + (c >= 2 ? 1 : 0);
                  const token = ZONE_TOKENS[q];
                  const isPeak = val === 9 || val === 7;
                  return (
                    <div
                      key={`${r}-${c}`}
                      className="flex h-10 w-10 items-center justify-center rounded font-mono text-sm font-bold text-[var(--color-text)] transition-all duration-200"
                      style={{
                        background: isPeak
                          ? `color-mix(in srgb, ${token} 32%, var(--color-bg-elevated))`
                          : `color-mix(in srgb, ${token} 12%, var(--color-bg))`,
                        border: isPeak
                          ? `2px solid ${token}`
                          : `1px solid color-mix(in srgb, ${token} 55%, transparent)`,
                      }}
                    >
                      {val}
                    </div>
                  );
                }),
              )}
            </div>
            <span className="mt-1.5 text-[10px] text-[var(--color-text-subtle)]">
              {POSITIONS[position].note}
            </span>
          </div>

          {/* 2x2 Pooled Output */}
          <div className="flex flex-col items-center">
            <div className="mb-2 flex flex-wrap items-center justify-center gap-2">
              <span className="text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                2×2 {poolMode === 'max' ? 'Max' : 'Average'} Output (4 Cells, 4× Smaller)
              </span>
              {position > 0 && (
                <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                  {unchanged ? 'Same as original' : 'Changed from original'}
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
              {pooled.map((row, r) =>
                row.map((val, c) => {
                  const q = r * 2 + c;
                  const token = ZONE_TOKENS[q];
                  return (
                    <div
                      key={`${r}-${c}`}
                      className="flex h-14 w-14 items-center justify-center rounded-md border-2 font-mono text-base font-bold text-[var(--color-text)]"
                      style={{
                        borderColor: token,
                        background: `color-mix(in srgb, ${token} 16%, var(--color-bg-elevated))`,
                      }}
                    >
                      {val}
                    </div>
                  );
                }),
              )}
            </div>

            {/* Live top-left zone math */}
            <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-1.5 font-mono text-[11px] text-[var(--color-text-muted)]">
              {poolMode === 'max' ? (
                <span>
                  Top-left zone: max([{topLeftNums.join(', ')}]) ={' '}
                  <strong className="text-[var(--color-accent-text)]">{topLeftOut}</strong>
                </span>
              ) : (
                <span>
                  Top-left zone: ({topLeftNums.join(' + ')}) / 4 ={' '}
                  <strong className="text-[var(--color-accent-text)]">{topLeftOut}</strong>
                </span>
              )}
            </div>
          </div>
        </div>

        <div
          role="status"
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">Takeaway: </strong>
          {position === 0
            ? `The top-left ${poolMode === 'max' ? 'maximum' : 'average'} is ${topLeftOut}. Select “Shift peaks right”. Will the order of the four values matter?`
            : unchanged
              ? 'Each patch still contains the same four values. Reordering them changes neither their maximum nor their average. Now cross the boundary.'
              : `This one-cell swap changed which values belong to each patch. The top row moved from [${original[0].join(', ')}] to [${pooled[0].join(', ')}]. Switch pooling methods and check the same swap.`}
        </div>
      </div>
    </div>
  );
}
