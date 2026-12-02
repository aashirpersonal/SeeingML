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

const ZONE_TOKENS = [
  'var(--color-accent)',
  'var(--color-domain-4)',
  'var(--color-domain-5)',
  'var(--color-domain-3)',
] as const;

export function PoolingInvarianceLab() {
  const [poolMode, setPoolMode] = useState<'max' | 'avg'>('max');
  const [shifted, setShifted] = useState(false);

  const grid = shifted ? SHIFTED_MAP : BASE_MAP;
  const pooled = useMemo(() => pool2x2(grid, poolMode), [grid, poolMode]);

  const topLeftNums = [grid[0][0], grid[0][1], grid[1][0], grid[1][1]];
  const topLeftOut = pooled[0][0];
  const bottomRightOut = pooled[1][1];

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
            Watch the loud peaks (<strong className="font-mono text-[var(--color-text)]">9</strong> and{' '}
            <strong className="font-mono text-[var(--color-text)]">7</strong>) when you shift them 1 pixel right:
          </span>
          <button
            type="button"
            aria-pressed={shifted}
            onClick={() => setShifted((s) => !s)}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
          >
            {shifted ? 'Reset Peaks to Original Position' : 'Shift Peaks 1 Pixel Right ->'}
          </button>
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
              {shifted
                ? 'Shifted state: 9 moved to Col 2, 7 moved to Col 4'
                : 'Original state: 9 sits at Col 1, 7 sits at Col 3'}
            </span>
          </div>

          {/* 2x2 Pooled Output */}
          <div className="flex flex-col items-center">
            <div className="mb-2 flex flex-wrap items-center justify-center gap-2">
              <span className="text-center text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                2×2 {poolMode === 'max' ? 'Max' : 'Average'} Output (4 Cells, 4× Smaller)
              </span>
              {shifted && (
                <span
                  className="rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold"
                  style={{
                    background: 'color-mix(in srgb, var(--color-domain-4) 18%, transparent)',
                    color: 'var(--color-domain-4)',
                  }}
                >
                  Output Unchanged!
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
          {poolMode === 'max'
            ? shifted
              ? `Look at the 2×2 Max Pooled output on the right: even though both strong detections (9 and 7) shifted 1 pixel right inside their zones, the output stayed 100% identical ([${pooled[0].join(', ')}] and [${pooled[1].join(', ')}])! Max Pooling ignores tiny 1-pixel wiggles while shrinking the grid 4×.`
              : `Max Pooling keeps only the single loudest detection in each 2×2 patch (${pooled[0][0]}, ${pooled[0][1]}, ${pooled[1][0]}, ${pooled[1][1]}), shouting "Yes, this pattern appeared in this neighborhood!" Click "Shift Peaks 1 Pixel Right ->" above to see the output stay completely unchanged.`
            : shifted
              ? `Even after shifting the peaks 1 pixel right inside their patches, Average Pooling blends all 4 numbers together and waters the strong 9 peak down to ${topLeftOut} and the 7 down to ${bottomRightOut}. Switch back to Max Pooling to preserve full peak strength while shrinking the grid 4×.`
              : `Average Pooling blends all 4 pixels in each zone together, which softens sharp peaks (9 drops to ${topLeftOut}, and 7 drops to ${bottomRightOut}). That is why middle CNN layers prefer Max Pooling to keep crisp detections loud, saving averaging for the final summary right before the prediction.`}
        </div>
      </div>
    </div>
  );
}
