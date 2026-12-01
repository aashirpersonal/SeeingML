import { useMemo, useState } from 'react';
import { pool2x2 } from '@lib/utils/cnn';

// Original 4x4 activation map where a strong "cat ear" detection (9) sits at (0, 0)
const BASE_MAP = [
  [9, 2, 1, 0],
  [1, 3, 2, 1],
  [0, 1, 7, 2],
  [1, 0, 1, 3],
] as const;

// Same feature shifted 1 pixel to the right!
const SHIFTED_MAP = [
  [2, 9, 1, 0],
  [1, 3, 2, 1],
  [0, 1, 2, 7],
  [1, 0, 1, 3],
] as const;

export function PoolingInvarianceLab() {
  const [poolMode, setPoolMode] = useState<'max' | 'avg'>('max');
  const [shifted, setShifted] = useState(false);

  const grid = shifted ? SHIFTED_MAP : BASE_MAP;
  const pooled = useMemo(() => pool2x2(grid, poolMode), [grid, poolMode]);

  const quadColors = [
    'border-[var(--color-accent)]/60 bg-[var(--color-accent)]/10',
    'border-[#4aaa80]/60 bg-[#4aaa80]/10',
    'border-[#d4904a]/60 bg-[#d4904a]/10',
    'border-[#4aadbd]/60 bg-[#4aadbd]/10',
  ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Max Pooling vs. Average Pooling (Small Shift Invariance!)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose pooling mode">
          <button
            type="button"
            aria-pressed={poolMode === 'max'}
            onClick={() => setPoolMode('max')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              poolMode === 'max' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Max Pooling (2×2)
          </button>
          <button
            type="button"
            aria-pressed={poolMode === 'avg'}
            onClick={() => setPoolMode('avg')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              poolMode === 'avg' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Average Pooling (2×2)
          </button>
        </div>
      </div>

      <div className="p-5">
        <div className="mb-4 flex justify-end">
          <button
            type="button"
            aria-pressed={shifted}
            onClick={() => setShifted((s) => !s)}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
          >
            {shifted ? 'Reset Position (Unshifted)' : 'Shift Peaks 1 Pixel Right →'}
          </button>
        </div>

        <div className="grid grid-cols-1 items-center gap-6 sm:grid-cols-2">
          <div className="flex flex-col items-center">
            <span className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              4×4 Feature Map (4 Coloured 2×2 Zones)
            </span>
            <div className="grid grid-cols-4 gap-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5">
              {grid.map((row, r) =>
                row.map((val, c) => {
                  const q = (r >= 2 ? 2 : 0) + (c >= 2 ? 1 : 0);
                  return (
                    <div
                      key={`${r}-${c}`}
                      className={`flex h-10 w-10 items-center justify-center rounded border font-mono text-sm font-bold text-[var(--color-text)] ${quadColors[q]}`}
                    >
                      {val}
                    </div>
                  );
                }),
              )}
            </div>
          </div>

          <div className="flex flex-col items-center">
            <span className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              2×2 {poolMode === 'max' ? 'Max' : 'Average'} Pooled Output (4× Smaller!)
            </span>
            <div className="grid grid-cols-2 gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
              {pooled.map((row, r) =>
                row.map((val, c) => {
                  const q = r * 2 + c;
                  return (
                    <div
                      key={`${r}-${c}`}
                      className={`flex h-14 w-14 items-center justify-center rounded-md border-2 font-mono text-base font-bold text-[var(--color-text)] ${quadColors[q]}`}
                    >
                      {val}
                    </div>
                  );
                }),
              )}
            </div>
          </div>
        </div>

        <p aria-live="polite" className="mt-4 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {poolMode === 'max'
            ? shifted
              ? 'Look at the 2×2 Max Pooled output on the right: even though both strong detections (9 and 7) shifted 1 pixel right inside the input map, the pooled output stays 100% IDENTICAL ([9, 2], [1, 7])! Max Pooling grants local shift invariance while shrinking spatial memory 4×.'
              : 'Max Pooling keeps only the single loudest detection in each 2×2 patch, shouting "Yes, an edge appeared in this neighbourhood!" Click "Shift Peaks 1 Pixel Right" to see the pooled output stay completely unchanged!'
            : 'Average Pooling blends all 4 pixels in each zone together. It softens sharp feature peaks (9 drops to 3.75!), which is why CNN hidden layers prefer Max Pooling while Global Average Pooling shines right before the final classifier.'}
        </p>
      </div>
    </div>
  );
}
