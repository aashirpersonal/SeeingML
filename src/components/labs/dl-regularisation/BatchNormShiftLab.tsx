import { useState } from 'react';

const W = 450;
const H = 224;
const PAD = { top: 28, right: 18, bottom: 44, left: 46 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const RAW_BARS = [
  { z: -4, h: 4 }, { z: -3, h: 6 }, { z: -2, h: 8 }, { z: -1, h: 10 },
  { z: 0, h: 12 }, { z: 1, h: 18 }, { z: 2, h: 32 }, { z: 3, h: 52 },
  { z: 4, h: 76 }, { z: 5, h: 90 }, { z: 6, h: 64 }, { z: 7, h: 30 },
];

const BN_BARS = [
  { z: -4, h: 2 }, { z: -3, h: 8 }, { z: -2, h: 24 }, { z: -1, h: 64 },
  { z: 0, h: 94 }, { z: 1, h: 64 }, { z: 2, h: 24 }, { z: 3, h: 8 },
  { z: 4, h: 2 }, { z: 5, h: 0 }, { z: 6, h: 0 }, { z: 7, h: 0 },
];

const LN_BARS = [
  { z: -4, h: 2 }, { z: -3, h: 10 }, { z: -2, h: 28 }, { z: -1, h: 68 },
  { z: 0, h: 90 }, { z: 1, h: 66 }, { z: 2, h: 26 }, { z: 3, h: 8 },
  { z: 4, h: 2 }, { z: 5, h: 0 }, { z: 6, h: 0 }, { z: 7, h: 0 },
];

// 4 examples x 4 hidden features (drifting high before normalization)
const RAW_GRID: readonly (readonly number[])[] = [
  [6.2, 4.8, 3.1, 5.5],
  [4.0, 5.2, 2.5, 4.9],
  [5.4, 3.6, 4.7, 6.1],
  [3.2, 4.4, 2.9, 3.9],
];

function normalizeColumns(grid: readonly (readonly number[])[]): number[][] {
  const rows = grid.length;
  const cols = grid[0].length;
  const out = Array.from({ length: rows }, () => Array<number>(cols).fill(0));
  for (let c = 0; c < cols; c++) {
    let sum = 0;
    for (let r = 0; r < rows; r++) sum += grid[r][c];
    const mean = sum / rows;
    let sq = 0;
    for (let r = 0; r < rows; r++) sq += (grid[r][c] - mean) ** 2;
    const std = Math.sqrt(sq / rows) || 1;
    for (let r = 0; r < rows; r++) {
      out[r][c] = Number(((grid[r][c] - mean) / std).toFixed(1));
    }
  }
  return out;
}

function normalizeRows(grid: readonly (readonly number[])[]): number[][] {
  return grid.map((row) => {
    const mean = row.reduce((a, b) => a + b, 0) / row.length;
    const std = Math.sqrt(row.reduce((a, v) => a + (v - mean) ** 2, 0) / row.length) || 1;
    return row.map((v) => Number(((v - mean) / std).toFixed(1)));
  });
}

const BN_GRID = normalizeColumns(RAW_GRID);
const LN_GRID = normalizeRows(RAW_GRID);

function formatNum(v: number): string {
  if (Object.is(v, -0) || v === 0) return '0.0';
  return v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1);
}

export function BatchNormShiftLab() {
  const [normOn, setNormOn] = useState(false);
  const [variant, setVariant] = useState<'bn' | 'ln'>('bn');
  const [focusCol, setFocusCol] = useState(0);
  const [focusRow, setFocusRow] = useState(0);

  const bars = !normOn ? RAW_BARS : variant === 'bn' ? BN_BARS : LN_BARS;
  const gridValues = !normOn ? RAW_GRID : variant === 'bn' ? BN_GRID : LN_GRID;

  const activeColor = !normOn
    ? 'var(--color-domain-6)'
    : variant === 'bn'
      ? 'var(--color-domain-4)'
      : 'var(--color-domain-3)';

  const sx = (z: number) => Number((PAD.left + ((z + 4.5) / 12.5) * PW).toFixed(1));
  const sy = (h: number) => Number((PAD.top + (1 - h / 100) * PH).toFixed(1));

  const selectVariant = (next: 'bn' | 'ln') => {
    setVariant(next);
    setNormOn(true);
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: activeColor }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Leveling Drifting Signals (BatchNorm vs. LayerNorm)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle signal leveling"
        >
          <button
            type="button"
            aria-pressed={!normOn}
            onClick={() => setNormOn(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !normOn
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Raw Uncentered Signals
          </button>
          <button
            type="button"
            aria-pressed={normOn}
            onClick={() => setNormOn(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              normOn
                ? 'bg-[var(--color-domain-4)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Level Signals (Centered)
          </button>
        </div>
      </div>

      {/* Main visual grid: Histogram + 4x4 Interactive Mini Data Grid */}
      <div className="grid grid-cols-1 gap-3 px-4 pb-3 pt-3 lg:grid-cols-[1.25fr_1fr]">
        {/* Left: Signal Distribution Histogram */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px]">
            <span className="font-semibold text-[var(--color-text)]">Layer Signal Distribution</span>
            <span
              className="rounded px-2 py-0.5 font-mono text-[10px] font-semibold"
              style={{
                background: 'var(--color-bg-elevated)',
                color: activeColor,
              }}
            >
              {!normOn
                ? 'Average: +4.4 (Drifting!)'
                : variant === 'bn'
                  ? 'BatchNorm: Mean 0.0, Spread 1.0'
                  : 'LayerNorm: Mean 0.0, Spread 1.0'}
            </span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none"
            aria-label="Histogram of hidden layer signal strength before and after leveling"
          >
            {/* Sweet spot zone (-2 to +2) */}
            <rect
              x={sx(-2)}
              y={PAD.top}
              width={Number((sx(2) - sx(-2)).toFixed(1))}
              height={PH}
              fill="var(--color-domain-4)"
              fillOpacity={0.12}
            />
            <text
              x={sx(0)}
              y={PAD.top - 8}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-4)"
            >
              Healthy Zone (-2 to +2)
            </text>

            {/* Danger zone (+3.2 and above) */}
            <rect
              x={sx(3.2)}
              y={PAD.top}
              width={Number((PAD.left + PW - sx(3.2)).toFixed(1))}
              height={PH}
              fill="var(--color-domain-6)"
              fillOpacity={0.1}
            />
            <text
              x={sx(5.3)}
              y={PAD.top - 8}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-6)"
            >
              Danger Zone
            </text>

            {/* Axes */}
            <line
              x1={PAD.left}
              x2={PAD.left + PW}
              y1={PAD.top + PH}
              y2={PAD.top + PH}
              stroke="var(--color-border)"
            />
            <line
              x1={PAD.left}
              x2={PAD.left}
              y1={PAD.top}
              y2={PAD.top + PH}
              stroke="var(--color-border)"
            />

            {/* Y-axis title */}
            <text
              x={14}
              y={PAD.top + PH / 2}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--color-text-subtle)"
              transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
            >
              Count
            </text>

            {/* X-axis title */}
            <text
              x={PAD.left + PW / 2}
              y={H - 5}
              textAnchor="middle"
              fontSize="10"
              fontWeight="600"
              fill="var(--color-text-subtle)"
            >
              Signal Strength
            </text>

            {/* Bars */}
            {bars.map((b) => {
              const bh = Number(((b.h / 100) * PH).toFixed(1));
              return (
                <g key={b.z}>
                  {b.h > 0 && (
                    <rect
                      x={Number((sx(b.z) - 11).toFixed(1))}
                      y={sy(b.h)}
                      width={22}
                      height={bh}
                      rx={3}
                      fill={activeColor}
                      fillOpacity={0.82}
                    />
                  )}
                  <text
                    x={sx(b.z)}
                    y={PAD.top + PH + 14}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-subtle)"
                  >
                    {b.z > 0 ? `+${b.z}` : b.z}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Right: Interactive 4x4 Mini Data Grid showing averaging direction */}
        <div className="flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div>
            <div className="mb-2 flex flex-wrap items-center justify-between gap-1 text-[11px]">
              <span className="font-semibold text-[var(--color-text)]">
                4×4 Layer Mini Grid
              </span>
              <span
                className="rounded px-2 py-0.5 text-[10px] font-semibold"
                style={{
                  background: 'var(--color-bg-elevated)',
                  color: activeColor,
                }}
              >
                {!normOn
                  ? 'Unleveled Raw Values'
                  : variant === 'bn'
                    ? '↓ Vertical Column Average'
                    : '→ Horizontal Row Average'}
              </span>
            </div>

            {/* Column headers (clickable in BatchNorm mode) */}
            <div className="grid grid-cols-[48px_repeat(4,minmax(0,1fr))] gap-1 text-center text-[10px]">
              <div className="py-1 text-left font-medium text-[var(--color-text-subtle)]">
                {variant === 'ln' && normOn ? 'Token' : 'Image'}
              </div>
              {[0, 1, 2, 3].map((c) => {
                const isHighlightedCol = normOn && variant === 'bn' && focusCol === c;
                return (
                  <button
                    key={`col-${c}`}
                    type="button"
                    onClick={() => {
                      setFocusCol(c);
                      setVariant('bn');
                      setNormOn(true);
                    }}
                    aria-pressed={isHighlightedCol}
                    className={`min-h-[24px] cursor-pointer rounded px-1 py-0.5 font-mono font-semibold transition-colors ${
                      isHighlightedCol
                        ? 'bg-[var(--color-domain-4)] text-white'
                        : 'bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                    }`}
                  >
                    F{c + 1}
                  </button>
                );
              })}
            </div>

            {/* 4 rows of cells */}
            <div className="mt-1 space-y-1">
              {gridValues.map((row, r) => {
                const isHighlightedRow = normOn && variant === 'ln' && focusRow === r;
                return (
                  <div
                    key={`row-${r}`}
                    className="grid grid-cols-[48px_repeat(4,minmax(0,1fr))] items-center gap-1 text-center font-mono text-[11px]"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setFocusRow(r);
                        setVariant('ln');
                        setNormOn(true);
                      }}
                      aria-pressed={isHighlightedRow}
                      className={`min-h-[28px] cursor-pointer rounded px-1 text-left font-sans text-[10px] font-semibold transition-colors ${
                        isHighlightedRow
                          ? 'bg-[var(--color-domain-3)] text-white'
                          : 'bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {variant === 'ln' && normOn ? `Tok ${r + 1}` : `Img ${r + 1}`}
                    </button>

                    {row.map((val, c) => {
                      const inBnCol = normOn && variant === 'bn' && c === focusCol;
                      const inLnRow = normOn && variant === 'ln' && r === focusRow;
                      const highlighted = inBnCol || inLnRow;
                      return (
                        <div
                          key={`cell-${r}-${c}`}
                          className="flex min-h-[28px] items-center justify-center rounded border text-[11px] font-semibold transition-colors"
                          style={{
                            borderColor: highlighted
                              ? activeColor
                              : !normOn
                                ? 'var(--color-domain-6)'
                                : 'var(--color-border-subtle)',
                            background: highlighted
                              ? 'var(--color-bg-elevated)'
                              : 'var(--color-bg-subtle)',
                            color: highlighted
                              ? activeColor
                              : !normOn
                                ? 'var(--color-domain-6)'
                                : 'var(--color-text-muted)',
                            borderWidth: highlighted ? '2px' : '1px',
                          }}
                        >
                          {formatNum(val)}
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-1.5 text-[11px] leading-snug text-[var(--color-text-muted)]">
            {!normOn ? (
              <span>
                All 16 numbers sit far above 0. Click <strong className="text-[var(--color-text)]">BatchNorm</strong> or{' '}
                <strong className="text-[var(--color-text)]">LayerNorm</strong> below to see which slice gets leveled!
              </span>
            ) : variant === 'bn' ? (
              <span>
                <strong style={{ color: 'var(--color-domain-4)' }}>Highlighted column F{focusCol + 1}:</strong>{' '}
                uses four values for this feature. One value alone gives no variation. A single image can supply many spatial values per channel.
              </span>
            ) : (
              <span>
                <strong style={{ color: 'var(--color-domain-3)' }}>Highlighted row Tok {focusRow + 1}:</strong>{' '}
                averages all 4 features inside 1 single token (mean = 0.0). Works cleanly for 1 token at a time!
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Controls and reactive takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="mb-3 flex flex-wrap items-center gap-2 text-xs" role="group" aria-label="Choose normalization direction">
          <span className="font-semibold text-[var(--color-text)]">Compare leveling direction:</span>
          <button
            type="button"
            aria-pressed={normOn && variant === 'bn'}
            onClick={() => selectVariant('bn')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-semibold transition-colors ${
              normOn && variant === 'bn'
                ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            BatchNorm (Across Images)
          </button>
          <button
            type="button"
            aria-pressed={normOn && variant === 'ln'}
            onClick={() => selectVariant('ln')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-semibold transition-colors ${
              normOn && variant === 'ln'
                ? 'border-[var(--color-domain-3)] bg-[var(--color-domain-3)] text-white'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            LayerNorm (Across 1 Token)
          </button>
        </div>

        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {!normOn
            ? 'Without a volume leveler, small shifts in early layers snowball into drifting signals (average +4.4), slamming later layers into the danger zone where learning stalls. Click BatchNorm or LayerNorm above to center them back around 0!'
            : variant === 'bn'
              ? 'BatchNorm (Across Images): averages vertically down each feature column across all 4 images in the batch to mean 0 and spread 1, then lets learnable stretch (γ) and shift (β) dials fine-tune the balance. Great for image batches, and uses saved running averages in real test mode.'
              : 'LayerNorm (Across 1 Token): averages horizontally across all 4 features inside each single word or token on its own (RMSNorm skips mean subtraction). Because it never depends on other examples in a batch, it works cleanly for batch size 1 and varying sentence lengths.'}
        </div>
      </div>
    </div>
  );
}
