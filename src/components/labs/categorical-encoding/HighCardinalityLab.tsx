import { useState } from 'react';

interface CardLevel {
  readonly id: string;
  readonly label: string;
  readonly uniqueCount: number;
  readonly zeroPct: string;
  readonly recommended: string;
  readonly altWidthLabel: string;
  readonly altBarPct: number;
  readonly sampleRows: readonly {
    readonly rowLabel: string;
    readonly activeCol: number;
  }[];
  readonly reason: string;
}

const PREVIEW_COLS = 8;

const LEVELS: readonly CardLevel[] = [
  {
    id: 'low',
    label: 'Neighborhoods (4)',
    uniqueCount: 4,
    zeroPct: '75%',
    recommended: 'One-Hot Encoding',
    altWidthLabel: '3 to 4 clean 0/1 columns',
    altBarPct: 12,
    sampleRows: [
      { rowLabel: 'Camden', activeCol: 0 },
      { rowLabel: 'Croydon', activeCol: 1 },
      { rowLabel: 'Mayfair', activeCol: 3 },
    ],
    reason:
      'Only 4 unique categories means just 3 to 4 tidy 0/1 switches. Every column fits comfortably, trains fast, and stays easy to interpret.',
  },
  {
    id: 'med',
    label: 'City Districts (120)',
    uniqueCount: 120,
    zeroPct: '99.2%',
    recommended: 'Smoothed Target Encoding',
    altWidthLabel: '1 historical average column',
    altBarPct: 6,
    sampleRows: [
      { rowLabel: 'Dist. 001', activeCol: 0 },
      { rowLabel: 'Dist. 005', activeCol: 4 },
      { rowLabel: 'Dist. 084', activeCol: -1 },
    ],
    reason:
      'Adding 120 mostly-zero columns widens your table needlessly and makes patterns harder to learn. Target Encoding packs all 120 districts into 1 rich historical average column.',
  },
  {
    id: 'high',
    label: 'ZIP Codes (50,000)',
    uniqueCount: 50000,
    zeroPct: '99.998%',
    recommended: 'Smoothed Target Encoding',
    altWidthLabel: '1 historical average column',
    altBarPct: 6,
    sampleRows: [
      { rowLabel: 'ZIP 10001', activeCol: 1 },
      { rowLabel: 'ZIP 94107', activeCol: -1 },
      { rowLabel: 'ZIP 60611', activeCol: -1 },
    ],
    reason:
      'One-Hot Encoding explodes 1 ZIP code column into 50,000 columns that are 99.998% empty zeros, bloating memory and overfitting rare ZIP codes. Smoothed Target Encoding replaces each ZIP code with 1 reliable historical average.',
  },
  {
    id: 'mega',
    label: 'User / Product IDs (250,000)',
    uniqueCount: 250000,
    zeroPct: '99.9996%',
    recommended: 'Learned Embeddings',
    altWidthLabel: '16 to 64 compact meaning coordinates',
    altBarPct: 24,
    sampleRows: [
      { rowLabel: 'ID #0004', activeCol: 3 },
      { rowLabel: 'ID #88219', activeCol: -1 },
      { rowLabel: 'ID #241005', activeCol: -1 },
    ],
    reason:
      'With 250,000 unique IDs, One-Hot tables become unmanageable. Neural networks instead learn 16 to 64 compact meaning coordinates per ID so similar users or products land close together automatically.',
  },
];

export function HighCardinalityLab() {
  const [selectedId, setSelectedId] = useState('high');
  const active = LEVELS.find((l) => l.id === selectedId) ?? LEVELS[2];
  const isExploding = active.uniqueCount > 20;
  const oneHotBarPct = Math.min(100, Math.max(10, Math.round((Math.log10(active.uniqueCount) / 5.5) * 100)));
  const shownCols = Math.min(active.uniqueCount, PREVIEW_COLS);
  const hiddenCols = Math.max(0, active.uniqueCount - shownCols);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{
              backgroundColor: isExploding ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
            }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: When One-Hot Explodes (Unique Categories in Column)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-domain-4)]">
          Best pick: <strong>{active.recommended}</strong>
        </span>
      </div>

      <div className="space-y-4 p-5">
        {/* Column Size Selector */}
        <div>
          <div className="mb-2 text-xs font-medium text-[var(--color-text-muted)]">
            Pick how many unique categories live in your column:
          </div>
          <div
            className="grid grid-cols-2 gap-2 sm:grid-cols-4"
            role="group"
            aria-label="Choose number of unique categories in column"
          >
            {LEVELS.map((lv) => {
              const selected = lv.id === selectedId;
              return (
                <button
                  key={lv.id}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => setSelectedId(lv.id)}
                  className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                    selected
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {lv.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Visual Mini-Spreadsheet Preview */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[var(--color-text)]">
              One-Hot Spreadsheet Preview (3 Sample Rows)
            </span>
            <span
              className={`rounded-[var(--radius-sm)] px-2 py-0.5 font-mono text-[11px] font-semibold ${
                isExploding
                  ? 'bg-[color-mix(in_srgb,var(--color-domain-6)_16%,var(--color-bg-subtle))] text-[var(--color-domain-6)]'
                  : 'bg-[color-mix(in_srgb,var(--color-domain-4)_16%,var(--color-bg-subtle))] text-[var(--color-domain-4)]'
              }`}
            >
              {isExploding
                ? `${active.uniqueCount.toLocaleString()} columns (${active.zeroPct} empty zeros!)`
                : 'Tidy! All 4 columns fit on screen'}
            </span>
          </div>

          <div className="overflow-x-auto pb-1">
            <div className="inline-flex min-w-full flex-col gap-1.5 font-mono text-[11px]">
              {/* Column Header Row */}
              <div className="flex items-center gap-1.5 text-[10px] text-[var(--color-text-subtle)]">
                <span className="w-[74px] shrink-0 font-sans font-medium">Raw Value</span>
                {Array.from({ length: shownCols }, (_, idx) => (
                  <span key={idx} className="w-6 shrink-0 text-center">
                    c{idx + 1}
                  </span>
                ))}
                {hiddenCols > 0 && (
                  <span className="ml-1 flex-1 truncate text-left text-[var(--color-domain-6)]">
                    ... +{hiddenCols.toLocaleString()} more columns
                  </span>
                )}
              </div>

              {/* Sample Data Rows */}
              {active.sampleRows.map((row) => (
                <div key={row.rowLabel} className="flex items-center gap-1.5">
                  <span className="w-[74px] shrink-0 truncate font-sans text-xs font-medium text-[var(--color-text)]">
                    {row.rowLabel}
                  </span>
                  {Array.from({ length: shownCols }, (_, colIdx) => {
                    const isOne = row.activeCol === colIdx;
                    return (
                      <span
                        key={colIdx}
                        className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[4px] font-bold ${
                          isOne
                            ? 'bg-[var(--color-accent)] text-white'
                            : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-subtle)]'
                        }`}
                      >
                        {isOne ? 1 : 0}
                      </span>
                    );
                  })}
                  {hiddenCols > 0 && (
                    <span className="ml-1 inline-flex h-6 flex-1 items-center rounded-[4px] border border-dashed border-[var(--color-domain-6)] bg-[color-mix(in_srgb,var(--color-domain-6)_10%,var(--color-bg-subtle))] px-2 text-[10px] text-[var(--color-domain-6)]">
                      {row.activeCol === -1
                        ? `1 lone "1" buried in ${hiddenCols.toLocaleString()} empty "0"s`
                        : `+ ${hiddenCols.toLocaleString()} empty "0" cells`}
                    </span>
                  )}
                </div>
              ))}
            </div>
          </div>

          {/* Side-by-Side Width Comparison Bars */}
          <div className="mt-4 space-y-3 border-t border-[var(--color-border-subtle)] pt-3.5">
            <div>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium text-[var(--color-text)]">
                  One-Hot Table Width (Log Scale)
                </span>
                <span
                  className={`font-mono font-bold ${
                    isExploding
                      ? 'text-[var(--color-domain-6)]'
                      : 'text-[var(--color-domain-4)]'
                  }`}
                >
                  {active.uniqueCount.toLocaleString()} columns
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-200"
                  style={{
                    width: `${oneHotBarPct}%`,
                    backgroundColor: isExploding
                      ? 'var(--color-domain-6)'
                      : 'var(--color-domain-4)',
                  }}
                />
              </div>
            </div>

            <div>
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium text-[var(--color-text)]">
                  Smart Choice: {active.recommended}
                </span>
                <span className="font-mono font-bold text-[var(--color-domain-4)]">
                  {active.altWidthLabel}
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-200"
                  style={{
                    width: `${active.altBarPct}%`,
                    backgroundColor: 'var(--color-domain-4)',
                  }}
                />
              </div>
            </div>
          </div>

          {/* Reactive Takeaway */}
          <div
            aria-live="polite"
            className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
          >
            <strong className="text-[var(--color-text)]">{active.recommended}:</strong>{' '}
            {active.reason}
          </div>
        </div>
      </div>
    </div>
  );
}
