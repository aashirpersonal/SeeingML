import { useState } from 'react';

const ORDERS = [
  { id: 'Row 1', borough: 'Camden', size: 'Small' },
  { id: 'Row 2', borough: 'Croydon', size: 'Medium' },
  { id: 'Row 3', borough: 'Hackney', size: 'Large' },
  { id: 'Row 4', borough: 'Mayfair', size: 'X-Large' },
] as const;

const SIZE_RANK: Record<string, number> = {
  Small: 1,
  Medium: 2,
  Large: 3,
  'X-Large': 4,
};

export function OneHotAndDummyTrapLab() {
  const [colType, setColType] = useState<'nominal' | 'ordinal'>('nominal');
  const [dropReference, setDropReference] = useState(false);

  const cols = dropReference
    ? (['Croydon', 'Hackney', 'Mayfair'] as const)
    : (['Camden', 'Croydon', 'Hackney', 'Mayfair'] as const);

  const takeaway =
    colType === 'ordinal'
      ? 'Cup sizes follow a real physical progression (Small < Medium < Large < X-Large), so mapping them cleanly to 1, 2, 3, 4 preserves their true rank in a single compact column.'
      : dropReference
        ? 'Clean reference baseline! Dropping is_Camden removes zero information because [0, 0, 0] uniquely identifies Camden. Plain linear equations no longer tie (and regularized models or trees handle either version smoothly).'
        : 'Look at the Row Sum column: every single row adds up to 1! If Croydon, Hackney, and Mayfair are all 0, the row must be Camden. Keeping that 4th redundant switch makes plain unregularized linear equations tie (the Dummy Variable Trap). Click "Drop 1 Redundant Column (Reference Baseline)" above to fix it.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{
              backgroundColor:
                colType === 'ordinal'
                  ? 'var(--color-domain-5)'
                  : dropReference
                    ? 'var(--color-domain-4)'
                    : 'var(--color-accent)',
            }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: One-Hot Switches, Ordinal Ranks &amp; Redundant Columns
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose category type"
        >
          <button
            type="button"
            aria-pressed={colType === 'nominal'}
            onClick={() => setColType('nominal')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
              colType === 'nominal'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Unordered (Borough)
          </button>
          <button
            type="button"
            aria-pressed={colType === 'ordinal'}
            onClick={() => setColType('ordinal')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
              colType === 'ordinal'
                ? 'border-[var(--color-domain-5)] bg-[color-mix(in_srgb,var(--color-domain-5)_20%,var(--color-bg))] text-[var(--color-text)]'
                : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Ordered (Cup Size)
          </button>
        </div>
      </div>

      {/* Live Encoding Table */}
      <div className="overflow-x-auto p-4">
        <table className="w-full min-w-[500px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--color-border)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              <th className="px-3 py-2">Raw Text</th>
              {colType === 'nominal' ? (
                <>
                  {cols.map((c) => {
                    const isRedundantHighlight = !dropReference && c === 'Camden';
                    return (
                      <th
                        key={c}
                        className={`px-3 py-2 ${
                          isRedundantHighlight
                            ? 'rounded-t-[var(--radius-sm)] bg-[color-mix(in_srgb,var(--color-domain-5)_14%,transparent)] text-[var(--color-domain-5)]'
                            : 'text-[var(--color-accent-text)]'
                        }`}
                      >
                        <div>is_{c}</div>
                        {isRedundantHighlight && (
                          <div className="mt-0.5 text-[9px] font-normal normal-case tracking-normal">
                            (redundant)
                          </div>
                        )}
                      </th>
                    );
                  })}
                  <th className="px-3 py-2 text-right">
                    {dropReference ? 'Encoded Meaning' : 'Row Sum'}
                  </th>
                </>
              ) : (
                <>
                  <th className="px-3 py-2 text-[var(--color-domain-5)]">Ordered Number</th>
                  <th className="px-3 py-2 text-[var(--color-text-subtle)]">Real Size Step</th>
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {ORDERS.map((row) => {
              const rank = SIZE_RANK[row.size];
              const isBaselineRow = dropReference && row.borough === 'Camden';
              return (
                <tr key={row.id} className="border-b border-[var(--color-border-subtle)]">
                  <td className="px-3 py-2.5 font-semibold text-[var(--color-text)]">
                    {colType === 'nominal' ? row.borough : row.size}
                  </td>
                  {colType === 'nominal' ? (
                    <>
                      {cols.map((c) => {
                        const hit = row.borough === c;
                        const isRedundantHighlight = !dropReference && c === 'Camden';
                        return (
                          <td
                            key={c}
                            className={`px-3 py-2.5 font-mono ${
                              isRedundantHighlight
                                ? 'bg-[color-mix(in_srgb,var(--color-domain-5)_8%,transparent)]'
                                : ''
                            }`}
                          >
                            <span
                              className={`inline-flex h-6 w-6 items-center justify-center rounded-[4px] font-bold ${
                                hit
                                  ? isRedundantHighlight
                                    ? 'border border-[var(--color-domain-5)] bg-[color-mix(in_srgb,var(--color-domain-5)_22%,var(--color-bg))] text-[var(--color-text)]'
                                    : 'bg-[var(--color-accent)] text-white'
                                  : 'bg-[var(--color-bg)] text-[var(--color-text-subtle)]'
                              }`}
                            >
                              {hit ? 1 : 0}
                            </span>
                          </td>
                        );
                      })}
                      <td className="px-3 py-2.5 text-right font-mono">
                        {dropReference ? (
                          isBaselineRow ? (
                            <span className="inline-block rounded-[var(--radius-sm)] border border-[var(--color-domain-4)] bg-[color-mix(in_srgb,var(--color-domain-4)_16%,var(--color-bg))] px-2 py-0.5 text-[11px] font-semibold text-[var(--color-domain-4)]">
                              Baseline (Camden)
                            </span>
                          ) : (
                            <span className="text-[11px] text-[var(--color-text-muted)]">
                              {row.borough} switch ON
                            </span>
                          )
                        ) : (
                          <span className="inline-block rounded-[var(--radius-sm)] bg-[color-mix(in_srgb,var(--color-domain-5)_16%,var(--color-bg))] px-2 py-0.5 text-[11px] font-bold text-[var(--color-domain-5)]">
                            = 1
                          </span>
                        )}
                      </td>
                    </>
                  ) : (
                    <>
                      <td className="px-3 py-2.5 font-mono font-bold text-[var(--color-domain-5)]">
                        {rank}
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-1.5" aria-hidden="true">
                          {[1, 2, 3, 4].map((step) => (
                            <span
                              key={step}
                              className="h-2.5 w-6 rounded-[3px] transition-colors"
                              style={{
                                backgroundColor:
                                  step <= rank
                                    ? 'var(--color-domain-5)'
                                    : 'var(--color-bg-elevated)',
                              }}
                            />
                          ))}
                        </div>
                      </td>
                    </>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Controls & Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        {colType === 'nominal' && (
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              aria-pressed={dropReference}
              onClick={() => setDropReference((v) => !v)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                dropReference
                  ? 'border-[var(--color-domain-4)] bg-[color-mix(in_srgb,var(--color-domain-4)_16%,var(--color-bg))] text-[var(--color-domain-4)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
              }`}
            >
              {dropReference
                ? 'Dropped 1 Redundant Column (Reference Baseline: Camden = [0, 0, 0])'
                : 'Drop 1 Redundant Column (Reference Baseline)'}
            </button>

            <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
              {dropReference ? '3 switch columns (clean)' : '4 switch columns (1 redundant)'}
            </span>
          </div>
        )}

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
