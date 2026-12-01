import { useState } from 'react';

const ORDERS = [
  { id: 'Order 1', borough: 'Camden', size: 'Small' },
  { id: 'Order 2', borough: 'Hackney', size: 'Large' },
  { id: 'Order 3', borough: 'Mayfair', size: 'Medium' },
  { id: 'Order 4', borough: 'Hackney', size: 'X-Large' },
] as const;

const SIZE_RANK: Record<string, number> = { Small: 1, Medium: 2, Large: 3, 'X-Large': 4 };

export function OneHotAndDummyTrapLab() {
  const [colType, setColType] = useState<'nominal' | 'ordinal'>('nominal');
  const [dropFirst, setDropFirst] = useState(false);

  const cols = dropFirst ? ['Hackney', 'Mayfair'] : ['Camden', 'Hackney', 'Mayfair'];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Live One-Hot Matrix, Ordinal Ranks &amp; drop_first
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose category type">
          <button
            type="button"
            aria-pressed={colType === 'nominal'}
            onClick={() => setColType('nominal')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              colType === 'nominal'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Nominal (Borough → One-Hot)
          </button>
          <button
            type="button"
            aria-pressed={colType === 'ordinal'}
            onClick={() => setColType('ordinal')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              colType === 'ordinal'
                ? 'bg-[#d4904a] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Ordinal (Cup Size → 1,2,3,4)
          </button>
        </div>
      </div>

      {/* Live Encoding Table */}
      <div className="overflow-x-auto p-4">
        <table className="w-full min-w-[460px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--color-border)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              <th className="px-3 py-2">Raw Text Column</th>
              {colType === 'nominal' ? (
                cols.map((c) => (
                  <th key={c} className="px-3 py-2 text-[var(--color-accent-text)]">
                    is_{c}
                  </th>
                ))
              ) : (
                <th className="px-3 py-2 text-[#d4904a]">size_rank (Ordered)</th>
              )}
            </tr>
          </thead>
          <tbody>
            {ORDERS.map((row) => (
              <tr key={row.id} className="border-b border-[var(--color-border-subtle)]">
                <td className="px-3 py-2 font-semibold text-[var(--color-text)]">
                  {colType === 'nominal' ? row.borough : row.size}
                </td>
                {colType === 'nominal' ? (
                  cols.map((c) => {
                    const hit = row.borough === c;
                    return (
                      <td key={c} className="px-3 py-2 font-mono">
                        <span
                          className={`inline-flex h-6 w-6 items-center justify-center rounded-[4px] font-bold ${
                            hit
                              ? 'bg-[var(--color-accent)] text-white'
                              : 'bg-[var(--color-bg)] text-[var(--color-text-subtle)]'
                          }`}
                        >
                          {hit ? 1 : 0}
                        </span>
                      </td>
                    );
                  })
                ) : (
                  <td className="px-3 py-2 font-mono font-bold text-[#d4904a]">
                    {SIZE_RANK[row.size]}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        {colType === 'nominal' && (
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              aria-pressed={dropFirst}
              onClick={() => setDropFirst((v) => !v)}
              className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
                dropFirst
                  ? 'border-[#4aaa80] bg-[#4aaa80]/15 text-[var(--color-domain-4)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]'
              }`}
            >
              {dropFirst ? '✓ drop_first=True (Reference: Camden = [0, 0])' : 'Toggle drop_first=True (Avoid Dummy Variable Trap)'}
            </button>
          </div>
        )}

        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {colType === 'ordinal'
            ? 'Cup sizes carry a real built-in order (Small < Medium < Large < X-Large), so mapping them cleanly to 1, 2, 3, 4 preserves real rank in a single column.'
            : dropFirst
              ? 'With drop_first=True, Camden is encoded cleanly as [0, 0] (the intercept baseline). Eliminating the redundant column prevents perfect multicollinearity in unregularised linear models!'
              : 'Notice every row sums to exactly 1 (is_Camden + is_Hackney + is_Mayfair = 1). Unregularized linear regression hits the Dummy Variable Trap because the 3rd column is 100% predictable from the other two!'}
        </p>
      </div>
    </div>
  );
}
