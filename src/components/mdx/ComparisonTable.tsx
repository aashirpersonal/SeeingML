interface ComparisonTableProps {
  columns: string[];
  rows: string[][];
  caption?: string;
}

export function ComparisonTable({ columns, rows, caption }: ComparisonTableProps) {
  const label = caption ?? columns.join(' · ');
  if (rows.some((row) => row.length !== columns.length)) {
    throw new Error('Mismatched comparison table columns for ' + label);
  }
  const cell = 'px-3 py-3 sm:px-4 text-left align-top text-sm leading-relaxed';
  const heading = cell + ' font-semibold text-[var(--color-text)]';
  return (
    <div
      tabIndex={0}
      role="region"
      aria-label={label}
      className="reference-table my-6 overflow-auto rounded-[var(--radius-md)] border border-[var(--color-border)]"
      data-long={rows.length >= 8 || undefined}
      data-wide={columns.length >= 5 || undefined}
    >
      <table className="w-full min-w-[32rem] border-separate border-spacing-0">
        <caption className={caption ? heading : 'sr-only'}>{label}</caption>
        <thead>
          <tr className="bg-[var(--color-bg-elevated)]">
            {columns.map((col, i) => (
              <th key={i} scope="col" className={heading}>
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, ...values], i) => (
            <tr
              key={i}
              className={i % 2 === 0 ? 'bg-[var(--color-bg)]' : 'bg-[var(--color-bg-subtle)]'}
            >
              <th scope="row" className={heading}>
                {name}
              </th>
              {values.map((value, j) => (
                <td key={j} className={cell + ' text-[var(--color-text-muted)]'}>
                  {value}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
