interface ComparisonTableProps {
  columns: string[];
  rows: string[][];
}

// DRY: renderCell is one function used for both <th> header cells and <td> body cells.
// Differs only in element tag and font-weight class.

export function ComparisonTable({ columns, rows }: ComparisonTableProps) {
  const renderCell = (content: string, isHeader: boolean, key: number) => {
    const cls = `px-4 py-3 text-left text-sm ${
      isHeader ? 'font-semibold text-[var(--color-text)]' : 'text-[var(--color-text-muted)]'
    }`;
    return isHeader ? (
      <th key={key} className={cls}>
        {content}
      </th>
    ) : (
      <td key={key} className={cls}>
        {content}
      </td>
    );
  };

  return (
    <div className="my-6 overflow-x-auto rounded-[var(--radius-md)] border border-[var(--color-border)]">
      <table className="w-full border-collapse">
        <thead>
          <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)]">
            {columns.map((col, i) => renderCell(col, true, i))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr
              key={rowIndex}
              className={
                rowIndex % 2 === 0 ? 'bg-[var(--color-bg)]' : 'bg-[var(--color-bg-subtle)]'
              }
            >
              {row.map((cell, cellIndex) => renderCell(cell, false, cellIndex))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
