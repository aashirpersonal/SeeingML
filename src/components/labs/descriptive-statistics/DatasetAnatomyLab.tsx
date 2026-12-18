import { useState } from 'react';
import { SAMPLE_FLATS_TABLE } from '@lib/utils/descriptiveStats';

type ColKey = 'monthlyRent' | 'rooms' | 'walkMins' | 'epcRating' | 'borough';

const COL_META: Record<
  ColKey,
  {
    label: string;
    kind: string;
    role: string;
    colorVar: string;
    summary: string;
  }
> = {
  monthlyRent: {
    label: 'Monthly Rent (£)',
    kind: 'Continuous Numerical (Target)',
    role: 'Answer to Predict',
    colorVar: 'var(--color-domain-4)',
    summary:
      'Continuous numbers can take any value along a smooth scale (£1,480, £1,650.50). Here it is the answer to predict (the target) that our model learns from the four clues.',
  },
  rooms: {
    label: 'Bedrooms',
    kind: 'Discrete Numerical',
    role: 'Clue 1',
    colorVar: 'var(--color-accent)',
    summary:
      'Discrete counts jump in whole steps (1, 2, 3 bedrooms). Half-steps like 1.37 bedrooms do not exist in real flat listings.',
  },
  walkMins: {
    label: 'Walk to Tube (min)',
    kind: 'Continuous Numerical',
    role: 'Clue 2',
    colorVar: 'var(--color-accent)',
    summary:
      'Continuous measurements can be sliced as finely as your stopwatch allows (3.1 min, 6.4 min). Closer walks to a station generally push rent higher.',
  },
  epcRating: {
    label: 'Energy Rating',
    kind: 'Ordinal Categorical',
    role: 'Clue 3',
    colorVar: 'var(--color-domain-5)',
    summary:
      'Categories with a meaningful built-in order (Rating A is strictly more energy-efficient than B, which beats C and D). Safe to keep in ranked order.',
  },
  borough: {
    label: 'London Borough',
    kind: 'Nominal Categorical',
    role: 'Clue 4',
    colorVar: 'var(--color-domain-6)',
    summary:
      'Named labels with NO natural order (Hackney is not "greater than" Camden). Never replace unordered names with raw numbers like 1, 2, 3, 4, or a model will invent a fake ranking.',
  },
};

export function DatasetAnatomyLab() {
  const [selectedCol, setSelectedCol] = useState<ColKey>('borough');
  const [selectedRowIdx, setSelectedRowIdx] = useState(0);

  const info = COL_META[selectedCol];
  const row = SAMPLE_FLATS_TABLE[selectedRowIdx];
  const bedLabel = row.rooms === 1 ? '1 bed' : `${row.rooms} beds`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full"
            style={{ backgroundColor: info.colorVar }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Inspect Columns &amp; Rows
          </span>
        </div>

        <span
          className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold text-[var(--color-text)]"
          style={{
            borderColor: info.colorVar,
            backgroundColor: `color-mix(in srgb, ${info.colorVar} 16%, var(--color-bg))`,
          }}
        >
          <span
            className="h-1.5 w-1.5 rounded-full"
            style={{ backgroundColor: info.colorVar }}
            aria-hidden="true"
          />
          {info.kind}
        </span>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2 text-[11px] text-[var(--color-text-muted)]">
        <strong className="text-[var(--color-text)]">Try this:</strong> Click any column header to inspect its data type, or click any flat row to see how one complete training example is put together.
      </div>

      {/* Interactive table */}
      <div className="overflow-x-auto p-4">
        <table className="w-full min-w-[560px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--color-border)]">
              <th className="px-3 py-2 font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                Row (Example)
              </th>
              {(Object.keys(COL_META) as ColKey[]).map((key) => {
                const active = key === selectedCol;
                const col = COL_META[key];
                return (
                  <th key={key} className="p-1.5 align-top">
                    <button
                      type="button"
                      aria-pressed={active}
                      onClick={() => setSelectedCol(key)}
                      className={`min-h-[42px] w-full cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-left transition-colors ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      <span className="block text-[11px] font-semibold leading-tight">{col.label}</span>
                      <span
                        className={`mt-0.5 block text-[10px] font-normal leading-tight ${
                          active ? 'text-[var(--color-bg)]' : 'text-[var(--color-text-subtle)]'
                        }`}
                      >
                        {col.role}
                      </span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {SAMPLE_FLATS_TABLE.map((item, idx) => {
              const rowActive = idx === selectedRowIdx;
              const colCellStyle = (col: ColKey) =>
                selectedCol === col
                  ? {
                      backgroundColor: `color-mix(in srgb, ${COL_META[col].colorVar} 12%, transparent)`,
                    }
                  : undefined;

              return (
                <tr
                  key={item.id}
                  onClick={() => setSelectedRowIdx(idx)}
                  className={`cursor-pointer border-b border-[var(--color-border-subtle)] transition-colors ${
                    rowActive ? 'bg-[var(--color-accent-subtle)]/45' : 'hover:bg-[var(--color-bg)]/60'
                  }`}
                >
                  <td className="px-2 py-1.5">
                    <button
                      type="button"
                      aria-pressed={rowActive}
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedRowIdx(idx);
                      }}
                      className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2 py-1 font-mono text-[11px] font-semibold transition-colors ${
                        rowActive
                          ? 'bg-[var(--color-accent)] text-white'
                          : 'text-[var(--color-text-muted)] hover:bg-[var(--color-bg-elevated)] hover:text-[var(--color-text)]'
                      }`}
                    >
                      {item.name}
                    </button>
                  </td>
                  <td
                    style={colCellStyle('monthlyRent')}
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'monthlyRent'
                        ? 'font-bold text-[var(--color-domain-4)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    £{item.monthlyRent.toLocaleString()}
                  </td>
                  <td
                    style={colCellStyle('rooms')}
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'rooms'
                        ? 'font-bold text-[var(--color-accent-text)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    {item.rooms}
                  </td>
                  <td
                    style={colCellStyle('walkMins')}
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'walkMins'
                        ? 'font-bold text-[var(--color-accent-text)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    {item.walkMins.toFixed(1)}
                  </td>
                  <td
                    style={colCellStyle('epcRating')}
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'epcRating'
                        ? 'font-bold text-[var(--color-domain-5)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    Rating {item.epcRating}
                  </td>
                  <td
                    style={colCellStyle('borough')}
                    className={`px-3 py-2 ${
                      selectedCol === 'borough'
                        ? 'font-bold text-[var(--color-domain-6)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    {item.borough}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Selected Row Summary & Column Explanation */}
      <div
        aria-live="polite"
        className="space-y-3 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4"
      >
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              {row.name}:
            </span>
            <span className="text-[var(--color-text)]">
              {bedLabel}, {row.walkMins.toFixed(1)} min walk, Energy Rating {row.epcRating}, {row.borough}
            </span>
            <span className="font-mono text-[var(--color-text-subtle)]" aria-hidden="true">
              -&gt;
            </span>
            <span className="font-semibold text-[var(--color-domain-4)]">
              Rent £{row.monthlyRent.toLocaleString()}/month
            </span>
          </div>
          <div className="mt-1 text-[11px] leading-relaxed text-[var(--color-text-muted)]">
            Each row is one complete training example: these 4 clues describe the flat, paired with its actual rent so a model can learn what drives the price.
          </div>
        </div>

        <div className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">
            {info.label} ({info.role}, {info.kind}):
          </strong>{' '}
          {info.summary}
        </div>
      </div>
    </div>
  );
}
