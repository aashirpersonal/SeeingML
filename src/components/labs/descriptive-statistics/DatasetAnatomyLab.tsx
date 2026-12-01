import { useState } from 'react';
import { SAMPLE_FLATS_TABLE } from '@lib/utils/descriptiveStats';

type ColKey = 'monthlyRent' | 'rooms' | 'walkMins' | 'epcRating' | 'borough';

const COL_META: Record<
  ColKey,
  {
    label: string;
    kind: string;
    role: string;
    badgeColor: string;
    summary: string;
  }
> = {
  monthlyRent: {
    label: 'Monthly Rent (£)',
    kind: 'Continuous Numerical (Target)',
    role: 'Target y (what we predict)',
    badgeColor: '#4aaa80',
    summary:
      'Continuous numbers can take any value along a scale (£1,480, £1,650.50). Here it is the target label our model learns to predict.',
  },
  rooms: {
    label: 'Bedrooms',
    kind: 'Discrete Numerical',
    role: 'Feature x₁',
    badgeColor: 'var(--color-accent)',
    summary:
      'Discrete counts jump in whole steps (1, 2, 3 bedrooms). Half-steps like 1.37 bedrooms do not exist in real listings.',
  },
  walkMins: {
    label: 'Walk to Tube (min)',
    kind: 'Continuous Numerical',
    role: 'Feature x₂',
    badgeColor: 'var(--color-accent)',
    summary:
      'Continuous measurements can be sliced as finely as your stopwatch allows (3.1 min, 6.4 min). Models use them directly after scaling.',
  },
  epcRating: {
    label: 'Energy Rating',
    kind: 'Ordinal Categorical',
    role: 'Feature x₃',
    badgeColor: '#d4904a',
    summary:
      'Categories with a meaningful built-in order (A is strictly more efficient than B, which beats C and D). Safe to map to ranked numbers.',
  },
  borough: {
    label: 'London Borough',
    kind: 'Nominal Categorical',
    role: 'Feature x₄',
    badgeColor: '#c45c5c',
    summary:
      'Named labels with NO natural order (Hackney is not "greater than" Camden). Must be one-hot encoded instead of assigned 1, 2, 3, 4.',
  },
};

export function DatasetAnatomyLab() {
  const [selectedCol, setSelectedCol] = useState<ColKey>('borough');
  const [selectedRowIdx, setSelectedRowIdx] = useState(0);

  const info = COL_META[selectedCol];
  const row = SAMPLE_FLATS_TABLE[selectedRowIdx];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Click Any Column to Inspect Its Data Type
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 text-[11px] font-semibold text-white"
          style={{ backgroundColor: info.badgeColor }}
        >
          {info.kind}
        </span>
      </div>

      {/* Interactive table */}
      <div className="overflow-x-auto p-4">
        <table className="w-full min-w-[540px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--color-border)]">
              <th className="px-3 py-2 font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                Row (Example)
              </th>
              {(Object.keys(COL_META) as ColKey[]).map((key) => {
                const active = key === selectedCol;
                return (
                  <th key={key} className="p-1.5">
                    <button
                      type="button"
                      aria-pressed={active}
                      onClick={() => setSelectedCol(key)}
                      className={`w-full cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1.5 text-left text-[11px] font-semibold transition-colors ${
                        active
                          ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                          : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
                      }`}
                    >
                      {COL_META[key].label}
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {SAMPLE_FLATS_TABLE.map((item, idx) => {
              const rowActive = idx === selectedRowIdx;
              return (
                <tr
                  key={item.id}
                  onClick={() => setSelectedRowIdx(idx)}
                  className={`cursor-pointer border-b border-[var(--color-border-subtle)] transition-colors ${
                    rowActive ? 'bg-[var(--color-accent-subtle)]/40' : 'hover:bg-[var(--color-bg)]/60'
                  }`}
                >
                  <td className="px-3 py-2 font-mono font-semibold text-[var(--color-text-muted)]">
                    {item.name}
                  </td>
                  <td
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'monthlyRent'
                        ? 'font-bold text-[var(--color-domain-4)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    £{item.monthlyRent.toLocaleString()}
                  </td>
                  <td
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'rooms'
                        ? 'font-bold text-[var(--color-accent-text)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    {item.rooms}
                  </td>
                  <td
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'walkMins'
                        ? 'font-bold text-[var(--color-accent-text)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    {item.walkMins.toFixed(1)}
                  </td>
                  <td
                    className={`px-3 py-2 font-mono ${
                      selectedCol === 'epcRating'
                        ? 'font-bold text-[#d4904a]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    {item.epcRating}
                  </td>
                  <td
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

      {/* Selected Row Feature Vector & Column Explanation */}
      <div className="space-y-3 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2 font-mono text-[11px]">
          <span className="text-[var(--color-text-subtle)]">
            Selected row as ML input ({row.name}):
          </span>
          <span className="text-[var(--color-text)]">
            x = [{row.rooms} bed, {row.walkMins}m, EPC {row.epcRating}, {row.borough}] → y = £{row.monthlyRent}
          </span>
        </div>

        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">
            {info.label} ({info.role}):
          </strong>{' '}
          {info.summary}
        </p>
      </div>
    </div>
  );
}
