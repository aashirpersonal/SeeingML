import { useState } from 'react';

interface MatrixPreset {
  id: string;
  label: string;
  columns: string[];
  rows: string[][];
  colCount: number;
  rank: number;
  status: 'full' | 'deficient' | 'intentional';
  badge: string;
  rule: string;
  mlLesson: string;
}

const PRESETS: MatrixPreset[] = [
  {
    id: 'clean',
    label: 'Clean ML Table',
    columns: ['Size_m2', 'Bedrooms', 'Age_yrs'],
    rows: [
      ['120', '3', '10'],
      ['85', '2', '4'],
      ['200', '4', '25'],
    ],
    colCount: 3,
    rank: 3,
    status: 'full',
    badge: 'Rank 3 / 3 (Full Rank)',
    rule: 'Every column brings independent information.',
    mlLesson: 'Zero redundant columns: Ordinary Least Squares finds one clean, unique weight for every feature.',
  },
  {
    id: 'units',
    label: 'Duplicate Units Bug',
    columns: ['Dist_km', 'Dist_mi', 'Fare_$'],
    rows: [
      ['10.0', '6.21', '22'],
      ['5.0', '3.11', '12'],
      ['20.0', '12.43', '41'],
    ],
    colCount: 3,
    rank: 2,
    status: 'deficient',
    badge: 'Rank 2 / 3 (Rank-Deficient!)',
    rule: 'Dist_mi = 0.621 × Dist_km (exact duplicate direction).',
    mlLesson: '3 columns only span a 2D subspace! Drop one unit column or add Ridge L2 regularization so weights do not explode.',
  },
  {
    id: 'onehot',
    label: 'Dummy Variable Trap',
    columns: ['Is_Cat', 'Is_Dog', 'Is_Bird', 'Bias (1)'],
    rows: [
      ['1', '0', '0', '1'],
      ['0', '1', '0', '1'],
      ['0', '0', '1', '1'],
    ],
    colCount: 4,
    rank: 3,
    status: 'deficient',
    badge: 'Rank 3 / 4 (Rank-Deficient!)',
    rule: 'Is_Cat + Is_Dog + Is_Bird = Bias (1) on every single row!',
    mlLesson: 'Linear models fail when all one-hot categories AND an intercept are kept together. That is why drop_first=True exists!',
  },
  {
    id: 'lora',
    label: 'LoRA Low-Rank Adapter',
    columns: ['4096 cols', 'via Rank-2', 'Bottleneck', 'B × A'],
    rows: [
      ['A: 2×4096', '8,192 params', 'B: 4096×2', '8,192 params'],
      ['Full ΔW:', '16,777,216', 'LoRA ΔW:', '16,384 (0.1%)'],
      ['Span:', '2D plane', 'inside', '4096D space'],
    ],
    colCount: 4096,
    rank: 2,
    status: 'intentional',
    badge: 'Intentional Rank 2 / 4096',
    rule: 'LoRA deliberately constrains weight updates ΔW = B·A to a tiny rank-r subspace.',
    mlLesson: 'Sometimes low rank is a superpower! Fine-tuning LLMs works inside a tiny low-dimensional basis, cutting VRAM by 99.9%.',
  },
];

export function RankAndDimensionsLab() {
  const [selectedId, setSelectedId] = useState<string>('units');
  const active = PRESETS.find((p) => p.id === selectedId) ?? PRESETS[0];

  const ratioPct =
    active.status === 'intentional' ? 12 : Math.round((active.rank / active.colCount) * 100);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Matrix Rank in Real ML Datasets &amp; LoRA
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            active.status === 'full'
              ? 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
              : active.status === 'deficient'
                ? 'bg-[#e06c60]/15 text-[#e06c60]'
                : 'bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
          }`}
        >
          {active.badge}
        </span>
      </div>

      <div className="px-5 py-4">
        <div className="mb-4 flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => setSelectedId(p.id)}
              className={`rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors ${
                p.id === active.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {/* Structured matrix table */}
          <div className="overflow-x-auto rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <span className="mb-2 block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
              Sample Matrix Columns
            </span>
            <table className="w-full border-collapse text-left font-mono text-xs">
              <thead>
                <tr className="border-b border-[var(--color-border-subtle)] text-[var(--color-text)]">
                  {active.columns.map((c) => (
                    <th key={c} className="px-2 py-1.5 font-semibold">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {active.rows.map((r, ri) => (
                  <tr key={`row-${ri}`} className="border-b border-[var(--color-border-subtle)]/50 last:border-0">
                    {r.map((val, ci) => (
                      <td key={`cell-${ri}-${ci}`} className="px-2 py-1.5 text-[var(--color-text-muted)]">
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Rank meter + diagnosis */}
          <div className="flex flex-col justify-between rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
            <div>
              <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                True Independent Dimensions (Rank)
              </span>
              <div className="mt-2 flex items-baseline justify-between font-mono text-sm">
                <strong className="text-[var(--color-text)]">Rank = {active.rank}</strong>
                <span className="text-xs text-[var(--color-text-muted)]">
                  out of {active.colCount.toLocaleString()} columns
                </span>
              </div>
              <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    active.status === 'full'
                      ? 'bg-[var(--color-domain-4)]'
                      : active.status === 'deficient'
                        ? 'bg-[#e06c60]'
                        : 'bg-[var(--color-accent)]'
                  }`}
                  style={{ width: `${ratioPct}%` }}
                />
              </div>
              <span className="mt-3 block text-xs font-medium text-[var(--color-text)]">
                {active.rule}
              </span>
            </div>

            <span className="mt-3 block border-t border-[var(--color-border-subtle)] pt-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
              {active.mlLesson}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
