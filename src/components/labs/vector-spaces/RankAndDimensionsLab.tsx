import { useState } from 'react';

type LabTab = 'spreadsheet' | 'lora';

interface HouseRow {
  id: string;
  sizeM2: number;
  sizeSqFt: number;
  bedrooms: number;
  isCat: 0 | 1;
  isDog: 0 | 1;
  isBird: 0 | 1;
  baseline: 1;
}

const HOUSE_ROWS: HouseRow[] = [
  { id: 'House A', sizeM2: 100, sizeSqFt: 1076, bedrooms: 2, isCat: 1, isDog: 0, isBird: 0, baseline: 1 },
  { id: 'House B', sizeM2: 125, sizeSqFt: 1345, bedrooms: 3, isCat: 0, isDog: 1, isBird: 0, baseline: 1 },
  { id: 'House C', sizeM2: 150, sizeSqFt: 1614, bedrooms: 3, isCat: 0, isDog: 0, isBird: 1, baseline: 1 },
  { id: 'House D', sizeM2: 200, sizeSqFt: 2152, bedrooms: 5, isCat: 1, isDog: 0, isBird: 0, baseline: 1 },
];

const LORA_RANKS = [2, 4, 8, 16] as const;
const FULL_DIM = 4096;
const FULL_PARAMS = FULL_DIM * FULL_DIM; // 16,777,216

interface ActiveColumn {
  key: string;
  label: string;
  sublabel?: string;
  redundant: boolean;
  petTrapMember?: boolean;
  renderValue: (row: HouseRow) => string;
}

export function RankAndDimensionsLab() {
  const [activeTab, setActiveTab] = useState<LabTab>('spreadsheet');
  const [includeSqFt, setIncludeSqFt] = useState(false);
  const [includePets, setIncludePets] = useState(false);
  const [dropBird, setDropBird] = useState(false);
  const [loraRank, setLoraRank] = useState<(typeof LORA_RANKS)[number]>(2);

  // Build live spreadsheet columns based on student toggles
  const columns: ActiveColumn[] = [
    {
      key: 'sizeM2',
      label: 'House Size (m²)',
      redundant: false,
      renderValue: (r) => String(r.sizeM2),
    },
  ];

  if (includeSqFt) {
    columns.push({
      key: 'sizeSqFt',
      label: 'Size (sq ft)',
      sublabel: '= 10.76 × m²',
      redundant: true,
      renderValue: (r) => r.sizeSqFt.toLocaleString(),
    });
  }

  columns.push({
    key: 'bedrooms',
    label: 'Bedrooms',
    redundant: false,
    renderValue: (r) => String(r.bedrooms),
  });

  if (includePets) {
    columns.push({
      key: 'isCat',
      label: 'Is_Cat',
      redundant: false,
      petTrapMember: !dropBird,
      renderValue: (r) => String(r.isCat),
    });
    columns.push({
      key: 'isDog',
      label: 'Is_Dog',
      redundant: false,
      petTrapMember: !dropBird,
      renderValue: (r) => String(r.isDog),
    });
    if (!dropBird) {
      columns.push({
        key: 'isBird',
        label: 'Is_Bird',
        sublabel: '= 1 - Cat - Dog',
        redundant: true,
        petTrapMember: true,
        renderValue: (r) => String(r.isBird),
      });
    }
    columns.push({
      key: 'baseline',
      label: 'Baseline (1)',
      redundant: false,
      petTrapMember: !dropBird,
      renderValue: (r) => String(r.baseline),
    });
  }

  const totalCols = columns.length;
  const redundantCols = columns.filter((c) => c.redundant).length;
  const trueRank = totalCols - redundantCols;
  const isClean = redundantCols === 0;
  const hasPetTrap = includePets && !dropBird;

  // LoRA numbers
  const loraParams = 2 * FULL_DIM * loraRank;
  const loraPct = (loraParams / FULL_PARAMS) * 100;
  const savedPct = 100 - loraPct;

  // SVG bottleneck height scales clearly with r = 2, 4, 8, 16
  const bottleH = loraRank === 2 ? 36 : loraRank === 4 ? 50 : loraRank === 8 ? 68 : 90;
  const midY = 148;
  const topY = Number((midY - bottleH / 2).toFixed(1));
  const botY = Number((midY + bottleH / 2).toFixed(1));

  const togglePets = () => {
    setIncludePets((prev) => {
      const next = !prev;
      if (!next) setDropBird(false);
      return next;
    });
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Matrix Rank in Spreadsheets &amp; LoRA
          </span>
        </div>

        {activeTab === 'spreadsheet' ? (
          <span
            className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
              isClean
                ? 'border-[var(--color-domain-4)]/35 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                : 'border-[var(--color-domain-6)]/35 bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
            }`}
          >
            {isClean
              ? `Rank = ${trueRank} of ${totalCols}: Clean!`
              : `Rank = ${trueRank} of ${totalCols}: ${redundantCols} Redundant ${redundantCols === 1 ? 'Column' : 'Columns'}!`}
          </span>
        ) : (
          <span className="rounded-full border border-[var(--color-accent)]/35 bg-[var(--color-accent-subtle)] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">
            Intentional Rank {loraRank} ({savedPct.toFixed(1)}% smaller)
          </span>
        )}
      </div>

      {/* Sub-tab switcher */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose Rank experiment">
          <button
            type="button"
            aria-pressed={activeTab === 'spreadsheet'}
            onClick={() => setActiveTab('spreadsheet')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
              activeTab === 'spreadsheet'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/60 hover:text-[var(--color-text)]'
            }`}
          >
            1. Live Spreadsheet Rank
          </button>
          <button
            type="button"
            aria-pressed={activeTab === 'lora'}
            onClick={() => setActiveTab('lora')}
            className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
              activeTab === 'lora'
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/60 hover:text-[var(--color-text)]'
            }`}
          >
            2. LoRA Bottleneck (4096 -&gt; {loraRank} -&gt; 4096)
          </button>
        </div>
      </div>

      {activeTab === 'spreadsheet' ? (
        <div className="px-4 py-4 sm:px-5">
          {/* Interactive column toggles */}
          <div className="mb-3 flex flex-wrap items-center gap-2" role="group" aria-label="Toggle spreadsheet columns">
            <button
              type="button"
              aria-pressed={includeSqFt}
              onClick={() => setIncludeSqFt((prev) => !prev)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors ${
                includeSqFt
                  ? 'border-[var(--color-domain-6)]/60 bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
              }`}
            >
              {includeSqFt ? '✓ Remove Size in sq ft' : '+ Add Size in sq ft (Copy of m²)'}
            </button>

            <button
              type="button"
              aria-pressed={includePets}
              onClick={togglePets}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors ${
                includePets
                  ? hasPetTrap
                    ? 'border-[var(--color-domain-6)]/60 bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                    : 'border-[var(--color-domain-4)]/60 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text)] hover:border-[var(--color-accent)]'
              }`}
            >
              {includePets
                ? '✓ Remove Pet Switches (+ Baseline 1)'
                : '+ Add All 3 Pet Switches (Cat/Dog/Bird + Baseline 1)'}
            </button>

            {includePets && (
              <button
                type="button"
                aria-pressed={dropBird}
                onClick={() => setDropBird((prev) => !prev)}
                className={`min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  dropBird
                    ? 'border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                    : 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                }`}
              >
                {dropBird ? '✓ Trap Fixed (Is_Bird Dropped)' : 'Fix Trap: Drop Is_Bird'}
              </button>
            )}
          </div>

          {/* Interactive 4-row spreadsheet */}
          <div className="overflow-x-auto rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                House Dataset Preview (4 of 500 houses)
              </span>
              <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                Total Columns: {totalCols} | True Info (Rank): {trueRank}
              </span>
            </div>

            <table className="w-full border-collapse text-left font-mono text-xs">
              <thead>
                <tr className="border-b border-[var(--color-border)]">
                  <th className="whitespace-nowrap px-2.5 py-2 text-[11px] font-semibold text-[var(--color-text-subtle)]">
                    Row
                  </th>
                  {columns.map((col) => (
                    <th
                      key={col.key}
                      className={`whitespace-nowrap px-2.5 py-2 font-semibold ${
                        col.redundant
                          ? 'bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                          : col.petTrapMember
                            ? 'bg-[var(--color-warning-subtle)]/70 text-[var(--color-domain-5)]'
                            : 'text-[var(--color-text)]'
                      }`}
                    >
                      <div>{col.label}</div>
                      {col.sublabel && (
                        <div className="text-[10px] font-normal text-[var(--color-domain-6)]">
                          {col.sublabel}
                        </div>
                      )}
                    </th>
                  ))}
                  {includePets && (
                    <th
                      className={`whitespace-nowrap border-l border-[var(--color-border)] px-2.5 py-2 font-semibold ${
                        hasPetTrap
                          ? 'bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                          : 'bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                      }`}
                    >
                      {hasPetTrap ? 'Check: Cat + Dog + Bird' : 'Check: Cat + Dog'}
                    </th>
                  )}
                </tr>
              </thead>
              <tbody>
                {HOUSE_ROWS.map((row) => (
                  <tr key={row.id} className="border-b border-[var(--color-border-subtle)]/60 last:border-0">
                    <td className="whitespace-nowrap px-2.5 py-2 font-sans text-[11px] font-medium text-[var(--color-text-subtle)]">
                      {row.id}
                    </td>
                    {columns.map((col) => (
                      <td
                        key={`${row.id}-${col.key}`}
                        className={`whitespace-nowrap px-2.5 py-2 ${
                          col.redundant
                            ? 'bg-[var(--color-domain-6)]/10 font-semibold text-[var(--color-domain-6)]'
                            : col.petTrapMember
                              ? 'bg-[var(--color-warning-subtle)]/35 text-[var(--color-text)]'
                              : 'text-[var(--color-text-muted)]'
                        }`}
                      >
                        {col.renderValue(row)}
                      </td>
                    ))}
                    {includePets && (
                      <td
                        className={`whitespace-nowrap border-l border-[var(--color-border)] px-2.5 py-2 font-semibold ${
                          hasPetTrap
                            ? 'bg-[var(--color-domain-6)]/10 text-[var(--color-domain-6)]'
                            : 'bg-[var(--color-tip-subtle)]/50 text-[var(--color-domain-4)]'
                        }`}
                      >
                        {hasPetTrap
                          ? `${row.isCat} + ${row.isDog} + ${row.isBird} = 1 (= Baseline!)`
                          : row.isCat + row.isDog === 0
                            ? '0 + 0 = 0 (must be Bird!)'
                            : `${row.isCat} + ${row.isDog} = 1`}
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Visual Rank Counter & Column-by-Column Breakdown */}
          <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                True Independent Info (Matrix Rank)
              </span>
              <span className="font-mono text-xs font-bold text-[var(--color-text)]">
                Rank = {trueRank} of {totalCols} columns
              </span>
            </div>

            <div className="mt-2.5 flex flex-wrap gap-1.5" role="list" aria-label="Column independence breakdown">
              {columns.map((col) => (
                <div
                  key={`chip-${col.key}`}
                  role="listitem"
                  className={`rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-[11px] font-semibold ${
                    col.redundant
                      ? 'border-dashed border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
                      : 'border-[var(--color-domain-4)]/45 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                  }`}
                >
                  {col.label}: {col.redundant ? '+0 Rank (Copy!)' : '+1 Rank'}
                </div>
              ))}
            </div>
          </div>

          {/* Reactive plain-English takeaway */}
          <div
            aria-live="polite"
            className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
          >
            {isClean && !includePets ? (
              <span>
                <strong className="text-[var(--color-domain-4)]">Clean table (Rank 2 of 2)!</strong> House Size (m²) and Bedrooms bring two genuinely separate facts about each house. Click{' '}
                <strong className="text-[var(--color-text)]">+ Add Size in sq ft</strong> or{' '}
                <strong className="text-[var(--color-text)]">+ Add All 3 Pet Switches</strong> above to watch the column count grow while True Info (Rank) stalls!
              </span>
            ) : isClean && includePets ? (
              <span>
                <strong className="text-[var(--color-domain-4)]">Dummy Variable Trap fixed (Rank {trueRank} of {totalCols})!</strong> Dropping{' '}
                <strong className="font-mono text-[var(--color-text)]">Is_Bird</strong> broke the hidden sum: look at House C where{' '}
                <strong className="font-mono text-[var(--color-domain-4)]">Is_Cat = 0</strong> and{' '}
                <strong className="font-mono text-[var(--color-domain-4)]">Is_Dog = 0</strong> already tells the model it is a Bird without needing a duplicate column. Every remaining column is linearly independent!
              </span>
            ) : includeSqFt && !hasPetTrap ? (
              <span>
                <strong className="text-[var(--color-domain-6)]">Redundant unit copy (Rank stuck at {trueRank} of {totalCols})!</strong> The table gained a wider column, yet{' '}
                <strong className="font-mono text-[var(--color-domain-6)]">Size (sq ft) = 10.76 × Size (m²)</strong> on every single row. Adding a rescaled copy adds zero fresh directions, so Rank refuses to budge!
              </span>
            ) : !includeSqFt && hasPetTrap ? (
              <span>
                <strong className="text-[var(--color-domain-6)]">Dummy Variable Trap (Rank stuck at {trueRank} of {totalCols})!</strong> Check the right column: on every single house,{' '}
                <strong className="font-mono text-[var(--color-domain-6)]">Is_Cat + Is_Dog + Is_Bird = 1</strong>, which matches{' '}
                <strong className="font-mono text-[var(--color-text)]">Baseline (1)</strong> identically! Because any one switch can be rebuilt from the others, one column is redundant. Click{' '}
                <strong className="text-[var(--color-accent-text)]">Fix Trap: Drop Is_Bird</strong> to cure it!
              </span>
            ) : (
              <span>
                <strong className="text-[var(--color-domain-6)]">Double redundancy (Rank stuck at {trueRank} of {totalCols})!</strong> Your table has{' '}
                <strong className="text-[var(--color-domain-6)]">2 redundant columns</strong> at once:{' '}
                <strong className="font-mono text-[var(--color-text)]">Size (sq ft)</strong> is just{' '}
                <strong className="font-mono text-[var(--color-text)]">10.76 × Size (m²)</strong>, AND{' '}
                <strong className="font-mono text-[var(--color-text)]">Is_Cat + Is_Dog + Is_Bird = 1</strong> equals{' '}
                <strong className="font-mono text-[var(--color-text)]">Baseline (1)</strong> on every row. Remove the duplicate unit and drop{' '}
                <strong className="font-mono text-[var(--color-text)]">Is_Bird</strong> to get back to full rank!
              </span>
            )}
          </div>
        </div>
      ) : (
        <div className="px-4 py-4 sm:px-5">
          {/* Bottleneck Rank selector */}
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Choose LoRA bottleneck rank">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                Bottleneck Width (Rank r):
              </span>
              {LORA_RANKS.map((r) => (
                <button
                  key={r}
                  type="button"
                  aria-pressed={loraRank === r}
                  onClick={() => setLoraRank(r)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs font-semibold transition-colors ${
                    loraRank === r
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/60 hover:text-[var(--color-text)]'
                  }`}
                >
                  r = {r}
                </button>
              ))}
            </div>

            <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
              Path: 4,096 -&gt; {loraRank} -&gt; 4,096
            </span>
          </div>

          {/* Visual LoRA Bottleneck SVG Diagram */}
          <svg
            viewBox="0 0 680 236"
            className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
            aria-label={`LoRA low-rank bottleneck diagram routing 4,096 features through rank ${loraRank} back to 4,096 features`}
          >
            {/* Top frozen full-grid reference strip */}
            <rect
              x={28}
              y={14}
              width={624}
              height={42}
              rx={7}
              fill="var(--color-bg-subtle)"
              stroke="var(--color-border)"
              strokeWidth="1.2"
              strokeDasharray="5 4"
            />
            <text
              x={340}
              y={32}
              textAnchor="middle"
              fontSize="11"
              fontWeight="700"
              fill="var(--color-text-muted)"
            >
              Frozen Full Weight Grid: 4,096 × 4,096 = 16,777,216 numbers
            </text>
            <text
              x={340}
              y={47}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-subtle)"
            >
              Instead of changing all 16.7 million numbers, LoRA routes the update through a tiny bottleneck below
            </text>

            {/* Left input vector block (4,096) */}
            <rect
              x={28}
              y={80}
              width={74}
              height={136}
              rx={7}
              fill="var(--color-bg-elevated)"
              stroke="var(--color-border)"
              strokeWidth="1.5"
            />
            <text x={65} y={142} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
              Input
            </text>
            <text x={65} y={160} textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-3)">
              4,096
            </text>

            {/* Funnel A: 4,096 -> r */}
            <polygon
              points={`102,80 278,${topY} 278,${botY} 102,216`}
              fill="var(--color-domain-3)"
              fillOpacity={0.18}
              stroke="var(--color-domain-3)"
              strokeWidth="1.6"
            />
            <text x={188} y={142} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-3)">
              Squeeze (A)
            </text>
            <text x={188} y={158} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
              4,096 × {loraRank}
            </text>

            {/* Center Bottleneck Pillar (Rank r) */}
            <rect
              x={278}
              y={topY}
              width={124}
              height={bottleH}
              rx={7}
              fill="var(--color-accent-subtle)"
              stroke="var(--color-accent)"
              strokeWidth="2.2"
            />
            <text
              x={340}
              y={midY - 3}
              textAnchor="middle"
              fontSize="11"
              fontWeight="700"
              fill="var(--color-accent-text)"
            >
              Bottleneck
            </text>
            <text
              x={340}
              y={midY + 12}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-text)"
            >
              Rank r = {loraRank}
            </text>

            {/* Expand B: r -> 4,096 */}
            <polygon
              points={`402,${topY} 578,80 578,216 402,${botY}`}
              fill="var(--color-domain-4)"
              fillOpacity={0.18}
              stroke="var(--color-domain-4)"
              strokeWidth="1.6"
            />
            <text x={492} y={142} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-domain-4)">
              Expand (B)
            </text>
            <text x={492} y={158} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
              {loraRank} × 4,096
            </text>

            {/* Right output vector block (4,096) */}
            <rect
              x={578}
              y={80}
              width={74}
              height={136}
              rx={7}
              fill="var(--color-bg-elevated)"
              stroke="var(--color-border)"
              strokeWidth="1.5"
            />
            <text x={615} y={142} textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">
              Output
            </text>
            <text x={615} y={160} textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
              4,096
            </text>
          </svg>

          {/* Honest proportional comparison cards */}
          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
                Full Layer Update (Rank 4,096)
              </div>
              <div className="mt-1 font-mono text-base font-bold text-[var(--color-text)]">
                {FULL_PARAMS.toLocaleString()} numbers
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                <div className="h-full w-full rounded-full bg-[var(--color-text-subtle)]" />
              </div>
              <div className="mt-1.5 text-[11px] text-[var(--color-text-subtle)]">
                100% of the 4,096 × 4,096 weight grid
              </div>
            </div>

            <div className="rounded-[var(--radius-lg)] border border-[var(--color-accent)]/40 bg-[var(--color-bg)] p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
                LoRA Bottleneck (Rank {loraRank})
              </div>
              <div className="mt-1 font-mono text-base font-bold text-[var(--color-domain-4)]">
                {loraParams.toLocaleString()} numbers
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                <div
                  className="h-full min-w-[3px] rounded-full bg-[var(--color-domain-4)] transition-all duration-300"
                  style={{ width: `${loraPct.toFixed(2)}%` }}
                />
              </div>
              <div className="mt-1.5 text-[11px] text-[var(--color-text-muted)]">
                Only <strong className="font-mono text-[var(--color-domain-4)]">{loraPct.toFixed(2)}%</strong> of full size (
                <strong className="font-mono text-[var(--color-text)]">{savedPct.toFixed(1)}% fewer</strong> trainable numbers!)
              </div>
            </div>
          </div>

          {/* Reactive plain-English takeaway */}
          <div
            aria-live="polite"
            className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
          >
            <span>
              <strong className="text-[var(--color-accent-text)]">Intentional low rank is a superpower!</strong> By squeezing the update through just{' '}
              <strong className="font-mono text-[var(--color-text)]">{loraRank} independent directions</strong> (4,096 -&gt; {loraRank} -&gt; 4,096), LoRA updates only{' '}
              <strong className="font-mono text-[var(--color-domain-4)]">{loraParams.toLocaleString()}</strong> numbers instead of{' '}
              <strong className="font-mono text-[var(--color-text)]">16,777,216</strong>, cutting trainable numbers by{' '}
              <strong className="font-mono text-[var(--color-domain-4)]">{savedPct.toFixed(1)}%</strong> while still adapting a giant language model cleanly to a new task.
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
