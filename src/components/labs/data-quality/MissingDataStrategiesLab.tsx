import { useMemo, useState } from 'react';
import { PATIENT_SURVEY } from '@lib/utils/dataQuality';
import { computeSummary } from '@lib/utils/descriptiveStats';

type Strategy = 'drop' | 'mean' | 'median-flag';

export function MissingDataStrategiesLab() {
  const [strategy, setStrategy] = useState<Strategy>('drop');

  const observed = useMemo(
    () => PATIENT_SURVEY.filter((r) => r.reportedIncomeK !== null).map((r) => r.reportedIncomeK as number),
    [],
  );
  const obsSummary = useMemo(() => computeSummary(observed), [observed]);
  const trueMean = useMemo(
    () =>
      Number(
        (
          PATIENT_SURVEY.reduce((a, r) => a + r.trueIncomeK, 0) / PATIENT_SURVEY.length
        ).toFixed(1),
      ),
    [],
  );

  const rowsKept = strategy === 'drop' ? observed.length : PATIENT_SURVEY.length;
  const elevatedKept =
    strategy === 'drop'
      ? PATIENT_SURVEY.filter((r) => r.reportedIncomeK !== null && r.riskGroup === 'Elevated').length
      : PATIENT_SURVEY.filter((r) => r.riskGroup === 'Elevated').length;

  const reaction =
    strategy === 'drop'
      ? `Dropping incomplete rows threw away 30% of the clinic table AND silently erased ALL 3 Elevated-risk patients! The surviving sample averages £${obsSummary.mean.toFixed(1)}k instead of the true £${trueMean}k.`
      : strategy === 'mean'
        ? `Filling blanks (imputing) with the observed average (£${obsSummary.mean.toFixed(0)}k) keeps all 10 patients, yet hides the fact that those 3 answers were ever blank (shrinking spread artificially and erasing a strong risk clue).`
        : `Best all-around default! Fill blank cells (NaN) with the Median (£${obsSummary.median.toFixed(0)}k, computed on Practice rows only) AND add the "Income Missing? Flag" column (1 = was blank, 0 = given). Now the model keeps all 10 patients AND notices that leaving income blank signals higher risk!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Handling Blank Cells (NaN) Without Deleting Signal
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose missing data strategy"
        >
          {[
            { id: 'drop' as const, label: 'Drop Rows' },
            { id: 'mean' as const, label: 'Fill With Mean' },
            { id: 'median-flag' as const, label: 'Median + Missing Flag' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={strategy === opt.id}
              onClick={() => setStrategy(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                strategy === opt.id
                  ? opt.id === 'median-flag'
                    ? 'bg-[#4aaa80] text-[#1c1714]'
                    : opt.id === 'drop'
                      ? 'bg-[var(--color-domain-6)] text-white'
                      : 'bg-[#d4904a] text-[#1c1714]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-xs text-[var(--color-text-muted)]">
        <span className="font-semibold text-[var(--color-text)]">Watch the 3 Elevated-risk patients:</span>{' '}
        all three left Income blank (<span className="font-mono text-[var(--color-domain-5)]">NaN</span>). Click through the three strategies above to compare what stays and what vanishes.
      </div>

      {/* Interactive Table */}
      <div className="overflow-x-auto p-4">
        <table className="w-full min-w-[520px] border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-[var(--color-border)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              <th className="px-3 py-2">Patient</th>
              <th className="px-3 py-2">Age</th>
              <th className="px-3 py-2">Income (£k)</th>
              {strategy === 'median-flag' && (
                <th className="px-3 py-2 text-[var(--color-domain-4)]">
                  Income Missing? Flag
                </th>
              )}
              <th className="px-3 py-2">Risk Group</th>
            </tr>
          </thead>
          <tbody>
            {PATIENT_SURVEY.map((r) => {
              const isBlank = r.reportedIncomeK === null;
              const isDropped = isBlank && strategy === 'drop';
              const shownIncome = isBlank
                ? strategy === 'mean'
                  ? `£${obsSummary.mean.toFixed(0)}k (filled mean)`
                  : strategy === 'median-flag'
                    ? `£${obsSummary.median.toFixed(0)}k (filled median)`
                    : 'NaN (row dropped)'
                : `£${r.reportedIncomeK}k`;

              return (
                <tr
                  key={r.id}
                  className={`border-b border-[var(--color-border-subtle)] transition-opacity ${
                    isDropped
                      ? 'bg-[color-mix(in_srgb,var(--color-domain-6)_10%,transparent)] line-through opacity-50'
                      : isBlank && strategy === 'median-flag'
                        ? 'bg-[color-mix(in_srgb,var(--color-domain-4)_8%,transparent)]'
                        : ''
                  }`}
                >
                  <td className="px-3 py-1.5 font-mono text-[var(--color-text-muted)]">{r.name}</td>
                  <td className="px-3 py-1.5 font-mono text-[var(--color-text)]">{r.age}</td>
                  <td
                    className={`px-3 py-1.5 font-mono ${
                      isBlank
                        ? strategy === 'drop'
                          ? 'font-semibold text-[var(--color-domain-6)]'
                          : 'font-semibold text-[var(--color-domain-5)]'
                        : 'text-[var(--color-text)]'
                    }`}
                  >
                    {shownIncome}
                  </td>
                  {strategy === 'median-flag' && (
                    <td className="px-3 py-1.5 font-mono">
                      <span
                        className={`inline-block rounded-[var(--radius-sm)] px-1.5 py-0.5 text-[11px] font-bold ${
                          isBlank
                            ? 'bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
                            : 'text-[var(--color-text-subtle)]'
                        }`}
                      >
                        {isBlank ? '1 (was blank)' : '0 (given)'}
                      </span>
                    </td>
                  )}
                  <td
                    className={`px-3 py-1.5 font-semibold ${
                      r.riskGroup === 'Elevated'
                        ? 'text-[var(--color-domain-6)]'
                        : 'text-[var(--color-text-muted)]'
                    }`}
                  >
                    {r.riskGroup}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Metrics + Explanation */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 flex flex-wrap items-center gap-5 font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">
            Rows kept: <strong className="text-[var(--color-text)]">{rowsKept}/10</strong>
          </span>
          <span className="text-[var(--color-text-muted)]">
            Elevated-risk patients kept:{' '}
            <strong className={elevatedKept === 0 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
              {elevatedKept}/3
            </strong>
          </span>
          <span className="text-[var(--color-text-muted)]">
            Blank-cell clue preserved:{' '}
            <strong className={strategy === 'median-flag' ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-text-subtle)]'}>
              {strategy === 'median-flag' ? 'Yes (flag column)' : 'No'}
            </strong>
          </span>
        </div>

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
