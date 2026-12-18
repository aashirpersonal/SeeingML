import { useState } from 'react';

interface ScanTile {
  readonly id: string;
  readonly patient: string;
  readonly code: string;
  readonly scanNo: number;
  readonly color: string;
}

const PATIENTS = [
  { name: 'Patient A', code: 'A', color: 'var(--color-domain-1)' },
  { name: 'Patient B', code: 'B', color: 'var(--color-domain-4)' },
  { name: 'Patient C', code: 'C', color: 'var(--color-domain-5)' },
  { name: 'Patient D', code: 'D', color: 'var(--color-domain-6)' },
  { name: 'Patient E', code: 'E', color: 'var(--color-domain-3)' },
  { name: 'Patient F', code: 'F', color: 'var(--color-domain-2)' },
];

const ALL_SCANS: ScanTile[] = PATIENTS.flatMap((p) =>
  [1, 2, 3, 4].map((scanNo) => ({
    id: `${p.name}-${scanNo}`,
    patient: p.name,
    code: p.code,
    scanNo,
    color: p.color,
  })),
);

const QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9', 'Q10'];

export function GroupAndTimeCVLab() {
  const [tab, setTab] = useState<'group' | 'time'>('group');
  const [groupSafe, setGroupSafe] = useState(false);
  const [timeSafe, setTimeSafe] = useState(false);
  const [timeFold, setTimeFold] = useState(2); // 0..4

  const safeMode = tab === 'group' ? groupSafe : timeSafe;

  function setSafeForCurrentTab(nextSafe: boolean) {
    if (tab === 'group') {
      setGroupSafe(nextSafe);
    } else {
      setTimeSafe(nextSafe);
    }
  }

  // Group K-Fold vs Plain K-Fold on 6 patients x 4 MRI scans = 24 scans
  const valScans = groupSafe
    ? ALL_SCANS.filter((s) => s.patient === 'Patient E' || s.patient === 'Patient F')
    : ALL_SCANS.filter((s) => s.scanNo === 4);

  const valSet = new Set(valScans.map((s) => s.id));
  const trainScans = ALL_SCANS.filter((s) => !valSet.has(s.id));

  const leakedPatients = PATIENTS.filter(
    (p) =>
      trainScans.some((s) => s.patient === p.name) &&
      valScans.some((s) => s.patient === p.name),
  ).length;

  function buildTimeReaction(): string {
    if (timeSafe) {
      const trainEnd = QUARTERS[timeFold + 3];
      const valQ = QUARTERS[timeFold + 4];
      const lockedText =
        timeFold === 4
          ? 'Q10 stays locked away'
          : `${QUARTERS[timeFold + 5]} to Q10 stay locked away`;
      return `Safe Forward-in-Time Split ${timeFold + 1}/5: Training uses strictly past quarters Q1 to ${trainEnd}, Validation tests the next unseen quarter ${valQ}, and ${lockedText}. Zero time travel, giving an honest 82% forecast score.`;
    }
    const valA = timeFold * 2;
    const valB = timeFold * 2 + 1;
    if (timeFold === 0) {
      return 'Broken Split 1/5: Validation tests Q1 and Q2, while Training sees future quarters Q3 to Q10! The model peeks 8 quarters into the future to guess the past, inflating the score to a fake 95%.';
    }
    if (timeFold === 4) {
      return 'Broken Split 5/5: Validation happens to land on Q9 and Q10 at the end, so this one row avoids future leak, yet Splits 1 to 4 already leaked future quarters into the average! Click Split 1 to 4 or switch to Safe: Forward-in-Time.';
    }
    return `Broken Split ${timeFold + 1}/5: Validation tests ${QUARTERS[valA]} and ${QUARTERS[valB]}, sitting right before future training quarters ${QUARTERS[valB + 1]} to Q10! Future seasonal jumps leak backward into earlier forecasts.`;
  }

  const reaction =
    tab === 'group'
      ? groupSafe
        ? 'Safe Patient-Grouped Folds! Patients E and F are held out completely (0 of 6 patients leaked). Every validation scan belongs to a brand-new person the model has never seen, giving an honest 79% score.'
        : `Hidden patient leak! Standard K-Fold put 3 scans of every patient in Train and their 4th scan in Validation (${leakedPatients} of 6 patients leaked). The model recognizes each person's skull shape and reports a fake 96% score!`
      : buildTimeReaction();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: When Plain K-Fold Leaks (Groups &amp; Time Series)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose special cross-validation scenario"
        >
          <button
            type="button"
            aria-pressed={tab === 'group'}
            onClick={() => setTab('group')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'group'
                ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Grouped Patients
          </button>
          <button
            type="button"
            aria-pressed={tab === 'time'}
            onClick={() => setTab('time')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'time'
                ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Time-Series Splits
          </button>
        </div>
      </div>

      {/* Main content */}
      <div className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div
            className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
            role="group"
            aria-label="Toggle broken leaky split versus safe split"
          >
            <button
              type="button"
              aria-pressed={!safeMode}
              onClick={() => setSafeForCurrentTab(false)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                !safeMode
                  ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {tab === 'group' ? 'Broken: Plain K-Fold' : 'Broken: Shuffled K-Fold'}
            </button>
            <button
              type="button"
              aria-pressed={safeMode}
              onClick={() => setSafeForCurrentTab(true)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
                safeMode
                  ? 'border-[var(--color-domain-4)] text-[var(--color-text)]'
                  : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
              style={
                safeMode
                  ? {
                      backgroundColor:
                        'color-mix(in srgb, var(--color-domain-4) 26%, var(--color-bg))',
                    }
                  : undefined
              }
            >
              {tab === 'group' ? 'Safe: Patient-Grouped Folds' : 'Safe: Forward-in-Time'}
            </button>
          </div>

          <span className="font-mono text-xs text-[var(--color-text-muted)]">
            Reported score:{' '}
            <strong
              className={
                !safeMode ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }
            >
              {tab === 'group'
                ? groupSafe
                  ? '79% (Honest)'
                  : '96% (Patient Leak!)'
                : timeSafe
                  ? '82% (Honest Forecast)'
                  : '95% (Future Leak!)'}
            </strong>
          </span>
        </div>

        {tab === 'group' ? (
          <div className="space-y-3">
            {/* Explicit inline tile key */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2 text-xs text-[var(--color-text-muted)]">
              <span>
                <strong className="font-mono text-[var(--color-text)]">
                  A#1 = Patient A, Scan 1
                </strong>{' '}
                (each color is one person with 4 MRI scans)
              </span>
              <div className="flex flex-wrap items-center gap-2">
                {PATIENTS.map((p) => (
                  <span key={p.code} className="inline-flex items-center gap-1 font-mono text-[11px]">
                    <span
                      className="h-2.5 w-2.5 rounded-[2px]"
                      style={{ backgroundColor: p.color }}
                      aria-hidden="true"
                    />
                    <span>{p.code}</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-12">
              {/* Train Scans */}
              <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:col-span-7">
                <div className="mb-2.5 text-xs font-semibold text-[var(--color-text)]">
                  Training Fold ({trainScans.length} MRI scans)
                </div>
                <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-6">
                  {trainScans.map((s) => (
                    <div
                      key={s.id}
                      className="flex h-8 items-center justify-center rounded-[4px] border-2 font-mono text-[10.5px] font-bold text-[var(--color-text)]"
                      style={{
                        borderColor: s.color,
                        backgroundColor: `color-mix(in srgb, ${s.color} 22%, var(--color-bg))`,
                      }}
                    >
                      {s.code}#{s.scanNo}
                    </div>
                  ))}
                </div>
              </div>

              {/* Val Scans */}
              <div
                className={`rounded-[var(--radius-lg)] border bg-[var(--color-bg)] p-4 sm:col-span-5 ${
                  leakedPatients > 0
                    ? 'border-[var(--color-domain-6)]'
                    : 'border-[var(--color-domain-4)]'
                }`}
              >
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-[var(--color-text)]">
                    Validation Fold ({valScans.length} scans)
                  </span>
                  <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                    Leaked:{' '}
                    <strong
                      className={
                        leakedPatients > 0
                          ? 'text-[var(--color-domain-6)]'
                          : 'text-[var(--color-domain-4)]'
                      }
                    >
                      {leakedPatients}/6
                    </strong>
                  </span>
                </div>
                <div className="grid grid-cols-4 gap-1.5">
                  {valScans.map((s) => (
                    <div
                      key={s.id}
                      className="flex h-8 items-center justify-center rounded-[4px] border-2 font-mono text-[10.5px] font-bold text-[var(--color-text)]"
                      style={{
                        borderColor: s.color,
                        backgroundColor: `color-mix(in srgb, ${s.color} 22%, var(--color-bg))`,
                      }}
                    >
                      {s.code}#{s.scanNo}
                    </div>
                  ))}
                </div>
                <div className="mt-2.5 text-[11px] text-[var(--color-text-subtle)]">
                  {leakedPatients > 0
                    ? 'Every color here also sits in Training on the left!'
                    : 'Patients E and F appear ONLY in Validation, never in Training.'}
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            {/* Legend + clickable hint */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2 text-xs text-[var(--color-text-muted)]">
              <span>Click any Split row below to inspect its quarters:</span>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-[2px] bg-[var(--color-accent)]"
                    aria-hidden="true"
                  />
                  <span>Purple: Train</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-[2px] border border-[var(--color-domain-5)]"
                    style={{
                      backgroundColor:
                        'color-mix(in srgb, var(--color-domain-5) 32%, var(--color-bg))',
                    }}
                    aria-hidden="true"
                  />
                  <span>Amber: Validation exam</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-[2px] border border-dashed border-[var(--color-border)]"
                    aria-hidden="true"
                  />
                  <span>Dashed: Future (locked)</span>
                </span>
              </div>
            </div>

            <div
              className="space-y-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:p-4"
              role="group"
              aria-label="Inspect 5 time-series splits across quarters Q1 to Q10"
            >
              {[0, 1, 2, 3, 4].map((row) => {
                const isSelected = row === timeFold;
                return (
                  <button
                    key={row}
                    type="button"
                    aria-pressed={isSelected}
                    onClick={() => setTimeFold(row)}
                    className={`flex min-h-[38px] w-full cursor-pointer items-center gap-2 rounded-[var(--radius-md)] border p-1.5 text-left transition-colors sm:gap-3 sm:p-2 ${
                      isSelected
                        ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                        : 'border-[var(--color-border-subtle)] hover:border-[var(--color-border)]'
                    }`}
                  >
                    <span className="w-12 shrink-0 font-mono text-[10.5px] font-semibold text-[var(--color-text-muted)] sm:w-14 sm:text-[11px]">
                      Split {row + 1}
                    </span>
                    <div className="grid flex-1 grid-cols-10 gap-0.5 sm:gap-1">
                      {QUARTERS.map((q, qi) => {
                        let role: 'train' | 'val' | 'unused' = 'unused';
                        if (timeSafe) {
                          if (qi < row + 4) role = 'train';
                          else if (qi === row + 4) role = 'val';
                        } else {
                          const valA = (row * 2) % 10;
                          const valB = (row * 2 + 1) % 10;
                          role = qi === valA || qi === valB ? 'val' : 'train';
                        }
                        return (
                          <div
                            key={q}
                            className={`flex h-6 items-center justify-center rounded-[3px] font-mono text-[8.5px] font-semibold sm:text-[10px] ${
                              role === 'val'
                                ? 'border border-[var(--color-domain-5)] text-[var(--color-text)]'
                                : role === 'train'
                                  ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                                  : 'border border-dashed border-[var(--color-border)] text-[var(--color-text-subtle)]'
                            }`}
                            style={
                              role === 'val'
                                ? {
                                    backgroundColor:
                                      'color-mix(in srgb, var(--color-domain-5) 30%, var(--color-bg))',
                                  }
                                : undefined
                            }
                          >
                            {q}
                          </div>
                        );
                      })}
                    </div>
                  </button>
                );
              })}

              {/* Quick step controls */}
              <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs">
                <span className="text-[var(--color-text-subtle)]">
                  Inspecting <strong className="font-mono text-[var(--color-text)]">Split {timeFold + 1} of 5</strong>
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={timeFold === 0}
                    onClick={() => setTimeFold((r) => Math.max(0, r - 1))}
                    className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:text-[var(--color-text-subtle)]"
                  >
                    Previous Split
                  </button>
                  <button
                    type="button"
                    disabled={timeFold === 4}
                    onClick={() => setTimeFold((r) => Math.min(4, r + 1))}
                    className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:text-[var(--color-text-subtle)]"
                  >
                    Next Split
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Live reaction */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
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
