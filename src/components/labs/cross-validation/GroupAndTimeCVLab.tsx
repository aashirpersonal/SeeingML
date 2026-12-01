import { useState } from 'react';

interface ScanTile {
  readonly id: string;
  readonly patient: string;
  readonly scanNo: number;
  readonly color: string;
}

const PATIENTS = [
  { name: 'Patient A', color: '#7c6fcd' },
  { name: 'Patient B', color: '#4aaa80' },
  { name: 'Patient C', color: '#d4904a' },
  { name: 'Patient D', color: '#c45c5c' },
  { name: 'Patient E', color: '#5b8fd9' },
  { name: 'Patient F', color: '#b07cc6' },
];

const ALL_SCANS: ScanTile[] = PATIENTS.flatMap((p) =>
  [1, 2, 3, 4].map((scanNo) => ({
    id: `${p.name}-${scanNo}`,
    patient: p.name,
    scanNo,
    color: p.color,
  })),
);

const QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7', 'Q8', 'Q9', 'Q10'];

export function GroupAndTimeCVLab() {
  const [tab, setTab] = useState<'group' | 'time'>('group');
  const [safeMode, setSafeMode] = useState(false);
  const [timeFold, setTimeFold] = useState(2); // 0..4

  // Group K-Fold vs Plain K-Fold on 6 patients x 4 MRI scans = 24 scans
  const valScans = safeMode
    ? ALL_SCANS.filter((s) => s.patient === 'Patient E' || s.patient === 'Patient F')
    : ALL_SCANS.filter((s) => s.scanNo === 4); // leaks every single patient!

  const valSet = new Set(valScans.map((s) => s.id));
  const trainScans = ALL_SCANS.filter((s) => !valSet.has(s.id));

  const leakedPatients = PATIENTS.filter(
    (p) =>
      trainScans.some((s) => s.patient === p.name) &&
      valScans.some((s) => s.patient === p.name),
  ).length;

  const reaction =
    tab === 'group'
      ? safeMode
        ? 'Safe Group K-Fold! Patients E and F are held out completely (0 leaked patients). Every validation scan belongs to a brand-new person the model has never seen, giving an honest 79% score.'
        : `Hidden patient leak! Standard K-Fold put 3 scans of every patient in Train and their 4th scan in Validation (${leakedPatients}/6 patients leaked). The model recognises each person's skull shape and reports a fake 96% score!`
      : safeMode
        ? `Honest Walk-Forward CV (Split ${timeFold + 1}/5): Train strictly uses past quarters Q1 to Q${timeFold + 4}, and Validation tests future quarter Q${timeFold + 5}. Zero time travel.`
        : 'Broken Shuffled K-Fold on time series: validation quarters sit sandwiched between training quarters from both earlier and later months, leaking future seasonal jumps into past forecasts!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: When Plain K-Fold Leaks (Groups &amp; Time Series)
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose special CV scenario"
        >
          <button
            type="button"
            aria-pressed={tab === 'group'}
            onClick={() => setTab('group')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              tab === 'group'
                ? 'bg-[var(--color-accent)] text-white'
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
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Time-Series Walk-Forward
          </button>
        </div>
      </div>

      {/* Main content */}
      <div className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div
            className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
            role="group"
            aria-label="Toggle leaky versus safe CV"
          >
            <button
              type="button"
              aria-pressed={!safeMode}
              onClick={() => setSafeMode(false)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                !safeMode
                  ? 'bg-[#c45c5c] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {tab === 'group' ? 'Broken: Standard K-Fold' : 'Broken: Shuffled K-Fold'}
            </button>
            <button
              type="button"
              aria-pressed={safeMode}
              onClick={() => setSafeMode(true)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                safeMode
                  ? 'bg-[#4aaa80] text-[#1c1714]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {tab === 'group' ? 'Safe: Group K-Fold' : 'Safe: Expanding Walk-Forward'}
            </button>
          </div>

          <span className="font-mono text-xs">
            Reported score:{' '}
            <strong className={!safeMode ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
              {tab === 'group'
                ? safeMode
                  ? '79% (Honest)'
                  : '96% (Patient Leak!)'
                : safeMode
                  ? '82% (Honest Forecast)'
                  : '95% (Future Leak!)'}
            </strong>
          </span>
        </div>

        {tab === 'group' ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-12">
            {/* Train Scans */}
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:col-span-7">
              <p className="mb-2.5 text-xs font-semibold text-[var(--color-text)]">
                Training Fold ({trainScans.length} MRI scans)
              </p>
              <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-6">
                {trainScans.map((s) => (
                  <div
                    key={s.id}
                    className="flex h-8 flex-col items-center justify-center rounded-[4px] font-mono text-[10px] font-bold text-white"
                    style={{ backgroundColor: s.color }}
                  >
                    {s.patient.slice(-1)}#{s.scanNo}
                  </div>
                ))}
              </div>
            </div>

            {/* Val Scans */}
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:col-span-5">
              <div className="mb-2.5 flex items-center justify-between text-xs">
                <span className="font-semibold text-[var(--color-text)]">
                  Validation Fold ({valScans.length} scans)
                </span>
                <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
                  Leaked: <strong className={leakedPatients > 0 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>{leakedPatients}/6</strong>
                </span>
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {valScans.map((s) => (
                  <div
                    key={s.id}
                    className="flex h-8 flex-col items-center justify-center rounded-[4px] font-mono text-[10px] font-bold text-white ring-2 ring-[#d4904a]/70"
                    style={{ backgroundColor: s.color }}
                  >
                    {s.patient.slice(-1)}#{s.scanNo}
                  </div>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="space-y-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
            {[0, 1, 2, 3, 4].map((row) => {
              const isSelected = row === timeFold;
              return (
                <button
                  key={row}
                  type="button"
                  onClick={() => setTimeFold(row)}
                  className={`flex w-full cursor-pointer items-center gap-3 rounded-[var(--radius-md)] border p-2 text-left transition-colors ${
                    isSelected
                      ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                      : 'border-[var(--color-border-subtle)] hover:border-[var(--color-border)]'
                  }`}
                >
                  <span className="w-14 shrink-0 font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
                    Split {row + 1}
                  </span>
                  <div className="grid flex-1 grid-cols-10 gap-1">
                    {QUARTERS.map((q, qi) => {
                      let role: 'train' | 'val' | 'unused' = 'unused';
                      if (safeMode) {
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
                          className={`flex h-6 items-center justify-center rounded-[3px] font-mono text-[9.5px] font-semibold ${
                            role === 'val'
                              ? 'bg-[#d4904a] text-[#1c1714]'
                              : role === 'train'
                                ? 'bg-[var(--color-accent)] text-white'
                                : 'border border-dashed border-[var(--color-border)] text-[var(--color-text-subtle)]'
                          }`}
                        >
                          {q}
                        </div>
                      );
                    })}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Live reaction */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
