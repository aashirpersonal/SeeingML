import { useState } from 'react';

type BugId = 'fake-code' | 'mixed-units' | 'duplicates';

const BUG_TABS: readonly { id: BugId; label: string }[] = [
  { id: 'fake-code', label: '1. Fake Missing Code (-999)' },
  { id: 'mixed-units', label: '2. Mixed Units (lbs vs. kg)' },
  { id: 'duplicates', label: '3. Duplicate Rows' },
];

const BP_ROWS = [
  { row: '#1', patient: 'P-101', age: 34, rawBp: 96, fixedBp: 96, isBad: false },
  { row: '#2', patient: 'P-102', age: 52, rawBp: -999, fixedBp: 100, isBad: true },
  { row: '#3', patient: 'P-103', age: 41, rawBp: 100, fixedBp: 100, isBad: false },
  { row: '#4', patient: 'P-104', age: 63, rawBp: 103, fixedBp: 103, isBad: false },
  { row: '#5', patient: 'P-105', age: 29, rawBp: 100, fixedBp: 100, isBad: false },
] as const;

const WEIGHT_ROWS = [
  { row: '#1', patient: 'P-201', branch: 'London', rawVal: 72, fixedKg: 72.0, isLbs: false },
  { row: '#2', patient: 'P-202', branch: 'London', rawVal: 75, fixedKg: 75.0, isLbs: false },
  { row: '#3', patient: 'P-203', branch: 'New York', rawVal: 165, fixedKg: 74.8, isLbs: true },
  { row: '#4', patient: 'P-204', branch: 'London', rawVal: 78, fixedKg: 78.0, isLbs: false },
  { row: '#5', patient: 'P-205', branch: 'New York', rawVal: 172, fixedKg: 78.0, isLbs: true },
] as const;

const DUP_ROWS = [
  { row: '#101', applicant: 'User A-44', income: '$62k', split: 'Practice (Train)', isDupSource: false, isDupLeak: false },
  { row: '#102', applicant: 'User B-19', income: '$48k', split: 'Practice (Train)', isDupSource: true, isDupLeak: false },
  { row: '#103', applicant: 'User C-82', income: '$91k', split: 'Practice (Train)', isDupSource: false, isDupLeak: false },
  { row: '#104', applicant: 'User B-19', income: '$48k', split: 'Final Test', isDupSource: false, isDupLeak: true },
  { row: '#105', applicant: 'User D-07', income: '$54k', split: 'Final Test', isDupSource: false, isDupLeak: false },
] as const;

export function SilentBugsLab() {
  const [bug, setBug] = useState<BugId>('fake-code');
  const [fixed, setFixed] = useState(false);

  const bpRawAvg = Math.round(BP_ROWS.reduce((a, r) => a + r.rawBp, 0) / BP_ROWS.length);
  const bpFixedAvg = Math.round(BP_ROWS.reduce((a, r) => a + r.fixedBp, 0) / BP_ROWS.length);

  const weightRawAvg = Number(
    (WEIGHT_ROWS.reduce((a, r) => a + r.rawVal, 0) / WEIGHT_ROWS.length).toFixed(1),
  );
  const weightFixedAvg = Number(
    (WEIGHT_ROWS.reduce((a, r) => a + r.fixedKg, 0) / WEIGHT_ROWS.length).toFixed(1),
  );

  const reaction =
    bug === 'fake-code'
      ? fixed
        ? `Cleaned! Converting the fake -999 code into a real blank (NaN) first, then filling with the Practice median (100 mmHg), restores the average blood pressure from an impossible -120 mmHg to a truthful ${bpFixedAvg} mmHg. Always check every column's minimum and maximum before training!`
        : `Silent bug active! Machine learning tools only treat real blank cells (NaN) as missing. Because Row #2 stores -999 as an ordinary number, Python throws zero errors while dragging average blood pressure down to ${bpRawAvg} mmHg and wrecking model predictions. Click "Apply Cleanup Fix" above!`
      : bug === 'mixed-units'
        ? fixed
          ? `Cleaned! Dividing the New York pounds (lbs) by 2.205 brings all 5 patients onto one shared kilogram (kg) scale. The fake "giant" cluster vanishes immediately and average weight drops from a bogus ${weightRawAvg} down to an honest ${weightFixedAvg} kg.`
          : `Silent bug active! London logged kilograms (72 to 78 kg) while New York logged pounds (165 to 172 lbs) inside the exact same column. Ordinary adults now split into two fake clusters (one 2.2x heavier!) and drag the column average up to ${weightRawAvg}. Click "Apply Cleanup Fix" above!`
        : fixed
          ? `Cleaned! Removing duplicate customer IDs BEFORE splitting into Practice and Test ensures User B-19 appears only once. The Test score drops from a fake 95% mirage to an honest 82% that actually matches real-world performance.`
          : `Silent bug active! User B-19 was exported twice: once in Row #102 (Practice) and again in Row #104 (Final Test). The model memorizes that exact duplicate and brags about a fake 95% Test score (+13% mirage), then crashes to 82% on real new applicants. Click "Apply Cleanup Fix" above!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Live 5-Row Spreadsheet Bug Fixer
          </span>
        </div>

        <span className="font-mono text-[11px] text-[var(--color-text-muted)]">
          Table state:{' '}
          <strong className={fixed ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
            {fixed ? 'Cleaned & Safe' : 'Broken Raw Table'}
          </strong>
        </span>
      </div>

      <div className="p-4 sm:p-5">
        {/* Bug Selector Tabs */}
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose silent spreadsheet bug">
          {BUG_TABS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={bug === opt.id}
              onClick={() => {
                setBug(opt.id);
                setFixed(false);
              }}
              className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                bug === opt.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        {/* Broken <-> Fix Toggle */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
          <span className="text-xs font-medium text-[var(--color-text-muted)]">
            Inspect raw table, then apply cleanup:
          </span>
          <div
            className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-xs"
            role="group"
            aria-label="Toggle broken raw table versus cleaned table"
          >
            <button
              type="button"
              aria-pressed={!fixed}
              onClick={() => setFixed(false)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                !fixed
                  ? 'bg-[var(--color-domain-6)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Broken Raw Table
            </button>
            <button
              type="button"
              aria-pressed={fixed}
              onClick={() => setFixed(true)}
              className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                fixed
                  ? 'bg-[#4aaa80] text-[#1c1714]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Apply Cleanup Fix
            </button>
          </div>
        </div>

        {/* 5-Row Live Mini Spreadsheet */}
        <div className="overflow-x-auto rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
          {bug === 'fake-code' && (
            <table className="w-full min-w-[490px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                  <th className="px-3 py-2">Row</th>
                  <th className="px-3 py-2">Patient</th>
                  <th className="px-3 py-2">Age</th>
                  <th className="px-3 py-2">Blood Pressure (mmHg)</th>
                  <th className="px-3 py-2">How the Model Reads It</th>
                </tr>
              </thead>
              <tbody>
                {BP_ROWS.map((r) => (
                  <tr
                    key={r.row}
                    className={`border-b border-[var(--color-border-subtle)] ${
                      r.isBad
                        ? fixed
                          ? 'bg-[color-mix(in_srgb,var(--color-domain-4)_10%,transparent)]'
                          : 'bg-[color-mix(in_srgb,var(--color-domain-6)_12%,transparent)]'
                        : ''
                    }`}
                  >
                    <td className="px-3 py-2 font-mono text-[var(--color-text-subtle)]">{r.row}</td>
                    <td className="px-3 py-2 font-mono text-[var(--color-text)]">{r.patient}</td>
                    <td className="px-3 py-2 font-mono text-[var(--color-text-muted)]">{r.age}</td>
                    <td className="px-3 py-2 font-mono">
                      {r.isBad ? (
                        fixed ? (
                          <span className="inline-block rounded-[var(--radius-sm)] bg-[var(--color-tip-subtle)] px-1.5 py-0.5 font-bold text-[var(--color-domain-4)]">
                            NaN → {r.fixedBp} (median)
                          </span>
                        ) : (
                          <span className="inline-block rounded-[var(--radius-sm)] bg-[color-mix(in_srgb,var(--color-domain-6)_18%,transparent)] px-1.5 py-0.5 font-bold text-[var(--color-domain-6)]">
                            -999
                          </span>
                        )
                      ) : (
                        <span className="text-[var(--color-text)]">{r.rawBp}</span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-[11px]">
                      {r.isBad ? (
                        fixed ? (
                          <span className="font-semibold text-[var(--color-domain-4)]">
                            Converted to NaN + filled cleanly
                          </span>
                        ) : (
                          <span className="font-semibold text-[var(--color-domain-6)]">
                            Treated as a real negative pressure!
                          </span>
                        )
                      ) : (
                        <span className="text-[var(--color-text-subtle)]">Normal reading</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {bug === 'mixed-units' && (
            <table className="w-full min-w-[490px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                  <th className="px-3 py-2">Row</th>
                  <th className="px-3 py-2">Patient</th>
                  <th className="px-3 py-2">Clinic Branch</th>
                  <th className="px-3 py-2">Weight Column</th>
                  <th className="px-3 py-2">Unit Status</th>
                </tr>
              </thead>
              <tbody>
                {WEIGHT_ROWS.map((r) => (
                  <tr
                    key={r.row}
                    className={`border-b border-[var(--color-border-subtle)] ${
                      r.isLbs
                        ? fixed
                          ? 'bg-[color-mix(in_srgb,var(--color-domain-4)_10%,transparent)]'
                          : 'bg-[color-mix(in_srgb,var(--color-domain-6)_12%,transparent)]'
                        : ''
                    }`}
                  >
                    <td className="px-3 py-2 font-mono text-[var(--color-text-subtle)]">{r.row}</td>
                    <td className="px-3 py-2 font-mono text-[var(--color-text)]">{r.patient}</td>
                    <td className="px-3 py-2 text-[var(--color-text-muted)]">{r.branch}</td>
                    <td className="px-3 py-2 font-mono">
                      {r.isLbs ? (
                        fixed ? (
                          <span className="inline-block rounded-[var(--radius-sm)] bg-[var(--color-tip-subtle)] px-1.5 py-0.5 font-bold text-[var(--color-domain-4)]">
                            {r.fixedKg.toFixed(1)} kg
                          </span>
                        ) : (
                          <span className="inline-block rounded-[var(--radius-sm)] bg-[color-mix(in_srgb,var(--color-domain-6)_18%,transparent)] px-1.5 py-0.5 font-bold text-[var(--color-domain-6)]">
                            {r.rawVal} (lbs!)
                          </span>
                        )
                      ) : (
                        <span className="text-[var(--color-text)]">{r.rawVal} kg</span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-[11px]">
                      {r.isLbs ? (
                        fixed ? (
                          <span className="font-semibold text-[var(--color-domain-4)]">
                            Converted ({r.rawVal} lbs ÷ 2.205)
                          </span>
                        ) : (
                          <span className="font-semibold text-[var(--color-domain-6)]">
                            Looks 2.2x heavier than kg rows!
                          </span>
                        )
                      ) : (
                        <span className="text-[var(--color-text-subtle)]">Metric (kg)</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {bug === 'duplicates' && (
            <table className="w-full min-w-[500px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)] font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                  <th className="px-3 py-2">Row</th>
                  <th className="px-3 py-2">Applicant ID</th>
                  <th className="px-3 py-2">Income</th>
                  <th className="px-3 py-2">Split Assignment</th>
                  <th className="px-3 py-2">Audit Status</th>
                </tr>
              </thead>
              <tbody>
                {DUP_ROWS.map((r) => {
                  const isRemoved = fixed && r.isDupLeak;
                  return (
                    <tr
                      key={r.row}
                      className={`border-b border-[var(--color-border-subtle)] transition-opacity ${
                        isRemoved
                          ? 'bg-[var(--color-bg-subtle)] line-through opacity-45'
                          : r.isDupLeak
                            ? 'bg-[color-mix(in_srgb,var(--color-domain-6)_13%,transparent)]'
                            : r.isDupSource && !fixed
                              ? 'bg-[color-mix(in_srgb,var(--color-domain-5)_12%,transparent)]'
                              : r.isDupSource && fixed
                                ? 'bg-[color-mix(in_srgb,var(--color-domain-4)_10%,transparent)]'
                                : ''
                      }`}
                    >
                      <td className="px-3 py-2 font-mono text-[var(--color-text-subtle)]">{r.row}</td>
                      <td
                        className={`px-3 py-2 font-mono ${
                          r.isDupLeak || r.isDupSource ? 'font-bold text-[var(--color-text)]' : 'text-[var(--color-text)]'
                        }`}
                      >
                        {r.applicant}
                      </td>
                      <td className="px-3 py-2 font-mono text-[var(--color-text-muted)]">{r.income}</td>
                      <td className="px-3 py-2">
                        <span
                          className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                            r.split.startsWith('Practice')
                              ? 'bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                              : 'bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
                          }`}
                        >
                          {r.split}
                        </span>
                      </td>
                      <td className="px-3 py-2 text-[11px]">
                        {r.isDupLeak ? (
                          fixed ? (
                            <span className="font-semibold text-[var(--color-domain-4)]">
                              Removed before split
                            </span>
                          ) : (
                            <span className="font-semibold text-[var(--color-domain-6)]">
                              DUPLICATE OF ROW #102!
                            </span>
                          )
                        ) : r.isDupSource ? (
                          fixed ? (
                            <span className="font-semibold text-[var(--color-domain-4)]">
                              Kept (1 unique copy)
                            </span>
                          ) : (
                            <span className="font-semibold text-[var(--color-domain-5)]">
                              Copied into Test too!
                            </span>
                          )
                        ) : (
                          <span className="text-[var(--color-text-subtle)]">Unique applicant</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        {/* Live Impact Bar Panel */}
        <div className="mt-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4">
          {bug === 'fake-code' && (
            <div>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[var(--color-text)]">
                  Live Impact: Computed Average Blood Pressure
                </span>
                <span
                  className={`font-mono text-sm font-bold ${
                    fixed ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
                  }`}
                >
                  {fixed ? `${bpFixedAvg} mmHg (Healthy & Accurate)` : `${bpRawAvg} mmHg (Impossible Negative!)`}
                </span>
              </div>

              {/* Diverging bar from -150 to +150 with 0 center */}
              <div className="relative h-7 w-full overflow-hidden rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)]">
                {/* Healthy zone (90 to 125 => 80% to 92%) */}
                <div
                  className="absolute bottom-0 top-0 bg-[color-mix(in_srgb,var(--color-domain-4)_16%,transparent)]"
                  style={{ left: '80%', width: '12%' }}
                  aria-hidden="true"
                />
                {/* Zero center marker */}
                <div
                  className="absolute bottom-0 top-0 w-[2px] bg-[var(--color-border)]"
                  style={{ left: '50%' }}
                  aria-hidden="true"
                />
                {fixed ? (
                  <div
                    className="absolute bottom-1 top-1 rounded-[var(--radius-sm)] bg-[var(--color-domain-4)] transition-all duration-300"
                    style={{ left: '50%', width: `${(bpFixedAvg / 150) * 50}%` }}
                  />
                ) : (
                  <div
                    className="absolute bottom-1 top-1 rounded-[var(--radius-sm)] bg-[var(--color-domain-6)] transition-all duration-300"
                    style={{
                      left: `${50 - (Math.abs(bpRawAvg) / 150) * 50}%`,
                      width: `${(Math.abs(bpRawAvg) / 150) * 50}%`,
                    }}
                  />
                )}
              </div>
              <div className="mt-1.5 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
                <span>-150 mmHg</span>
                <span>0</span>
                <span>+100 mmHg (Normal)</span>
                <span>+150 mmHg</span>
              </div>
            </div>
          )}

          {bug === 'mixed-units' && (
            <div>
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[var(--color-text)]">
                  Live Impact: Patient Weight Distribution & Average
                </span>
                <span
                  className={`font-mono text-sm font-bold ${
                    fixed ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
                  }`}
                >
                  {fixed
                    ? `Average: ${weightFixedAvg} kg (1 Honest Group)`
                    : `Average: ${weightRawAvg} (2 Fake Clusters!)`}
                </span>
              </div>

              <svg
                viewBox="0 0 600 84"
                className="h-auto w-full select-none"
                aria-label="Dot chart showing 5 patient weights split into two fake clusters when pounds and kilograms are mixed, collapsing into one true group when converted to kilograms"
              >
                <line x1="26" x2="574" y1="42" y2="42" stroke="var(--color-border)" strokeWidth="2" />
                {[60, 80, 100, 120, 140, 160, 180].map((v) => {
                  const x = Number((26 + ((v - 60) / 120) * 548).toFixed(1));
                  return (
                    <g key={v}>
                      <line x1={x} x2={x} y1="38" y2="46" stroke="var(--color-border)" />
                      <text
                        x={x}
                        y="64"
                        textAnchor="middle"
                        fontSize="10"
                        fontFamily="var(--font-mono)"
                        fill="var(--color-text-subtle)"
                      >
                        {v}
                      </text>
                    </g>
                  );
                })}

                {/* Average vertical indicator */}
                {(() => {
                  const avg = fixed ? weightFixedAvg : weightRawAvg;
                  const ax = Number((26 + ((avg - 60) / 120) * 548).toFixed(1));
                  const col = fixed ? 'var(--color-domain-4)' : 'var(--color-domain-6)';
                  return (
                    <g>
                      <line x1={ax} x2={ax} y1="14" y2="52" stroke={col} strokeWidth="2.2" strokeDasharray="4 3" />
                      <text x={ax + 6} y="20" fontSize="10" fontFamily="var(--font-mono)" fontWeight="700" fill={col}>
                        Avg {avg}
                      </text>
                    </g>
                  );
                })()}

                {/* 5 patient dots */}
                {WEIGHT_ROWS.map((r) => {
                  const v = fixed ? r.fixedKg : r.rawVal;
                  const cx = Number((26 + ((v - 60) / 120) * 548).toFixed(1));
                  return (
                    <circle
                      key={r.row}
                      cx={cx}
                      cy="42"
                      r={r.isLbs && !fixed ? 6.5 : 5.5}
                      fill={
                        r.isLbs
                          ? fixed
                            ? 'var(--color-domain-4)'
                            : 'var(--color-domain-6)'
                          : 'var(--color-accent)'
                      }
                      stroke="var(--color-bg)"
                      strokeWidth="1.8"
                    />
                  );
                })}

                {/* Fake cluster callout when broken */}
                {!fixed && (
                  <text
                    x={574}
                    y="24"
                    textAnchor="end"
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--color-domain-6)"
                  >
                    Fake giant cluster (lbs!)
                  </text>
                )}
                {fixed && (
                  <text
                    x={300}
                    y="80"
                    textAnchor="middle"
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--color-domain-4)"
                  >
                    All 5 patients aligned cleanly in kg (72 to 78 kg)
                  </text>
                )}
              </svg>
            </div>
          )}

          {bug === 'duplicates' && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-[var(--color-text)]">
                  Live Impact: Reported Test Score vs. Real-World Live Score
                </span>
                <span
                  className={`font-mono text-xs font-bold ${
                    fixed ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
                  }`}
                >
                  {fixed ? '0% Gap (Honest Test Vault!)' : '+13% Fake Mirage Gap!'}
                </span>
              </div>

              {/* Bar 1: Reported Test Score */}
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-[var(--color-text-muted)]">Reported Test Score</span>
                  <span
                    className={`font-mono font-bold ${
                      fixed ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
                    }`}
                  >
                    {fixed ? '82% (Honest)' : '95% (Leakage Mirage!)'}
                  </span>
                </div>
                <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      fixed ? 'bg-[var(--color-domain-4)]' : 'bg-[var(--color-domain-6)]'
                    }`}
                    style={{ width: fixed ? '82%' : '95%' }}
                  />
                </div>
              </div>

              {/* Bar 2: Real-World Score */}
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-[var(--color-text-muted)]">Real-World Live Score (Brand-New Applicants)</span>
                  <span className="font-mono font-bold text-[var(--color-text)]">82%</span>
                </div>
                <div className="h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
                  <div
                    className="h-full rounded-full bg-[var(--color-accent)]"
                    style={{ width: '82%' }}
                  />
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Reactive Takeaway */}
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
