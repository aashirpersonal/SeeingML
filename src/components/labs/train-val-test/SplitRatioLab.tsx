import { useId, useMemo, useState } from 'react';
import { evaluateSplitStability, shuffleDeterministic } from '@lib/utils/dataSplits';

type DatasetSize = 150 | 1000 | 10000;
type SplitRole = 'train' | 'val' | 'test';

const SIZE_OPTIONS: readonly { val: DatasetSize; label: string }[] = [
  { val: 150, label: 'Small (150 rows)' },
  { val: 1000, label: 'Medium (1,000)' },
  { val: 10000, label: 'Large (10,000)' },
];

const PRESETS: readonly { label: string; t: number; v: number }[] = [
  { label: 'Classic 70 / 15 / 15', t: 70, v: 15 },
  { label: '80 / 10 / 10', t: 80, v: 10 },
  { label: 'Tiny Test 90 / 5 / 5', t: 90, v: 5 },
  { label: 'Starved Train 30 / 35 / 35', t: 30, v: 35 },
];

export function SplitRatioLab() {
  const [trainPct, setTrainPct] = useState(70);
  const [valPct, setValPct] = useState(15);
  const [datasetSize, setDatasetSize] = useState<DatasetSize>(150);
  const [seed, setSeed] = useState(1);

  const trainId = useId();
  const valId = useId();

  const testPct = Math.max(5, 100 - trainPct - valPct);

  function handleTrainChange(nextTrain: number) {
    const clamped = Math.max(20, Math.min(90, nextTrain));
    const maxVal = Math.max(0, 95 - clamped);
    setTrainPct(clamped);
    if (valPct > maxVal) setValPct(maxVal);
  }

  function handleValChange(nextVal: number) {
    const maxVal = Math.max(0, 95 - trainPct);
    setValPct(Math.max(0, Math.min(maxVal, nextVal)));
  }

  function applyPreset(t: number, v: number) {
    setTrainPct(t);
    setValPct(v);
  }

  const stats = useMemo(
    () => evaluateSplitStability(datasetSize, trainPct, valPct, testPct, seed),
    [datasetSize, trainPct, valPct, testPct, seed],
  );

  const tileRoles = useMemo(() => {
    const base: SplitRole[] = [
      ...Array<SplitRole>(trainPct).fill('train'),
      ...Array<SplitRole>(valPct).fill('val'),
      ...Array<SplitRole>(testPct).fill('test'),
    ];
    return shuffleDeterministic(base, seed * 37 + trainPct * 11 + valPct * 5);
  }, [trainPct, valPct, testPct, seed]);

  const marginPct = Math.round(stats.marginOfError * 100);
  const truePct = Math.round(stats.trueAcc * 100);
  const reportedPct = Math.round(stats.reportedTestAcc * 100);
  const drawDiff = reportedPct - truePct;
  const drawDiffText = drawDiff === 0 ? 'spot on' : `${drawDiff > 0 ? '+' : ''}${drawDiff}% vs true skill`;

  // Positions on a 50% to 100% accuracy scale for the visual wobble bar
  const toBarPct = (val: number) => Math.max(0, Math.min(100, ((val - 50) / 50) * 100));
  const bandLeft = toBarPct(truePct - marginPct);
  const bandRight = toBarPct(truePct + marginPct);
  const truePos = toBarPct(truePct);
  const reportedPos = toBarPct(reportedPct);

  const reaction =
    trainPct <= 35 && datasetSize === 150
      ? `Training pile is starved (${stats.nTrain} rows). The model only reaches ${truePct}% true skill because it saw too few examples, and this draw scored ${reportedPct}% (${drawDiffText}).`
      : testPct <= 6 && datasetSize === 150
        ? `Watch out! With only ${stats.nTest} rows in the Test Vault, typical luck wobble jumps to ±${marginPct}%. On Draw #${seed}, your grade landed at ${reportedPct}% (${drawDiffText}). Switch to Large (10,000) to see the wobble shrink.`
        : valPct === 0
          ? `With 0% Validation set, you have no practice exam for tuning settings safely. Any tweaking would force you to peek at your ${stats.nTest.toLocaleString()}-row Test Vault.`
          : datasetSize === 10000
            ? `Big dataset advantage on 10,000 rows: even with ${testPct}% in the Test Vault (${stats.nTest.toLocaleString()} rows), typical luck wobble drops to ±${marginPct}%. Draw #${seed} measured ${reportedPct}% vs ${truePct}% true skill.`
            : `Balanced split on ${datasetSize.toLocaleString()} rows: ${stats.nTrain.toLocaleString()} rows to learn (${truePct}% true skill), ${stats.nVal.toLocaleString()} to tune, and ${stats.nTest.toLocaleString()} locked in the Test Vault (±${marginPct}% luck wobble; Draw #${seed} scored ${reportedPct}%).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Split Ratios &amp; Score Reliability
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose total dataset size"
        >
          {SIZE_OPTIONS.map((opt) => (
            <button
              key={opt.val}
              type="button"
              aria-pressed={datasetSize === opt.val}
              onClick={() => setDatasetSize(opt.val)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                datasetSize === opt.val
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Visual split proportions + shuffled 100-tile row grid */}
      <div className="px-5 pb-4 pt-5">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
              <span className="h-3 w-3 rounded-[3px] bg-[var(--color-accent)]" aria-hidden="true" />
              Train: {trainPct}% ({stats.nTrain.toLocaleString()})
            </span>
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
              <span className="h-3 w-3 rounded-[3px] bg-[var(--color-domain-5)]" aria-hidden="true" />
              Validation: {valPct}% ({stats.nVal.toLocaleString()})
            </span>
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
              <span className="h-3 w-3 rounded-[3px] bg-[var(--color-domain-4)]" aria-hidden="true" />
              Test Vault: {testPct}% ({stats.nTest.toLocaleString()})
            </span>
          </div>

          <button
            type="button"
            onClick={() => setSeed((s) => s + 1)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-accent-text)]"
          >
            Reshuffle Split (Draw #{seed})
          </button>
        </div>

        {/* Clean proportional share bar */}
        <div
          className="mb-2.5 flex h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]"
          aria-hidden="true"
        >
          <div
            className="h-full transition-all duration-200"
            style={{ width: `${trainPct}%`, backgroundColor: 'var(--color-accent)' }}
          />
          <div
            className="h-full transition-all duration-200"
            style={{ width: `${valPct}%`, backgroundColor: 'var(--color-domain-5)' }}
          />
          <div
            className="h-full transition-all duration-200"
            style={{ width: `${testPct}%`, backgroundColor: 'var(--color-domain-4)' }}
          />
        </div>

        {/* 100 shuffled dataset row tiles */}
        <div
          className="grid grid-cols-10 gap-1 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-[repeat(20,minmax(0,1fr))]"
          role="img"
          aria-label={`Random Draw ${seed}: 100 sample blocks shuffled into ${trainPct}% training, ${valPct}% validation, and ${testPct}% test vault`}
        >
          {tileRoles.map((role, idx) => {
            const bg =
              role === 'train'
                ? 'var(--color-accent)'
                : role === 'val'
                  ? 'var(--color-domain-5)'
                  : 'var(--color-domain-4)';
            return (
              <span
                key={idx}
                className="h-3.5 rounded-[2px] transition-colors duration-200"
                style={{ backgroundColor: bg }}
              />
            );
          })}
        </div>

        <div className="mt-1.5 text-[11px] text-[var(--color-text-subtle)]">
          Each square shows 1% of your rows. Click <strong className="text-[var(--color-text-muted)]">Reshuffle Split</strong> to see different rows move into Train, Validation, and Test.
        </div>

        {/* Quick Presets */}
        <div className="mt-3 flex flex-wrap items-center gap-2" role="group" aria-label="Quick split ratio presets">
          <span className="text-[11px] text-[var(--color-text-subtle)]">Quick presets:</span>
          {PRESETS.map((p) => {
            const isActive = trainPct === p.t && valPct === p.v;
            return (
              <button
                key={p.label}
                type="button"
                aria-pressed={isActive}
                onClick={() => applyPreset(p.t, p.v)}
                className={`min-h-[30px] cursor-pointer rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                  isActive
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Live Metrics + Visual Wobble Range */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 pt-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Model True Skill
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">
              {truePct}%
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Driven by training rows
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Measured Test Score
            </div>
            <div className="mt-0.5 font-mono text-xl font-bold text-[var(--color-domain-4)]">
              {reportedPct}%
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Single draw from Test Vault
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Test Score Uncertainty
            </div>
            <div
              className={`mt-0.5 font-mono text-xl font-bold ${
                marginPct >= 12 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-accent-text)]'
              }`}
            >
              ±{marginPct}%
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Typical luck wobble
            </div>
          </div>
        </div>

        {/* Mini visual wobble range meter */}
        <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-medium text-[var(--color-text-muted)]">
              Where a single test draw can land (50% to 100% scale)
            </span>
            <span className="font-mono text-[var(--color-text-subtle)]">
              True: {truePct}% | Draw #{seed}: {reportedPct}%
            </span>
          </div>
          <div className="relative h-3 w-full rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="absolute top-0 h-full rounded-full transition-all duration-200"
              style={{
                left: `${bandLeft}%`,
                width: `${Math.max(2, bandRight - bandLeft)}%`,
                backgroundColor:
                  marginPct >= 12
                    ? 'color-mix(in srgb, var(--color-domain-6) 35%, transparent)'
                    : 'color-mix(in srgb, var(--color-accent) 32%, transparent)',
                border:
                  marginPct >= 12
                    ? '1px solid var(--color-domain-6)'
                    : '1px solid var(--color-accent)',
              }}
            />
            <span
              className="absolute top-[-3px] h-[18px] w-0.5 -translate-x-1/2 rounded-full bg-[var(--color-text)] transition-all duration-200"
              style={{ left: `${truePos}%` }}
              title={`True skill: ${truePct}%`}
            />
            <span
              className="absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[var(--color-bg)] bg-[var(--color-domain-4)] transition-all duration-200"
              style={{ left: `${reportedPos}%` }}
              title={`Measured test score on Draw #${seed}: ${reportedPct}%`}
            />
          </div>
          <div className="mt-1 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
            <span>50%</span>
            <span>75%</span>
            <span>100%</span>
          </div>
        </div>
      </div>

      {/* Sliders + Reactive Takeaway */}
      <div className="bg-[var(--color-bg)] px-5 pb-4 pt-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={trainId} className="font-medium text-[var(--color-text)]">
                Training Share
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{trainPct}%</span>
            </div>
            <input
              id={trainId}
              type="range"
              min={20}
              max={90}
              step={5}
              value={trainPct}
              onChange={(e) => handleTrainChange(Number(e.target.value))}
              className="w-full cursor-pointer accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={valId} className="font-medium text-[var(--color-text)]">
                Validation Share (rest goes to Test)
              </label>
              <span className="font-mono text-[var(--color-domain-5)]">{valPct}%</span>
            </div>
            <input
              id={valId}
              type="range"
              min={0}
              max={Math.max(0, 95 - trainPct)}
              step={5}
              value={valPct}
              onChange={(e) => handleValChange(Number(e.target.value))}
              className="w-full cursor-pointer accent-[var(--color-domain-5)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
