import { useId, useMemo, useState } from 'react';
import { evaluateSplitStability } from '@lib/utils/dataSplits';

const TOTAL_TILES = 100;

export function SplitRatioLab() {
  const [trainPct, setTrainPct] = useState(70);
  const [valPct, setValPct] = useState(15);
  const [datasetSize, setDatasetSize] = useState<100 | 1000 | 10000>(200 as 100);
  const [seed, setSeed] = useState(1);

  const trainId = useId();
  const valId = useId();

  // Keep valid datasetSize clean
  const actualRows = datasetSize === 100 ? 150 : datasetSize;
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
    () => evaluateSplitStability(actualRows, trainPct, valPct, testPct, seed),
    [actualRows, trainPct, valPct, testPct, seed],
  );

  const marginPct = Math.round(stats.marginOfError * 100);
  const truePct = Math.round(stats.trueAcc * 100);
  const reportedPct = Math.round(stats.reportedTestAcc * 100);

  const reaction =
    trainPct <= 35
      ? `Training set is starved (${stats.nTrain} examples). The model only learns to ${truePct}% true accuracy because it didn't see enough examples.`
      : testPct <= 6 && actualRows <= 200
        ? `Watch out! With only ${stats.nTest} examples in the test vault, your test score swings wildly by ±${marginPct}%. One lucky or unlucky split can fool you.`
        : valPct === 0
          ? `With 0% Validation set, you have nowhere safe to tune knobs without peeking at your Test vault.`
          : `Healthy balance on ${actualRows.toLocaleString()} rows: ${stats.nTrain.toLocaleString()} examples to learn (${truePct}% true skill), ${stats.nVal.toLocaleString()} to tune, and ${stats.nTest.toLocaleString()} locked away for an honest ±${marginPct}% test grade.`;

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
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose total dataset size"
        >
          {[
            { val: 100 as const, label: 'Small (150 rows)' },
            { val: 1000 as const, label: 'Medium (1,000)' },
            { val: 10000 as const, label: 'Large (10,000)' },
          ].map((opt) => (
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

      {/* Visual 100-tile waffle bar */}
      <div className="px-5 pb-4 pt-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
              <span className="h-3 w-3 rounded-[3px] bg-[var(--color-accent)]" />
              Train: {trainPct}% ({stats.nTrain.toLocaleString()})
            </span>
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
              <span className="h-3 w-3 rounded-[3px] bg-[#d4904a]" />
              Validation: {valPct}% ({stats.nVal.toLocaleString()})
            </span>
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
              <span className="h-3 w-3 rounded-[3px] bg-[#4aaa80]" />
              Test Vault: {testPct}% ({stats.nTest.toLocaleString()})
            </span>
          </div>

          <button
            type="button"
            onClick={() => setSeed((s) => s + 1)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
          >
            Reshuffle Split
          </button>
        </div>

        {/* 100 visual applicant tiles */}
        <div
          className="grid grid-cols-10 gap-1 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-[repeat(20,minmax(0,1fr))]"
          role="img"
          aria-label={`Dataset split into ${trainPct}% training, ${valPct}% validation, and ${testPct}% test examples`}
        >
          {Array.from({ length: TOTAL_TILES }, (_, i) => {
            const bg =
              i < trainPct
                ? 'var(--color-accent)'
                : i < trainPct + valPct
                  ? '#d4904a'
                  : '#4aaa80';
            return (
              <span
                key={i}
                className="h-3.5 rounded-[2px] transition-colors duration-150"
                style={{ backgroundColor: bg }}
              />
            );
          })}
        </div>

        {/* Presets */}
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-[11px] text-[var(--color-text-subtle)]">Quick presets:</span>
          {[
            { label: 'Classic 70 / 15 / 15', t: 70, v: 15 },
            { label: '80 / 10 / 10', t: 80, v: 10 },
            { label: 'Tiny Test 90 / 5 / 5', t: 90, v: 5 },
            { label: 'Starved Train 30 / 35 / 35', t: 30, v: 35 },
          ].map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => applyPreset(p.t, p.v)}
              className="min-h-[30px] cursor-pointer rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Live Metrics + Uncertainty Bar */}
      <div className="grid grid-cols-1 gap-3 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 pt-4 sm:grid-cols-3">
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Model True Skill
          </p>
          <p className="mt-0.5 font-mono text-xl font-bold text-[var(--color-text)]">{truePct}%</p>
          <p className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
            Driven by training count
          </p>
        </div>

        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Measured Test Score
          </p>
          <p className="mt-0.5 font-mono text-xl font-bold text-[var(--color-domain-4)]">
            {reportedPct}%
          </p>
          <p className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
            Single draw from test vault
          </p>
        </div>

        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Test Score Uncertainty
          </p>
          <p
            className={`mt-0.5 font-mono text-xl font-bold ${
              marginPct >= 12 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-accent-text)]'
            }`}
          >
            ±{marginPct}%
          </p>
          <p className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
            95% confidence band
          </p>
        </div>
      </div>

      {/* Sliders */}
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
              className="w-full accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={valId} className="font-medium text-[var(--color-text)]">
                Validation Share (remainder goes to Test)
              </label>
              <span className="font-mono text-[#d4904a]">{valPct}%</span>
            </div>
            <input
              id={valId}
              type="range"
              min={0}
              max={Math.max(0, 95 - trainPct)}
              step={5}
              value={valPct}
              onChange={(e) => handleValChange(Number(e.target.value))}
              className="w-full accent-[#d4904a]"
            />
          </div>
        </div>

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
