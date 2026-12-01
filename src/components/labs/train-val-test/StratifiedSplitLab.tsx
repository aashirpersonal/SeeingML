import { useMemo, useState } from 'react';
import { RARE_EVENTS_40, splitRareEvents } from '@lib/utils/dataSplits';

// Seeds intentionally chosen so clicking Reshuffle in plain random mode
// immediately demonstrates realistic 0-fraud, 1-fraud, and 3-fraud test swings.
const DEMO_SEEDS = [3, 12, 19, 27, 41, 58, 73, 88];

export function StratifiedSplitLab() {
  const [stratified, setStratified] = useState(false);
  const [seedIdx, setSeedIdx] = useState(0);

  const seed = DEMO_SEEDS[seedIdx % DEMO_SEEDS.length];
  const { train, test } = useMemo(
    () => splitRareEvents(RARE_EVENTS_40, stratified, seed, 0.25),
    [stratified, seed],
  );

  const trainFrauds = train.filter((x) => x.isFraud).length;
  const testFrauds = test.filter((x) => x.isFraud).length;
  const trainPct = Math.round((trainFrauds / train.length) * 100);
  const testPct = Math.round((testFrauds / test.length) * 100);

  const reaction = stratified
    ? `Stratified split locked both piles to the exact 10% fraud rate every single time (${trainFrauds} of 30 in Train, ${testFrauds} of 10 in Test). Click Reshuffle as often as you like: the balance never breaks.`
    : testFrauds === 0
      ? `Uh oh! This random draw put ZERO frauds in the Test Set (0%). Your test evaluation cannot even check whether the model catches fraud!`
      : testFrauds >= 2
        ? `Skewed random split: ${testFrauds} of the 4 rare frauds landed in the tiny 10-row Test Set (${testPct}%), starving the Training Set down to ${trainPct}%.`
        : `Got lucky on this draw (${testFrauds} fraud in Test), but click "Reshuffle Split" a few times to see plain random sampling drop to 0 frauds or overload the test set.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Rare Events Need Stratified Splits
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose split method"
        >
          <button
            type="button"
            aria-pressed={!stratified}
            onClick={() => setStratified(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !stratified
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Plain Random Split
          </button>
          <button
            type="button"
            aria-pressed={stratified}
            onClick={() => setStratified(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              stratified
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Stratified Split
          </button>
        </div>
      </div>

      {/* Visual Split Piles */}
      <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-12">
        {/* Train pile (30 items) */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:col-span-8">
          <div className="mb-3 flex items-center justify-between text-xs">
            <span className="font-semibold text-[var(--color-text)]">Training Set (30 records)</span>
            <span className="font-mono text-[var(--color-text-muted)]">
              Frauds: <strong className="text-[var(--color-domain-6)]">{trainFrauds}</strong> ({trainPct}%)
            </span>
          </div>
          <div className="grid grid-cols-10 gap-1.5">
            {train.map((item) => (
              <div
                key={item.id}
                title={item.isFraud ? 'Fraud record' : 'Safe record'}
                className={`flex h-7 items-center justify-center rounded-[4px] font-mono text-[10px] font-bold ${
                  item.isFraud
                    ? 'bg-[#c45c5c] text-white'
                    : 'bg-[#4aaa80]/25 text-[var(--color-domain-4)]'
                }`}
              >
                {item.isFraud ? '!' : '·'}
              </div>
            ))}
          </div>
        </div>

        {/* Test pile (10 items) */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:col-span-4">
          <div className="mb-3 flex items-center justify-between text-xs">
            <span className="font-semibold text-[var(--color-text)]">Test Vault (10)</span>
            <span className="font-mono text-[var(--color-text-muted)]">
              Frauds:{' '}
              <strong
                className={
                  testFrauds === 0 || testFrauds >= 2
                    ? 'text-[var(--color-domain-6)]'
                    : 'text-[var(--color-domain-4)]'
                }
              >
                {testFrauds}
              </strong>{' '}
              ({testPct}%)
            </span>
          </div>
          <div className="grid grid-cols-5 gap-1.5">
            {test.map((item) => (
              <div
                key={item.id}
                title={item.isFraud ? 'Fraud record' : 'Safe record'}
                className={`flex h-7 items-center justify-center rounded-[4px] font-mono text-[10px] font-bold ${
                  item.isFraud
                    ? 'bg-[#c45c5c] text-white'
                    : 'bg-[#4aaa80]/25 text-[var(--color-domain-4)]'
                }`}
              >
                {item.isFraud ? '!' : '·'}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            onClick={() => setSeedIdx((i) => i + 1)}
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
          >
            Reshuffle Split (Draw #{(seedIdx % DEMO_SEEDS.length) + 1})
          </button>

          <span className="text-xs text-[var(--color-text-subtle)]">
            Original dataset: 4 frauds out of 40 transactions (10% true rate)
          </span>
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
