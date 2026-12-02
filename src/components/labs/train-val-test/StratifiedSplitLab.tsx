import { useMemo, useState } from 'react';
import { RARE_EVENTS_40, splitRareEvents } from '@lib/utils/dataSplits';

// Seeds ordered so Draw #1 starts in the broken 0-fraud Test Vault state,
// and clicking Reshuffle immediately reveals 2-fraud, 1-fraud, and 0-fraud swings.
const DEMO_SEEDS = [19, 27, 3, 41, 58, 12, 73, 88];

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
  const testSkewed = !stratified && (testFrauds === 0 || testFrauds >= 2);

  const reaction = stratified
    ? `Stratified split locked both piles to the exact 10% fraud rate on every draw (${trainFrauds} of 30 in Train, ${testFrauds} of 10 in Test). Click Reshuffle as often as you like: the balance never breaks.`
    : testFrauds === 0
      ? 'Uh oh! This random draw put ZERO frauds in the Test Vault (0%). Your test exam cannot even check whether the model catches fraud! Switch to Stratified Split or click Reshuffle Split.'
      : testFrauds >= 2
        ? `Skewed random split: ${testFrauds} of the 4 rare frauds landed in the tiny 10-row Test Vault (${testPct}%), starving the Training Set down to ${trainPct}%. Switch to Stratified Split to lock both piles to 10%.`
        : `Got lucky on Draw #${(seedIdx % DEMO_SEEDS.length) + 1} (${testFrauds} fraud in Test), but click "Reshuffle Split" again to watch plain random sampling drop to 0 frauds or overload the Test Vault.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Rare Events Need Stratified Splits
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose split method"
        >
          <button
            type="button"
            aria-pressed={!stratified}
            onClick={() => setStratified(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !stratified
                ? 'bg-[var(--color-domain-6)] text-white'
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
                ? 'text-[var(--color-domain-4)] ring-1 ring-inset ring-[var(--color-domain-4)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              stratified
                ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 18%, transparent)' }
                : undefined
            }
          >
            Stratified Split
          </button>
        </div>
      </div>

      {/* Inline Tile Key right above the waffle grids */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-4">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Tile key:
          </span>
          <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
            <span
              className="inline-flex h-5 w-5 items-center justify-center rounded-[4px] bg-[var(--color-domain-6)] font-mono text-[10px] font-bold text-white"
              aria-hidden="true"
            >
              !
            </span>
            <span>! = Fraud (4 total)</span>
          </span>
          <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-text)]">
            <span
              className="inline-flex h-5 w-5 items-center justify-center rounded-[4px] font-mono text-[10px] font-bold text-[var(--color-domain-4)]"
              style={{
                backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 22%, transparent)',
              }}
              aria-hidden="true"
            >
              ·
            </span>
            <span>· = Safe (36 total)</span>
          </span>
        </div>

        <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
          True rate: 10% fraud
        </span>
      </div>

      {/* Visual Split Piles */}
      <div className="grid grid-cols-1 gap-4 p-5 sm:grid-cols-12">
        {/* Train pile (30 items) */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:col-span-8">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[var(--color-text)]">Training Set (30 records)</span>
            <span className="font-mono text-[var(--color-text-muted)]">
              Frauds: <strong className="text-[var(--color-domain-6)]">{trainFrauds}</strong> ({trainPct}%)
            </span>
          </div>
          <div
            className="grid grid-cols-10 gap-1.5"
            role="img"
            aria-label={`Training Set of 30 transactions containing ${trainFrauds} frauds (${trainPct} percent)`}
          >
            {train.map((item) => (
              <div
                key={item.id}
                title={item.isFraud ? 'Fraud transaction' : 'Safe transaction'}
                className={`flex h-7 items-center justify-center rounded-[4px] font-mono text-[10px] font-bold ${
                  item.isFraud
                    ? 'bg-[var(--color-domain-6)] text-white'
                    : 'text-[var(--color-domain-4)]'
                }`}
                style={
                  !item.isFraud
                    ? {
                        backgroundColor:
                          'color-mix(in srgb, var(--color-domain-4) 22%, transparent)',
                      }
                    : undefined
                }
              >
                {item.isFraud ? '!' : '·'}
              </div>
            ))}
          </div>
        </div>

        {/* Test pile (10 items) */}
        <div
          className="rounded-[var(--radius-lg)] border bg-[var(--color-bg)] p-4 transition-colors sm:col-span-4"
          style={{
            borderColor: stratified
              ? 'var(--color-domain-4)'
              : testSkewed
                ? 'var(--color-domain-6)'
                : 'var(--color-border-subtle)',
          }}
        >
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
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
          <div
            className="grid grid-cols-5 gap-1.5"
            role="img"
            aria-label={`Test Vault of 10 transactions containing ${testFrauds} frauds (${testPct} percent)`}
          >
            {test.map((item) => (
              <div
                key={item.id}
                title={item.isFraud ? 'Fraud transaction' : 'Safe transaction'}
                className={`flex h-7 items-center justify-center rounded-[4px] font-mono text-[10px] font-bold ${
                  item.isFraud
                    ? 'bg-[var(--color-domain-6)] text-white'
                    : 'text-[var(--color-domain-4)]'
                }`}
                style={
                  !item.isFraud
                    ? {
                        backgroundColor:
                          'color-mix(in srgb, var(--color-domain-4) 22%, transparent)',
                      }
                    : undefined
                }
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
            className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)]"
          >
            Reshuffle Split (Draw #{(seedIdx % DEMO_SEEDS.length) + 1})
          </button>

          <span className="text-xs text-[var(--color-text-subtle)]">
            Original dataset: 4 frauds out of 40 transactions (10% true rate)
          </span>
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
