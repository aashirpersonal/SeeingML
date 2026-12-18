import { useState } from 'react';
import { CLINIC_PATIENTS_40, runKFoldCV } from '@lib/utils/crossValidation';

const size = CLINIC_PATIENTS_40.length;
const folds = [2, 5, 10, size];
const seeds = [17, 14, 5, 31, 9];
const option =
  'cursor-pointer rounded-md border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1.5 text-xs font-medium text-[var(--color-text-muted)] aria-pressed:border-[var(--color-accent)] aria-pressed:bg-[var(--color-accent-subtle)] aria-pressed:text-[var(--color-text)]';
const score = (accuracy: number) => Number((accuracy * 100).toFixed(1)) + '%';

// Keep each patient in the same screen position even when their fold changes.
const runs = seeds.map((seed) =>
  folds.map((k) => {
    const run = runKFoldCV(k, seed);
    // One path per outcome keeps the chart small, even in the initial HTML.
    let hits = '',
      misses = '';
    run.predictions.forEach(({ correct }, i) => {
      const x = i * 10 + 5;
      if (correct) hits += `M${x} 9v4`;
      else misses += `M${x - 3} 6l6 10m0 -10l-6 10`;
    });
    return { ...run, hits, misses };
  }),
);

export function ChoosingKTradeoffLab() {
  const [example, setExample] = useState(0);
  const [budget, setBudget] = useState(10);
  const [k, setK] = useState(5);
  const [pin, setPin] = useState(17);
  const results = runs[example];
  const selected = results[folds.indexOf(k)];
  const subject = selected.predictions[pin - 1];
  const correct = selected.predictions.filter((p) => p.correct).length;
  const train = size - size / k;
  return (
    <section
      className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)]"
      aria-label="Choose how to spend a cross-validation fit budget"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border)] px-4 py-3">
        <span className="font-semibold">How many fits can you afford?</span>
        <div className="flex gap-1" role="group" aria-label="Maximum fits per experiment">
          {[5, 10, 40].map((n) => (
            <button
              key={n}
              type="button"
              className={option}
              aria-pressed={budget === n}
              onClick={() => {
                setBudget(n);
                setK(Math.min(n, k));
              }}
            >
              {n} fits
            </button>
          ))}
        </div>
      </div>
      <div className="p-4 sm:p-5">
        <p className="mb-3 text-sm">
          One run per row. Each column follows the same patient through all four runs. Pick a row,
          then change the shuffle.
        </p>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
          <div className="flex gap-3">
            <span>
              <b className="text-[var(--color-domain-4)]">●</b> Correct
            </span>
            <span>
              <b className="text-[var(--color-domain-6)]">×</b> Missed
            </span>
          </div>
          <span className="font-mono">Shuffle {seeds[example]}</span>
        </div>
        <div className="grid gap-1.5" role="group" aria-label="Compare fold counts">
          {results.map((run) => {
            const locked = run.k > budget;
            const name = run.k === size ? 'Leave one out' : run.k + ' folds';
            const value = score(run.mean);
            return (
              <button
                type="button"
                key={run.k}
                disabled={locked}
                aria-pressed={k === run.k}
                className={
                  option +
                  ' grid w-full grid-cols-[auto_auto_1fr] items-center gap-x-2 gap-y-2 py-2 text-left sm:grid-cols-[6rem_1fr_4rem] disabled:cursor-not-allowed'
                }
                onClick={() => setK(run.k)}
              >
                <span>{name}</span>
                <svg
                  aria-hidden="true"
                  viewBox="0 0 400 22"
                  preserveAspectRatio="none"
                  className="col-span-3 row-start-2 h-5 w-full sm:col-span-1 sm:col-start-2 sm:row-start-1"
                >
                  {locked ? (
                    <path
                      d="M3 11H400"
                      stroke="var(--color-border)"
                      strokeDasharray="4 6"
                      strokeWidth="2"
                    />
                  ) : (
                    <g fill="none">
                      <path
                        d={run.hits}
                        stroke="var(--color-domain-4)"
                        strokeWidth="6"
                        strokeLinecap="round"
                      />
                      <path d={run.misses} stroke="var(--color-domain-6)" strokeWidth="2.2" />
                    </g>
                  )}
                  {!locked && (
                    <rect
                      x={10 * (pin - 1) + 0.6}
                      y="1"
                      width="8.8"
                      height="20"
                      rx="3"
                      fill="none"
                      stroke="var(--color-text)"
                      strokeWidth="1.25"
                    />
                  )}
                </svg>
                <span className="col-start-3 text-right font-mono text-xs">
                  {locked ? run.k + ' fits' : value}
                  <span className="sr-only">{locked ? ' required' : ' validation accuracy'}</span>
                </span>
              </button>
            );
          })}
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-[var(--color-text-muted)]">
            {k} fits · {train} train · {size - train} held out per fit
          </span>
          <button
            type="button"
            className={option}
            onClick={() => setExample((example + 1) % seeds.length)}
          >
            Reshuffle patients ↻
          </button>
        </div>
        <div className="mt-4 border-t border-[var(--color-border)] pt-4">
          <label className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs font-medium">
            <span className="tabular-nums">
              Follow patient {pin} of {size}
            </span>
            <input
              type="range"
              min={1}
              max={size}
              value={pin}
              aria-label="Follow patient"
              onChange={(e) => setPin(e.target.valueAsNumber)}
              className="min-w-32 flex-1 cursor-pointer accent-[var(--color-accent)]"
            />
          </label>
          <div
            role="status"
            className="mt-3 text-sm leading-relaxed tabular-nums text-[var(--color-text-muted)]"
          >
            <strong className="text-[var(--color-text)]">
              {correct} of {size} correct.
            </strong>{' '}
            Patient {pin} was held out in fold {subject.fold}. The training rows gave a cutoff of{' '}
            {subject.threshold}. A reading of {subject.patient.biomarker} predicted{' '}
            {subject.patient.biomarker >= subject.threshold ? 'positive' : 'negative'}. The recorded
            label was {subject.patient.positive ? 'positive' : 'negative'}.
          </div>
        </div>
      </div>
    </section>
  );
}
