import { useMemo, useState } from 'react';
import { evaluateImbalanced } from '@lib/utils/imbalancedData';

// 100 clinic tiles where each tile represents 10 patients (1,000 total)
const TILE_COUNT = 100;
const PATIENTS_PER_TILE = 10;

export function AccuracyParadoxLab() {
  const [prevalencePct, setPrevalencePct] = useState<50 | 10 | 2 | 1>(1);
  const [modelMode, setModelMode] = useState<'lazy' | 'smart'>('lazy');

  const stats = useMemo(
    () => evaluateImbalanced(prevalencePct, 0.5, 1000, modelMode === 'lazy'),
    [prevalencePct, modelMode],
  );

  // Exact number of 10-patient sick tiles out of 100 (1, 2, 10, or 50)
  const sickTiles = Math.max(1, Math.round((prevalencePct / 100) * TILE_COUNT));
  // Number of healthy 10-patient tiles falsely alarmed in smart mode
  const falseAlarmTiles =
    modelMode === 'smart'
      ? Math.min(TILE_COUNT - sickTiles, Math.round(stats.fp / PATIENTS_PER_TILE))
      : 0;

  const accPct = (stats.accuracy * 100).toFixed(1);
  const caughtPct = Math.round(stats.recall * 100);
  const realHitsPct = Math.round(stats.precision * 100);
  const totalAlarms = stats.tp + stats.fp;

  const reaction =
    modelMode === 'lazy'
      ? `The Accuracy Paradox in action! This lazy model guesses "Healthy" for every single patient without looking at the scan. Because ${100 - prevalencePct}% of patients are healthy, it brags ${accPct}% accuracy while missing ALL ${stats.positives} sick patients (0% caught). Click "Real Screening Model" above to compare!`
      : prevalencePct <= 2
        ? `Notice the twist! The real screening model catches ${stats.tp} of ${stats.positives} sick patients (${caughtPct}% caught), yet its headline accuracy (${accPct}%) looks LOWER than the useless lazy model (${(100 - prevalencePct).toFixed(1)}%) because ${stats.fp} healthy scans triggered amber false alarms (leaving only ${realHitsPct}% real hits among alarms).`
        : `The real screening model catches ${stats.tp} of ${stats.positives} sick patients (${caughtPct}% caught) with ${stats.fp} false alarms on healthy patients (${realHitsPct}% real hits among alarms). Now click "1% Positive" to see how rarity flips the accuracy headline!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The 99% Accuracy Paradox (1,000 Clinic Scans)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose screening model"
        >
          <button
            type="button"
            aria-pressed={modelMode === 'lazy'}
            onClick={() => setModelMode('lazy')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              modelMode === 'lazy'
                ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Lazy Model (Always &quot;Healthy&quot;)
          </button>
          <button
            type="button"
            aria-pressed={modelMode === 'smart'}
            onClick={() => setModelMode('smart')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              modelMode === 'smart'
                ? 'bg-[var(--color-domain-4)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Real Screening Model
          </button>
        </div>
      </div>

      {/* Population Grid + Rarity Picker */}
      <div className="p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-medium text-[var(--color-text)]">
            How rare is the disease in this clinic?
          </span>
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose disease rarity">
            {([50, 10, 2, 1] as const).map((pct) => (
              <button
                key={pct}
                type="button"
                aria-pressed={prevalencePct === pct}
                onClick={() => setPrevalencePct(pct)}
                className={`min-h-[30px] cursor-pointer rounded-full border px-3 py-0.5 text-xs font-medium transition-colors ${
                  prevalencePct === pct
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {pct}% Positive
              </button>
            ))}
          </div>
        </div>

        {/* Explicit Tile Legend */}
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-[11px] text-[var(--color-text-muted)]">
          <span className="font-semibold text-[var(--color-text)]">
            Each tile = 10 patients (100 tiles = 1,000 scans)
          </span>
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-flex h-3.5 w-3.5 items-center justify-center rounded-[3px] bg-[#2e7d5b] text-[9px] font-bold text-white" aria-hidden="true">
                ✓
              </span>
              Sick caught
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-flex h-3.5 w-3.5 items-center justify-center rounded-[3px] bg-[#b84444] text-[9px] font-bold text-white" aria-hidden="true">
                ✕
              </span>
              Sick missed
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-flex h-3.5 w-3.5 items-center justify-center rounded-[3px] bg-[#d4904a] text-[9px] font-bold text-[#1c1714]" aria-hidden="true">
                !
              </span>
              Healthy false alarm
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-3.5 w-3.5 rounded-[3px] border border-[var(--color-border)] bg-[var(--color-bg-elevated)]" aria-hidden="true" />
              Healthy cleared
            </span>
          </div>
        </div>

        {/* 100 visual tiles (each = 10 patients) */}
        <div
          className="grid grid-cols-10 gap-1 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-[repeat(20,minmax(0,1fr))]"
          role="img"
          aria-label={`Clinic population of 1,000 patients (each tile equals 10 patients): ${stats.tp} sick caught, ${stats.fn} sick missed, ${stats.fp} healthy falsely alarmed, ${stats.tn} healthy cleared`}
        >
          {Array.from({ length: TILE_COUNT }, (_, idx) => {
            const isSick = idx < sickTiles;
            const isFalseAlarm = !isSick && idx < sickTiles + falseAlarmTiles;

            if (isSick) {
              // Exact number of caught sick patients inside this 10-patient tile
              const caughtInTile =
                modelMode === 'smart'
                  ? Math.max(0, Math.min(PATIENTS_PER_TILE, stats.tp - idx * PATIENTS_PER_TILE))
                  : 0;
              const isAllCaught = caughtInTile === PATIENTS_PER_TILE;
              const isAllMissed = caughtInTile === 0;
              const isPartial = !isAllCaught && !isAllMissed;
              const caughtPctTile = Math.round((caughtInTile / PATIENTS_PER_TILE) * 100);

              return (
                <span
                  key={idx}
                  style={
                    isPartial
                      ? {
                          background: `linear-gradient(90deg, #2e7d5b ${caughtPctTile}%, #b84444 ${caughtPctTile}%)`,
                        }
                      : undefined
                  }
                  className={`flex h-5 items-center justify-center rounded-[3px] font-mono text-[8.5px] font-bold leading-none text-white transition-colors ${
                    isAllCaught ? 'bg-[#2e7d5b]' : isAllMissed ? 'bg-[#b84444]' : ''
                  }`}
                  title={
                    isAllCaught
                      ? '10 of 10 sick patients caught'
                      : isAllMissed
                        ? '0 of 10 sick patients caught (all missed)'
                        : `${caughtInTile} of 10 sick patients caught, ${PATIENTS_PER_TILE - caughtInTile} missed`
                  }
                >
                  {isAllCaught ? '✓' : isAllMissed ? '✕' : `${caughtInTile}/10`}
                </span>
              );
            }

            if (isFalseAlarm) {
              return (
                <span
                  key={idx}
                  className="flex h-5 items-center justify-center rounded-[3px] bg-[#d4904a] text-[9px] font-bold leading-none text-[#1c1714] transition-colors"
                  title="Healthy patients flagged as false alarms (about 10 per amber tile)"
                >
                  !
                </span>
              );
            }

            return (
              <span
                key={idx}
                className="flex h-5 items-center justify-center rounded-[3px] bg-[var(--color-bg-elevated)] text-[9px] text-[var(--color-text-subtle)] transition-colors"
                title="10 healthy patients cleared cleanly"
              />
            );
          })}
        </div>

        {/* Big Side-by-Side Plain-English Score Cards */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Headline Accuracy
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-[var(--color-text)]">{accPct}%</div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              {stats.tp + stats.tn} / 1,000 right overall
            </div>
          </div>

          <div
            className={`rounded-[var(--radius-md)] border p-3.5 ${
              stats.tp === 0
                ? 'border-[var(--color-domain-6)]/60 bg-[var(--color-domain-6)]/10'
                : 'border-[var(--color-domain-4)]/60 bg-[var(--color-domain-4)]/10'
            }`}
          >
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Sick Patients Caught
            </div>
            <div
              className={`mt-1 font-mono text-2xl font-bold ${
                stats.tp === 0 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {stats.tp} / {stats.positives} ({caughtPct}%)
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Missed sick patients: {stats.fn}
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              False Alarms on Healthy Patients
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-[var(--color-domain-5)]">{stats.fp}</div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Healthy scans flagged for recheck
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Real Hits Among Alarms
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-[var(--color-accent-text)]">
              {totalAlarms === 0 ? 'No alarms' : `${realHitsPct}%`}
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              {totalAlarms === 0
                ? 'Model never flags anyone'
                : `${stats.tp} truly sick out of ${totalAlarms} flagged`}
            </div>
          </div>
        </div>
      </div>

      {/* Live reaction */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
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
