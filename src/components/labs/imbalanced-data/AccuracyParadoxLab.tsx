import { useMemo, useState } from 'react';
import { evaluateImbalanced } from '@lib/utils/imbalancedData';

// 100 clinic tiles where each tile represents 10 patients (1,000 total)
const TILE_COUNT = 100;

export function AccuracyParadoxLab() {
  const [prevalencePct, setPrevalencePct] = useState<50 | 10 | 2 | 1>(1);
  const [modelMode, setModelMode] = useState<'lazy' | 'smart'>('lazy');

  const stats = useMemo(
    () => evaluateImbalanced(prevalencePct, 0.5, 1000, modelMode === 'lazy'),
    [prevalencePct, modelMode],
  );

  // Number of red sick tiles to visualise out of 100 (at least 1 tile for 1%)
  const sickTiles = Math.max(1, Math.round((prevalencePct / 100) * TILE_COUNT));

  const accPct = (stats.accuracy * 100).toFixed(1);
  const recallPct = Math.round(stats.recall * 100);
  const precPct = Math.round(stats.precision * 100);

  const reaction =
    modelMode === 'lazy'
      ? `The Accuracy Paradox in action! This completely useless model predicts "Healthy" for every single patient without even looking at the scan. Yet because ${100 - prevalencePct}% of patients are healthy, it brags ${accPct}% accuracy while missing ALL ${stats.positives} sick patients (0% Recall)!`
      : `The real screening model actually catches ${stats.tp} of ${stats.positives} sick patients (${recallPct}% Recall) with ${precPct}% Precision. Notice its accuracy (${accPct}%) can actually look LOWER than the useless lazy model on 1% rare diseases because of false alarms!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The 99% Accuracy Paradox (1,000 Clinic Scans)
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose classifier"
        >
          <button
            type="button"
            aria-pressed={modelMode === 'lazy'}
            onClick={() => setModelMode('lazy')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              modelMode === 'lazy'
                ? 'bg-[#c45c5c] text-white'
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
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Real Screening Model
          </button>
        </div>
      </div>

      {/* Population Grid + Rarity Picker */}
      <div className="p-5">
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

        {/* 100 visual tiles (each = 10 patients) */}
        <div
          className="grid grid-cols-10 gap-1 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-[repeat(20,minmax(0,1fr))]"
          role="img"
          aria-label={`Clinic population showing ${prevalencePct}% positive patients out of 1,000`}
        >
          {Array.from({ length: TILE_COUNT }, (_, idx) => {
            const isSick = idx < sickTiles;
            const caught = isSick && modelMode === 'smart' && idx < Math.max(1, Math.round(sickTiles * stats.recall));
            return (
              <span
                key={idx}
                className={`flex h-4 items-center justify-center rounded-[3px] text-[9px] font-bold transition-colors ${
                  isSick
                    ? caught
                      ? 'bg-[#4aaa80] text-[#1c1714]'
                      : 'bg-[#c45c5c] text-white'
                    : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-subtle)]'
                }`}
                title={isSick ? (caught ? 'Sick patient caught' : 'Sick patient missed!') : 'Healthy patient'}
              >
                {isSick ? (caught ? '✓' : '✕') : ''}
              </span>
            );
          })}
        </div>

        {/* Big Side-by-Side Score Cards */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Headline Accuracy
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-[var(--color-text)]">{accPct}%</p>
            <p className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              {stats.tp + stats.tn} / 1,000 right overall
            </p>
          </div>

          <div
            className={`rounded-[var(--radius-md)] border p-3.5 ${
              stats.recall === 0
                ? 'border-[#c45c5c]/60 bg-[#c45c5c]/10'
                : 'border-[#4aaa80]/60 bg-[#4aaa80]/10'
            }`}
          >
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Sick Patients Caught (Recall)
            </p>
            <p
              className={`mt-1 font-mono text-2xl font-bold ${
                stats.recall === 0 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {stats.tp} / {stats.positives} ({recallPct}%)
            </p>
            <p className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Missed sick patients: {stats.fn}
            </p>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              False Alarms (FP)
            </p>
            <p className="mt-1 font-mono text-2xl font-bold text-[#d4904a]">{stats.fp}</p>
            <p className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Healthy patients flagged for recheck
            </p>
          </div>
        </div>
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
