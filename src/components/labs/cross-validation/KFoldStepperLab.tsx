import { useEffect, useMemo, useState } from 'react';
import { runKFoldCV } from '@lib/utils/crossValidation';

const TOTAL_PATIENTS = 40;

export function KFoldStepperLab() {
  const [k, setK] = useState<3 | 5 | 10>(5);
  const [activeFold, setActiveFold] = useState(0);
  const [playing, setPlaying] = useState(false);

  const result = useMemo(() => runKFoldCV(k, 17), [k]);

  function handleChangeK(nextK: 3 | 5 | 10) {
    setPlaying(false);
    setK(nextK);
    setActiveFold(0);
  }

  function handlePlay() {
    if (playing) {
      setPlaying(false);
      return;
    }
    const reduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setActiveFold(k - 1);
      return;
    }
    if (activeFold >= k - 1) setActiveFold(0);
    setPlaying(true);
  }

  useEffect(() => {
    if (!playing) return;
    if (activeFold >= k - 1) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => {
      setActiveFold((f) => Math.min(k - 1, f + 1));
    }, 650);
    return () => window.clearTimeout(id);
  }, [playing, activeFold, k]);

  const completedScores = result.foldScores.slice(0, activeFold + 1);
  const runningMean = completedScores.reduce((a, b) => a + b, 0) / completedScores.length;
  const activeScorePct = Math.round(result.foldScores[activeFold] * 100);
  const finalMeanPct = (result.mean * 100).toFixed(1);
  const finalStdPct = (result.std * 100).toFixed(1);

  const foldStart = Math.floor((activeFold * TOTAL_PATIENTS) / k);
  const foldEnd = Math.floor(((activeFold + 1) * TOTAL_PATIENTS) / k);
  const activeValPatients = foldEnd - foldStart;
  const activeTrainPatients = TOTAL_PATIENTS - activeValPatients;
  const testedSoFar = foldEnd;

  const reaction =
    activeFold === k - 1
      ? `All ${k} rounds complete! All ${TOTAL_PATIENTS} patients took the exam exactly once, giving a reliable ${k}-fold average of ${finalMeanPct}% with a fold-to-fold spread of ±${finalStdPct}%.`
      : `Round ${activeFold + 1} of ${k}: Fold ${activeFold + 1} (${activeValPatients} unseen patients) takes the exam and scores ${activeScorePct}%, while the other ${k - 1} folds (${activeTrainPatients} patients) train a fresh copy of the model. ${testedSoFar} of ${TOTAL_PATIENTS} patients tested so far.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full bg-[var(--color-accent)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Step Through K-Fold Cross-Validation
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose number of folds K"
        >
          {([3, 5, 10] as const).map((nFolds) => (
            <button
              key={nFolds}
              type="button"
              aria-pressed={k === nFolds}
              onClick={() => handleChangeK(nFolds)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                k === nFolds
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {nFolds}-Fold
            </button>
          ))}
        </div>
      </div>

      {/* Visual Fold Matrix */}
      <div className="space-y-2 p-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--color-text-muted)]">
          <span>Click any round below to see which slice takes the exam:</span>
          <div className="flex flex-wrap items-center gap-4">
            <span className="inline-flex items-center gap-1.5">
              <span
                className="h-2.5 w-2.5 rounded-[2px] bg-[var(--color-accent)]"
                aria-hidden="true"
              />
              <span>Train ({Math.round(((k - 1) / k) * 100)}%)</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="h-2.5 w-2.5 rounded-[2px] border border-[var(--color-domain-5)]"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--color-domain-5) 32%, var(--color-bg))',
                }}
                aria-hidden="true"
              />
              <span>Validation Exam ({Math.round((1 / k) * 100)}%)</span>
            </span>
          </div>
        </div>

        <div className="space-y-1.5" role="group" aria-label={`${k}-fold cross-validation rounds`}>
          {Array.from({ length: k }, (_, roundIdx) => {
            const isActive = roundIdx === activeFold;
            const isScored = roundIdx <= activeFold;
            const scorePct = Math.round(result.foldScores[roundIdx] * 100);
            return (
              <button
                key={roundIdx}
                type="button"
                aria-pressed={isActive}
                onClick={() => {
                  setPlaying(false);
                  setActiveFold(roundIdx);
                }}
                className={`flex min-h-[38px] w-full cursor-pointer items-center gap-2 rounded-[var(--radius-md)] border p-1.5 text-left transition-colors sm:gap-3 sm:p-2 ${
                  isActive
                    ? 'border-[var(--color-accent)] bg-[var(--color-bg-elevated)]'
                    : 'border-[var(--color-border-subtle)] bg-[var(--color-bg)] hover:border-[var(--color-border)]'
                }`}
              >
                <span className="w-14 shrink-0 font-mono text-[11px] font-semibold text-[var(--color-text-muted)] sm:w-16">
                  Round {roundIdx + 1}
                </span>

                <div className="flex flex-1 gap-1">
                  {Array.from({ length: k }, (_, sliceIdx) => {
                    const isVal = sliceIdx === roundIdx;
                    return (
                      <div
                        key={sliceIdx}
                        className={`flex h-6 flex-1 items-center justify-center rounded-[3px] font-mono text-[10px] font-semibold transition-opacity ${
                          isVal
                            ? 'border border-[var(--color-domain-5)] text-[var(--color-text)]'
                            : 'bg-[var(--color-accent)] text-white'
                        } ${isActive ? 'opacity-100' : 'opacity-60'}`}
                        style={
                          isVal
                            ? {
                                backgroundColor:
                                  'color-mix(in srgb, var(--color-domain-5) 30%, var(--color-bg))',
                              }
                            : undefined
                        }
                      >
                        {isVal ? (
                          k === 10 ? (
                            <>
                              <span className="sm:hidden">E</span>
                              <span className="hidden sm:inline">Exam</span>
                            </>
                          ) : (
                            'Exam'
                          )
                        ) : k <= 5 ? (
                          <span className="hidden sm:inline">Train</span>
                        ) : null}
                      </div>
                    );
                  })}
                </div>

                <span
                  className={`w-11 shrink-0 text-right font-mono text-xs font-semibold sm:w-14 ${
                    isScored ? 'text-[var(--color-text)]' : 'text-[var(--color-text-subtle)]'
                  }`}
                >
                  {isScored ? `${scorePct}%` : '...'}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Controls + Summary */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setActiveFold((f) => (f + 1) % k);
              }}
              className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3.5 py-1.5 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)]"
            >
              Next Round ({activeFold + 1}/{k})
            </button>
            <button
              type="button"
              onClick={handlePlay}
              className="min-h-[36px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)]"
            >
              {playing ? 'Pause' : activeFold >= k - 1 ? 'Replay All Folds' : 'Run All Folds'}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs">
            <span className="text-[var(--color-text-muted)]">
              Tested:{' '}
              <strong className="text-[var(--color-text)]">
                {testedSoFar}/{TOTAL_PATIENTS}
              </strong>
            </span>
            <span className="text-[var(--color-text-muted)]">
              Round {activeFold + 1}:{' '}
              <strong className="text-[var(--color-domain-5)]">{activeScorePct}%</strong>
            </span>
            <span className="text-[var(--color-text-muted)]">
              {activeFold === k - 1 ? `${k}-Fold Avg:` : 'Running Avg:'}{' '}
              <strong className="text-[var(--color-domain-4)]">
                {activeFold === k - 1
                  ? `${finalMeanPct}% (±${finalStdPct}%)`
                  : `${(runningMean * 100).toFixed(1)}%`}
              </strong>
            </span>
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
