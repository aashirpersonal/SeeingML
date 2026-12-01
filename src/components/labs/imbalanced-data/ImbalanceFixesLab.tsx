import { useState } from 'react';

interface FixOption {
  readonly id: string;
  readonly label: string;
  readonly recall: number;
  readonly precision: number;
  readonly f1: number;
  readonly calibration: string;
  readonly whenToUse: string;
  readonly trapWarning: string;
}

const FIXES: readonly FixOption[] = [
  {
    id: 'threshold',
    label: '1. Threshold Tuning',
    recall: 86,
    precision: 24,
    f1: 38,
    calibration: 'Preserved (Honest probabilities)',
    whenToUse:
      'Always try this FIRST! Keep training untouched so predicted probabilities stay genuinely calibrated, then simply lower the decision cutoff (e.g. from 0.50 down to 0.25) to match real business costs.',
    trapWarning: 'Tune the threshold on Validation or CV only, never on your sealed Test Vault.',
  },
  {
    id: 'weights',
    label: '2. Class Weights',
    recall: 88,
    precision: 22,
    f1: 35,
    calibration: 'Shifted (Needs recalibration if using raw probs)',
    whenToUse:
      'Tell the loss function to count every missed rare case as 10x or 20x heavier during training (class_weight="balanced" in scikit-learn). Fast, clean, and creates zero synthetic rows.',
    trapWarning: 'Inflates raw predicted probabilities upward. Use Platt or isotonic calibration if you show percentages to doctors.',
  },
  {
    id: 'smote',
    label: '3. Oversampling / SMOTE',
    recall: 84,
    precision: 20,
    f1: 32,
    calibration: 'Distorted (Trained on artificial 50/50 mix)',
    whenToUse:
      'Generates synthetic in-between minority examples during training to help small tabular models notice rare regions.',
    trapWarning:
      'CRITICAL TRAP: Never run SMOTE before train/test splitting! Putting near-duplicate synthetic clones into both train and validation causes fake 98% scores that collapse live. Always put SMOTE inside your CV Pipeline.',
  },
];

export function ImbalanceFixesLab() {
  const [activeId, setActiveId] = useState('threshold');
  const [smoteLeak, setSmoteLeak] = useState(false);

  const current = FIXES.find((f) => f.id === activeId) ?? FIXES[0];

  const shownRecall = activeId === 'smote' && smoteLeak ? 99 : current.recall;
  const shownPrec = activeId === 'smote' && smoteLeak ? 97 : current.precision;
  const shownF1 = activeId === 'smote' && smoteLeak ? 98 : current.f1;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Comparing Real Imbalance Fixes (1% Rare Clinic)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Probabilities: <strong className="text-[var(--color-text)]">{current.calibration}</strong>
        </span>
      </div>

      {/* Strategy Tabs */}
      <div className="p-5">
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose class imbalance fix">
          {FIXES.map((fix) => {
            const selected = fix.id === activeId;
            return (
              <button
                key={fix.id}
                type="button"
                aria-pressed={selected}
                onClick={() => {
                  setActiveId(fix.id);
                  if (fix.id !== 'smote') setSmoteLeak(false);
                }}
                className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-2 text-xs font-semibold transition-colors ${
                  selected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {fix.label}
              </button>
            );
          })}
        </div>

        {/* SMOTE leak interactive toggle when SMOTE tab active */}
        {activeId === 'smote' && (
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-[var(--radius-md)] border border-[#d4904a]/45 bg-[#d4904a]/10 p-3">
            <span className="text-xs font-medium text-[var(--color-text)]">
              Test the classic SMOTE pipeline bug:
            </span>
            <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs">
              <button
                type="button"
                aria-pressed={!smoteLeak}
                onClick={() => setSmoteLeak(false)}
                className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium ${
                  !smoteLeak ? 'bg-[#4aaa80] text-[#1c1714]' : 'text-[var(--color-text-muted)]'
                }`}
              >
                Safe: SMOTE Inside Train Fold
              </button>
              <button
                type="button"
                aria-pressed={smoteLeak}
                onClick={() => setSmoteLeak(true)}
                className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium ${
                  smoteLeak ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
                }`}
              >
                Broken: SMOTE Before Split
              </button>
            </div>
          </div>
        )}

        {/* Metric Cards */}
        <div className="grid grid-cols-3 gap-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Recall (Caught)
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-[var(--color-domain-4)]">
              {shownRecall}%
            </p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Precision
            </p>
            <p className="mt-0.5 font-mono text-xl font-bold text-[#d4904a]">{shownPrec}%</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              F1-Score
            </p>
            <p
              className={`mt-0.5 font-mono text-xl font-bold ${
                smoteLeak ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-accent-text)]'
              }`}
            >
              {shownF1}%{smoteLeak ? ' (Fake!)' : ''}
            </p>
          </div>
        </div>

        {/* Details */}
        <div className="mt-4 space-y-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
          <p className="text-[var(--color-text)]">
            <strong>How it works:</strong> {current.whenToUse}
          </p>
          <p className="text-[var(--color-text-muted)]">
            <strong className="text-[#d4904a]">Watch out:</strong>{' '}
            {smoteLeak
              ? 'Running SMOTE before splitting copied synthetic clones of the same 10 rare patients into BOTH Train and Validation, inflating F1 to a fake 98% while true unseen F1 stays stuck at 32%!'
              : current.trapWarning}
          </p>
        </div>
      </div>
    </div>
  );
}
