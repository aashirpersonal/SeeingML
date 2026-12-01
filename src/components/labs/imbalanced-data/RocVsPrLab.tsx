import { useMemo, useState } from 'react';
import { buildRocAndPr, evaluateImbalanced } from '@lib/utils/imbalancedData';

const W = 310;
const H = 235;
const PAD = { top: 22, right: 18, bottom: 42, left: 46 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function RocVsPrLab() {
  const [prevalencePct, setPrevalencePct] = useState<50 | 10 | 2 | 1>(50);

  const { points, rocAuc, prAuc, baselinePr } = useMemo(
    () => buildRocAndPr(prevalencePct),
    [prevalencePct],
  );

  // Sample operating point at threshold = 0.50
  const op = useMemo(() => evaluateImbalanced(prevalencePct, 0.5, 1000, false), [prevalencePct]);

  const sx = (v: number) => PAD.left + v * PW;
  const sy = (v: number) => PAD.top + (1 - v) * PH;

  const rocPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.fpr).toFixed(1)},${sy(p.tpr).toFixed(1)}`)
    .join(' ');
  const prPath = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.tpr).toFixed(1)},${sy(p.precision).toFixed(1)}`)
    .join(' ');

  const reaction =
    prevalencePct === 50
      ? `On a balanced 50/50 dataset, BOTH curves look rosy (ROC-AUC ${rocAuc.toFixed(2)}, PR-AUC ${prAuc.toFixed(2)}). Now click "1% Rare" to watch what happens to the exact same model when disease becomes rare!`
      : prevalencePct <= 2
        ? `Watch closely! The ROC curve barely moved (still ${rocAuc.toFixed(2)} AUC!) because False Positive Rate divides by ${op.negatives} healthy people. Meanwhile, the Precision-Recall curve plunged to ${prAuc.toFixed(2)} PR-AUC, honestly revealing that at 50% cutoff, ${op.fp} false alarms drown out ${op.tp} true catches!`
        : `At ${prevalencePct}% prevalence, ROC-AUC stays frozen at ${rocAuc.toFixed(2)}, while PR-AUC drops to ${prAuc.toFixed(2)} to reflect the rising false-alarm burden (${op.fp} false alarms for ${op.tp} real catches).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why ROC Looks Rosy While PR Tells the Truth
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Select positive class prevalence">
          {([50, 10, 2, 1] as const).map((pct) => (
            <button
              key={pct}
              type="button"
              aria-pressed={prevalencePct === pct}
              onClick={() => setPrevalencePct(pct)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                prevalencePct === pct
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {pct}% {pct === 50 ? 'Balanced' : 'Rare'}
            </button>
          ))}
        </div>
      </div>

      {/* Side-by-side ROC & PR SVGs */}
      <div className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-2">
        {/* ROC Curve */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="font-semibold text-[var(--color-text)]">ROC Curve (Unchanged!)</span>
            <span className="font-mono font-bold text-[var(--color-accent-text)]">
              ROC-AUC: {rocAuc.toFixed(2)}
            </span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="ROC curve showing True Positive Rate versus False Positive Rate">
            {[0, 0.5, 1].map((v) => (
              <g key={v}>
                <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
                <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {v.toFixed(1)}
                </text>
                <text x={sx(v)} y={H - 20} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {v.toFixed(1)}
                </text>
              </g>
            ))}
            <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
              False Positive Rate (FPR)
            </text>

            {/* Random chance diagonal */}
            <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="var(--color-border)" strokeDasharray="4 4" />

            <path d={rocPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" />
            <circle cx={sx(op.fpr)} cy={sy(op.recall)} r={5.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="2" />
          </svg>
        </div>

        {/* Precision-Recall Curve */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="font-semibold text-[var(--color-text)]">Precision-Recall Curve (Honest)</span>
            <span
              className={`font-mono font-bold ${
                prAuc <= 0.45 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              PR-AUC: {prAuc.toFixed(2)}
            </span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="Precision-Recall curve reacting strongly to class rarity">
            {[0, 0.5, 1].map((v) => (
              <g key={v}>
                <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
                <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {v.toFixed(1)}
                </text>
                <text x={sx(v)} y={H - 20} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {v.toFixed(1)}
                </text>
              </g>
            ))}
            <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
              Recall (Fraction of Sick Patients Caught)
            </text>

            {/* Random baseline = prevalence */}
            <line
              x1={PAD.left}
              x2={PAD.left + PW}
              y1={sy(baselinePr)}
              y2={sy(baselinePr)}
              stroke="var(--color-border)"
              strokeDasharray="4 4"
            />
            <text x={PAD.left + 8} y={Math.max(PAD.top + 12, sy(baselinePr) - 6)} textAnchor="start" fontSize="9.5" fill="var(--color-text-subtle)">
              No-skill baseline ({prevalencePct}%)
            </text>

            <path
              d={prPath}
              fill="none"
              stroke={prAuc <= 0.45 ? '#c45c5c' : '#4aaa80'}
              strokeWidth="2.8"
            />
            <circle cx={sx(op.recall)} cy={sy(op.precision)} r={5.5} fill="#d4904a" stroke="var(--color-bg)" strokeWidth="2" />
          </svg>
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
