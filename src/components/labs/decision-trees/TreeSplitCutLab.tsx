import { useId, useMemo, useState } from 'react';
import { evaluateSplit, LOAN_TRAIN } from '@lib/utils/decisionTree';

const W = 680;
const H = 276;
const PAD = { top: 22, right: 24, bottom: 42, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function TreeSplitCutLab() {
  const [feature, setFeature] = useState<'credit' | 'income'>('credit');
  const [creditCut, setCreditCut] = useState(585);
  const [incomeCut, setIncomeCut] = useState(55);
  const sliderId = useId();

  const threshold = feature === 'credit' ? creditCut : incomeCut;

  const sx = (c: number) => Number((PAD.left + ((c - 500) / 300) * PW).toFixed(1));
  const sy = (inc: number) => Number((PAD.top + ((100 - inc) / 80) * PH).toFixed(1));

  const split = useMemo(
    () => evaluateSplit(LOAN_TRAIN, feature, threshold),
    [feature, threshold],
  );

  // Best possible threshold for the currently chosen feature
  const best = useMemo(() => {
    let bestTh = feature === 'credit' ? 634 : 46;
    let bestGain = -1;
    const minV = feature === 'credit' ? 525 : 28;
    const maxV = feature === 'credit' ? 775 : 88;
    for (let v = minV; v <= maxV; v++) {
      const ev = evaluateSplit(LOAN_TRAIN, feature, v);
      if (ev.gain > bestGain) {
        bestGain = ev.gain;
        bestTh = v;
      }
    }
    return { th: bestTh, gain: bestGain };
  }, [feature]);

  const atBest = Math.abs(threshold - best.th) <= 4;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Slide a Decision Fence &amp; Maximise Purity Gain
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose split feature">
          <button
            type="button"
            aria-pressed={feature === 'credit'}
            onClick={() => setFeature('credit')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              feature === 'credit' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Cut by Credit Score
          </button>
          <button
            type="button"
            aria-pressed={feature === 'income'}
            onClick={() => setFeature('income')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              feature === 'income' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Cut by Income (£k)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="Loan applicant scatter plot with draggable split threshold fence">
          {/* Shaded split halves */}
          {feature === 'credit' ? (
            <>
              <rect x={PAD.left} y={PAD.top} width={Number((sx(threshold) - PAD.left).toFixed(1))} height={PH} fill="#c45c5c" fillOpacity={0.11} />
              <rect x={sx(threshold)} y={PAD.top} width={Number((PAD.left + PW - sx(threshold)).toFixed(1))} height={PH} fill="#4aaa80" fillOpacity={0.11} />
            </>
          ) : (
            <>
              <rect x={PAD.left} y={PAD.top} width={PW} height={Number((sy(threshold) - PAD.top).toFixed(1))} fill="#4aaa80" fillOpacity={0.11} />
              <rect x={PAD.left} y={sy(threshold)} width={PW} height={Number((PAD.top + PH - sy(threshold)).toFixed(1))} fill="#c45c5c" fillOpacity={0.11} />
            </>
          )}

          {/* Grid & axes */}
          {[500, 575, 650, 725, 800].map((c) => (
            <g key={c}>
              <line x1={sx(c)} x2={sx(c)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={sx(c)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{c}</text>
            </g>
          ))}
          {[20, 40, 60, 80, 100].map((inc) => (
            <g key={inc}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(inc)} y2={sy(inc)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(inc) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">£{inc}k</text>
            </g>
          ))}

          {/* Active split fence */}
          {feature === 'credit' ? (
            <line x1={sx(threshold)} x2={sx(threshold)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-accent)" strokeWidth="2.8" strokeDasharray="6 4" />
          ) : (
            <line x1={PAD.left} x2={PAD.left + PW} y1={sy(threshold)} y2={sy(threshold)} stroke="var(--color-accent)" strokeWidth="2.8" strokeDasharray="6 4" />
          )}

          {/* Data dots */}
          {LOAN_TRAIN.map((p) => (
            <circle
              key={p.id}
              cx={sx(p.credit)}
              cy={sy(p.income)}
              r={5.5}
              fill={p.approved ? '#4aaa80' : '#c45c5c'}
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />
          ))}

          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Credit Score (X) vs. Annual Income (Y) · Green = Approved · Coral = Rejected
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            {feature === 'credit'
              ? `Split Question: Is Credit Score < ${threshold}?`
              : `Split Question: Is Annual Income < £${threshold}k?`}
          </label>
          <button
            type="button"
            onClick={() => {
              if (feature === 'credit') setCreditCut(best.th);
              else setIncomeCut(best.th);
            }}
            className="min-h-[28px] cursor-pointer rounded border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-2.5 py-0.5 text-[11px] font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
          >
            Snap to Best CART Split ({feature === 'credit' ? best.th : `£${best.th}k`})
          </button>
        </div>

        <input
          id={sliderId}
          type="range"
          min={feature === 'credit' ? 525 : 28}
          max={feature === 'credit' ? 775 : 88}
          step={1}
          value={threshold}
          onChange={(e) => {
            const val = Number(e.target.value);
            if (feature === 'credit') setCreditCut(val);
            else setIncomeCut(val);
          }}
          className="w-full accent-[var(--color-accent)]"
        />

        <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-3 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Left / Lower Group ({split.left.length})
            </span>
            <p className="mt-1 font-mono font-semibold text-[var(--color-text)]">
              {split.leftApproved} Approved · {split.leftRejected} Rejected
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">Gini = {split.leftGini.toFixed(3)}</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Right / Upper Group ({split.right.length})
            </span>
            <p className="mt-1 font-mono font-semibold text-[var(--color-text)]">
              {split.rightApproved} Approved · {split.rightRejected} Rejected
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">Gini = {split.rightGini.toFixed(3)}</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-accent)]/40 bg-[var(--color-accent-subtle)] p-3">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
              Gini Impurity Reduction (Gain)
            </span>
            <p className="mt-1 font-mono text-base font-bold text-[var(--color-text)]">
              +{split.gain.toFixed(3)}
            </p>
            <p className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
              {split.parentGini.toFixed(2)} → {split.weightedGini.toFixed(3)}
            </p>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {atBest
            ? `Spot on! Around ${feature === 'credit' ? best.th : `£${best.th}k`}, this single question achieves the largest possible purity drop (+${split.gain.toFixed(3)}) for ${feature === 'credit' ? 'Credit Score' : 'Annual Income'}. Compare both columns to see which single fence separates Approved vs. Rejected most cleanly!`
            : `Keep sliding or click "Snap to Best CART Split". A CART decision tree tests every candidate threshold on every column and greedily picks whichever single fence makes the two resulting buckets purest.`}
        </p>
      </div>
    </div>
  );
}
