import { useId, useMemo, useState } from 'react';

const W = 680;
const H = 248;
const PAD = { top: 28, right: 24, bottom: 44, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

function rfValErr(t: number): number {
  return Number((18.5 + 19 * Math.exp(-t / 18)).toFixed(2));
}

function gbValErr(t: number): number {
  const base = 11.4 + 27 * Math.exp(-t / 14);
  const overfit = t > 42 ? 0.0042 * (t - 42) * (t - 42) : 0;
  return Number((base + overfit).toFixed(2));
}

const BEST_ROUND = Array.from({ length: 100 }, (_, i) => i + 1).reduce(
  (best, t) => gbValErr(t) < gbValErr(best) ? t : best,
);

export function BaggingVsBoostingLab() {
  const [trees, setTrees] = useState(10);
  const sliderId = useId();

  const sx = (t: number) => Number((PAD.left + ((t - 1) / 99) * PW).toFixed(1));
  const sy = (err: number) => Number((PAD.top + ((42 - err) / 34) * PH).toFixed(1));

  const paths = useMemo(() => {
    const rf: string[] = [];
    const gb: string[] = [];
    for (let t = 1; t <= 100; t++) {
      rf.push(`${t === 1 ? 'M' : 'L'} ${sx(t)} ${sy(rfValErr(t))}`);
      gb.push(`${t === 1 ? 'M' : 'L'} ${sx(t)} ${sy(gbValErr(t))}`);
    }
    return { rf: rf.join(' '), gb: gb.join(' ') };
  }, []);

  const curRf = rfValErr(trees);
  const curGb = gbValErr(trees);
  const treeWord = trees === 1 ? 'tree' : 'trees';

  const note =
    trees < BEST_ROUND
      ? 'Both validation curves fall here. Follow the boosting curve to the right. Where does adding trees start to hurt?'
      : trees === BEST_ROUND
        ? `At ${BEST_ROUND} trees the illustrated boosting curve reaches its lowest validation error (${curGb.toFixed(2)}%). Early stopping can keep this model if later rounds fail to improve it.`
        : `Boosting error is now ${curGb.toFixed(2)}%, up from ${gbValErr(BEST_ROUND).toFixed(2)}% at ${BEST_ROUND} trees. Choose the round on validation data and reserve separate data for the final evaluation.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Random Forest vs. Gradient Boosting + Early Stopping
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Random Forest: <strong className="text-[var(--color-domain-3)]">{curRf.toFixed(2)}%</strong> · Gradient Boosting:{' '}
          <strong className="text-[var(--color-accent-text)]">{curGb.toFixed(2)}%</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-[var(--color-text-muted)]">
          <span>
            <strong className="text-[var(--color-text)]">Illustrative curves.</strong> These shapes are examples. Drag to compare how validation error changes.
          </span>
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-4 rounded bg-[var(--color-domain-3)]" aria-hidden="true" />
              Random Forest
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-4 rounded bg-[var(--color-accent)]" aria-hidden="true" />
              Gradient Boosting
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-0.5 bg-[var(--color-domain-4)]" aria-hidden="true" />
              Best round ({BEST_ROUND})
            </span>
          </div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Illustrative validation error curves comparing Random Forest flat plateau against Gradient Boosting U-shaped curve"
        >
          {[10, 20, 30, 40].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}%
              </text>
            </g>
          ))}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Validation Error (%)
          </text>
          {[1, 25, 50, 75, 100].map((t) => (
            <text key={t} x={sx(t)} y={H - 22} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {t}
            </text>
          ))}

          {/* Optimal Early Stopping guide */}
          <line x1={sx(BEST_ROUND)} x2={sx(BEST_ROUND)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-domain-4)" strokeDasharray="4 3" strokeWidth="1.6" />
          <text x={sx(BEST_ROUND) + 6} y={PAD.top + 11} fontSize="10" fontWeight="600" fill="var(--color-domain-4)">
            Boosting minimum ({BEST_ROUND})
          </text>

          <path d={paths.rf} fill="none" stroke="var(--color-domain-3)" strokeWidth="2.6" strokeLinecap="round" />
          <path d={paths.gb} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" strokeLinecap="round" />

          {/* Current probe */}
          <line x1={sx(trees)} x2={sx(trees)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-text-subtle)" strokeDasharray="2 2" />
          <circle cx={sx(trees)} cy={sy(curRf)} r={5.5} fill="var(--color-domain-3)" stroke="var(--color-bg)" strokeWidth="1.8" />
          <circle cx={sx(trees)} cy={sy(curGb)} r={5.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.8" />

          <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Number of Trees
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Number of Trees (1 to 100)
          </label>
          <div className="flex items-center gap-2">
            <span className="font-mono text-[var(--color-accent-text)]">
              {trees} {treeWord}
            </span>
            <button
              type="button"
              onClick={() => setTrees(BEST_ROUND)}
              className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--color-domain-4)] transition-colors hover:border-[var(--color-domain-4)]"
            >
              Jump to best round ({BEST_ROUND})
            </button>
          </div>
        </div>
        <input
          id={sliderId}
          type="range"
          min={1}
          max={100}
          step={1}
          value={trees}
          onChange={(e) => setTrees(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {note}
        </div>
      </div>
    </div>
  );
}
