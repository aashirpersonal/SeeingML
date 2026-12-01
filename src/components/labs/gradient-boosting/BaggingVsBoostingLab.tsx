import { useId, useMemo, useState } from 'react';

const W = 680;
const H = 230;
const PAD = { top: 24, right: 26, bottom: 40, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

function rfValErr(t: number): number {
  // Smoothly drops and plateaus (never overfits more trees!)
  return Number((18.5 + 19 * Math.exp(-t / 18)).toFixed(2));
}

function gbValErr(t: number): number {
  // Dives much lower (reduces bias!) until sweet spot ~42 trees, then rises if you forget early stopping
  const base = 11.4 + 27 * Math.exp(-t / 14);
  const overfit = t > 42 ? 0.0028 * (t - 42) * (t - 42) : 0;
  return Number((base + overfit).toFixed(2));
}

export function BaggingVsBoostingLab() {
  const [trees, setTrees] = useState(42);
  const sliderId = useId();

  const sx = (t: number) => Number((PAD.left + ((t - 1) / 99) * PW).toFixed(1));
  const sy = (err: number) => Number((PAD.top + ((42 - err) / 34) * PH).toFixed(1));

  const paths = useMemo(() => {
    const rf: string[] = [];
    const gb: string[] = [];
    for (let t = 1; t <= 100; t += 2) {
      rf.push(`${t === 1 ? 'M' : 'L'} ${sx(t)} ${sy(rfValErr(t))}`);
      gb.push(`${t === 1 ? 'M' : 'L'} ${sx(t)} ${sy(gbValErr(t))}`);
    }
    return { rf: rf.join(' '), gb: gb.join(' ') };
  }, []);

  const curRf = rfValErr(trees);
  const curGb = gbValErr(trees);

  const note =
    trees < 25
      ? 'Early rounds: both ensembles are rapidly dropping validation error as more trees join the team.'
      : trees <= 55
        ? 'Sweet Spot (~42 trees, Early Stopping): Gradient Boosting dives well below Random Forest by fixing systematic bias! This is where early_stopping_rounds automatically halts training.'
        : 'Past the Early Stopping point: Random Forest stays safely flat forever, whereas unconstrained Gradient Boosting begins chasing residual noise and creeps back upward!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Random Forest (Bagging) vs. Gradient Boosting + Early Stopping
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          RF Error: <strong className="text-[#4aadbd]">{curRf.toFixed(1)}</strong> · GB Error:{' '}
          <strong className="text-[var(--color-accent-text)]">{curGb.toFixed(1)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="Validation error curves comparing Random Forest plateau against Gradient Boosting early stopping U-curve">
          {[10, 20, 30, 40].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}%</text>
            </g>
          ))}
          {[1, 25, 50, 75, 100].map((t) => (
            <text key={t} x={sx(t)} y={H - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{t}</text>
          ))}

          {/* Optimal Early Stopping guide */}
          <line x1={sx(42)} x2={sx(42)} y1={PAD.top} y2={PAD.top + PH} stroke="#4aaa80" strokeDasharray="4 3" strokeWidth="1.4" />
          <text x={sx(42) + 6} y={PAD.top + 12} fontSize="10" fontWeight="600" fill="#4aaa80">Early Stopping Sweet Spot</text>

          <path d={paths.rf} fill="none" stroke="#4aadbd" strokeWidth="2.5" strokeLinecap="round" />
          <path d={paths.gb} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" strokeLinecap="round" />

          {/* Current probe */}
          <line x1={sx(trees)} x2={sx(trees)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-text-subtle)" strokeDasharray="2 2" />
          <circle cx={sx(trees)} cy={sy(curRf)} r={5.5} fill="#4aadbd" stroke="var(--color-bg)" strokeWidth="1.8" />
          <circle cx={sx(trees)} cy={sy(curGb)} r={5.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.8" />

          <text x={PAD.left + PW - 6} y={sy(19) - 8} textAnchor="end" fontSize="10.5" fontWeight="600" fill="#4aadbd">Random Forest (flat plateau)</text>
          <text x={PAD.left + PW - 6} y={sy(28) - 6} textAnchor="end" fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">Gradient Boosting (can overfit late)</text>
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Number of Trees Grown (n_estimators)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Inspect Ensemble Size (1 to 100 Trees)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">{trees} trees</span>
        </div>
        <input id={sliderId} type="range" min={1} max={100} step={1} value={trees} onChange={(e) => setTrees(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {note}
        </p>
      </div>
    </div>
  );
}
