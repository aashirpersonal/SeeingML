import { useMemo, useState } from 'react';
import { predictForestProb, RF_TEST, RF_TRAIN } from '@lib/utils/randomForest';

const W = 680;
const H = 260;
const PAD = { top: 20, right: 24, bottom: 40, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const COLS = 24;
const ROWS = 12;

export function WisdomOfCrowdLab() {
  const [nTrees, setNTrees] = useState<1 | 5 | 25 | 100>(1);

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const grid = useMemo(() => {
    const cw = PW / COLS;
    const ch = PH / ROWS;
    const cells: Array<{ x: number; y: number; w: number; h: number; prob: number }> = [];
    for (let r = 0; r < ROWS; r++) {
      const tickets = 100 - ((r + 0.5) / ROWS) * 100;
      for (let c = 0; c < COLS; c++) {
        const tenure = ((c + 0.5) / COLS) * 100;
        const prob = predictForestProb(nTrees, tenure, tickets);
        cells.push({
          x: Number((PAD.left + c * cw).toFixed(1)),
          y: Number((PAD.top + r * ch).toFixed(1)),
          w: Number((cw + 0.6).toFixed(1)),
          h: Number((ch + 0.6).toFixed(1)),
          prob,
        });
      }
    }
    const trainOk = RF_TRAIN.filter((row) => (predictForestProb(nTrees, row.tenure, row.tickets) >= 0.5) === row.retained).length;
    const testOk = RF_TEST.filter((row) => (predictForestProb(nTrees, row.tenure, row.tickets) >= 0.5) === row.retained).length;
    return {
      cells,
      trainAcc: Math.round((trainOk / RF_TRAIN.length) * 100),
      testAcc: Math.round((testOk / RF_TEST.length) * 100),
      testOk,
    };
  }, [nTrees]);

  const feedback =
    nTrees === 1
      ? '1 Single Tree: blocky, jittery rectangular islands chase the two noisy outliers, hurting unseen Test accuracy.'
      : nTrees === 5
        ? '5 Trees Voting: already smoother! Noisy outlier pockets shrink as neighbouring trees disagree with them.'
        : nTrees === 25
          ? '25 Trees Voting: notice the soft shaded confidence gradient along the diagonal! Averaging many straight boxes magically creates a smooth diagonal boundary.'
          : '100 Trees Voting: rock-solid stability. Adding even more trees never causes overfitting in a Random Forest: variance simply settles smoothly toward its floor!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Watch 1 Jagged Tree Smooth Into a 100-Tree Forest
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose number of trees">
          {([1, 5, 25, 100] as const).map((n) => (
            <button
              key={n}
              type="button"
              aria-pressed={nTrees === n}
              onClick={() => setNTrees(n)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                nTrees === n ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {n === 1 ? '1 Tree' : `${n} Trees`}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Random forest decision probability surface with ${nTrees} trees`}>
          {grid.cells.map((c, idx) => {
            const isRetain = c.prob >= 0.5;
            const strength = Number((Math.abs(c.prob - 0.5) * 0.65 + 0.06).toFixed(2));
            return (
              <rect
                key={idx}
                x={c.x}
                y={c.y}
                width={c.w}
                height={c.h}
                fill={isRetain ? '#4aaa80' : '#c45c5c'}
                fillOpacity={strength}
              />
            );
          })}

          {RF_TRAIN.map((p) => (
            <circle key={p.id} cx={sx(p.tenure)} cy={sy(p.tickets)} r={4.8} fill={p.retained ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="1.6" />
          ))}

          {RF_TEST.map((p) => {
            const cx = sx(p.tenure);
            const cy = sy(p.tickets);
            return (
              <polygon
                key={p.id}
                points={`${cx},${Number((cy - 4.8).toFixed(1))} ${Number((cx + 4.8).toFixed(1))},${cy} ${cx},${Number((cy + 4.8).toFixed(1))} ${Number((cx - 4.8).toFixed(1))},${cy}`}
                fill="none"
                stroke={p.retained ? '#4aaa80' : '#c45c5c'}
                strokeWidth="2"
              />
            );
          })}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Customer Tenure (X) vs. Support Friction (Y) · Deeper Colour = Stronger Forest Agreement
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-3 gap-2.5 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Trees Voting</span>
            <p className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">{nTrees}</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Train Fit</span>
            <p className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">{grid.trainAcc}%</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Unseen Test</span>
            <p className={`mt-0.5 font-mono text-base font-bold ${grid.testAcc >= 90 ? 'text-[var(--color-domain-4)]' : 'text-[#d4904a]'}`}>
              {grid.testAcc}% ({grid.testOk}/12)
            </p>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {feedback}
        </p>
      </div>
    </div>
  );
}
