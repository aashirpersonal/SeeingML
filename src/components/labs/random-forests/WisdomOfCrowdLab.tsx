import { useMemo, useState } from 'react';
import { predictForestProb, RF_TEST, RF_TRAIN } from '@lib/utils/randomForest';

const W = 680;
const H = 290;
const PAD = { top: 18, right: 24, bottom: 48, left: 62 };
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
      ? `1 Single Tree (${grid.testAcc}% Unseen Test): blocky, jittery rectangular islands chase the two noisy outliers, hurting accuracy on nearby unseen Test customers.`
      : nTrees === 5
        ? `5 Trees Voting (${grid.testAcc}% Unseen Test): already smoother! Noisy outlier pockets shrink as neighboring trees outvote them.`
        : nTrees === 25
          ? `25 Trees Voting (${grid.testAcc}% Unseen Test): notice the soft shaded confidence gradient along the diagonal! Averaging many straight boxes magically creates a smooth diagonal boundary.`
          : `100 Trees Voting (${grid.testAcc}% Unseen Test): rock-solid stability. Adding even more trees never causes overfitting in a Random Forest: error wobble settles smoothly down without overfitting!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Watch 1 Jagged Tree Smooth Into a 100-Tree Forest
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose number of trees"
        >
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

      <div className="px-4 pb-3 pt-3">
        <div className="mb-2 text-xs text-[var(--color-text-muted)]">
          Step through <strong>1 Tree</strong> up to <strong>100 Trees</strong> to watch outlier islands vanish and unseen Test accuracy climb.
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Random forest decision probability surface with ${nTrees} trees`}
        >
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
                fill={isRetain ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                fillOpacity={strength}
              />
            );
          })}

          {/* Axis lines */}
          <line
            x1={PAD.left}
            y1={PAD.top}
            x2={PAD.left}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
            strokeWidth="1.2"
          />
          <line
            x1={PAD.left}
            y1={PAD.top + PH}
            x2={PAD.left + PW}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
            strokeWidth="1.2"
          />

          {/* X-axis ticks */}
          {[0, 50, 100].map((v) => (
            <g key={`xt-${v}`}>
              <line
                x1={sx(v)}
                y1={PAD.top + PH}
                x2={sx(v)}
                y2={PAD.top + PH + 5}
                stroke="var(--color-border)"
                strokeWidth="1.2"
              />
              <text
                x={sx(v)}
                y={PAD.top + PH + 17}
                textAnchor="middle"
                fontSize="10"
                fill="var(--color-text-subtle)"
              >
                {v === 0 ? 'Low' : v === 50 ? 'Mid' : 'High'}
              </text>
            </g>
          ))}

          {/* Y-axis ticks */}
          {[0, 50, 100].map((v) => (
            <g key={`yt-${v}`}>
              <line
                x1={PAD.left - 5}
                y1={sy(v)}
                x2={PAD.left}
                y2={sy(v)}
                stroke="var(--color-border)"
                strokeWidth="1.2"
              />
              <text
                x={PAD.left - 9}
                y={sy(v) + 3.5}
                textAnchor="end"
                fontSize="10"
                fill="var(--color-text-subtle)"
              >
                {v === 0 ? 'Low' : v === 50 ? 'Mid' : 'High'}
              </text>
            </g>
          ))}

          {/* Practice data: filled circles */}
          {RF_TRAIN.map((p) => (
            <circle
              key={p.id}
              cx={sx(p.tenure)}
              cy={sy(p.tickets)}
              r={4.8}
              fill={p.retained ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
              stroke="var(--color-bg)"
              strokeWidth="1.6"
            />
          ))}

          {/* Unseen Test data: hollow diamonds */}
          {RF_TEST.map((p) => {
            const cx = sx(p.tenure);
            const cy = sy(p.tickets);
            return (
              <polygon
                key={p.id}
                points={`${cx},${Number((cy - 5).toFixed(1))} ${Number((cx + 5).toFixed(1))},${cy} ${cx},${Number((cy + 5).toFixed(1))} ${Number((cx - 5).toFixed(1))},${cy}`}
                fill="none"
                stroke={p.retained ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                strokeWidth="2.2"
              />
            );
          })}

          {/* Crisp X and Y axis titles */}
          <text
            x={PAD.left + PW / 2}
            y={H - 10}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Customer Tenure (Longer Stay on Right)
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Support Friction (Higher Up)
          </text>
        </svg>

        {/* Crisp SVG Legend */}
        <div
          className="mt-2.5 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-[11px] text-[var(--color-text-muted)]"
          aria-label="Chart legend"
        >
          <span className="inline-flex items-center gap-1.5">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" rx="2" fill="var(--color-domain-4)" />
            </svg>
            <span>Stayed</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" rx="2" fill="var(--color-domain-6)" />
            </svg>
            <span>Left / Churned</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <circle cx="6" cy="6" r="4.5" fill="var(--color-text-muted)" />
            </svg>
            <span>Filled Circle = Practice</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <polygon points="6,1 11,6 6,11 1,6" fill="none" stroke="var(--color-text-muted)" strokeWidth="1.8" />
            </svg>
            <span>Hollow Diamond = Unseen Test</span>
          </span>
          <span className="text-[var(--color-text-subtle)]">Deeper color = stronger forest agreement</span>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-3 gap-2 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Trees Voting</span>
            <div className="mt-0.5 font-mono text-sm font-bold text-[var(--color-text)] sm:text-base">{nTrees}</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Practice Fit</span>
            <div className="mt-0.5 font-mono text-sm font-bold text-[var(--color-text)] sm:text-base">{grid.trainAcc}%</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Unseen Test</span>
            <div
              className={`mt-0.5 font-mono text-sm font-bold sm:text-base ${
                grid.testAcc >= 90 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-5)]'
              }`}
            >
              {grid.testAcc}% ({grid.testOk}/12)
            </div>
          </div>
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {feedback}
        </div>
      </div>
    </div>
  );
}
