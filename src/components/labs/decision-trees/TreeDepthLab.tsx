import { useMemo, useState } from 'react';
import {
  collectPartitions,
  countLeaves,
  LOAN_TEST,
  LOAN_TRAIN,
  predictCartTree,
  trainCartTree,
} from '@lib/utils/decisionTree';

const W = 680;
const H = 264;
const PAD = { top: 20, right: 24, bottom: 40, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function TreeDepthLab() {
  const [depth, setDepth] = useState<1 | 2 | 3 | 6>(1);

  const model = useMemo(() => {
    const tree = trainCartTree(LOAN_TRAIN, depth);
    const rects = collectPartitions(tree);
    const leaves = countLeaves(tree);
    const trainOk = LOAN_TRAIN.filter((r) => predictCartTree(tree, r.credit, r.income) === r.approved).length;
    const testOk = LOAN_TEST.filter((r) => predictCartTree(tree, r.credit, r.income) === r.approved).length;
    return {
      rects,
      leaves,
      trainAcc: Math.round((trainOk / LOAN_TRAIN.length) * 100),
      testAcc: Math.round((testOk / LOAN_TEST.length) * 100),
      trainOk,
      testOk,
    };
  }, [depth]);

  const sx = (c: number) => Number((PAD.left + ((c - 500) / 300) * PW).toFixed(1));
  const sy = (inc: number) => Number((PAD.top + ((100 - inc) / 80) * PH).toFixed(1));

  const insight =
    depth === 1
      ? 'Depth 1 (Decision Stump): only 1 straight question ("Annual Income >= £46k?"). Too blunt: it approves high-income applicants with poor credit who actually default (Underfitting).'
      : depth === 2
        ? 'Depth 2 (Sweet Spot!): adds ONE Credit Score check on the upper half ("Credit Score >= 635?"). Unseen Test accuracy jumps to 100% (12/12) with just 3 clean rules and zero outlier chasing!'
        : depth === 3
          ? 'Depth 3 (Starting to Chase Noise): begins carving an extra slice around a single stray outlier dot, causing unseen Test accuracy to dip slightly.'
          : 'Depth 6 (Overfitted Slivers): reaches 100% Training accuracy (24/24) by wrapping tiny trap boxes around both noisy outlier dots, pulling unseen Test accuracy down to 83%!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Growing Tree Depth &amp; Watching Overfit Boxes Appear
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose max tree depth">
          {([1, 2, 3, 6] as const).map((d) => (
            <button
              key={d}
              type="button"
              aria-pressed={depth === d}
              onClick={() => setDepth(d)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                depth === d
                  ? d === 6
                    ? 'bg-[#c45c5c] text-white'
                    : 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Depth {d}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Decision tree rectangular partitions at depth ${depth}`}>
          {model.rects.map((r, idx) => {
            const x = sx(r.xMin);
            const y = sy(r.yMax);
            const w = Number((sx(r.xMax) - x).toFixed(1));
            const h = Number((sy(r.yMin) - y).toFixed(1));
            return (
              <rect
                key={idx}
                x={x}
                y={y}
                width={w}
                height={h}
                fill={r.approved ? '#4aaa80' : '#c45c5c'}
                fillOpacity={0.2}
                stroke="var(--color-text-subtle)"
                strokeWidth="1"
                strokeDasharray="3 2"
              />
            );
          })}

          {LOAN_TRAIN.map((p) => (
            <circle
              key={p.id}
              cx={sx(p.credit)}
              cy={sy(p.income)}
              r={5}
              fill={p.approved ? '#4aaa80' : '#c45c5c'}
              stroke="var(--color-bg)"
              strokeWidth="1.6"
            />
          ))}

          {/* Unseen Test diamonds */}
          {LOAN_TEST.map((p) => {
            const cx = sx(p.credit);
            const cy = sy(p.income);
            return (
              <polygon
                key={p.id}
                points={`${cx},${Number((cy - 5).toFixed(1))} ${Number((cx + 5).toFixed(1))},${cy} ${cx},${Number((cy + 5).toFixed(1))} ${Number((cx - 5).toFixed(1))},${cy}`}
                fill="none"
                stroke={p.approved ? '#4aaa80' : '#c45c5c'}
                strokeWidth="2"
              />
            );
          })}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Filled circles = Training Loans · Hollow diamonds = Unseen Test Loans · Dashed lines = Tree Cuts
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-3 gap-2.5 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Leaf Boxes</span>
            <p className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">{model.leaves}</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Train Accuracy</span>
            <p className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">
              {model.trainAcc}% ({model.trainOk}/24)
            </p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Unseen Test</span>
            <p className={`mt-0.5 font-mono text-base font-bold ${model.testAcc >= 90 ? 'text-[var(--color-domain-4)]' : 'text-[#d4904a]'}`}>
              {model.testAcc}% ({model.testOk}/12)
            </p>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {insight}
        </p>
      </div>
    </div>
  );
}
