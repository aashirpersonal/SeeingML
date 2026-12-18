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
const H = 290;
const PAD = { top: 20, right: 24, bottom: 48, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function TreeDepthLab() {
  const [depth, setDepth] = useState<1 | 2 | 3 | 6>(1);

  const model = useMemo(() => {
    const tree = trainCartTree(LOAN_TRAIN, depth);
    const rects = collectPartitions(tree);
    const leaves = countLeaves(tree);
    const trainOk = LOAN_TRAIN.filter(
      (r) => predictCartTree(tree, r.credit, r.income) === r.approved,
    ).length;
    const testResults = LOAN_TEST.map((r) => {
      const predicted = predictCartTree(tree, r.credit, r.income);
      return {
        ...r,
        predicted,
        correct: predicted === r.approved,
      };
    });
    const testOk = testResults.filter((r) => r.correct).length;
    const testMissed = testResults.length - testOk;
    return {
      rects,
      leaves,
      testResults,
      trainAcc: Math.round((trainOk / LOAN_TRAIN.length) * 100),
      testAcc: Math.round((testOk / LOAN_TEST.length) * 100),
      trainOk,
      testOk,
      testMissed,
    };
  }, [depth]);

  const sx = (c: number) => Number((PAD.left + ((c - 500) / 300) * PW).toFixed(1));
  const sy = (inc: number) => Number((PAD.top + ((100 - inc) / 80) * PH).toFixed(1));

  const insight =
    depth === 1
      ? `Depth 1 (Decision Stump): asks only 1 straight question ("Annual Income >= £46k?"). Too blunt: ${model.testMissed} validation diamonds fail (ringed in coral) because high-income applicants with poor credit get approved by mistake (Underfitting).`
      : depth === 2
        ? `Depth 2: adds 1 Credit Score check on the upper half ("Credit Score >= 635?"). Validation accuracy hits ${model.testAcc}% (${model.testOk}/12) with just ${model.leaves} clean leaf boxes and zero outlier chasing!`
        : depth === 3
          ? `Depth 3 (Starting to Chase Noise): begins carving an extra slice around a single stray training outlier, causing ${model.testMissed} validation diamond${model.testMissed === 1 ? '' : 's'} (ringed in coral) to fail.`
          : `Depth 6 (Overfitted Slivers): reaches ${model.trainAcc}% Training accuracy (${model.trainOk}/24) by wrapping tiny trap boxes around noisy outlier dots, causing ${model.testMissed} validation diamonds sitting nearby (ringed in coral) to fail and pulling unseen accuracy down to ${model.testAcc}%!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Growing Tree Depth &amp; Watching Overfit Boxes Appear
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose max tree depth"
        >
          {([1, 2, 3, 6] as const).map((d) => (
            <button
              key={d}
              type="button"
              aria-pressed={depth === d}
              onClick={() => setDepth(d)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                depth === d
                  ? d === 6
                    ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                    : 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              Depth {d}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-[var(--color-text-muted)]">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
              Filled = Practice
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2.5 w-2.5 rotate-45 border-2 border-[var(--color-domain-4)] bg-[var(--color-bg)]"
                aria-hidden="true"
              />
              Hollow = Validation
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-3.5 w-3.5 rounded-full border-2 border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/20"
                aria-hidden="true"
              />
              Coral Ring = Missed validation
            </span>
          </div>

          <span
            className={`rounded border px-2 py-0.5 font-mono text-[11px] ${
              model.testMissed === 0
                ? 'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10 text-[var(--color-domain-4)]'
                : 'border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
            }`}
          >
            {model.testMissed === 0
              ? '0 validation errors'
              : `${model.testMissed} validation ${model.testMissed === 1 ? 'error' : 'errors'} ringed`}
          </span>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Decision tree rectangular partitions at depth ${depth}`}
        >
          {/* Partition boxes */}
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
                fill={r.approved ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                fillOpacity={0.2}
                stroke="var(--color-text-subtle)"
                strokeWidth="1"
                strokeDasharray="3 2"
              />
            );
          })}

          {/* Axis ticks */}
          {[500, 575, 650, 725, 800].map((c) => (
            <text
              key={c}
              x={sx(c)}
              y={PAD.top + PH + 16}
              textAnchor="middle"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {c}
            </text>
          ))}
          {[20, 40, 60, 80, 100].map((inc) => (
            <text
              key={inc}
              x={PAD.left - 8}
              y={sy(inc) + 4}
              textAnchor="end"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              £{inc}k
            </text>
          ))}

          {/* Plot frame */}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={PW}
            height={PH}
            fill="none"
            stroke="var(--color-border)"
            strokeWidth="1"
          />

          {/* Practice (training) filled circles */}
          {LOAN_TRAIN.map((p) => (
            <circle
              key={p.id}
              cx={sx(p.credit)}
              cy={sy(p.income)}
              r={4.8}
              fill={p.approved ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
          ))}

          {/* Validation hollow diamonds, with coral ring whenever misclassified */}
          {model.testResults.map((p) => {
            const cx = sx(p.credit);
            const cy = sy(p.income);
            return (
              <g key={p.id}>
                {!p.correct && (
                  <>
                    <circle cx={cx} cy={cy} r={11.5} fill="var(--color-domain-6)" fillOpacity={0.22} />
                    <circle
                      cx={cx}
                      cy={cy}
                      r={10.5}
                      fill="none"
                      stroke="var(--color-domain-6)"
                      strokeWidth="2.2"
                    />
                  </>
                )}
                <polygon
                  points={`${cx},${Number((cy - 5.2).toFixed(1))} ${Number((cx + 5.2).toFixed(1))},${cy} ${cx},${Number((cy + 5.2).toFixed(1))} ${Number((cx - 5.2).toFixed(1))},${cy}`}
                  fill="var(--color-bg)"
                  stroke={p.approved ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  strokeWidth="2.2"
                />
              </g>
            );
          })}

          {/* Crisp X/Y axis labels */}
          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Credit Score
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
            Annual Income
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-3 gap-2.5 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Leaf Boxes</span>
            <div className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">{model.leaves}</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Train Accuracy</span>
            <div className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">
              {model.trainAcc}% ({model.trainOk}/24)
            </div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Validation</span>
            <div
              className={`mt-0.5 font-mono text-base font-bold ${
                model.testAcc >= 90 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
              }`}
            >
              {model.testAcc}% ({model.testOk}/12)
            </div>
          </div>
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {insight}
        </div>
      </div>
    </div>
  );
}
