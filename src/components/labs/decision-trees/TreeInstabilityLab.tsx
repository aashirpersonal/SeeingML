import { useMemo, useState } from 'react';
import { collectPartitions, LOAN_TRAIN, trainCartTree } from '@lib/utils/decisionTree';

const W = 680;
const H = 290;
const PAD = { top: 20, right: 24, bottom: 48, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const FLIP_IDS = new Set(['r8', 'r9', 'r10']);

function diagonalBoundaryY(credit: number): number {
  return 88 - ((credit - 500) / 300) * 64;
}

const STAIR_SAMPLE = [
  { id: 'd1', credit: 525, income: 92 },
  { id: 'd2', credit: 525, income: 77 },
  { id: 'd3', credit: 560, income: 82 },
  { id: 'd4', credit: 592, income: 70 },
  { id: 'd5', credit: 620, income: 68 },
  { id: 'd6', credit: 635, income: 54 },
  { id: 'd7', credit: 665, income: 48 },
  { id: 'd8', credit: 690, income: 66 },
  { id: 'd9', credit: 720, income: 48 },
  { id: 'd10', credit: 740, income: 32 },
  { id: 'd11', credit: 760, income: 31 },
  { id: 'd12', credit: 775, income: 36 },
  { id: 'd13', credit: 540, income: 42 },
  { id: 'd14', credit: 585, income: 34 },
  { id: 'd15', credit: 645, income: 86 },
  { id: 'd16', credit: 760, income: 78 },
].map((pt) => ({
  ...pt,
  approved: pt.income >= diagonalBoundaryY(pt.credit),
}));

export function TreeInstabilityLab() {
  const [mode, setMode] = useState<'instability' | 'staircase'>('instability');
  const [flipped, setFlipped] = useState(false);
  const [stairDepth, setStairDepth] = useState<'shallow' | 'jagged'>('shallow');

  const sx = (c: number) => Number((PAD.left + ((c - 500) / 300) * PW).toFixed(1));
  const sy = (inc: number) => Number((PAD.top + ((100 - inc) / 80) * PH).toFixed(1));

  // Flip 3 borderline loans to demonstrate high sensitivity in a single tree
  const activeRows = useMemo(() => {
    if (!flipped) return LOAN_TRAIN;
    return LOAN_TRAIN.map((r) => (FLIP_IDS.has(r.id) ? { ...r, approved: !r.approved } : r));
  }, [flipped]);

  const tree = useMemo(() => trainCartTree(activeRows, 2), [activeRows]);
  const rects = useMemo(() => collectPartitions(tree), [tree]);

  // Staircase steps for Mode 2 (2 steps vs 6 steps)
  const diagSteps = useMemo(() => {
    const count = stairDepth === 'shallow' ? 2 : 6;
    const width = 300 / count;
    return Array.from({ length: count }, (_, i) => {
      const x1 = 500 + i * width;
      const x2 = x1 + width;
      const midX = (x1 + x2) / 2;
      return {
        x1,
        x2,
        y: Number(diagonalBoundaryY(midX).toFixed(2)),
      };
    });
  }, [stairDepth]);

  const stairEvaluated = useMemo(() => {
    return STAIR_SAMPLE.map((pt) => {
      const step =
        diagSteps.find((s) => pt.credit >= s.x1 && pt.credit < s.x2) ??
        diagSteps[diagSteps.length - 1];
      const predicted = pt.income >= step.y;
      return {
        ...pt,
        correct: predicted === pt.approved,
      };
    });
  }, [diagSteps]);

  const stairMisses = stairEvaluated.filter((pt) => !pt.correct).length;

  const rootRule =
    tree.feature === 'credit'
      ? `First Question: Credit Score < ${tree.threshold}? (Vertical Cut)`
      : `First Question: Annual Income < £${tree.threshold}k? (Horizontal Cut)`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Two Weaknesses of a Single Decision Tree
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose tree limitation"
        >
          <button
            type="button"
            aria-pressed={mode === 'instability'}
            onClick={() => setMode('instability')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'instability'
                ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Tiny Tweak Flips Whole Tree
          </button>
          <button
            type="button"
            aria-pressed={mode === 'staircase'}
            onClick={() => setMode('staircase')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'staircase'
                ? 'bg-[var(--color-domain-6)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Diagonal Staircase Trap
          </button>
        </div>
      </div>

      {mode === 'instability' ? (
        <div className="px-4 pb-2 pt-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 px-1">
            <span className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
              {rootRule}
            </span>
            <button
              type="button"
              onClick={() => setFlipped((f) => !f)}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-[var(--color-bg)]"
            >
              {flipped ? 'Reset to Original 24 Loans' : 'Tweak Just 3 Borderline Loans'}
            </button>
          </div>

          <div className="mb-2 flex flex-wrap items-center gap-3 px-1 text-[11px] text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
              Approved
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
              Rejected
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-3.5 w-3.5 rounded-full border-2 border-[var(--color-domain-5)] bg-[var(--color-domain-5)]/20"
                aria-hidden="true"
              />
              {flipped ? 'Amber Ring = 3 Flipped Borrowers' : 'Amber Ring = 3 Borderline Rows to Tweak'}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-accent)]"
                aria-hidden="true"
              />
              Root Cut
            </span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
            aria-label="Decision tree partition instability when three borderline borrowers change"
          >
            {/* Partition regions */}
            {rects.map((r, i) => {
              const x = sx(r.xMin);
              const y = sy(r.yMax);
              return (
                <rect
                  key={i}
                  x={x}
                  y={y}
                  width={Number((sx(r.xMax) - x).toFixed(1))}
                  height={Number((sy(r.yMin) - y).toFixed(1))}
                  fill={r.approved ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  fillOpacity={0.18}
                  stroke="var(--color-text-subtle)"
                  strokeDasharray="4 2"
                />
              );
            })}

            {/* Highlighted root fence */}
            {tree.feature === 'credit' && tree.threshold !== undefined ? (
              <line
                x1={sx(tree.threshold)}
                x2={sx(tree.threshold)}
                y1={PAD.top}
                y2={PAD.top + PH}
                stroke="var(--color-accent)"
                strokeWidth="2.8"
                strokeDasharray="6 4"
              />
            ) : tree.feature === 'income' && tree.threshold !== undefined ? (
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(tree.threshold)}
                y2={sy(tree.threshold)}
                stroke="var(--color-accent)"
                strokeWidth="2.8"
                strokeDasharray="6 4"
              />
            ) : null}

            {/* Axis ticks & frame */}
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
            <rect
              x={PAD.left}
              y={PAD.top}
              width={PW}
              height={PH}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1"
            />

            {/* Borrowers with prominent amber ring on the 3 tweaked dots (r8, r9, r10) */}
            {activeRows.map((p) => {
              const isTweaked = FLIP_IDS.has(p.id);
              const cx = sx(p.credit);
              const cy = sy(p.income);
              return (
                <g key={p.id}>
                  {isTweaked && (
                    <>
                      <circle
                        cx={cx}
                        cy={cy}
                        r={11.5}
                        fill="var(--color-domain-5)"
                        fillOpacity={flipped ? 0.28 : 0.16}
                      />
                      <circle
                        cx={cx}
                        cy={cy}
                        r={10.5}
                        fill="none"
                        stroke="var(--color-domain-5)"
                        strokeWidth={flipped ? '2.4' : '1.8'}
                        strokeDasharray={flipped ? undefined : '3 2'}
                      />
                    </>
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={5.2}
                    fill={p.approved ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                    stroke="var(--color-bg)"
                    strokeWidth="1.6"
                  />
                </g>
              );
            })}

            {/* Axis labels */}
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
      ) : (
        <div className="px-4 pb-2 pt-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="font-semibold text-[var(--color-text)]">Steps (Depth):</span>
              <span className="rounded border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-2 py-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                {diagSteps.length} steps · {stairMisses} corner {stairMisses === 1 ? 'miss' : 'misses'}
              </span>
            </div>

            <div
              className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
              role="group"
              aria-label="Choose staircase detail"
            >
              <button
                type="button"
                aria-pressed={stairDepth === 'shallow'}
                onClick={() => setStairDepth('shallow')}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  stairDepth === 'shallow'
                    ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Shallow 2-Step
              </button>
              <button
                type="button"
                aria-pressed={stairDepth === 'jagged'}
                onClick={() => setStairDepth('jagged')}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  stairDepth === 'jagged'
                    ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Jagged 6-Step
              </button>
            </div>
          </div>

          <div className="mb-2 flex flex-wrap items-center gap-3 px-1 text-[11px] text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
                aria-hidden="true"
              />
              True Diagonal Rule
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4 bg-[var(--color-accent)]" aria-hidden="true" />
              Tree Staircase Cuts
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-3.5 w-3.5 rounded-full border-2 border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/20"
                aria-hidden="true"
              />
              Coral Ring = Staircase Corner Error
            </span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
            aria-label={`Axis-aligned decision tree using ${diagSteps.length} staircase steps to approximate a smooth diagonal boundary`}
          >
            {/* Staircase shaded regions & solid steps */}
            {diagSteps.map((s, i) => (
              <g key={i}>
                <rect
                  x={sx(s.x1)}
                  y={PAD.top}
                  width={Number((sx(s.x2) - sx(s.x1)).toFixed(1))}
                  height={Number((sy(s.y) - PAD.top).toFixed(1))}
                  fill="var(--color-domain-4)"
                  fillOpacity={0.16}
                />
                <rect
                  x={sx(s.x1)}
                  y={sy(s.y)}
                  width={Number((sx(s.x2) - sx(s.x1)).toFixed(1))}
                  height={Number((PAD.top + PH - sy(s.y)).toFixed(1))}
                  fill="var(--color-domain-6)"
                  fillOpacity={0.14}
                />
                <line
                  x1={sx(s.x1)}
                  y1={sy(s.y)}
                  x2={sx(s.x2)}
                  y2={sy(s.y)}
                  stroke="var(--color-accent)"
                  strokeWidth="2.6"
                />
                {i < diagSteps.length - 1 && (
                  <line
                    x1={sx(s.x2)}
                    y1={sy(s.y)}
                    x2={sx(s.x2)}
                    y2={sy(diagSteps[i + 1].y)}
                    stroke="var(--color-accent)"
                    strokeWidth="2.6"
                  />
                )}
              </g>
            ))}

            {/* True smooth diagonal boundary */}
            <line
              x1={sx(500)}
              y1={sy(88)}
              x2={sx(800)}
              y2={sy(24)}
              stroke="var(--color-domain-4)"
              strokeWidth="2.4"
              strokeDasharray="6 4"
            />

            {/* Axis ticks & frame */}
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
            <rect
              x={PAD.left}
              y={PAD.top}
              width={PW}
              height={PH}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1"
            />

            {/* Sample borrowers along the diagonal rule */}
            {stairEvaluated.map((pt) => {
              const cx = sx(pt.credit);
              const cy = sy(pt.income);
              return (
                <g key={pt.id}>
                  {!pt.correct && (
                    <>
                      <circle cx={cx} cy={cy} r={10.5} fill="var(--color-domain-6)" fillOpacity={0.22} />
                      <circle cx={cx} cy={cy} r={9.5} fill="none" stroke="var(--color-domain-6)" strokeWidth="2" />
                    </>
                  )}
                  <circle
                    cx={cx}
                    cy={cy}
                    r={4.8}
                    fill={pt.approved ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                    stroke="var(--color-bg)"
                    strokeWidth="1.5"
                  />
                </g>
              );
            })}

            {/* Axis labels */}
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
      )}

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'instability'
            ? flipped
              ? 'Look at the 3 amber-ringed dots in the bottom right: changing just 3 borderline rows flipped the very first question from horizontal (Annual Income < £46k) to vertical (Credit Score < 635), redrawing every region underneath! This instability (high variance) is why practitioners rarely trust one tree alone and average hundreds inside a Random Forest.'
              : 'A single decision tree builds its flowchart greedily from the top down. Click "Tweak Just 3 Borderline Loans" above to flip the 3 amber-ringed dots in the bottom right and watch the entire root fence jump!'
            : stairDepth === 'shallow'
              ? `With only 2 flat steps, a tree restricted to straight horizontal and vertical cuts leaves big triangular corner errors along a tilted rule (${stairMisses} borrowers missed, ringed in coral). Switch to "Jagged 6-Step" to see what happens when the tree adds deeper cuts!`
              : `Even after tripling to 6 jagged steps, the staircase still misses ${stairMisses} corner borrowers right beside one clean diagonal line (and risks overfitting real data). Combining columns into a single ratio or sum, or averaging many trees in a forest, fixes this cleanly.`}
        </div>
      </div>
    </div>
  );
}
