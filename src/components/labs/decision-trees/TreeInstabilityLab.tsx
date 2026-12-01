import { useMemo, useState } from 'react';
import { collectPartitions, LOAN_TRAIN, trainCartTree } from '@lib/utils/decisionTree';

const W = 680;
const H = 240;
const PAD = { top: 20, right: 24, bottom: 38, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function TreeInstabilityLab() {
  const [mode, setMode] = useState<'instability' | 'staircase'>('instability');
  const [flipped, setFlipped] = useState(false);

  const sx = (c: number) => Number((PAD.left + ((c - 500) / 300) * PW).toFixed(1));
  const sy = (inc: number) => Number((PAD.top + ((100 - inc) / 80) * PH).toFixed(1));

  // Flip 3 borderline loans to demonstrate high variance in a single greedy tree
  const activeRows = useMemo(() => {
    if (!flipped) return LOAN_TRAIN;
    const flipIds = new Set(['r8', 'r9', 'r10']);
    return LOAN_TRAIN.map((r) => (flipIds.has(r.id) ? { ...r, approved: !r.approved } : r));
  }, [flipped]);

  const tree = useMemo(() => trainCartTree(activeRows, 2), [activeRows]);
  const rects = useMemo(() => collectPartitions(tree), [tree]);

  // Diagonal staircase demo points
  const diagSteps = [
    { x1: 500, x2: 560, y: 82 },
    { x1: 560, x2: 620, y: 69 },
    { x1: 620, x2: 680, y: 56 },
    { x1: 680, x2: 740, y: 43 },
    { x1: 740, x2: 800, y: 30 },
  ];

  const rootRule = tree.feature === 'credit'
    ? `Root Question: Credit Score < ${tree.threshold}?`
    : `Root Question: Annual Income < £${tree.threshold}k?`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Two Weaknesses of a Single Decision Tree
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose tree limitation">
          <button
            type="button"
            aria-pressed={mode === 'instability'}
            onClick={() => setMode('instability')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'instability' ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            1. High-Variance Instability
          </button>
          <button
            type="button"
            aria-pressed={mode === 'staircase'}
            onClick={() => setMode('staircase')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'staircase' ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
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
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
            >
              {flipped ? 'Reset to Original 24 Loans' : 'Tweak Just 3 Borderline Loans'}
            </button>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Decision tree partition instability when a few borderline points change">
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
                  fill={r.approved ? '#4aaa80' : '#c45c5c'}
                  fillOpacity={0.2}
                  stroke="var(--color-text-subtle)"
                  strokeDasharray="4 2"
                />
              );
            })}
            {activeRows.map((p) => (
              <circle key={p.id} cx={sx(p.credit)} cy={sy(p.income)} r={5} fill={p.approved ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="1.6" />
            ))}
            <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
              Click "Tweak Just 3 Borderline Loans" to see the root fence jump from horizontal to vertical!
            </text>
          </svg>
        </div>
      ) : (
        <div className="px-4 pb-2 pt-3">
          <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Axis-aligned decision tree struggling to approximate a smooth diagonal line">
            {/* True smooth diagonal boundary */}
            <line x1={sx(500)} y1={sy(88)} x2={sx(800)} y2={sy(24)} stroke="#4aaa80" strokeWidth="2.5" strokeDasharray="6 4" />
            {/* Clunky staircase approximation */}
            {diagSteps.map((s, i) => (
              <g key={i}>
                <rect
                  x={sx(s.x1)}
                  y={PAD.top}
                  width={Number((sx(s.x2) - sx(s.x1)).toFixed(1))}
                  height={Number((sy(s.y) - PAD.top).toFixed(1))}
                  fill="#4aaa80"
                  fillOpacity={0.18}
                />
                <rect
                  x={sx(s.x1)}
                  y={sy(s.y)}
                  width={Number((sx(s.x2) - sx(s.x1)).toFixed(1))}
                  height={Number((PAD.top + PH - sy(s.y)).toFixed(1))}
                  fill="#c45c5c"
                  fillOpacity={0.16}
                />
                <line x1={sx(s.x1)} y1={sy(s.y)} x2={sx(s.x2)} y2={sy(s.y)} stroke="var(--color-accent)" strokeWidth="2.5" />
                {i < diagSteps.length - 1 && (
                  <line x1={sx(s.x2)} y1={sy(s.y)} x2={sx(s.x2)} y2={sy(diagSteps[i + 1].y)} stroke="var(--color-accent)" strokeWidth="2.5" />
                )}
              </g>
            ))}
            <text x={sx(520)} y={sy(93)} fontSize="10.5" fontWeight="600" fill="#4aaa80">Dashed line: True diagonal rule (Credit + Income)</text>
            <text x={sx(520)} y={sy(26)} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">Solid steps: Axis-aligned Decision Tree staircase</text>
            <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
              Because trees only cut straight horizontally or vertically, tilted rules force jagged staircases!
            </text>
          </svg>
        </div>
      )}

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'instability'
            ? flipped
              ? 'Look at the top banner: tweaking just 3 borderline rows flipped the greedy root split completely from Annual Income (£46k) to Credit Score (635), redrawing every single region below it! This extreme sensitivity is why practitioners rarely trust one tree alone and average hundreds inside a Random Forest.'
              : 'A single CART tree makes greedy top-down decisions. Because every downstream cut depends on the root split, tiny shifts in training data can produce a radically different tree.'
            : 'Because each node asks about one column at a time (X < c or Y < c), a single tree needs dozens of deep steps to approximate a clean diagonal relationship. Feature engineering (like ratios or sums) or averaging many trees fixes this neatly.'}
        </p>
      </div>
    </div>
  );
}
