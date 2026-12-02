import { useState } from 'react';

const W = 680;
const H = 266;

// Layer x-positions and node y-positions (8 hidden nodes per layer = 16 total hidden nodes)
const IN_NODES = [76, 132, 188];
const H1_NODES = [34, 62, 90, 118, 146, 174, 202, 230];
const H2_NODES = [34, 62, 90, 118, 146, 174, 202, 230];
const OUT_NODES = [104, 160];

const XS = [76, 252, 432, 604] as const;

// Deterministic masks for 5 training batches so SSR and Client match 100%.
// Each batch drops exact 4 of 8 per layer (8 of 16 = exact 50%) for Drop 50%,
// and exact 2 of 8 per layer (4 of 16 = exact 25%) for Drop 25%.
const MASKS_50: readonly [readonly number[], readonly number[]][] = [
  [[0, 2, 5, 7], [1, 3, 4, 6]],
  [[1, 3, 4, 6], [0, 2, 5, 7]],
  [[0, 1, 4, 7], [2, 3, 5, 6]],
  [[2, 3, 6, 7], [0, 1, 4, 5]],
  [[0, 3, 5, 6], [1, 2, 4, 7]],
];

const MASKS_25: readonly [readonly number[], readonly number[]][] = [
  [[1, 5], [2, 6]],
  [[0, 4], [1, 7]],
  [[2, 7], [0, 4]],
  [[3, 6], [3, 5]],
  [[1, 6], [0, 5]],
];

const TOTAL_HIDDEN = H1_NODES.length + H2_NODES.length;

export function DropoutMaskLab() {
  const [phase, setPhase] = useState<'train' | 'eval'>('train');
  const [rate, setRate] = useState<0 | 25 | 50>(50);
  const [batch, setBatch] = useState(0);
  const [switchedNotice, setSwitchedNotice] = useState(false);

  const droppedH1 = new Set<number>(
    phase === 'eval' || rate === 0
      ? []
      : rate === 50
        ? MASKS_50[batch][0]
        : MASKS_25[batch][0],
  );
  const droppedH2 = new Set<number>(
    phase === 'eval' || rate === 0
      ? []
      : rate === 50
        ? MASKS_50[batch][1]
        : MASKS_25[batch][1],
  );

  const droppedCount = droppedH1.size + droppedH2.size;
  const activeCount = TOTAL_HIDDEN - droppedCount;
  const activeRatio = activeCount / TOTAL_HIDDEN;
  const scaleFactor = phase === 'train' && rate > 0 ? (100 / (100 - rate)).toFixed(2) : '1.00';
  const isEval = phase === 'eval';

  const handleRateClick = (nextRate: 0 | 25 | 50) => {
    setRate(nextRate);
    if (phase === 'eval') {
      setPhase('train');
      setSwitchedNotice(true);
    } else {
      setSwitchedNotice(false);
    }
  };

  const handlePhaseClick = (nextPhase: 'train' | 'eval') => {
    setPhase(nextPhase);
    setSwitchedNotice(false);
  };

  const handleNextBatch = () => {
    setBatch((b) => (b + 1) % 5);
    setSwitchedNotice(false);
  };

  const modePrefix = switchedNotice
    ? `Switched back to Practice Mode (Batch #${batch + 1}) to preview Drop ${rate}%: `
    : '';

  const explain = isEval
    ? 'Real Match (Test Mode): Dropout turns OFF and all 16 hidden neurons step onto the field at 1.00x strength. Because Inverted Dropout already boosted the active players during practice, the team plays at the exact same overall loudness with zero extra rescaling!'
    : rate === 0
      ? `${modePrefix}Drop 0% in Practice Mode: all 16 hidden neurons stay on during every batch. Without benches, a few star neurons can memorize shortcuts while neighboring neurons coast (co-adaptation).`
      : `${modePrefix}Practice Batch #${batch + 1} with Drop ${rate}%: randomly benching ${droppedCount} of ${TOTAL_HIDDEN} hidden neurons (exact ${rate}%) forces every active neuron to carry its own weight. Inverted Dropout boosts the ${activeCount} active neurons by ${scaleFactor}x so total team loudness stays at 100%.`;

  const activeNodeColor = isEval ? 'var(--color-domain-4)' : 'var(--color-accent)';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: activeNodeColor }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Practice Benches (Dropout) vs. Full Team (Test Mode)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose practice or real match mode"
        >
          <button
            type="button"
            aria-pressed={phase === 'train'}
            onClick={() => handlePhaseClick('train')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              phase === 'train'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Practice Mode (Training)
          </button>
          <button
            type="button"
            aria-pressed={phase === 'eval'}
            onClick={() => handlePhaseClick('eval')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              phase === 'eval'
                ? 'bg-[var(--color-domain-4)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Real Match (Test Mode)
          </button>
        </div>
      </div>

      <div className="px-4 pb-3 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Neural network diagram illustrating randomly benched hidden neurons during practice versus all neurons active in real test mode"
        >
          {/* Mode badge inside diagram */}
          <rect
            x={16}
            y={10}
            width={212}
            height={22}
            rx={6}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-border-subtle)"
          />
          <circle cx={28} cy={21} r={4} fill={activeNodeColor} />
          <text x={38} y={24.5} fontSize="10" fontWeight="600" fill="var(--color-text)">
            {isEval
              ? 'Full Squad ON (1.00x Strength)'
              : rate === 0
                ? 'All 16 Active (No Benches)'
                : `Batch #${batch + 1}: Active Boosted ${scaleFactor}x`}
          </text>

          {/* Compact legend top-right */}
          <circle cx={506} cy={21} r={5} fill={activeNodeColor} />
          <text x={516} y={24.5} fontSize="10" fill="var(--color-text-muted)">
            Active
          </text>
          <circle
            cx={570}
            cy={21}
            r={5}
            fill="var(--color-bg)"
            stroke="var(--color-domain-6)"
            strokeWidth="1.6"
            strokeDasharray="2.5 1.8"
          />
          <text x={580} y={24.5} fontSize="10" fill="var(--color-text-muted)">
            Benched
          </text>

          {/* Wires In -> H1 */}
          {IN_NODES.map((y1, i) =>
            H1_NODES.map((y2, j) => {
              const off = droppedH1.has(j);
              return (
                <line
                  key={`w1-${i}-${j}`}
                  x1={XS[0]}
                  y1={y1}
                  x2={XS[1]}
                  y2={y2}
                  stroke={off ? 'var(--color-border-subtle)' : activeNodeColor}
                  strokeWidth={off ? '0.7' : '1.25'}
                  opacity={off ? 0.2 : 0.45}
                />
              );
            }),
          )}

          {/* Wires H1 -> H2 */}
          {H1_NODES.map((y1, i) =>
            H2_NODES.map((y2, j) => {
              const off = droppedH1.has(i) || droppedH2.has(j);
              return (
                <line
                  key={`w2-${i}-${j}`}
                  x1={XS[1]}
                  y1={y1}
                  x2={XS[2]}
                  y2={y2}
                  stroke={off ? 'var(--color-border-subtle)' : activeNodeColor}
                  strokeWidth={off ? '0.65' : '1.2'}
                  opacity={off ? 0.16 : 0.4}
                />
              );
            }),
          )}

          {/* Wires H2 -> Out */}
          {H2_NODES.map((y1, i) =>
            OUT_NODES.map((y2, j) => {
              const off = droppedH2.has(i);
              return (
                <line
                  key={`w3-${i}-${j}`}
                  x1={XS[2]}
                  y1={y1}
                  x2={XS[3]}
                  y2={y2}
                  stroke={off ? 'var(--color-border-subtle)' : 'var(--color-domain-4)'}
                  strokeWidth={off ? '0.7' : '1.35'}
                  opacity={off ? 0.2 : 0.55}
                />
              );
            }),
          )}

          {/* Input nodes */}
          {IN_NODES.map((y, i) => (
            <circle
              key={`in-${i}`}
              cx={XS[0]}
              cy={y}
              r={8.5}
              fill="var(--color-bg-elevated)"
              stroke="var(--color-text-muted)"
              strokeWidth="2"
            />
          ))}

          {/* H1 nodes */}
          {H1_NODES.map((y, i) => {
            const off = droppedH1.has(i);
            return (
              <g key={`h1-${i}`}>
                <circle
                  cx={XS[1]}
                  cy={y}
                  r={9}
                  fill={off ? 'var(--color-bg)' : activeNodeColor}
                  stroke={off ? 'var(--color-domain-6)' : 'var(--color-bg)'}
                  strokeWidth="2"
                  strokeDasharray={off ? '3 2' : undefined}
                />
                {off && (
                  <text
                    x={XS[1]}
                    y={y + 3.8}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="700"
                    fill="var(--color-domain-6)"
                  >
                    ×
                  </text>
                )}
              </g>
            );
          })}

          {/* H2 nodes */}
          {H2_NODES.map((y, i) => {
            const off = droppedH2.has(i);
            return (
              <g key={`h2-${i}`}>
                <circle
                  cx={XS[2]}
                  cy={y}
                  r={9}
                  fill={off ? 'var(--color-bg)' : activeNodeColor}
                  stroke={off ? 'var(--color-domain-6)' : 'var(--color-bg)'}
                  strokeWidth="2"
                  strokeDasharray={off ? '3 2' : undefined}
                />
                {off && (
                  <text
                    x={XS[2]}
                    y={y + 3.8}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="700"
                    fill="var(--color-domain-6)"
                  >
                    ×
                  </text>
                )}
              </g>
            );
          })}

          {/* Output nodes */}
          {OUT_NODES.map((y, i) => (
            <circle
              key={`out-${i}`}
              cx={XS[3]}
              cy={y}
              r={9.5}
              fill="var(--color-domain-4)"
              stroke="var(--color-bg)"
              strokeWidth="2"
            />
          ))}

          <text x={XS[0]} y={254} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
            Inputs (3)
          </text>
          <text x={XS[1]} y={254} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
            Hidden 1 ({H1_NODES.length - droppedH1.size}/{H1_NODES.length})
          </text>
          <text x={XS[2]} y={254} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
            Hidden 2 ({H2_NODES.length - droppedH2.size}/{H2_NODES.length})
          </text>
          <text x={XS[3]} y={254} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
            Outputs (2)
          </text>
        </svg>

        {/* Live Inverted Dropout Readout */}
        <div className="mt-3 grid grid-cols-1 gap-2 text-xs sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[11px] text-[var(--color-text-subtle)]">Active Hidden Neurons</span>
            <span className="font-mono font-semibold text-[var(--color-text)]">
              {activeCount} / {TOTAL_HIDDEN} ({Math.round(activeRatio * 100)}% playing)
            </span>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[11px] text-[var(--color-text-subtle)]">Active Volume Boost</span>
            <span className="font-mono font-semibold" style={{ color: activeNodeColor }}>
              {scaleFactor}x {isEval ? '(Test Mode)' : rate > 0 ? '(Inverted Dropout)' : '(No Boost)'}
            </span>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <span className="block text-[11px] text-[var(--color-text-subtle)]">Overall Team Loudness</span>
            <span className="font-mono font-semibold text-[var(--color-domain-4)]">
              100% (Steady Match)
            </span>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Choose practice dropout rate">
            <span className="mr-1 text-xs font-medium text-[var(--color-text-muted)]">Practice bench rate:</span>
            {([0, 25, 50] as const).map((r) => (
              <button
                key={r}
                type="button"
                aria-pressed={phase === 'train' && rate === r}
                onClick={() => handleRateClick(r)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
                  phase === 'train' && rate === r
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Drop {r}%
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={isEval || rate === 0}
            onClick={handleNextBatch}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            Draw Next Batch →
          </button>
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </div>
      </div>
    </div>
  );
}
