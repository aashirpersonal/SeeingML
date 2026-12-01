import { useState } from 'react';

const W = 680;
const H = 232;

// Layer x-positions and node y-positions
const IN_NODES = [66, 116, 166];
const H1_NODES = [36, 68, 100, 132, 164, 196];
const H2_NODES = [36, 68, 100, 132, 164, 196];
const OUT_NODES = [86, 146];

const XS = [80, 260, 440, 600] as const;

// Deterministic masks for 5 training batches so SSR and Client match 100%
const MASKS_50: readonly [readonly number[], readonly number[]][] = [
  [[0, 2, 5], [1, 3, 4]],
  [[1, 3, 4], [0, 2, 5]],
  [[0, 1, 4], [2, 3, 5]],
  [[2, 3, 5], [0, 1, 4]],
  [[0, 3, 5], [1, 2, 4]],
];

const MASKS_25: readonly [readonly number[], readonly number[]][] = [
  [[1], [4]],
  [[3], [0]],
  [[5], [2]],
  [[0], [3]],
  [[2], [5]],
];

export function DropoutMaskLab() {
  const [phase, setPhase] = useState<'train' | 'eval'>('train');
  const [rate, setRate] = useState<0 | 25 | 50>(50);
  const [batch, setBatch] = useState(0);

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

  const scaleFactor = phase === 'train' && rate > 0 ? (100 / (100 - rate)).toFixed(2) : '1.00';

  const explain =
    phase === 'eval'
      ? 'Inference / Test Mode (model.eval()): EVERY neuron switches back ON at full strength! Because training used Inverted Dropout (scaling active outputs by 1 / (1 - p)), the expected sum matches training seamlessly without any extra test-time scaling!'
      : rate === 0
        ? '0% Dropout: every neuron stays on during every batch. On small datasets, pairs of neurons can become lazy codependent buddies ("co-adaptation") that memorise training quirks instead of general features.'
        : `Training Batch #${batch + 1} with ${rate}% Dropout: randomly silencing ${droppedH1.size + droppedH2.size} of 12 hidden neurons forces EVERY surviving pathway to learn independent, robust clues (and scales surviving outputs by ${scaleFactor}x via Inverted Dropout).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Dropout in Training Mode vs. Full-Team Inference (model.eval)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose training or test mode">
          <button
            type="button"
            aria-pressed={phase === 'train'}
            onClick={() => setPhase('train')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              phase === 'train' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Training (model.train)
          </button>
          <button
            type="button"
            aria-pressed={phase === 'eval'}
            onClick={() => setPhase('eval')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              phase === 'eval' ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Test Time (model.eval)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Neural network diagram illustrating randomly silenced hidden neurons under Dropout">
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
                  stroke={off ? 'var(--color-border-subtle)' : 'var(--color-accent)'}
                  strokeWidth={off ? '0.8' : '1.3'}
                  opacity={off ? 0.2 : 0.48}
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
                  stroke={off ? 'var(--color-border-subtle)' : 'var(--color-accent)'}
                  strokeWidth={off ? '0.7' : '1.3'}
                  opacity={off ? 0.16 : 0.48}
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
                  stroke={off ? 'var(--color-border-subtle)' : '#4aaa80'}
                  strokeWidth={off ? '0.8' : '1.4'}
                  opacity={off ? 0.2 : 0.55}
                />
              );
            }),
          )}

          {/* Input nodes */}
          {IN_NODES.map((y, i) => (
            <circle key={`in-${i}`} cx={XS[0]} cy={y} r={9} fill="var(--color-bg-elevated)" stroke="var(--color-text-muted)" strokeWidth="2" />
          ))}

          {/* H1 nodes */}
          {H1_NODES.map((y, i) => {
            const off = droppedH1.has(i);
            return (
              <g key={`h1-${i}`}>
                <circle
                  cx={XS[1]}
                  cy={y}
                  r={10}
                  fill={off ? 'var(--color-bg)' : 'var(--color-accent)'}
                  stroke={off ? '#c45c5c' : 'var(--color-bg)'}
                  strokeWidth="2"
                  strokeDasharray={off ? '3 2' : undefined}
                />
                {off && (
                  <text x={XS[1]} y={y + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill="#c45c5c">×</text>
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
                  r={10}
                  fill={off ? 'var(--color-bg)' : 'var(--color-accent)'}
                  stroke={off ? '#c45c5c' : 'var(--color-bg)'}
                  strokeWidth="2"
                  strokeDasharray={off ? '3 2' : undefined}
                />
                {off && (
                  <text x={XS[2]} y={y + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill="#c45c5c">×</text>
                )}
              </g>
            );
          })}

          {/* Output nodes */}
          {OUT_NODES.map((y, i) => (
            <circle key={`out-${i}`} cx={XS[3]} cy={y} r={10} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
          ))}

          <text x={XS[0]} y={218} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">Inputs</text>
          <text x={XS[1]} y={218} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">Hidden 1</text>
          <text x={XS[2]} y={218} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">Hidden 2</text>
          <text x={XS[3]} y={218} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">Outputs</text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose dropout rate">
            {([0, 25, 50] as const).map((r) => (
              <button
                key={r}
                type="button"
                aria-pressed={rate === r}
                onClick={() => {
                  setRate(r);
                  setPhase('train');
                }}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                  rate === r
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
                }`}
              >
                p = {r}%
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={phase === 'eval' || rate === 0}
            onClick={() => setBatch((b) => (b + 1) % 5)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            Draw Next Training Batch →
          </button>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </p>
      </div>
    </div>
  );
}
