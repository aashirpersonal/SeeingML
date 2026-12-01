import { useId, useState } from 'react';

const W = 680;
const H = 250;
const CX = 340;
const CY = 128;
const SCALE = 20;

const B1 = { x: 2, y: 1 };
const B2 = { x: -1, y: 2 };

const TARGETS = [
  { id: 'pin-a', label: 'Pin A [3, 4]', x: 3, y: 4, hint: 'Try a = 2, b = 1' },
  { id: 'pin-b', label: 'Pin B [-4, 3]', x: -4, y: 3, hint: 'Try a = -1, b = 2' },
  { id: 'pin-c', label: 'Pin C [4, -3]', x: 4, y: -3, hint: 'Try a = 1, b = -2' },
] as const;

export function LinearCombinationLab() {
  const [a, setA] = useState(1);
  const [b, setB] = useState(1);
  const [targetIdx, setTargetIdx] = useState(0);
  const aId = useId();
  const bId = useId();

  const target = TARGETS[targetIdx];

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const ab1 = { x: a * B1.x, y: a * B1.y };
  const res = { x: ab1.x + b * B2.x, y: ab1.y + b * B2.y };
  const hit = res.x === target.x && res.y === target.y;

  // Tilted basis lattice lines for visualising the full 2D span
  const latticeA = [-4, -3, -2, -1, 0, 1, 2, 3, 4];
  const latticeB = [-3, -2, -1, 0, 1, 2, 3];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Linear Combinations &amp; Span (Reach Any Target Pin)
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            hit
              ? 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          {hit
            ? `TARGET HIT: [${res.x}, ${res.y}]`
            : `v = ${a}·b₁ + ${b}·b₂ = [${res.x}, ${res.y}]`}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
            Target Pin:
          </span>
          {TARGETS.map((t, idx) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTargetIdx(idx)}
              className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                idx === targetIdx
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Linear combination ${a} times [2, 1] plus ${b} times [-1, 2] equals [${res.x}, ${res.y}]`}
        >
          {/* Faint tilted span lattice proving b1 and b2 tile the full 2D plane */}
          {latticeB.map((k) => {
            const x1 = -5 * B1.x + k * B2.x;
            const y1 = -5 * B1.y + k * B2.y;
            const x2 = 5 * B1.x + k * B2.x;
            const y2 = 5 * B1.y + k * B2.y;
            return (
              <line
                key={`lat-b-${k}`}
                x1={sx(x1)}
                y1={sy(y1)}
                x2={sx(x2)}
                y2={sy(y2)}
                stroke="#4aadbd"
                strokeOpacity={0.14}
                strokeWidth="1"
              />
            );
          })}
          {latticeA.map((k) => {
            const x1 = k * B1.x - 4 * B2.x;
            const y1 = k * B1.y - 4 * B2.y;
            const x2 = k * B1.x + 4 * B2.x;
            const y2 = k * B1.y + 4 * B2.y;
            return (
              <line
                key={`lat-a-${k}`}
                x1={sx(x1)}
                y1={sy(y1)}
                x2={sx(x2)}
                y2={sy(y2)}
                stroke="#4aaa80"
                strokeOpacity={0.14}
                strokeWidth="1"
              />
            );
          })}

          {/* Axes */}
          <line x1={32} x2={W - 32} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border)" strokeWidth="1.2" />

          {/* Base vectors b1 and b2 from origin */}
          <line x1={CX} y1={CY} x2={sx(B1.x)} y2={sy(B1.y)} stroke="#4aadbd" strokeWidth="2" strokeOpacity={0.65} />
          <line x1={CX} y1={CY} x2={sx(B2.x)} y2={sy(B2.y)} stroke="#4aaa80" strokeWidth="2" strokeOpacity={0.65} />

          {/* Tip-to-tail walk: a*b1 then + b*b2 */}
          <line x1={CX} y1={CY} x2={sx(ab1.x)} y2={sy(ab1.y)} stroke="#4aadbd" strokeWidth="2.8" strokeDasharray="5 4" />
          <line x1={sx(ab1.x)} y1={sy(ab1.y)} x2={sx(res.x)} y2={sy(res.y)} stroke="#4aaa80" strokeWidth="2.8" strokeDasharray="5 4" />

          {/* Target pin */}
          <circle
            cx={sx(target.x)}
            cy={sy(target.y)}
            r={11}
            fill="none"
            stroke={hit ? '#4aaa80' : '#d97757'}
            strokeWidth="2"
            strokeDasharray="3 2"
          />
          <circle cx={sx(target.x)} cy={sy(target.y)} r={4} fill={hit ? '#4aaa80' : '#d97757'} />
          <text
            x={Number((sx(target.x) + (target.x >= 0 ? 14 : -14)).toFixed(1))}
            y={Number((sy(target.y) - 6).toFixed(1))}
            textAnchor={target.x >= 0 ? 'start' : 'end'}
            fontSize="11"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={hit ? '#4aaa80' : '#d97757'}
          >
            {target.label}
          </text>

          {/* Resulting linear combination vector */}
          <line x1={CX} y1={CY} x2={sx(res.x)} y2={sy(res.y)} stroke="var(--color-accent)" strokeWidth="3.2" strokeLinecap="round" />
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />
          <circle cx={sx(res.x)} cy={sy(res.y)} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />

          {/* Legend */}
          <text x={24} y={26} fontSize="10.5" fontWeight="600" fill="#4aadbd">b₁ = [2, 1] (scaled by a = {a})</text>
          <text x={24} y={42} fontSize="10.5" fontWeight="600" fill="#4aaa80">b₂ = [-1, 2] (scaled by b = {b})</text>
          <text x={24} y={58} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">Result: v = [{res.x}, {res.y}]</text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={aId} className="font-medium text-[var(--color-text)]">Multiplier a (along b₁ = [2, 1])</label>
              <span className="font-mono text-[#4aadbd]">{a}</span>
            </div>
            <input id={aId} type="range" min={-3} max={3} step={1} value={a} onChange={(e) => setA(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={bId} className="font-medium text-[var(--color-text)]">Multiplier b (along b₂ = [-1, 2])</label>
              <span className="font-mono text-[var(--color-domain-4)]">{b}</span>
            </div>
            <input id={bId} type="range" min={-3} max={3} step={1} value={b} onChange={(e) => setB(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {hit ? (
            <>
              <strong>Bullseye!</strong> You reached <strong>{target.label}</strong> using <strong>{a}·b₁ + {b}·b₂</strong>. Because b₁ and b₂ point in genuinely distinct directions, their tilted grid tiles the <strong>entire 2D plane</strong> (every possible target has one unique recipe).
            </>
          ) : (
            <>
              Currently at <strong>[{res.x}, {res.y}]</strong>. Notice the faint tilted lattice: any spot on the entire 2D map can be reached by dialing <strong>a</strong> and <strong>b</strong> ({target.hint} to land on {target.label}). The collection of all reachable points is the <strong>Span</strong> of b₁ and b₂.
            </>
          )}
        </p>
      </div>
    </div>
  );
}
