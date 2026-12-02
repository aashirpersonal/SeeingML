import { useId, useState } from 'react';

const W = 680;
const H = 286;
const CX = 340;
const CY = 143;
const SCALE = 15;

const B1 = { x: 2, y: 1 };
const B2 = { x: -1, y: 2 };

const TARGETS = [
  { id: 'pin-a', label: 'Pin A [3, 4]', x: 3, y: 4, hint: 'Try a = 2, b = 1' },
  { id: 'pin-b', label: 'Pin B [-4, 3]', x: -4, y: 3, hint: 'Try a = -1, b = 2' },
  { id: 'pin-c', label: 'Pin C [4, -3]', x: 4, y: -3, hint: 'Try a = 1, b = -2' },
] as const;

function buildArrow(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  headLen = 9.5,
  headWidth = 4.2,
) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1) return null;

  const clampedLen = Math.min(headLen, len * 0.45);
  const clampedWidth = headWidth * (clampedLen / headLen);
  const ux = dx / len;
  const uy = dy / len;
  const px = -uy;
  const py = ux;

  const lineEndX = Number((x2 - ux * clampedLen * 0.72).toFixed(1));
  const lineEndY = Number((y2 - uy * clampedLen * 0.72).toFixed(1));
  const baseX = x2 - ux * clampedLen;
  const baseY = y2 - uy * clampedLen;

  const points = [
    `${x2.toFixed(1)},${y2.toFixed(1)}`,
    `${(baseX + px * clampedWidth).toFixed(1)},${(baseY + py * clampedWidth).toFixed(1)}`,
    `${(baseX - px * clampedWidth).toFixed(1)},${(baseY - py * clampedWidth).toFixed(1)}`,
  ].join(' ');

  return { lineEndX, lineEndY, points };
}

export function LinearCombinationLab() {
  const [a, setA] = useState(1);
  const [b, setB] = useState(1);
  const [targetIdx, setTargetIdx] = useState(0);
  const [solvedIds, setSolvedIds] = useState<string[]>([]);
  const aId = useId();
  const bId = useId();
  const clipId = useId();

  const target = TARGETS[targetIdx];

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const ab1 = { x: a * B1.x, y: a * B1.y };
  const res = { x: ab1.x + b * B2.x, y: ab1.y + b * B2.y };
  const hit = res.x === target.x && res.y === target.y;

  const updateDials = (nextA: number, nextB: number, nextTargetIdx = targetIdx) => {
    setA(nextA);
    setB(nextB);
    const nextX = nextA * B1.x + nextB * B2.x;
    const nextY = nextA * B1.y + nextB * B2.y;
    const activeTarget = TARGETS[nextTargetIdx];
    if (nextX === activeTarget.x && nextY === activeTarget.y) {
      setSolvedIds((prev) => (prev.includes(activeTarget.id) ? prev : [...prev, activeTarget.id]));
    }
  };

  const selectTarget = (idx: number) => {
    setTargetIdx(idx);
    const activeTarget = TARGETS[idx];
    if (res.x === activeTarget.x && res.y === activeTarget.y) {
      setSolvedIds((prev) => (prev.includes(activeTarget.id) ? prev : [...prev, activeTarget.id]));
    }
  };

  const b1Arrow = buildArrow(CX, CY, sx(B1.x), sy(B1.y), 9.5, 4.2);
  const b2Arrow = buildArrow(CX, CY, sx(B2.x), sy(B2.y), 9.5, 4.2);
  const stepAArrow = buildArrow(CX, CY, sx(ab1.x), sy(ab1.y), 8, 3.6);
  const stepBArrow = buildArrow(sx(ab1.x), sy(ab1.y), sx(res.x), sy(res.y), 8, 3.6);
  const resArrow = buildArrow(CX, CY, sx(res.x), sy(res.y), 10.5, 4.8);

  // Tilted basis lattice lines for visualizing the full 2D span
  const latticeA = [-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7];
  const latticeB = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6];

  const allSolved = solvedIds.length === TARGETS.length;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Linear Combinations &amp; Span (Reach Any Target Pin)
          </span>
        </div>

        <span
          className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            hit
              ? 'border-[var(--color-domain-4)]/35 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
              : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          {hit
            ? `TARGET HIT: [${res.x}, ${res.y}]`
            : `v = ${a}·b₁ + ${b}·b₂ = [${res.x}, ${res.y}]`}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Choose a target pin">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-muted)]">
              Target Pin:
            </span>
            {TARGETS.map((t, idx) => {
              const isSolved = solvedIds.includes(t.id);
              const isSelected = idx === targetIdx;
              return (
                <button
                  key={t.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => selectTarget(idx)}
                  className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                    isSelected
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : isSolved
                        ? 'border-[var(--color-domain-4)]/45 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)] hover:border-[var(--color-domain-4)]'
                        : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/60 hover:text-[var(--color-text)]'
                  }`}
                >
                  {isSolved ? '✓ ' : ''}
                  {t.label}
                </button>
              );
            })}
          </div>

          <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
            Pins hit: {solvedIds.length}/{TARGETS.length}
          </span>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Linear combination ${a} times [2, 1] plus ${b} times [-1, 2] equals [${res.x}, ${res.y}]`}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={14} y={10} width={W - 28} height={H - 20} rx={6} />
            </clipPath>
          </defs>

          {/* Faint tilted span lattice proving b1 and b2 tile the full 2D plane */}
          <g clipPath={`url(#${clipId})`}>
            {latticeB.map((k) => {
              const x1 = -10 * B1.x + k * B2.x;
              const y1 = -10 * B1.y + k * B2.y;
              const x2 = 10 * B1.x + k * B2.x;
              const y2 = 10 * B1.y + k * B2.y;
              return (
                <line
                  key={`lat-b-${k}`}
                  x1={sx(x1)}
                  y1={sy(y1)}
                  x2={sx(x2)}
                  y2={sy(y2)}
                  stroke="var(--color-domain-3)"
                  strokeOpacity={0.14}
                  strokeWidth="1"
                />
              );
            })}
            {latticeA.map((k) => {
              const x1 = k * B1.x - 8 * B2.x;
              const y1 = k * B1.y - 8 * B2.y;
              const x2 = k * B1.x + 8 * B2.x;
              const y2 = k * B1.y + 8 * B2.y;
              return (
                <line
                  key={`lat-a-${k}`}
                  x1={sx(x1)}
                  y1={sy(y1)}
                  x2={sx(x2)}
                  y2={sy(y2)}
                  stroke="var(--color-domain-4)"
                  strokeOpacity={0.14}
                  strokeWidth="1"
                />
              );
            })}
          </g>

          {/* Axes */}
          <line x1={20} x2={W - 20} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border)" strokeWidth="1.2" />
          <text x={W - 24} y={CY - 6} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            x
          </text>
          <text x={CX + 8} y={24} fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            y
          </text>

          {/* Tip-to-tail walk: a*b1 then + b*b2 */}
          {stepAArrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={stepAArrow.lineEndX}
                y2={stepAArrow.lineEndY}
                stroke="var(--color-domain-3)"
                strokeWidth="2.4"
                strokeDasharray="5 4"
              />
              <polygon points={stepAArrow.points} fill="var(--color-domain-3)" fillOpacity={0.85} />
            </g>
          )}
          {stepBArrow && (
            <g>
              <line
                x1={sx(ab1.x)}
                y1={sy(ab1.y)}
                x2={stepBArrow.lineEndX}
                y2={stepBArrow.lineEndY}
                stroke="var(--color-domain-4)"
                strokeWidth="2.4"
                strokeDasharray="5 4"
              />
              <polygon points={stepBArrow.points} fill="var(--color-domain-4)" fillOpacity={0.85} />
            </g>
          )}

          {/* Starter basis arrows b1 and b2 from origin with crisp arrowheads */}
          {b1Arrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={b1Arrow.lineEndX}
                y2={b1Arrow.lineEndY}
                stroke="var(--color-domain-3)"
                strokeWidth="2.8"
                strokeLinecap="round"
              />
              <polygon
                points={b1Arrow.points}
                fill="var(--color-domain-3)"
                stroke="var(--color-bg)"
                strokeWidth="0.9"
                strokeLinejoin="round"
              />
              <text
                x={Number((sx(B1.x) + 7).toFixed(1))}
                y={Number((sy(B1.y) + 12).toFixed(1))}
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-3)"
              >
                b₁
              </text>
            </g>
          )}
          {b2Arrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={b2Arrow.lineEndX}
                y2={b2Arrow.lineEndY}
                stroke="var(--color-domain-4)"
                strokeWidth="2.8"
                strokeLinecap="round"
              />
              <polygon
                points={b2Arrow.points}
                fill="var(--color-domain-4)"
                stroke="var(--color-bg)"
                strokeWidth="0.9"
                strokeLinejoin="round"
              />
              <text
                x={Number((sx(B2.x) - 18).toFixed(1))}
                y={Number((sy(B2.y) - 4).toFixed(1))}
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                b₂
              </text>
            </g>
          )}

          {/* Target pin */}
          <circle
            cx={sx(target.x)}
            cy={sy(target.y)}
            r={hit ? 14 : 11}
            fill={hit ? 'var(--color-domain-4)' : 'none'}
            fillOpacity={hit ? 0.16 : 0}
            stroke={hit ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
            strokeWidth="2"
            strokeDasharray={hit ? undefined : '3 2'}
          />
          <circle
            cx={sx(target.x)}
            cy={sy(target.y)}
            r={4}
            fill={hit ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
          />
          <text
            x={Number((sx(target.x) + (target.x >= 0 ? 15 : -15)).toFixed(1))}
            y={Number((sy(target.y) - 6).toFixed(1))}
            textAnchor={target.x >= 0 ? 'start' : 'end'}
            fontSize="11"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={hit ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
          >
            {target.label}
          </text>

          {/* Resulting linear combination vector */}
          {resArrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={resArrow.lineEndX}
                y2={resArrow.lineEndY}
                stroke="var(--color-accent)"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              <polygon
                points={resArrow.points}
                fill="var(--color-accent)"
                stroke="var(--color-bg)"
                strokeWidth="0.9"
                strokeLinejoin="round"
              />
            </g>
          )}
          <circle cx={CX} cy={CY} r={3.8} fill="var(--color-text)" />
          <circle
            cx={sx(res.x)}
            cy={sy(res.y)}
            r={5.5}
            fill={hit ? 'var(--color-domain-4)' : 'var(--color-accent)'}
            stroke="var(--color-bg)"
            strokeWidth="2"
          />

          {/* Compact legend card */}
          <rect
            x={16}
            y={14}
            width={220}
            height={60}
            rx={6}
            fill="var(--color-bg)"
            fillOpacity={0.9}
            stroke="var(--color-border-subtle)"
            strokeWidth="1"
          />
          <text x={26} y={31} fontSize="10.5" fontWeight="600" fill="var(--color-domain-3)">
            Teal b₁ = [2, 1] (× {a})
          </text>
          <text x={26} y={47} fontSize="10.5" fontWeight="600" fill="var(--color-domain-4)">
            Green b₂ = [-1, 2] (× {b})
          </text>
          <text x={26} y={63} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
            Result: v = [{res.x}, {res.y}]
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label htmlFor={aId} className="font-medium text-[var(--color-text)]">
                Steps along Teal Arrow (a)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-3)]">
                a = {a}
              </span>
            </div>
            <input
              id={aId}
              type="range"
              min={-3}
              max={3}
              step={1}
              value={a}
              onChange={(e) => updateDials(Number(e.target.value), b)}
              className="w-full cursor-pointer accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label htmlFor={bId} className="font-medium text-[var(--color-text)]">
                Steps along Green Arrow (b)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-4)]">
                b = {b}
              </span>
            </div>
            <input
              id={bId}
              type="range"
              min={-3}
              max={3}
              step={1}
              value={b}
              onChange={(e) => updateDials(a, Number(e.target.value))}
              className="w-full cursor-pointer accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {hit ? (
            <span>
              <strong className="text-[var(--color-domain-4)]">Bullseye!</strong> You reached{' '}
              <strong className="text-[var(--color-text)]">{target.label}</strong> using{' '}
              <strong className="font-mono text-[var(--color-text)]">
                {a}·b₁ + {b}·b₂
              </strong>
              .{' '}
              {allSolved
                ? 'You nailed all three pins! Because b₁ and b₂ point in genuinely distinct directions, their tilted grid tiles the entire 2D plane with one unique recipe per spot.'
                : 'Try picking another Target Pin above to see how the same two levers can reach anywhere on the map.'}
            </span>
          ) : a === 0 && b === 0 ? (
            <span>
              Both dials are at <strong className="font-mono text-[var(--color-text)]">0</strong>, so you are standing right at the origin{' '}
              <strong className="font-mono text-[var(--color-text)]">[0, 0]</strong>. Slide{' '}
              <strong className="text-[var(--color-domain-3)]">a</strong> and{' '}
              <strong className="text-[var(--color-domain-4)]">b</strong> ({target.hint}) to walk tip-to-tail onto{' '}
              <strong className="text-[var(--color-text)]">{target.label}</strong>.
            </span>
          ) : (
            <span>
              Currently at{' '}
              <strong className="font-mono text-[var(--color-text)]">
                [{res.x}, {res.y}]
              </strong>
              {a < 0 || b < 0
                ? ' (notice how a negative dial flips that arrow backward!). '
                : '. '}
              Follow the faint tilted lattice: any spot on the flat 2D map can be reached by dialing{' '}
              <strong className="text-[var(--color-domain-3)]">a</strong> and{' '}
              <strong className="text-[var(--color-domain-4)]">b</strong> ({target.hint} to land on{' '}
              <strong className="text-[var(--color-text)]">{target.label}</strong>). All reachable points together form their{' '}
              <strong className="text-[var(--color-text)]">Span</strong>.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
