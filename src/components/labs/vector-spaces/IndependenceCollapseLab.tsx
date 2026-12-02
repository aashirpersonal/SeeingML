import { useId, useState } from 'react';

const W = 680;
const H = 264;
const CX = 340;
const CY = 132;
const SCALE = 18;

type RegimeKey = 'dependent' | 'near-dependent' | 'independent';

interface RegimeConfig {
  label: string;
  b1: { x: number; y: number };
  b2: { x: number; y: number };
  b1LabelOffset: { dx: number; dy: number };
  b2LabelOffset: { dx: number; dy: number };
  area: number;
  isCollapsed: boolean;
  statusBadge: string;
  headline: string;
  explanation: string;
}

const REGIME_ORDER: RegimeKey[] = ['dependent', 'near-dependent', 'independent'];

const REGIMES: Record<RegimeKey, RegimeConfig> = {
  dependent: {
    label: 'Same Line (Trapped on Rail!)',
    b1: { x: 2, y: 1 },
    b2: { x: 4, y: 2 },
    b1LabelOffset: { dx: -8, dy: -12 },
    b2LabelOffset: { dx: 10, dy: 14 },
    area: 0.0,
    isCollapsed: true,
    statusBadge: '1 Direction Only (Trapped on Rail)',
    headline: 'Linearly Dependent (Redundant)',
    explanation:
      'Green arrow b₂ = 2·b₁ points along the exact same diagonal line as teal arrow b₁, adding zero fresh direction. No matter how you dial a and b, your cursor stays glued to the red track and can never reach [-3, 3]. This is why duplicate columns (like Distance_km and Distance_miles) confuse linear regression: infinitely many weight splits give identical answers.',
  },
  'near-dependent': {
    label: 'Almost Parallel (Wobbly!)',
    b1: { x: 2, y: 1 },
    b2: { x: 3.4, y: 2.1 },
    b1LabelOffset: { dx: 8, dy: 14 },
    b2LabelOffset: { dx: -8, dy: -11 },
    area: 0.8,
    isCollapsed: false,
    statusBadge: '2 Squeezed Directions (Wobbly)',
    headline: 'Nearly Dependent (Multicollinearity)',
    explanation:
      'Green arrow b₂ is almost parallel to teal arrow b₁, leaving a razor-thin shaded parallelogram (area = 0.8). You can technically reach [-3, 3], yet tiny measurement noise causes regression weights to swing wildly between the two nearly identical columns.',
  },
  independent: {
    label: '2 Fresh Directions (Full Map)',
    b1: { x: 2, y: 1 },
    b2: { x: -1, y: 2 },
    b1LabelOffset: { dx: 8, dy: 12 },
    b2LabelOffset: { dx: -16, dy: -4 },
    area: 5.0,
    isCollapsed: false,
    statusBadge: '2 Independent Directions (Full Map)',
    headline: 'Linearly Independent (Clean Basis)',
    explanation:
      'Teal b₁ and green b₂ point in genuinely separate directions, opening a wide parallelogram (area = 5.0). Every point on the 2D sheet, including [-3, 3], has one clean, unique recipe so regression finds stable weights.',
  },
};

function buildArrow(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  headLen = 10,
  headWidth = 4.6,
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

export function IndependenceCollapseLab() {
  const [regime, setRegime] = useState<RegimeKey>('dependent');
  const [a, setA] = useState(1);
  const [b, setB] = useState(-1);
  const aId = useId();
  const bId = useId();

  const cfg = REGIMES[regime];
  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const res = {
    x: Number((a * cfg.b1.x + b * cfg.b2.x).toFixed(1)),
    y: Number((a * cfg.b1.y + b * cfg.b2.y).toFixed(1)),
  };

  const b1Arrow = buildArrow(CX, CY, sx(cfg.b1.x), sy(cfg.b1.y), 10, 4.6);
  const b2Arrow = buildArrow(CX, CY, sx(cfg.b2.x), sy(cfg.b2.y), 10, 4.6);
  const resArrow = buildArrow(CX, CY, sx(res.x), sy(res.y), 8.5, 3.8);

  // Parallelogram corners formed by b1 and b2
  const polyPoints = `${sx(0)},${sy(0)} ${sx(cfg.b1.x)},${sy(cfg.b1.y)} ${sx(cfg.b1.x + cfg.b2.x)},${sy(cfg.b1.y + cfg.b2.y)} ${sx(cfg.b2.x)},${sy(cfg.b2.y)}`;

  const badgeTone =
    regime === 'dependent'
      ? 'border-[var(--color-domain-6)]/35 bg-[var(--color-domain-6)]/15 text-[var(--color-domain-6)]'
      : regime === 'near-dependent'
        ? 'border-[var(--color-domain-5)]/35 bg-[var(--color-warning-subtle)] text-[var(--color-domain-5)]'
        : 'border-[var(--color-domain-4)]/35 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Linear Independence vs. Redundant Arrows
          </span>
        </div>

        <span className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${badgeTone}`}>
          {cfg.statusBadge}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2" role="group" aria-label="Choose arrow relationship">
          {REGIME_ORDER.map((key) => {
            const isSelected = regime === key;
            return (
              <button
                key={key}
                type="button"
                aria-pressed={isSelected}
                onClick={() => setRegime(key)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
                  isSelected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/60 hover:text-[var(--color-text)]'
                }`}
              >
                {REGIMES[key].label}
              </button>
            );
          })}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Span visualization showing ${cfg.label} with shaded parallelogram area ${cfg.area.toFixed(1)}`}
        >
          {/* Full-plane tint when arrows open a 2D sheet */}
          {!cfg.isCollapsed && (
            <rect
              x={16}
              y={12}
              width={W - 32}
              height={H - 24}
              rx={8}
              fill={regime === 'independent' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
              fillOpacity={0.07}
            />
          )}

          {/* Collapsed 1D rail when b2 = 2 * b1 */}
          {cfg.isCollapsed && (
            <line
              x1={sx(-15)}
              y1={sy(-7.5)}
              x2={sx(15)}
              y2={sy(7.5)}
              stroke="var(--color-domain-6)"
              strokeWidth="4.5"
              strokeOpacity={0.35}
              strokeDasharray="7 5"
            />
          )}

          {/* Axes */}
          <line x1={20} x2={W - 20} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border)" strokeWidth="1.2" />
          <text x={W - 24} y={CY - 6} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            x
          </text>
          <text x={CX + 8} y={24} fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            y
          </text>

          {/* Shaded parallelogram spanned by b1 and b2 */}
          {cfg.area > 0 && (
            <polygon
              points={polyPoints}
              fill={regime === 'independent' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
              fillOpacity={0.24}
              stroke={regime === 'independent' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
              strokeWidth="1.5"
            />
          )}

          {/* Test spot [-3, 3] outside the collapsed 1D rail */}
          <circle
            cx={sx(-3)}
            cy={sy(3)}
            r={6.5}
            fill="none"
            stroke={cfg.isCollapsed ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
            strokeWidth="2"
          />
          <circle
            cx={sx(-3)}
            cy={sy(3)}
            r={2.5}
            fill={cfg.isCollapsed ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
          />
          <text
            x={sx(-3)}
            y={Number((sy(3) - 13).toFixed(1))}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={cfg.isCollapsed ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
          >
            {cfg.isCollapsed ? '[-3, 3] Unreachable!' : '[-3, 3] Reachable'}
          </text>

          {/* Green arrow b2 drawn first with crisp arrowhead */}
          {b2Arrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={b2Arrow.lineEndX}
                y2={b2Arrow.lineEndY}
                stroke="var(--color-domain-4)"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              <polygon
                points={b2Arrow.points}
                fill="var(--color-domain-4)"
                stroke="var(--color-bg)"
                strokeWidth="1"
                strokeLinejoin="round"
              />
              <text
                x={Number((sx(cfg.b2.x) + cfg.b2LabelOffset.dx).toFixed(1))}
                y={Number((sy(cfg.b2.y) + cfg.b2LabelOffset.dy).toFixed(1))}
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                b₂
              </text>
            </g>
          )}

          {/* Teal arrow b1 drawn on top with crisp outlined arrowhead so overlap is obvious */}
          {b1Arrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={b1Arrow.lineEndX}
                y2={b1Arrow.lineEndY}
                stroke="var(--color-domain-3)"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              <polygon
                points={b1Arrow.points}
                fill="var(--color-domain-3)"
                stroke="var(--color-bg)"
                strokeWidth="1.2"
                strokeLinejoin="round"
              />
              <text
                x={Number((sx(cfg.b1.x) + cfg.b1LabelOffset.dx).toFixed(1))}
                y={Number((sy(cfg.b1.y) + cfg.b1LabelOffset.dy).toFixed(1))}
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-3)"
              >
                b₁
              </text>
            </g>
          )}

          {/* Resulting cursor position a*b1 + b*b2 */}
          {resArrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={resArrow.lineEndX}
                y2={resArrow.lineEndY}
                stroke="var(--color-accent)"
                strokeWidth="2.4"
                strokeDasharray="4 3"
              />
              <polygon points={resArrow.points} fill="var(--color-accent)" fillOpacity={0.9} />
            </g>
          )}
          <circle cx={sx(res.x)} cy={sy(res.y)} r={5.8} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Compact legend card */}
          <rect
            x={16}
            y={14}
            width={196}
            height={60}
            rx={6}
            fill="var(--color-bg)"
            fillOpacity={0.92}
            stroke="var(--color-border-subtle)"
            strokeWidth="1"
          />
          <text x={26} y={31} fontSize="10.5" fontWeight="600" fill="var(--color-domain-3)">
            Teal b₁ = [{cfg.b1.x}, {cfg.b1.y}]
          </text>
          <text x={26} y={47} fontSize="10.5" fontWeight="600" fill="var(--color-domain-4)">
            Green b₂ = [{cfg.b2.x}, {cfg.b2.y}]
          </text>
          <text
            x={26}
            y={63}
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill={
              cfg.area === 0
                ? 'var(--color-domain-6)'
                : regime === 'near-dependent'
                  ? 'var(--color-domain-5)'
                  : 'var(--color-domain-4)'
            }
          >
            Parallelogram Area = {cfg.area.toFixed(1)}
          </text>
        </svg>

        <div className="mt-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-1.5 text-[11px] text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Reading the shaded shape:</strong> Area &gt; 0 means your two arrows span the whole flat sheet; Area = 0 means they collapsed onto one line!
        </div>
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
              min={-2}
              max={2}
              step={1}
              value={a}
              onChange={(e) => setA(Number(e.target.value))}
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
              min={-2}
              max={2}
              step={1}
              value={b}
              onChange={(e) => setB(Number(e.target.value))}
              className="w-full cursor-pointer accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <span>
            <strong className="text-[var(--color-text)]">{cfg.headline}:</strong> {cfg.explanation}{' '}
            Your current mix lands at{' '}
            <strong className="font-mono text-[var(--color-text)]">
              {a}·b₁ + {b}·b₂ = [{res.x.toFixed(1)}, {res.y.toFixed(1)}]
            </strong>
            {cfg.isCollapsed
              ? ' (still stuck on the red 1D rail!).'
              : '.'}
          </span>
        </div>
      </div>
    </div>
  );
}
