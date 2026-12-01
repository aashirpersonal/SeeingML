import { useId, useState } from 'react';

const W = 680;
const H = 250;
const CX = 340;
const CY = 128;
const SCALE = 20;

type RegimeKey = 'independent' | 'near-dependent' | 'dependent';

const REGIMES: Record<
  RegimeKey,
  {
    label: string;
    b1: { x: number; y: number };
    b2: { x: number; y: number };
    rank: number;
    area: number;
    status: string;
    note: string;
  }
> = {
  independent: {
    label: 'Independent (Rank 2)',
    b1: { x: 2, y: 1 },
    b2: { x: -1, y: 2 },
    rank: 2,
    area: 5.0,
    status: 'FULL 2D SPAN',
    note: 'b₁ and b₂ point in completely separate directions (area = 5.0). Every point on the 2D plane is uniquely reachable, and Ordinary Least Squares (XᵀX)⁻¹ solves cleanly.',
  },
  'near-dependent': {
    label: 'Nearly Dependent (Collinear Warning)',
    b1: { x: 2, y: 1 },
    b2: { x: 3.4, y: 2.1 },
    rank: 2,
    area: 0.8,
    status: 'SQUEEZED / UNSTABLE',
    note: 'b₂ is almost parallel to b₁ (tiny area = 0.8). Mathematically Rank 2, yet tiny measurement noise causes regression weights to swing wildly (multicollinearity!).',
  },
  dependent: {
    label: 'Linearly Dependent (Rank 1 Collapse)',
    b1: { x: 2, y: 1 },
    b2: { x: 4, y: 2 },
    rank: 1,
    area: 0.0,
    status: 'COLLAPSED TO 1D LINE',
    note: 'b₂ = 2·b₁ adds ZERO new direction! Drag a and b as hard as you want: v = a·b₁ + b·b₂ stays permanently trapped on the red 1D rail, and (XᵀX)⁻¹ crashes (Singular Matrix).',
  },
};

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
    x: Number((a * cfg.b1.x + b * cfg.b2.x).toFixed(2)),
    y: Number((a * cfg.b1.y + b * cfg.b2.y).toFixed(2)),
  };

  // Parallelogram corners formed by b1 and b2
  const polyPoints = `${sx(0)},${sy(0)} ${sx(cfg.b1.x)},${sy(cfg.b1.y)} ${sx(cfg.b1.x + cfg.b2.x)},${sy(cfg.b1.y + cfg.b2.y)} ${sx(cfg.b2.x)},${sy(cfg.b2.y)}`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Linear Independence vs. Rank Collapse
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            regime === 'dependent'
              ? 'bg-[#e06c60]/15 text-[#e06c60]'
              : regime === 'near-dependent'
                ? 'bg-[#d99b38]/15 text-[#d99b38]'
                : 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
          }`}
        >
          Rank {cfg.rank} · {cfg.status}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2">
          {(Object.keys(REGIMES) as RegimeKey[]).map((key) => (
            <button
              key={key}
              type="button"
              onClick={() => setRegime(key)}
              className={`rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
                regime === key
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {REGIMES[key].label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Span visualization showing ${cfg.label} with area ${cfg.area}`}
        >
          {/* Full-plane tint when Rank 2 */}
          {cfg.rank === 2 && (
            <rect
              x={24}
              y={14}
              width={W - 48}
              height={H - 28}
              rx={8}
              fill={regime === 'independent' ? '#4aaa80' : '#d99b38'}
              fillOpacity={0.07}
            />
          )}

          {/* Collapsed 1D rail when Rank 1 */}
          {cfg.rank === 1 && (
            <line
              x1={sx(-12)}
              y1={sy(-6)}
              x2={sx(12)}
              y2={sy(6)}
              stroke="#e06c60"
              strokeWidth="4"
              strokeOpacity={0.35}
              strokeDasharray="7 5"
            />
          )}

          {/* Axes */}
          <line x1={24} x2={W - 24} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border)" strokeWidth="1.2" />

          {/* Area parallelogram */}
          {cfg.area > 0 && (
            <polygon
              points={polyPoints}
              fill={regime === 'independent' ? '#4aaa80' : '#d99b38'}
              fillOpacity={0.22}
              stroke={regime === 'independent' ? '#4aaa80' : '#d99b38'}
              strokeWidth="1.5"
            />
          )}

          {/* Unreachable marker outside the 1D rail */}
          <circle cx={sx(-3)} cy={sy(3)} r={6} fill="none" stroke={cfg.rank === 1 ? '#e06c60' : '#4aaa80'} strokeWidth="2" />
          <text x={Number((sx(-3) - 10).toFixed(1))} y={Number((sy(3) - 10).toFixed(1))} textAnchor="end" fontSize="10.5" fontWeight="600" fill={cfg.rank === 1 ? '#e06c60' : '#4aaa80'}>
            {cfg.rank === 1 ? '[-3, 3] Unreachable!' : '[-3, 3] Reachable'}
          </text>

          {/* Basis arrows b1 and b2 */}
          <line x1={CX} y1={CY} x2={sx(cfg.b2.x)} y2={sy(cfg.b2.y)} stroke="#4aaa80" strokeWidth="3" strokeLinecap="round" />
          <line x1={CX} y1={CY} x2={sx(cfg.b1.x)} y2={sy(cfg.b1.y)} stroke="#4aadbd" strokeWidth="3" strokeLinecap="round" />

          {/* Resulting point a*b1 + b*b2 */}
          <line x1={CX} y1={CY} x2={sx(res.x)} y2={sy(res.y)} stroke="var(--color-accent)" strokeWidth="2.5" strokeDasharray="4 3" />
          <circle cx={sx(res.x)} cy={sy(res.y)} r={6} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Readouts */}
          <text x={24} y={30} fontSize="10.5" fontWeight="600" fill="#4aadbd">b₁ = [{cfg.b1.x}, {cfg.b1.y}]</text>
          <text x={24} y={46} fontSize="10.5" fontWeight="600" fill="#4aaa80">b₂ = [{cfg.b2.x}, {cfg.b2.y}]</text>
          <text x={24} y={62} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            Parallelogram Area = {cfg.area.toFixed(1)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={aId} className="font-medium text-[var(--color-text)]">Test dial a (on b₁)</label>
              <span className="font-mono text-[#4aadbd]">{a}</span>
            </div>
            <input id={aId} type="range" min={-2} max={2} step={1} value={a} onChange={(e) => setA(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={bId} className="font-medium text-[var(--color-text)]">Test dial b (on b₂)</label>
              <span className="font-mono text-[var(--color-domain-4)]">{b}</span>
            </div>
            <input id={bId} type="range" min={-2} max={2} step={1} value={b} onChange={(e) => setB(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {cfg.note} Current combination: <strong>a·b₁ + b·b₂ = [{res.x.toFixed(1)}, {res.y.toFixed(1)}]</strong>.
        </p>
      </div>
    </div>
  );
}
