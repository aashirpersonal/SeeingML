import { useId, useState } from 'react';

const W = 680;
const H = 230;
const CX = 190;
const CY = 120;
const UNIT = 24;

export function EuclideanVsManhattanLab() {
  const [dx, setDx] = useState(4);
  const [dy, setDy] = useState(3);
  const [metric, setMetric] = useState<'euclidean' | 'manhattan' | 'chebyshev'>('euclidean');

  const dxId = useId();
  const dyId = useId();

  const euc = Number(Math.hypot(dx, dy).toFixed(2));
  const man = Math.abs(dx) + Math.abs(dy);
  const cheb = Math.max(Math.abs(dx), Math.abs(dy));

  const bx = Number((CX + dx * UNIT).toFixed(1));
  const by = Number((CY - dy * UNIT).toFixed(1));

  // Right panel unit-ball illustration (centre 515, 118, radius 62)
  const UX = 515;
  const UY = 118;
  const UR = 62;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Euclidean (L2) vs. Manhattan (L1) vs. Chebyshev (L∞)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Highlight distance metric">
          {[
            { id: 'euclidean' as const, label: `Euclidean (${euc})` },
            { id: 'manhattan' as const, label: `Manhattan (${man})` },
            { id: 'chebyshev' as const, label: `Chebyshev (${cheb})` },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={metric === opt.id}
              onClick={() => setMetric(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                metric === opt.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Street grid showing Euclidean diagonal versus Manhattan city blocks and equal-distance unit shapes">
          {/* Left panel: city grid */}
          {[-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6].map((gx) => (
            <line key={`vx-${gx}`} x1={CX + gx * UNIT} x2={CX + gx * UNIT} y1={24} y2={208} stroke="var(--color-border-subtle)" />
          ))}
          {[-3, -2, -1, 0, 1, 2, 3, 4].map((gy) => (
            <line key={`hy-${gy}`} x1={74} x2={346} y1={CY - gy * UNIT} y2={CY - gy * UNIT} stroke="var(--color-border-subtle)" />
          ))}

          {/* Manhattan L-path */}
          <path
            d={`M ${CX},${CY} L ${bx},${CY} L ${bx},${by}`}
            fill="none"
            stroke="#d4904a"
            strokeWidth={metric === 'manhattan' ? 3.5 : 1.8}
            strokeDasharray={metric === 'manhattan' ? undefined : '4 4'}
            opacity={metric === 'manhattan' ? 1 : 0.45}
          />

          {/* Euclidean straight diagonal */}
          <line
            x1={CX}
            y1={CY}
            x2={bx}
            y2={by}
            stroke="var(--color-accent)"
            strokeWidth={metric === 'euclidean' ? 3.5 : 1.8}
            opacity={metric === 'euclidean' ? 1 : 0.45}
          />

          {/* Point A & Point B */}
          <circle cx={CX} cy={CY} r={6} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={CX - 10} y={CY + 16} textAnchor="end" fontSize="10.5" fontWeight="700" fill="#4aaa80">A (0,0)</text>

          <circle cx={bx} cy={by} r={6.5} fill="#c45c5c" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={bx + 8} y={by - 6} fontSize="10.5" fontWeight="700" fill="#c45c5c">B ({dx},{dy})</text>

          {/* Divider */}
          <line x1={385} x2={385} y1={20} y2={210} stroke="var(--color-border)" strokeDasharray="4 4" />

          {/* Right panel: Equal-distance shape (Unit Circle/Diamond/Square) */}
          <text x={UX} y={24} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text)">
            All Points at Distance = 1
          </text>
          <line x1={UX - 85} x2={UX + 85} y1={UY} y2={UY} stroke="var(--color-border-subtle)" />
          <line x1={UX} x2={UX} y1={UY - 78} y2={UY + 78} stroke="var(--color-border-subtle)" />

          {/* L1 Diamond */}
          <polygon
            points={`${UX},${UY - UR} ${UX + UR},${UY} ${UX},${UY + UR} ${UX - UR},${UY}`}
            fill={metric === 'manhattan' ? '#d4904a' : 'none'}
            fillOpacity={metric === 'manhattan' ? 0.2 : 0}
            stroke="#d4904a"
            strokeWidth={metric === 'manhattan' ? 3 : 1.3}
            opacity={metric === 'manhattan' ? 1 : 0.35}
          />
          {/* L2 Circle */}
          <circle
            cx={UX}
            cy={UY}
            r={UR}
            fill={metric === 'euclidean' ? 'var(--color-accent)' : 'none'}
            fillOpacity={metric === 'euclidean' ? 0.2 : 0}
            stroke="var(--color-accent)"
            strokeWidth={metric === 'euclidean' ? 3 : 1.3}
            opacity={metric === 'euclidean' ? 1 : 0.35}
          />
          {/* L-inf Square */}
          <rect
            x={UX - UR}
            y={UY - UR}
            width={UR * 2}
            height={UR * 2}
            fill={metric === 'chebyshev' ? '#4aaa80' : 'none'}
            fillOpacity={metric === 'chebyshev' ? 0.16 : 0}
            stroke="#4aaa80"
            strokeWidth={metric === 'chebyshev' ? 3 : 1.3}
            opacity={metric === 'chebyshev' ? 1 : 0.35}
          />
          <circle cx={UX} cy={UY} r={4} fill="var(--color-text)" />
          <text x={UX} y={210} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
            {metric === 'euclidean' ? 'L2 Circle (Straight ruler)' : metric === 'manhattan' ? 'L1 Diamond (Grid blocks)' : 'L∞ Square (Max single jump)'}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={dxId} className="font-medium text-[var(--color-text)]">Blocks East (Δx)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{dx}</span>
            </div>
            <input id={dxId} type="range" min={-3} max={6} step={1} value={dx} onChange={(e) => setDx(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={dyId} className="font-medium text-[var(--color-text)]">Blocks North (Δy)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{dy}</span>
            </div>
            <input id={dyId} type="range" min={-3} max={4} step={1} value={dy} onChange={(e) => setDy(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>
      </div>
    </div>
  );
}
