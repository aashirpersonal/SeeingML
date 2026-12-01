import { useId, useState } from 'react';

const W = 680;
const H = 250;
const CX = 340;
const CY = 132;
const SCALE = 24;

// Highlighted physical data point P (NEVER moves in space!)
const P = { x: 3.5, y: 2.5 };

// Correlated tilted data cloud around ~35 degrees (just like PCA!)
const CLOUD = [
  { x: -3.2, y: -2.1 },
  { x: -2.1, y: -1.6 },
  { x: -1.2, y: -0.7 },
  { x: -0.4, y: -0.4 },
  { x: 0.9, y: 0.8 },
  { x: 1.8, y: 1.1 },
  { x: 2.7, y: 1.8 },
  { x: 3.5, y: 2.5 },
];

export function ChangeOfBasisLab() {
  const [angleDeg, setAngleDeg] = useState(0);
  const angleId = useId();

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const rad = (angleDeg * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);

  // Orthonormal rotated basis u1, u2
  const u1 = { x: cos, y: sin };
  const u2 = { x: -sin, y: cos };

  // Coordinates of the EXACT SAME physical point P in the rotated basis
  const c1 = P.x * u1.x + P.y * u1.y;
  const c2 = P.x * u2.x + P.y * u2.y;

  // Projections along u1 and u2 in world coordinates
  const proj1 = { x: c1 * u1.x, y: c1 * u1.y };

  // Percentage of P's squared length captured by axis u1 alone
  const pSq = P.x * P.x + P.y * P.y;
  const axis1Pct = Math.round(((c1 * c1) / pSq) * 100);
  const aligned = Math.abs(angleDeg - 35) <= 5;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Change of Basis (Same Point, Smarter Rulers)
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            aligned
              ? 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          {axis1Pct}% on Axis u₁
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setAngleDeg(0)}
            className={`rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              angleDeg === 0
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Standard Basis (0°)
          </button>
          <button
            type="button"
            onClick={() => setAngleDeg(35)}
            className={`rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              angleDeg === 35
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            PCA-Aligned Basis (35°)
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Fixed point P at [3.5, 2.5] expressed in a basis rotated by ${angleDeg} degrees as [${c1.toFixed(2)}, ${c2.toFixed(2)}]`}
        >
          {/* Faint original standard grid */}
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border-subtle)" strokeWidth="1" />

          {/* Rotated basis axis lines u1 and u2 */}
          <line
            x1={sx(-7 * u1.x)}
            y1={sy(-7 * u1.y)}
            x2={sx(7 * u1.x)}
            y2={sy(7 * u1.y)}
            stroke="#4aadbd"
            strokeWidth="2"
            strokeOpacity={0.75}
          />
          <line
            x1={sx(-4.5 * u2.x)}
            y1={sy(-4.5 * u2.y)}
            x2={sx(4.5 * u2.x)}
            y2={sy(4.5 * u2.y)}
            stroke="#4aaa80"
            strokeWidth="2"
            strokeOpacity={0.75}
          />

          {/* Unit basis arrows u1 and u2 */}
          <line x1={CX} y1={CY} x2={sx(u1.x * 1.4)} y2={sy(u1.y * 1.4)} stroke="#4aadbd" strokeWidth="3.5" strokeLinecap="round" />
          <line x1={CX} y1={CY} x2={sx(u2.x * 1.4)} y2={sy(u2.y * 1.4)} stroke="#4aaa80" strokeWidth="3.5" strokeLinecap="round" />

          {/* Correlated data cloud */}
          {CLOUD.map((pt, i) => (
            <circle
              key={`pt-${i}`}
              cx={sx(pt.x)}
              cy={sy(pt.y)}
              r={4}
              fill="var(--color-text-muted)"
              fillOpacity={0.45}
            />
          ))}

          {/* Orthogonal drop from fixed P onto rotated u1 axis */}
          <line
            x1={sx(proj1.x)}
            y1={sy(proj1.y)}
            x2={sx(P.x)}
            y2={sy(P.y)}
            stroke="#4aaa80"
            strokeWidth="2"
            strokeDasharray="4 3"
          />
          <line
            x1={CX}
            y1={CY}
            x2={sx(proj1.x)}
            y2={sy(proj1.y)}
            stroke="#4aadbd"
            strokeWidth="2.4"
            strokeDasharray="4 3"
          />

          {/* Fixed physical point P */}
          <circle cx={sx(P.x)} cy={sy(P.y)} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <text
            x={Number((sx(P.x) + 12).toFixed(1))}
            y={Number((sy(P.y) - 6).toFixed(1))}
            fontSize="11.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-accent-text)"
          >
            Fixed Point P
          </text>

          {/* Coordinate readouts */}
          <text x={24} y={28} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            Standard coords: [3.50, 2.50] (unchanged)
          </text>
          <text x={24} y={45} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aadbd">
            New basis coords: [{c1.toFixed(2)}, {c2.toFixed(2)}]
          </text>
          <text x={24} y={62} fontSize="10.5" fontWeight="600" fill="#4aaa80">
            Axis u₁ energy: {axis1Pct}% · Axis u₂ leftover: {100 - axis1Pct}%
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="text-xs">
          <div className="mb-1 flex justify-between">
            <label htmlFor={angleId} className="font-medium text-[var(--color-text)]">
              Rotate Basis Rulers (θ)
            </label>
            <span className="font-mono text-[var(--color-accent-text)]">{angleDeg}°</span>
          </div>
          <input
            id={angleId}
            type="range"
            min={0}
            max={75}
            step={5}
            value={angleDeg}
            onChange={(e) => setAngleDeg(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Notice that <strong>Point P never moves a single pixel!</strong> Only our ruler orientation changes. At <strong>35°</strong>, P&apos;s second coordinate shrinks to <strong>{c2.toFixed(2)}</strong>, letting you compress 2 features down to 1 with almost zero information loss (the exact geometry of PCA!).
        </p>
      </div>
    </div>
  );
}
