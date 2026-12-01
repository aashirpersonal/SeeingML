import { useMemo, useState } from 'react';

const W = 680;
const H = 230;
const CX = W / 2;
const CY = H / 2;

export function GradientBowlScalingLab() {
  const [scaled, setScaled] = useState(false);
  const [stepCount, setStepCount] = useState(14);

  // Simulate exact gradient descent on f(x, y) = 0.5 * (a * x^2 + b * y^2)
  // Unscaled: stretched ellipse (a = 0.08, b = 1.0), lr = 1.85 -> dramatic zigzagging!
  // Scaled: clean circle (a = 1.0, b = 1.0), lr = 0.55 -> straight march in 5 steps!
  const trail = useMemo(() => {
    const a = scaled ? 1.0 : 0.09;
    const b = 1.0;
    const lr = scaled ? 0.55 : 1.78;
    let x = -230;
    let y = -58;
    const pts: Array<{ x: number; y: number }> = [{ x, y }];
    for (let i = 0; i < 16; i++) {
      const gx = a * x;
      const gy = b * y;
      x -= lr * gx;
      y -= lr * gy;
      pts.push({ x: Number(x.toFixed(1)), y: Number(y.toFixed(1)) });
    }
    return pts;
  }, [scaled]);

  const visible = trail.slice(0, Math.min(trail.length, stepCount + 1));
  const last = visible[visible.length - 1];
  const distToOpt = Math.round(Math.hypot(last.x, last.y));

  const pathD = visible
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${(CX + p.x).toFixed(1)},${(CY + p.y).toFixed(1)}`)
    .join(' ');

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Why Gradient Descent Zigzags on Unscaled Bowls
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle unscaled canyon versus scaled bowl">
          <button
            type="button"
            aria-pressed={!scaled}
            onClick={() => setScaled(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !scaled
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Unscaled (Steep Canyon)
          </button>
          <button
            type="button"
            aria-pressed={scaled}
            onClick={() => setScaled(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scaled
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Scaled (Smooth Bowl)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Contour plot comparing gradient descent zigzagging on unscaled features versus converging straight on scaled features">
          {/* Loss Contours */}
          {[1, 2, 3, 4].map((ring) => (
            <ellipse
              key={ring}
              cx={CX}
              cy={CY}
              rx={scaled ? ring * 48 : ring * 74}
              ry={scaled ? ring * 24 : ring * 21}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1.2"
              opacity={0.75}
            />
          ))}

          {/* Target optimum */}
          <circle cx={CX} cy={CY} r={6} fill="#4aaa80" />
          <text x={CX + 10} y={CY + 4} fontSize="10" fontWeight="700" fill="#4aaa80">
            Optimum
          </text>

          {/* Gradient descent path */}
          <path d={pathD} fill="none" stroke={scaled ? '#4aaa80' : '#c45c5c'} strokeWidth="2.4" />
          {visible.map((p, idx) => (
            <circle
              key={idx}
              cx={Number((CX + p.x).toFixed(1))}
              cy={Number((CY + p.y).toFixed(1))}
              r={idx === visible.length - 1 ? 5.5 : 3.2}
              fill={idx === 0 ? '#d4904a' : scaled ? '#4aaa80' : '#c45c5c'}
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
          ))}

          <text x={18} y={24} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            {scaled ? 'Equal scales → direct straight descent' : 'Mismatched scales → steep walls cause wild bouncing'}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setStepCount((s) => (s >= 16 ? 1 : s + 1))}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--color-accent)]"
            >
              Take 1 Step ({stepCount}/16)
            </button>
            <button
              type="button"
              onClick={() => setStepCount(16)}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[var(--color-accent-hover)]"
            >
              Show 16 Steps
            </button>
            <button
              type="button"
              onClick={() => setStepCount(0)}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)]"
            >
              Reset
            </button>
          </div>

          <span className="font-mono text-xs text-[var(--color-text-muted)]">
            Distance left to bottom:{' '}
            <strong className={distToOpt <= 5 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
              {distToOpt === 0 ? 'Converged!' : distToOpt}
            </strong>
          </span>
        </div>
      </div>
    </div>
  );
}
