import { useState } from 'react';

const W = 680;
const H = 240;
const CX = 340;
const CY = 156;
const SCALE = 104;

// Precomputed exact normalized power-iteration trajectory for A = [[2,1],[1,2]] starting at 125 deg
interface StepPoint {
  k: number;
  x: number;
  y: number;
  deg: number;
  rayleigh: number;
}

const STEPS: StepPoint[] = (() => {
  const out: StepPoint[] = [];
  const startRad = (125 * Math.PI) / 180;
  let vx = Math.cos(startRad);
  let vy = Math.sin(startRad);

  for (let k = 0; k <= 6; k += 1) {
    const ax = 2 * vx + vy;
    const ay = vx + 2 * vy;
    const rayleigh = vx * ax + vy * ay;
    const deg = (Math.atan2(vy, vx) * 180) / Math.PI;
    out.push({
      k,
      x: Number(vx.toFixed(4)),
      y: Number(vy.toFixed(4)),
      deg: Number(deg.toFixed(1)),
      rayleigh: Number(rayleigh.toFixed(2)),
    });
    const norm = Math.hypot(ax, ay);
    vx = ax / norm;
    vy = ay / norm;
  }
  return out;
})();

export function PowerIterationLab() {
  const [step, setStep] = useState(0);
  const current = STEPS[step];

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Dominant eigenvector at 45 deg
  const domX = Math.SQRT1_2;
  const domY = Math.SQRT1_2;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Power Iteration (How Google PageRank Finds the Top Eigenvector)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Step k = <strong className="text-[var(--color-text)]">{step}</strong> · Angle ={' '}
          <strong className="text-[var(--color-domain-4)]">{current.deg.toFixed(1)}°</strong> (target 45.0°)
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setStep((s) => Math.min(6, s + 1))}
            disabled={step >= 6}
            className="rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-soft)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-opacity disabled:opacity-45"
          >
            Multiply by A &amp; Normalize (Step {step} → {Math.min(6, step + 1)})
          </button>
          <button
            type="button"
            onClick={() => setStep(0)}
            className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
          >
            Reset (k = 0)
          </button>
          <button
            type="button"
            onClick={() => setStep(6)}
            className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
          >
            Jump to k = 6
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Power iteration at step ${step}, arrow angle ${current.deg} degrees converging toward 45 degrees`}
        >
          {/* Upper unit semicircle */}
          <path
            d={`M ${sx(-1)} ${CY} A ${SCALE} ${SCALE} 0 0 1 ${sx(1)} ${CY}`}
            fill="none"
            stroke="var(--color-border)"
            strokeDasharray="4 3"
          />
          <line x1={sx(-1.4)} x2={sx(1.4)} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={24} y2={CY + 14} stroke="var(--color-border)" strokeWidth="1.2" />

          {/* Dominant eigenvector target axis (45 deg) */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(domX * 1.25)}
            y2={sy(domY * 1.25)}
            stroke="#4aaa80"
            strokeWidth="2"
            strokeDasharray="5 4"
          />
          <text
            x={Number((sx(domX * 1.25) + 8).toFixed(1))}
            y={Number((sy(domY * 1.25) - 4).toFixed(1))}
            fontSize="10.5"
            fontWeight="700"
            fill="#4aaa80"
          >
            Dominant e₁ (45°, λ₁ = 3)
          </text>

          {/* Ghost trail of previous power-iteration steps */}
          {STEPS.slice(0, step).map((pt) => (
            <g key={`ghost-${pt.k}`}>
              <line
                x1={CX}
                y1={CY}
                x2={sx(pt.x)}
                y2={sy(pt.y)}
                stroke="var(--color-text-muted)"
                strokeOpacity={0.28}
                strokeWidth="1.6"
              />
              <circle cx={sx(pt.x)} cy={sy(pt.y)} r={3.5} fill="var(--color-text-muted)" fillOpacity={0.45} />
            </g>
          ))}

          {/* Current arrow v_k */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(current.x)}
            y2={sy(current.y)}
            stroke="var(--color-accent)"
            strokeWidth="3.5"
            strokeLinecap="round"
          />
          <circle cx={sx(current.x)} cy={sy(current.y)} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Live Rayleigh quotient estimate */}
          <text x={22} y={28} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            v_{step} = [{current.x.toFixed(2)}, {current.y.toFixed(2)}] ({current.deg.toFixed(1)}°)
          </text>
          <text x={22} y={45} fontSize="10.5" fontWeight="600" fontFamily="var(--font-mono)" fill="#4aaa80">
            Estimated λ₁ (vᵀAv) = {current.rayleigh.toFixed(2)} (true = 3.00)
          </text>
          <text x={22} y={62} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            Why it snaps: 3^{step} = {Math.pow(3, step)} vs 1^{step} = 1!
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          Even starting way over at <strong>125°</strong> (almost perpendicular to the winner!), every click multiplies the 45° piece by <strong>3×</strong> while leaving the 135° piece at <strong>1×</strong>. By step 6, the 45° component is amplified by <strong>729×</strong>, automatically snapping right onto the top eigenvector!
        </p>
      </div>
    </div>
  );
}
