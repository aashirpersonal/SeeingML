import { useId, useState } from 'react';

const W = 680;
const H = 236;
const CX = 340;
const CY = 172;
const SCALE = 112;

interface StepPoint {
  k: number;
  x: number;
  y: number;
  deg: number;
  stretchFactor: number;
  share45Pct: number;
  share135Pct: number;
}

// Precomputed exact normalized power-iteration trajectory for A = [[2,1],[1,2]] starting at 125 deg
const STEPS: StepPoint[] = (() => {
  const out: StepPoint[] = [];
  const startRad = (125 * Math.PI) / 180;
  let vx = Math.cos(startRad);
  let vy = Math.sin(startRad);

  const e1x = Math.SQRT1_2;
  const e1y = Math.SQRT1_2;
  const e2x = -Math.SQRT1_2;
  const e2y = Math.SQRT1_2;

  for (let k = 0; k <= 6; k += 1) {
    const ax = 2 * vx + vy;
    const ay = vx + 2 * vy;
    const stretchFactor = vx * ax + vy * ay;
    const deg = (Math.atan2(vy, vx) * 180) / Math.PI;
    const c1 = Math.abs(vx * e1x + vy * e1y);
    const c2 = Math.abs(vx * e2x + vy * e2y);
    const share45Pct = Math.round((c1 / (c1 + c2)) * 100);
    out.push({
      k,
      x: Number(vx.toFixed(4)),
      y: Number(vy.toFixed(4)),
      deg: Number(deg.toFixed(1)),
      stretchFactor: Number(stretchFactor.toFixed(2)),
      share45Pct,
      share135Pct: 100 - share45Pct,
    });
    const norm = Math.hypot(ax, ay);
    vx = ax / norm;
    vy = ay / norm;
  }
  return out;
})();

function trimArrowLine(x1: number, y1: number, x2: number, y2: number, trim = 7) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy);
  if (dist <= trim + 1) {
    return { x: x2, y: y2, hasShaft: false };
  }
  const ratio = (dist - trim) / dist;
  return {
    x: Number((x1 + dx * ratio).toFixed(1)),
    y: Number((y1 + dy * ratio).toFixed(1)),
    hasShaft: true,
  };
}

export function PowerIterationLab() {
  const [step, setStep] = useState(0);
  const current = STEPS[step];
  const activeMarkerId = useId();
  const targetMarkerId = useId();

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Dominant eigenvector at 45 deg and weaker eigenvector at 135 deg
  const domX = Math.SQRT1_2;
  const domY = Math.SQRT1_2;
  const weakX = -Math.SQRT1_2;
  const weakY = Math.SQRT1_2;

  const targetTipX = sx(domX * 1.24);
  const targetTipY = sy(domY * 1.24);
  const targetEnd = trimArrowLine(CX, CY, targetTipX, targetTipY, 7);

  const curTipX = sx(current.x);
  const curTipY = sy(current.y);
  const curEnd = trimArrowLine(CX, CY, curTipX, curTipY, 8);

  const pow3 = Math.pow(3, step);
  const gapDeg = Math.max(0, Number((current.deg - 45).toFixed(1)));
  const isLocked = step === 6;

  // Sweep arc from current angle down to 45 deg
  const curRad = (current.deg * Math.PI) / 180;
  const domRad = Math.PI / 4;
  const gapArcR = 34;
  const gapStartX = Number((CX + gapArcR * Math.cos(curRad)).toFixed(1));
  const gapStartY = Number((CY - gapArcR * Math.sin(curRad)).toFixed(1));
  const gapEndX = Number((CX + gapArcR * Math.cos(domRad)).toFixed(1));
  const gapEndY = Number((CY - gapArcR * Math.sin(domRad)).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Power Iteration (Finding the Top Eigenvector)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Step <strong className="text-[var(--color-text)]">{step} / 6</strong> · Angle{' '}
          <strong className="text-[var(--color-domain-4)]">{current.deg.toFixed(1)}°</strong> (target 45.0°)
        </span>
      </div>

      <div className="px-4 pb-3 pt-3">
        {/* Controls */}
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setStep((s) => Math.min(6, s + 1))}
            disabled={isLocked}
            className="min-h-[32px] rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-opacity disabled:opacity-45"
          >
            {isLocked
              ? 'Step 6 Reached (Locked On!)'
              : `Multiply by A & Normalize (Step ${step} to ${step + 1})`}
          </button>
          <button
            type="button"
            onClick={() => setStep(0)}
            disabled={step === 0}
            className="min-h-[32px] rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] disabled:opacity-45"
          >
            Reset (Step 0)
          </button>
          <button
            type="button"
            onClick={() => setStep(6)}
            disabled={isLocked}
            className="min-h-[32px] rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] disabled:opacity-45"
          >
            Jump to Step 6
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Power iteration at step ${step}, current arrow angle ${current.deg} degrees moving toward the dominant 45 degree eigenvector`}
        >
          <defs>
            <marker
              id={activeMarkerId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="10"
              markerHeight="10"
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M 0 1 L 10 5 L 0 9 Z" fill="var(--color-accent)" />
            </marker>
            <marker
              id={targetMarkerId}
              viewBox="0 0 9 9"
              refX="2"
              refY="4.5"
              markerWidth="8"
              markerHeight="8"
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M 0 1 L 9 4.5 L 0 8 Z" fill="var(--color-domain-4)" />
            </marker>
          </defs>

          {/* Upper unit semicircle (normalization rail) */}
          <path
            d={`M ${sx(-1)} ${CY} A ${SCALE} ${SCALE} 0 0 1 ${sx(1)} ${CY}`}
            fill="none"
            stroke="var(--color-border)"
            strokeDasharray="4 3"
          />
          <line x1={sx(-1.45)} x2={sx(1.45)} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={22} y2={CY + 16} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <text
            x={CX}
            y={CY + 30}
            textAnchor="middle"
            fontSize="9.5"
            fill="var(--color-text-subtle)"
          >
            Rescaled back to length 1 on every step
          </text>

          {/* Weaker eigenvector reference axis (135 deg) */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(weakX * 1.22)}
            y2={sy(weakY * 1.22)}
            stroke="var(--color-domain-5)"
            strokeOpacity={0.45}
            strokeWidth="1.6"
            strokeDasharray="4 4"
          />
          <text
            x={Number((sx(weakX * 1.22) - 14).toFixed(1))}
            y={Number((sy(weakY * 1.22) - 8).toFixed(1))}
            textAnchor="end"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-domain-5)"
          >
            Weaker axis (135°, λ = 1)
          </text>

          {/* Dominant eigenvector target axis (45 deg) */}
          {targetEnd.hasShaft && (
            <line
              x1={CX}
              y1={CY}
              x2={targetEnd.x}
              y2={targetEnd.y}
              stroke="var(--color-domain-4)"
              strokeWidth="2.2"
              strokeDasharray="5 4"
              markerEnd={`url(#${targetMarkerId})`}
            />
          )}
          <text
            x={Number((targetTipX + 10).toFixed(1))}
            y={Number((targetTipY - 4).toFixed(1))}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            Dominant axis (45°, λ = 3)
          </text>

          {/* Remaining angle wedge between current arrow and 45 deg target */}
          {gapDeg > 2 && (
            <path
              d={`M ${CX} ${CY} L ${gapStartX} ${gapStartY} A ${gapArcR} ${gapArcR} 0 0 1 ${gapEndX} ${gapEndY} Z`}
              fill="var(--color-accent)"
              fillOpacity={0.14}
            />
          )}

          {/* Starting point marker (125 deg) */}
          <circle
            cx={sx(STEPS[0].x)}
            cy={sy(STEPS[0].y)}
            r={4}
            fill="none"
            stroke="var(--color-text-subtle)"
            strokeWidth="1.5"
          />
          {step > 0 && (
            <text
              x={Number((sx(STEPS[0].x) - 8).toFixed(1))}
              y={Number((sy(STEPS[0].y) + 16).toFixed(1))}
              textAnchor="end"
              fontSize="9.5"
              fill="var(--color-text-subtle)"
            >
              Start (125°)
            </text>
          )}

          {/* Ghost trail of previous steps */}
          {STEPS.slice(0, step).map((pt) => (
            <g key={`ghost-${pt.k}`}>
              <line
                x1={CX}
                y1={CY}
                x2={sx(pt.x)}
                y2={sy(pt.y)}
                stroke="var(--color-text-subtle)"
                strokeOpacity={0.32}
                strokeWidth="1.5"
              />
              <circle
                cx={sx(pt.x)}
                cy={sy(pt.y)}
                r={3.5}
                fill="var(--color-text-subtle)"
                fillOpacity={0.55}
              />
            </g>
          ))}

          {/* Current arrow */}
          {curEnd.hasShaft && (
            <line
              x1={CX}
              y1={CY}
              x2={curEnd.x}
              y2={curEnd.y}
              stroke="var(--color-accent)"
              strokeWidth="3.6"
              strokeLinecap="round"
              markerEnd={`url(#${activeMarkerId})`}
            />
          )}
          <circle cx={CX} cy={CY} r={3.6} fill="var(--color-text)" />

          {/* Active angle badge placed cleanly away from axis labels */}
          <text
            x={Number((curTipX + (step >= 3 ? 14 : 10)).toFixed(1))}
            y={Number((curTipY + (step >= 3 ? 16 : -14)).toFixed(1))}
            textAnchor="start"
            fontSize="10.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-accent-text)"
          >
            Step {step}: {current.deg.toFixed(1)}°
          </text>
        </svg>

        {/* Plain-English live metrics with proper HTML <sup> powers */}
        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <div className="text-[11px] text-[var(--color-text-subtle)]">Current arrow direction</div>
            <div className="font-mono text-sm font-semibold text-[var(--color-accent-text)]">
              {current.deg.toFixed(1)}°{' '}
              <span className="text-xs font-normal text-[var(--color-text-muted)]">
                [{current.x.toFixed(2)}, {current.y.toFixed(2)}]
              </span>
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <div className="text-[11px] text-[var(--color-text-subtle)]">Current stretch factor (λ)</div>
            <div className="font-mono text-sm font-semibold text-[var(--color-domain-4)]">
              {current.stretchFactor.toFixed(2)}{' '}
              <span className="text-xs font-normal text-[var(--color-text-muted)]">(true top = 3.00)</span>
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <div className="text-[11px] text-[var(--color-text-subtle)]">Why the 45° axis wins</div>
            <div className="font-mono text-sm font-semibold text-[var(--color-text)]">
              3<sup>{step}</sup> = {pow3}×{' '}
              <span className="text-xs font-normal text-[var(--color-text-muted)]">
                vs 1<sup>{step}</sup> = 1×
              </span>
            </div>
          </div>
        </div>

        {/* Visual direction dominance bar */}
        <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
          <div className="mb-1 flex flex-wrap justify-between gap-2 text-[11px]">
            <span className="font-medium text-[var(--color-domain-4)]">
              45° dominant axis share: {current.share45Pct}%
            </span>
            <span className="font-medium text-[var(--color-domain-5)]">
              135° weaker axis share: {current.share135Pct}%
            </span>
          </div>
          <div
            className="flex h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]"
            role="presentation"
          >
            <div
              className="h-full transition-all duration-300"
              style={{
                width: `${current.share45Pct}%`,
                backgroundColor: 'var(--color-domain-4)',
              }}
            />
            <div
              className="h-full transition-all duration-300"
              style={{
                width: `${current.share135Pct}%`,
                backgroundColor: 'var(--color-domain-5)',
                opacity: 0.75,
              }}
            />
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {step === 0 && (
            <span>
              <strong className="text-[var(--color-text)]">Step 0 (Starting guess):</strong> our arrow starts way over
              at <strong className="text-[var(--color-text)]">125.0°</strong>, leaning heavily toward the weaker 135°
              axis ({current.share135Pct}% share) with a current stretch factor of just{' '}
              <strong className="text-[var(--color-text)]">{current.stretchFactor.toFixed(2)}</strong>. Right now, no
              multiplication has happened yet (3<sup>0</sup> = 1× vs 1<sup>0</sup> = 1×). Click{' '}
              <strong className="text-[var(--color-accent-text)]">Multiply by A &amp; Normalize</strong> to take Step 1!
            </span>
          )}
          {step === 1 && (
            <span>
              <strong className="text-[var(--color-text)]">Step 1 (First pull):</strong> one pass through matrix A
              triples the 45° piece (3<sup>1</sup> = 3×) while leaving the 135° piece at 1<sup>1</sup> = 1×. Our arrow
              already swings from 125.0° down to{' '}
              <strong className="text-[var(--color-text)]">{current.deg.toFixed(1)}°</strong>, and the current stretch
              factor climbs to{' '}
              <strong className="text-[var(--color-domain-4)]">{current.stretchFactor.toFixed(2)}</strong>!
            </span>
          )}
          {(step === 2 || step === 3) && (
            <span>
              <strong className="text-[var(--color-text)]">Step {step} (Swinging rapidly):</strong> the 45° piece is
              now amplified by{' '}
              <strong className="text-[var(--color-text)]">
                3<sup>{step}</sup> = {pow3}×
              </strong>{' '}
              against 1<sup>{step}</sup> = 1×. The arrow sweeps past{' '}
              <strong className="text-[var(--color-text)]">{current.deg.toFixed(1)}°</strong> as the dominant axis
              captures <strong className="text-[var(--color-domain-4)]">{current.share45Pct}%</strong> of the arrow and
              the current stretch factor climbs to{' '}
              <strong className="text-[var(--color-domain-4)]">{current.stretchFactor.toFixed(2)}</strong>.
            </span>
          )}
          {(step === 4 || step === 5) && (
            <span>
              <strong className="text-[var(--color-text)]">Step {step} (Nearly locked on):</strong> with a{' '}
              <strong className="text-[var(--color-text)]">
                3<sup>{step}</sup> = {pow3}×
              </strong>{' '}
              lead over the weaker direction, the arrow sits at{' '}
              <strong className="text-[var(--color-text)]">{current.deg.toFixed(1)}°</strong> (just {gapDeg}° away from
              45.0°), and the current stretch factor reads{' '}
              <strong className="text-[var(--color-domain-4)]">{current.stretchFactor.toFixed(2)}</strong> (almost
              identical to the true top eigenvalue 3.00).
            </span>
          )}
          {step === 6 && (
            <span>
              <strong className="text-[var(--color-domain-4)]">Step 6 (Locked onto the top eigenvector!):</strong> after
              just 6 multiply-and-rescale loops, the 45° component has been amplified{' '}
              <strong className="text-[var(--color-text)]">
                3<sup>6</sup> = 729×
              </strong>{' '}
              against 1<sup>6</sup> = 1×. Starting from a sideways guess at 125°, Power Iteration automatically snapped
              to <strong className="text-[var(--color-text)]">{current.deg.toFixed(1)}°</strong> and recovered the exact
              stretch factor <strong className="text-[var(--color-domain-4)]">3.00</strong>!
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
