import { useState } from 'react';

const W = 680;
const H = 250;
const CX = 340;
const CY = 128;
const SCALE = 58;

// Elliptical bowl: L(x, y) = 0.4 * x^2 + 1.2 * y^2
// Gradient: grad L = [0.8 * x, 2.4 * y]
const lossBowl = (x: number, y: number) => 0.4 * x * x + 1.2 * y * y;

const SPOTS = [
  { label: 'East Ridge [2.2, 1.0]', x: 2.2, y: 1.0 },
  { label: 'North Steep Wall [0.6, 1.4]', x: 0.6, y: 1.4 },
  { label: 'West Slope [-2.4, -0.8]', x: -2.4, y: -0.8 },
] as const;

export function GradientCompassLab() {
  const [pos, setPos] = useState<{ x: number; y: number }>({ x: 2.2, y: 1.0 });
  const [trail, setTrail] = useState<{ x: number; y: number }[]>([{ x: 2.2, y: 1.0 }]);

  const gx = 0.8 * pos.x;
  const gy = 2.4 * pos.y;
  const gMag = Math.hypot(gx, gy);
  const curLoss = lossBowl(pos.x, pos.y);

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Normalize display arrow length neatly so it never leaves the box
  const arrowScale = gMag > 0.01 ? Math.min(1.1, gMag * 0.45) / gMag : 0;
  const upTip = { x: pos.x + gx * arrowScale, y: pos.y + gy * arrowScale };
  const downTip = { x: pos.x - gx * arrowScale, y: pos.y - gy * arrowScale };

  const takeStep = () => {
    const lr = 0.25;
    const nx = Number((pos.x - lr * gx).toFixed(3));
    const ny = Number((pos.y - lr * gy).toFixed(3));
    const next = { x: nx, y: ny };
    setPos(next);
    setTrail((prev) => [...prev.slice(-12), next]);
  };

  const pickSpot = (x: number, y: number) => {
    setPos({ x, y });
    setTrail([{ x, y }]);
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: The Gradient Compass (+∇L Uphill vs. -∇L Downhill)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Loss = <strong className="text-[var(--color-text)]">{curLoss.toFixed(2)}</strong> · ‖∇L‖ ={' '}
          <strong className="text-[var(--color-domain-4)]">{gMag.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={takeStep}
            className="rounded-[var(--radius-md)] border border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 px-3 py-1 text-xs font-semibold text-[var(--color-domain-4)] transition-colors hover:bg-[var(--color-domain-4)]/25"
          >
            Take 1 Gradient Descent Step (-η·∇L)
          </button>
          {SPOTS.map((sp) => (
            <button
              key={sp.label}
              type="button"
              onClick={() => pickSpot(sp.x, sp.y)}
              className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
            >
              {sp.label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Contour bowl with hiker at [${pos.x.toFixed(2)}, ${pos.y.toFixed(2)}], gradient [${gx.toFixed(2)}, ${gy.toFixed(2)}]`}
        >
          {/* Elliptical elevation contours */}
          {[0.3, 0.9, 1.8, 3.0, 4.5].map((lvl) => (
            <ellipse
              key={`lvl-${lvl}`}
              cx={CX}
              cy={CY}
              rx={Number((Math.sqrt(lvl / 0.4) * SCALE).toFixed(1))}
              ry={Number((Math.sqrt(lvl / 1.2) * SCALE).toFixed(1))}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1.2"
            />
          ))}

          {/* Valley minimum target */}
          <circle cx={CX} cy={CY} r={5} fill="#4aaa80" fillOpacity={0.3} stroke="#4aaa80" strokeWidth="1.6" />
          <text x={CX} y={Number((CY + 18).toFixed(1))} textAnchor="middle" fontSize="10" fontWeight="700" fill="#4aaa80">
            Min (0, 0)
          </text>

          {/* Trail */}
          {trail.length > 1 && (
            <polyline
              points={trail.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')}
              fill="none"
              stroke="#4aaa80"
              strokeWidth="2"
              strokeDasharray="4 3"
            />
          )}

          {/* +grad L (Coral: Steepest Uphill, 90° to contours!) */}
          {gMag > 0.05 && (
            <g>
              <line
                x1={sx(pos.x)}
                y1={sy(pos.y)}
                x2={sx(upTip.x)}
                y2={sy(upTip.y)}
                stroke="#e06c60"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              <circle cx={sx(upTip.x)} cy={sy(upTip.y)} r={4.5} fill="#e06c60" />

              {/* -grad L (Green: Steepest Downhill -> Gradient Descent!) */}
              <line
                x1={sx(pos.x)}
                y1={sy(pos.y)}
                x2={sx(downTip.x)}
                y2={sy(downTip.y)}
                stroke="#4aaa80"
                strokeWidth="3.6"
                strokeLinecap="round"
              />
              <circle cx={sx(downTip.x)} cy={sy(downTip.y)} r={5} fill="#4aaa80" />
            </g>
          )}

          {/* Hiker dot */}
          <circle cx={sx(pos.x)} cy={sy(pos.y)} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />

          {/* Legend */}
          <text x={22} y={26} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#e06c60">
            Coral +∇L = [{gx.toFixed(2)}, {gy.toFixed(2)}] (Steepest Uphill, 90° to contour)
          </text>
          <text x={22} y={43} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
            Green -∇L = [{(-gx).toFixed(2)}, {(-gy).toFixed(2)}] (Gradient Descent Step!)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          Stack every partial derivative into one vector: <strong>∇L = [∂L/∂w₁, ∂L/∂w₂]</strong>. Geometrically, <strong>+∇L ALWAYS points straight uphill at 90° to the contour rings</strong>. Flip the sign to <strong>-∇L</strong> and click <strong>Take 1 Gradient Descent Step</strong> repeatedly to watch the hiker descend straight into the minimum!
        </p>
      </div>
    </div>
  );
}
