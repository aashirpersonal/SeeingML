import { useId, useState } from 'react';

const W = 680;
const H = 268;
const CX = 340;
const CY = 138;
const SCALE = 56;

// Elliptical bowl: L(w1, w2) = 0.4 * w1^2 + 1.2 * w2^2
// Gradient: [+0.8 * w1, +2.4 * w2]
const lossBowl = (x: number, y: number) => 0.4 * x * x + 1.2 * y * y;

const SPOTS = [
  { label: 'East Ridge [2.2, 1.0]', x: 2.2, y: 1.0 },
  { label: 'North Steep Wall [0.6, 1.4]', x: 0.6, y: 1.4 },
  { label: 'West Slope [-2.4, -0.8]', x: -2.4, y: -0.8 },
] as const;

const CONTOURS = [
  { lvl: 4.5, fill: 'var(--color-domain-6)', opacity: 0.06 },
  { lvl: 3.0, fill: 'var(--color-domain-5)', opacity: 0.06 },
  { lvl: 1.8, fill: 'var(--color-domain-3)', opacity: 0.05 },
  { lvl: 0.9, fill: 'var(--color-domain-3)', opacity: 0.06 },
  { lvl: 0.3, fill: 'var(--color-domain-4)', opacity: 0.14 },
] as const;

export function GradientCompassLab() {
  const [activeSpotIdx, setActiveSpotIdx] = useState(0);
  const [pos, setPos] = useState<{ x: number; y: number }>({ x: SPOTS[0].x, y: SPOTS[0].y });
  const [trail, setTrail] = useState<{ x: number; y: number }[]>([{ x: SPOTS[0].x, y: SPOTS[0].y }]);
  const [steps, setSteps] = useState(0);
  const upArrowId = useId();
  const downArrowId = useId();

  const startSpot = SPOTS[activeSpotIdx];
  const startLoss = lossBowl(startSpot.x, startSpot.y);

  const gx = 0.8 * pos.x;
  const gy = 2.4 * pos.y;
  const gMag = Math.hypot(gx, gy);
  const curLoss = lossBowl(pos.x, pos.y);
  const arrived = curLoss < 0.03 || gMag < 0.2;
  const completelySettled = gMag < 0.05;

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Normalize display arrow length neatly so it stays inside the plot
  const arrowScale = gMag > 0.01 ? Math.min(1.05, Math.max(0.42, gMag * 0.42)) / gMag : 0;
  const upTip = { x: pos.x + gx * arrowScale, y: pos.y + gy * arrowScale };
  const downTip = { x: pos.x - gx * arrowScale, y: pos.y - gy * arrowScale };

  const takeStep = () => {
    if (completelySettled) return;
    const lr = 0.25;
    const nx = Number((pos.x - lr * gx).toFixed(3));
    const ny = Number((pos.y - lr * gy).toFixed(3));
    const next = { x: nx, y: ny };
    setPos(next);
    setTrail((prev) => [...prev.slice(-28), next]);
    setSteps((s) => s + 1);
  };

  const pickSpot = (idx: number) => {
    const sp = SPOTS[idx];
    setActiveSpotIdx(idx);
    setPos({ x: sp.x, y: sp.y });
    setTrail([{ x: sp.x, y: sp.y }]);
    setSteps(0);
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: The Gradient Compass (Uphill vs. Downhill)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Error = <strong className="text-[var(--color-text)]">{curLoss.toFixed(2)}</strong> · Slope steepness ={' '}
          <strong className="text-[var(--color-domain-4)]">{gMag.toFixed(2)}</strong>
          {steps > 0 && (
            <>
              {' '}· Steps = <strong className="text-[var(--color-accent-text)]">{steps}</strong>
            </>
          )}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={completelySettled}
            onClick={takeStep}
            className={`min-h-[30px] rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
              completelySettled
                ? 'cursor-not-allowed border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10 text-[var(--color-domain-4)]/70'
                : 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)] hover:bg-[var(--color-domain-4)]/25'
            }`}
          >
            {completelySettled ? 'Settled at Valley Floor' : 'Take 1 Downhill Step'}
          </button>

          {SPOTS.map((sp, idx) => (
            <button
              key={sp.label}
              type="button"
              aria-pressed={activeSpotIdx === idx}
              onClick={() => pickSpot(idx)}
              className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                activeSpotIdx === idx
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {sp.label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Elevation contour bowl with hiker at w1 = ${pos.x.toFixed(2)}, w2 = ${pos.y.toFixed(2)}, error ${curLoss.toFixed(2)}, and slope steepness ${gMag.toFixed(2)}`}
        >
          <defs>
            <marker id={upArrowId} viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--color-domain-6)" />
            </marker>
            <marker id={downArrowId} viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--color-domain-4)" />
            </marker>
          </defs>

          {/* Subtle axes */}
          <line x1={30} x2={644} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1" />
          <line x1={CX} x2={CX} y1={22} y2={252} stroke="var(--color-border-subtle)" strokeWidth="1" />
          <text x={652} y={CY + 4} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            w₁
          </text>
          <text x={CX + 8} y={28} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            w₂
          </text>

          {/* Elliptical elevation contours */}
          {CONTOURS.map((c) => (
            <ellipse
              key={`lvl-${c.lvl}`}
              cx={CX}
              cy={CY}
              rx={Number((Math.sqrt(c.lvl / 0.4) * SCALE).toFixed(1))}
              ry={Number((Math.sqrt(c.lvl / 1.2) * SCALE).toFixed(1))}
              fill={c.fill}
              fillOpacity={c.opacity}
              stroke="var(--color-border)"
              strokeWidth="1.2"
            />
          ))}

          {/* High elevation cue */}
          <text x={546} y={48} fontSize="9.5" fontWeight="700" fill="var(--color-domain-6)">
            High rim
          </text>

          {/* Valley minimum target */}
          <circle
            cx={CX}
            cy={CY}
            r={arrived ? 8 : 5}
            fill="var(--color-domain-4)"
            fillOpacity={arrived ? 0.35 : 0.25}
            stroke="var(--color-domain-4)"
            strokeWidth="1.8"
          />
          <text x={CX} y={Number((CY + 20).toFixed(1))} textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--color-domain-4)">
            Low Valley (0, 0)
          </text>

          {/* Footstep trail */}
          {trail.length > 1 && (
            <g>
              <polyline
                points={trail.map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2.2"
                strokeDasharray="4 3"
              />
              {trail.slice(0, -1).map((p, idx) => (
                <circle
                  key={`tr-${idx}`}
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={2.8}
                  fill="var(--color-domain-4)"
                  fillOpacity={0.65}
                />
              ))}
            </g>
          )}

          {/* Uphill compass (+∇L) & Downhill step (-∇L) arrows */}
          {gMag >= 0.05 && (
            <g>
              <line
                x1={sx(pos.x)}
                y1={sy(pos.y)}
                x2={sx(upTip.x)}
                y2={sy(upTip.y)}
                stroke="var(--color-domain-6)"
                strokeWidth="3"
                strokeLinecap="round"
                markerEnd={`url(#${upArrowId})`}
              />
              <line
                x1={sx(pos.x)}
                y1={sy(pos.y)}
                x2={sx(downTip.x)}
                y2={sy(downTip.y)}
                stroke="var(--color-domain-4)"
                strokeWidth="3.4"
                strokeLinecap="round"
                markerEnd={`url(#${downArrowId})`}
              />
            </g>
          )}

          {/* Hiker dot */}
          <circle cx={sx(pos.x)} cy={sy(pos.y)} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />

          {/* Clean top-left legend card */}
          <rect
            x={16}
            y={14}
            width={284}
            height={48}
            rx={6}
            fill="var(--color-bg-subtle)"
            fillOpacity={0.92}
            stroke="var(--color-border-subtle)"
            strokeWidth="1"
          />
          <text x={26} y={32} fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
            Coral Uphill compass (+∇L): [{gx.toFixed(2)}, {gy.toFixed(2)}]
          </text>
          <text x={26} y={50} fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
            Green Downhill step (-∇L): [{(-gx).toFixed(2)}, {(-gy).toFixed(2)}]
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {arrived ? (
            <>
              <strong>Valley floor reached in {steps} {steps === 1 ? 'step' : 'steps'}!</strong> Starting from <strong>{startSpot.label}</strong>, the error dropped from <strong>{startLoss.toFixed(2)}</strong> down to <strong>{curLoss.toFixed(2)}</strong> and the slope steepness shrank to <strong>{gMag.toFixed(2)}</strong> near <strong>(0, 0)</strong>. Pick another starting ridge above to watch the compass adapt from a new slope!
            </>
          ) : steps === 0 ? (
            <>
              Standing on <strong>{startSpot.label}</strong> (error <strong>{curLoss.toFixed(2)}</strong>): the coral <strong>Uphill compass (+∇L)</strong> always cuts across the contour rings at 90 degrees toward steeper error, while the green <strong>Downhill step (-∇L)</strong> points the fastest way down. Click <strong>Take 1 Downhill Step</strong> repeatedly to descend into <strong>(0, 0)</strong>!
            </>
          ) : (
            <>
              <strong>Step {steps} from {startSpot.label}:</strong> Error has dropped from <strong>{startLoss.toFixed(2)}</strong> to <strong>{curLoss.toFixed(2)}</strong> (slope steepness <strong>{gMag.toFixed(2)}</strong>). Notice how the steep North-South walls pull the hiker inward first, then the compass turns cleanly toward the valley floor at <strong>(0, 0)</strong>. Keep clicking <strong>Take 1 Downhill Step</strong>!
            </>
          )}
        </div>
      </div>
    </div>
  );
}
