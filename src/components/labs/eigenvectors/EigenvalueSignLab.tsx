import { useId, useState } from 'react';

const W = 680;
const H = 246;
const CX = 340;
const CY = 128;
const SCALE = 36;
const STEPS = [1, 2, 3, 4, 5] as const;

type RegimeId = 'stretch' | 'shrink' | 'steady' | 'flip' | 'zero' | 'rotation';

interface RegimeConfig {
  id: RegimeId;
  label: string;
  badge: string;
  lambda: number | null;
  colorVar: string;
  axis: 'x' | 'y' | 'rotate';
}

const REGIMES: RegimeConfig[] = [
  {
    id: 'stretch',
    label: 'Stretch (λ = +1.5)',
    badge: 'λ = +1.5 (Grows outward)',
    lambda: 1.5,
    colorVar: 'var(--color-domain-4)',
    axis: 'x',
  },
  {
    id: 'shrink',
    label: 'Shrink (λ = +0.5)',
    badge: 'λ = +0.5 (Fades to zero)',
    lambda: 0.5,
    colorVar: 'var(--color-domain-3)',
    axis: 'x',
  },
  {
    id: 'steady',
    label: 'Steady (λ = +1.0)',
    badge: 'λ = +1.0 (Stays frozen)',
    lambda: 1.0,
    colorVar: 'var(--color-domain-1)',
    axis: 'x',
  },
  {
    id: 'flip',
    label: 'Flip (λ = -1.4)',
    badge: 'λ = -1.4 (Flips 180° each step)',
    lambda: -1.4,
    colorVar: 'var(--color-domain-5)',
    axis: 'x',
  },
  {
    id: 'zero',
    label: 'Collapse (λ = 0.0)',
    badge: 'λ = 0.0 (Flattens to zero)',
    lambda: 0.0,
    colorVar: 'var(--color-domain-6)',
    axis: 'y',
  },
  {
    id: 'rotation',
    label: 'Pure 90° Turn (No Real λ)',
    badge: 'No real λ (Spins off rail)',
    lambda: null,
    colorVar: 'var(--color-domain-2)',
    axis: 'rotate',
  },
];

function trimArrowLine(x1: number, y1: number, x2: number, y2: number, trim = 7) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy);
  if (dist <= trim + 2) {
    return { x: x2, y: y2, hasShaft: false };
  }
  const ratio = (dist - trim) / dist;
  return {
    x: Number((x1 + dx * ratio).toFixed(1)),
    y: Number((y1 + dy * ratio).toFixed(1)),
    hasShaft: true,
  };
}

function formatStepValue(regime: RegimeConfig, k: number): string {
  if (regime.id === 'rotation') return `${k * 90}°`;
  if (regime.lambda === null) return '';
  const val = Math.pow(regime.lambda, k);
  if (regime.id === 'zero') return '0.00';
  const sign = regime.id === 'flip' && val > 0 ? '+' : '';
  return `${sign}${val.toFixed(2)}×`;
}

export function EigenvalueSignLab() {
  const [selected, setSelected] = useState<RegimeId>('stretch');
  const [step, setStep] = useState<number>(1);
  const startMarkerId = useId();
  const activeMarkerId = useId();

  const active = REGIMES.find((r) => r.id === selected) ?? REGIMES[0];

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Starting unit vector
  const vStart = active.axis === 'y' ? { x: 0, y: 1 } : { x: 1, y: 0 };

  // Compute position after k steps
  const getTipAtStep = (k: number) => {
    if (active.id === 'rotation') {
      const rad = (k * Math.PI) / 2;
      return { x: Math.cos(rad), y: Math.sin(rad) };
    }
    if (active.id === 'zero') {
      return { x: 0, y: 0 };
    }
    const factor = Math.pow(active.lambda ?? 1, k);
    return { x: factor, y: 0 };
  };

  const currentTip = getTipAtStep(step);
  const currentVal = active.lambda !== null ? Math.pow(active.lambda, step) : null;

  // Ellipse radii for visual context
  const ellipseRx = (() => {
    if (active.id === 'rotation') return SCALE;
    if (active.id === 'zero') return 1.8 * SCALE;
    if (currentVal === null) return SCALE;
    return Math.max(2, Math.min(8.2, Math.abs(currentVal)) * SCALE);
  })();

  const ellipseRy = (() => {
    if (active.id === 'zero') return 2;
    if (active.id === 'shrink') return Math.max(10, Math.pow(0.88, step) * SCALE);
    return SCALE;
  })();

  const vStartEnd = trimArrowLine(CX, CY, sx(vStart.x), sy(vStart.y), 6);
  const activeTipX = sx(currentTip.x);
  const activeTipY = sy(currentTip.y);
  const activeEnd = trimArrowLine(CX, CY, activeTipX, activeTipY, 8);

  // Previous step tip for rotation curved arc
  const prevTip = getTipAtStep(step - 1);
  const rotArcR = SCALE + 12;
  const prevAngle = ((step - 1) * Math.PI) / 2;
  const currAngle = (step * Math.PI) / 2;
  const rotArcStartX = Number((CX + rotArcR * Math.cos(prevAngle)).toFixed(1));
  const rotArcStartY = Number((CY - rotArcR * Math.sin(prevAngle)).toFixed(1));
  const rotArcEndX = Number((CX + rotArcR * Math.cos(currAngle)).toFixed(1));
  const rotArcEndY = Number((CY - rotArcR * Math.sin(currAngle)).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Watch Repeated Matrix Steps (k = 1 to 5)
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{
            backgroundColor: `color-mix(in srgb, ${active.colorVar} 16%, transparent)`,
            color: active.colorVar,
          }}
        >
          {active.badge}
        </span>
      </div>

      <div className="px-4 pb-3 pt-3">
        {/* Step 1: Choose eigenvalue regime */}
        <div className="mb-1.5 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Step 1: Choose how matrix A behaves on its eigenvector
        </div>
        <div className="mb-3 flex flex-wrap gap-1.5">
          {REGIMES.map((r) => (
            <button
              key={r.id}
              type="button"
              aria-pressed={r.id === active.id}
              onClick={() => setSelected(r.id)}
              className={`min-h-[32px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                r.id === active.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {r.label}
            </button>
          ))}
        </div>

        {/* Step 2: Interactive Step k = 1..5 stepper */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2.5">
          <div className="text-xs font-medium text-[var(--color-text)]">
            Step 2: Apply matrix A repeatedly (k = 1 to 5)
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {STEPS.map((k) => {
              const isSelected = step === k;
              return (
                <button
                  key={k}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => setStep(k)}
                  className={`min-h-[32px] rounded-[var(--radius-md)] border px-2.5 py-1 font-mono text-xs transition-colors ${
                    isSelected
                      ? 'font-semibold text-[var(--color-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                  style={
                    isSelected
                      ? {
                          borderColor: active.colorVar,
                          backgroundColor: `color-mix(in srgb, ${active.colorVar} 18%, transparent)`,
                          color: active.colorVar,
                        }
                      : undefined
                  }
                >
                  k={k} ({formatStepValue(active, k)})
                </button>
              );
            })}
          </div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`After ${step} steps of ${active.label}, arrow reaches ${formatStepValue(active, step)}`}
        >
          <defs>
            <marker
              id={startMarkerId}
              viewBox="0 0 8 8"
              refX="2"
              refY="4"
              markerWidth="7"
              markerHeight="7"
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M 0 1 L 8 4 L 0 7 Z" fill="var(--color-text-subtle)" />
            </marker>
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
              <path d="M 0 1 L 10 5 L 0 9 Z" fill={active.colorVar} />
            </marker>
          </defs>

          {/* Axes + numeric tick marks along x */}
          <line x1={28} x2={W - 28} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={18} y2={H - 18} stroke="var(--color-border-subtle)" strokeWidth="1.2" />

          {[-6, -4, -2, 2, 4, 6].map((tick) => (
            <g key={tick}>
              <line
                x1={sx(tick)}
                x2={sx(tick)}
                y1={CY - 3.5}
                y2={CY + 3.5}
                stroke="var(--color-border)"
                strokeWidth="1.2"
              />
              <text
                x={sx(tick)}
                y={CY + 16}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {tick > 0 ? `+${tick}` : tick}
              </text>
            </g>
          ))}

          {/* Dashed unit circle (before) */}
          <circle
            cx={CX}
            cy={CY}
            r={SCALE}
            fill="none"
            stroke="var(--color-text-subtle)"
            strokeDasharray="4 3"
            strokeOpacity={0.65}
          />

          {/* Warped shape (after k steps) */}
          <ellipse
            cx={CX}
            cy={CY}
            rx={Number(ellipseRx.toFixed(1))}
            ry={Number(ellipseRy.toFixed(1))}
            fill={active.colorVar}
            fillOpacity={0.12}
            stroke={active.colorVar}
            strokeWidth="1.8"
            strokeOpacity={0.7}
          />

          {/* Ghost markers for previous steps 1..step-1 */}
          {STEPS.filter((k) => k < step).map((k) => {
            const pt = getTipAtStep(k);
            return (
              <g key={`ghost-${k}`}>
                {active.id === 'rotation' && (
                  <line
                    x1={CX}
                    y1={CY}
                    x2={sx(pt.x)}
                    y2={sy(pt.y)}
                    stroke={active.colorVar}
                    strokeOpacity={0.28}
                    strokeWidth="1.6"
                    strokeDasharray="3 3"
                  />
                )}
                <circle
                  cx={sx(pt.x)}
                  cy={sy(pt.y)}
                  r={3.5}
                  fill={active.colorVar}
                  fillOpacity={0.45}
                />
              </g>
            );
          })}

          {/* Curved sweep arrow for rotation */}
          {active.id === 'rotation' && (
            <path
              d={`M ${rotArcStartX} ${rotArcStartY} A ${rotArcR} ${rotArcR} 0 0 0 ${rotArcEndX} ${rotArcEndY}`}
              fill="none"
              stroke={active.colorVar}
              strokeWidth="2"
              strokeDasharray="4 3"
            />
          )}

          {/* Starting arrow v (dashed gray) */}
          {vStartEnd.hasShaft && (
            <line
              x1={CX}
              y1={CY}
              x2={vStartEnd.x}
              y2={vStartEnd.y}
              stroke="var(--color-text-subtle)"
              strokeWidth="2.4"
              strokeDasharray="4 3"
              markerEnd={`url(#${startMarkerId})`}
            />
          )}

          {/* Active arrow after k steps */}
          {active.id === 'zero' ? (
            <g>
              <circle
                cx={CX}
                cy={CY}
                r={11}
                fill={active.colorVar}
                fillOpacity={0.22}
                stroke={active.colorVar}
                strokeWidth="2"
              />
              <text
                x={CX + 16}
                y={CY - 12}
                fontSize="11"
                fontWeight="700"
                fill={active.colorVar}
              >
                Crushed to [0, 0]
              </text>
            </g>
          ) : activeEnd.hasShaft ? (
            <line
              x1={CX}
              y1={CY}
              x2={activeEnd.x}
              y2={activeEnd.y}
              stroke={active.colorVar}
              strokeWidth="3.8"
              strokeLinecap="round"
              markerEnd={`url(#${activeMarkerId})`}
            />
          ) : (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={activeTipX}
                y2={activeTipY}
                stroke={active.colorVar}
                strokeWidth="3.5"
                strokeLinecap="round"
              />
              <circle
                cx={activeTipX}
                cy={activeTipY}
                r={7}
                fill={active.colorVar}
                fillOpacity={0.25}
                stroke={active.colorVar}
                strokeWidth="2"
              />
            </g>
          )}

          {/* Subtle previous-step hint on rotation */}
          {active.id === 'rotation' && (
            <circle cx={sx(prevTip.x)} cy={sy(prevTip.y)} r={3.5} fill={active.colorVar} fillOpacity={0.5} />
          )}

          {/* Origin dot */}
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Clean top-left legend inside SVG */}
          <text x={20} y={24} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            Dashed gray: Starting arrow v (length 1.00)
          </text>
          <text x={20} y={42} fontSize="10.5" fontWeight="700" fill={active.colorVar}>
            Solid colored: After step k = {step} ({formatStepValue(active, step)})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.id === 'stretch' && (
            <span>
              <strong className="text-[var(--color-text)]">Step {step} (Growth):</strong> multiplying by{' '}
              <strong className="text-[var(--color-text)]">+1.5</strong>{' '}
              {step === 1 ? 'once' : `${step} times`} scales the arrow to{' '}
              <strong style={{ color: active.colorVar }}>
                1.5<sup>{step}</sup> = {Math.pow(1.5, step).toFixed(2)}×
              </strong>
              .{' '}
              {step < 5
                ? 'Click higher steps (up to k = 5) to watch the arrow explode outward faster on every pass!'
                : 'After just 5 steps, the arrow has grown more than 7.5×! In deep networks, stretch factors above 1 compound rapidly and cause exploding gradients.'}
            </span>
          )}
          {active.id === 'shrink' && (
            <span>
              <strong className="text-[var(--color-text)]">Step {step} (Decay):</strong> cutting the arrow in half{' '}
              {step === 1 ? 'once' : `${step} times`} leaves{' '}
              <strong style={{ color: active.colorVar }}>
                0.5<sup>{step}</sup> = {Math.pow(0.5, step).toFixed(2)}×
              </strong>{' '}
              of its original length.{' '}
              {step < 5
                ? 'Step higher toward k = 5 to watch the arrow vanish right into the center dot!'
                : 'After 5 steps, only 3% of the starting signal survives. Repeated eigenvalues between 0 and 1 are the exact cause of vanishing gradients.'}
            </span>
          )}
          {active.id === 'steady' && (
            <span>
              <strong className="text-[var(--color-text)]">Step {step} (Frozen in place):</strong> even after{' '}
              {step === 1 ? '1 multiplication' : `${step} multiplications`},{' '}
              <strong style={{ color: active.colorVar }}>
                1.0<sup>{step}</sup> = 1.00×
              </strong>
              . The arrow never grows and never shrinks, staying completely steady along its rail forever.
            </span>
          )}
          {active.id === 'flip' && (
            <span>
              <strong className="text-[var(--color-text)]">
                Step {step} ({step % 2 === 1 ? 'Flipped backward 180°' : 'Flipped back forward'}):
              </strong>{' '}
              <strong style={{ color: active.colorVar }}>
                (-1.4)<sup>{step}</sup> = {formatStepValue(active, step)}
              </strong>
              . Every step reverses the arrow across zero along the exact same line while stretching it by 1.4×,
              bouncing back and forth (negative, positive, negative, positive).
            </span>
          )}
          {active.id === 'zero' && (
            <span>
              <strong className="text-[var(--color-text)]">Step {step} (Dimension lost):</strong>{' '}
              <strong style={{ color: active.colorVar }}>
                0.0<sup>{step}</sup> = 0.00
              </strong>
              . Even on step 1, an eigenvalue of 0 flattens the entire vertical direction onto the origin [0, 0]. No
              matter how many steps follow, that crushed dimension can never be undone (the matrix has no inverse).
            </span>
          )}
          {active.id === 'rotation' && (
            <span>
              <strong className="text-[var(--color-text)]">
                Step {step} (Rotated {step * 90}°):
              </strong>{' '}
              each single application turns every non-zero arrow 90° counterclockwise off its starting line. Because no
              arrow stays on its own rail on a single step, a pure 90° rotation has zero real eigenvectors on the 2D
              plane.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
