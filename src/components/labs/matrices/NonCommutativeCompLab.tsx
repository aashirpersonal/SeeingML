import { useId, useState } from 'react';

const W = 680;
const H = 276;
const CX = 340;
const CY = 204;
const SCALE = 44;

type OrderMode = 'both' | 'sr' | 'rs';
type StepStage = 0 | 1 | 2;

// Fixed starting arrow x = [2, 1]
const X = { x: 2, y: 1 };
// Order A (S * R): Rotate 90 deg CCW first -> [-1, 2], then Shear right -> [1, 2]
const SR_STEP1 = { x: -1, y: 2 };
const SR_FINAL = { x: 1, y: 2 };
// Order B (R * S): Shear right first -> [3, 1], then Rotate 90 deg CCW -> [-1, 3]
const RS_STEP1 = { x: 3, y: 1 };
const RS_FINAL = { x: -1, y: 3 };

function trimSegment(x1: number, y1: number, x2: number, y2: number, trim = 8) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len <= trim + 2) {
    return { x2, y2, showMarker: false };
  }
  const ratio = (len - trim) / len;
  return {
    x2: Number((x1 + dx * ratio).toFixed(1)),
    y2: Number((y1 + dy * ratio).toFixed(1)),
    showMarker: true,
  };
}

// Trim the end of a quadratic Bezier curve so the arrowhead sits cleanly outside the target dot
function quadEndTrimmed(
  x0: number,
  y0: number,
  cx: number,
  cy: number,
  x1: number,
  y1: number,
  trim = 10,
) {
  const tx = x1 - cx;
  const ty = y1 - cy;
  const len = Math.hypot(tx, ty) || 1;
  const ex = Number((x1 - (tx / len) * trim).toFixed(1));
  const ey = Number((y1 - (ty / len) * trim).toFixed(1));
  return `M ${x0} ${y0} Q ${cx} ${cy} ${ex} ${ey}`;
}

export function NonCommutativeCompLab() {
  const [mode, setMode] = useState<OrderMode>('both');
  // Start at Step 1 so the beginner immediately sees the two first-step paths diverge and can trigger Step 2!
  const [step, setStep] = useState<StepStage>(1);
  const uid = useId().replace(/:/g, '');

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const showSR = mode === 'both' || mode === 'sr';
  const showRS = mode === 'both' || mode === 'rs';

  const startArrow = trimSegment(CX, CY, sx(X.x), sy(X.y), 8);
  const srStep1Vec = trimSegment(CX, CY, sx(SR_STEP1.x), sy(SR_STEP1.y), 8);
  const srFinalVec = trimSegment(CX, CY, sx(SR_FINAL.x), sy(SR_FINAL.y), 8);
  const srStep2Hop = trimSegment(sx(SR_STEP1.x), sy(SR_STEP1.y), sx(SR_FINAL.x), sy(SR_FINAL.y), 11);

  const rsStep1Vec = trimSegment(CX, CY, sx(RS_STEP1.x), sy(RS_STEP1.y), 8);
  const rsFinalVec = trimSegment(CX, CY, sx(RS_FINAL.x), sy(RS_FINAL.y), 8);
  const rsStep1Hop = trimSegment(sx(X.x), sy(X.y), sx(RS_STEP1.x), sy(RS_STEP1.y), 11);

  // Smooth rotation arcs for the 90-degree counter-clockwise turns
  const srRotateArc = quadEndTrimmed(sx(X.x), sy(X.y), 378, 92, sx(SR_STEP1.x), sy(SR_STEP1.y), 10);
  const rsRotateArc = quadEndTrimmed(sx(RS_STEP1.x), sy(RS_STEP1.y), 436, 46, sx(RS_FINAL.x), sy(RS_FINAL.y), 10);

  const arrStartId = `nc-start-${uid}`;
  const arrTealId = `nc-teal-${uid}`;
  const arrAmberId = `nc-amber-${uid}`;
  const arrTealHopId = `nc-teal-hop-${uid}`;
  const arrAmberHopId = `nc-amber-hop-${uid}`;

  const handleAdvanceStep = () => {
    setStep((prev) => (prev === 2 ? 0 : ((prev + 1) as StepStage)));
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Order Matters (Why S·R ≠ R·S)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Start arrow x = <strong className="text-[var(--color-text)]">[2, 1]</strong>
        </span>
      </div>

      <div className="px-4 pb-3 pt-3 sm:px-5">
        {/* Controls Row 1: Order selector */}
        <div className="mb-2 flex flex-wrap items-center gap-1.5" role="group" aria-label="Choose transformation order">
          {[
            { id: 'both' as const, label: 'Compare Both Orders' },
            { id: 'sr' as const, label: 'Rotate 1st, Shear 2nd (S·R)' },
            { id: 'rs' as const, label: 'Shear 1st, Rotate 2nd (R·S)' },
          ].map((btn) => {
            const active = mode === btn.id;
            return (
              <button
                key={btn.id}
                type="button"
                aria-pressed={active}
                onClick={() => setMode(btn.id)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {btn.label}
              </button>
            );
          })}
        </div>

        {/* Controls Row 2: Step 0 -> Step 1 -> Step 2 progression */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Animation step">
            <span className="mr-1 text-[11px] font-semibold text-[var(--color-text-subtle)]">Playback:</span>
            {[
              { id: 0 as const, label: 'Start' },
              { id: 1 as const, label: 'Step 1 (1st Warp)' },
              { id: 2 as const, label: 'Step 2 (Final)' },
            ].map((s) => {
              const active = step === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setStep(s.id)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {s.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={handleAdvanceStep}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
          >
            {step === 0 ? 'Run Step 1 →' : step === 1 ? 'Apply Step 2 →' : 'Replay from Start'}
          </button>
        </div>

        {/* Path summary pills (outside SVG so zero overlap) */}
        <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
          {showSR && (
            <div
              className="rounded-[var(--radius-md)] px-3 py-2 text-xs"
              style={{
                backgroundColor: 'color-mix(in srgb, var(--color-domain-3) 12%, transparent)',
                border: '1px solid color-mix(in srgb, var(--color-domain-3) 35%, transparent)',
              }}
            >
              <div className="font-semibold text-[var(--color-domain-3)]">
                Teal Path (S·R): Rotate 90° first, then Shear
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                [2, 1]{' '}
                <span className={step >= 1 ? 'font-bold text-[var(--color-text)]' : 'text-[var(--color-text-muted)]'}>
                  → Step 1: [-1, 2]
                </span>{' '}
                <span className={step >= 2 ? 'font-bold text-[var(--color-domain-3)]' : 'text-[var(--color-text-muted)]'}>
                  → Final: [1, 2] (top-right)
                </span>
              </div>
            </div>
          )}

          {showRS && (
            <div
              className="rounded-[var(--radius-md)] px-3 py-2 text-xs"
              style={{
                backgroundColor: 'color-mix(in srgb, var(--color-domain-5) 12%, transparent)',
                border: '1px solid color-mix(in srgb, var(--color-domain-5) 35%, transparent)',
              }}
            >
              <div className="font-semibold text-[var(--color-domain-5)]">
                Amber Path (R·S): Shear first, then Rotate 90°
              </div>
              <div className="mt-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                [2, 1]{' '}
                <span className={step >= 1 ? 'font-bold text-[var(--color-text)]' : 'text-[var(--color-text-muted)]'}>
                  → Step 1: [3, 1]
                </span>{' '}
                <span className={step >= 2 ? 'font-bold text-[var(--color-domain-5)]' : 'text-[var(--color-text-muted)]'}>
                  → Final: [-1, 3] (top-left)
                </span>
              </div>
            </div>
          )}
        </div>

        {/* SVG Grid */}
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Grid showing step ${step} of comparing Rotate-then-Shear versus Shear-then-Rotate starting from [2, 1].`}
        >
          <defs>
            <marker
              id={arrStartId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-text)" />
            </marker>
            <marker
              id={arrTealId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="7.5"
              markerHeight="7.5"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-3)" />
            </marker>
            <marker
              id={arrAmberId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="7.5"
              markerHeight="7.5"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-5)" />
            </marker>
            <marker
              id={arrTealHopId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="6.5"
              markerHeight="6.5"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="var(--color-domain-3)" />
            </marker>
            <marker
              id={arrAmberHopId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="6.5"
              markerHeight="6.5"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="var(--color-domain-5)" />
            </marker>
          </defs>

          {/* Subtle unit grid */}
          {[-4, -3, -2, -1, 1, 2, 3, 4].map((g) => (
            <line key={`gx-${g}`} x1={sx(g)} x2={sx(g)} y1={16} y2={H - 16} stroke="var(--color-border-subtle)" />
          ))}
          {[-1, 1, 2, 3, 4].map((g) => (
            <line key={`gy-${g}`} x1={28} x2={W - 28} y1={sy(g)} y2={sy(g)} stroke="var(--color-border-subtle)" />
          ))}
          <line x1={28} x2={W - 28} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.4" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border)" strokeWidth="1.4" />

          {/* Plain compass corner hints */}
          <text x={32} y={29} fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            top-left
          </text>
          <text x={W - 32} y={29} textAnchor="end" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            top-right
          </text>
          <text x={CX - 8} y={CY + 14} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            (0,0)
          </text>

          {/* Starting vector x = [2, 1] */}
          <line
            x1={CX}
            y1={CY}
            x2={startArrow.x2}
            y2={startArrow.y2}
            stroke="var(--color-text)"
            strokeWidth={step === 0 ? '3.2' : '2.2'}
            strokeOpacity={step === 0 ? 1 : 0.65}
            strokeLinecap="round"
            markerEnd={startArrow.showMarker ? `url(#${arrStartId})` : undefined}
          />
          <text
            x={sx(X.x)}
            y={sy(X.y) + 22}
            textAnchor="middle"
            fontSize="11"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            Start [2, 1]
          </text>

          {/* Teal Path (S * R): Step 1 Rotate -> [-1, 2], Step 2 Shear -> [1, 2] */}
          {showSR && step >= 1 && (
            <g>
              {/* Curved 90-degree rotation hop arrow */}
              <path
                d={srRotateArc}
                fill="none"
                stroke="var(--color-domain-3)"
                strokeWidth="1.9"
                strokeDasharray="4 3"
                strokeOpacity={step === 1 ? 0.9 : 0.65}
                markerEnd={`url(#${arrTealHopId})`}
              />
              {/* Intermediate arrow from origin to Step 1 */}
              <line
                x1={CX}
                y1={CY}
                x2={srStep1Vec.x2}
                y2={srStep1Vec.y2}
                stroke="var(--color-domain-3)"
                strokeWidth={step === 1 ? '3.2' : '1.8'}
                strokeOpacity={step === 1 ? 1 : 0.45}
                strokeLinecap="round"
                markerEnd={srStep1Vec.showMarker ? `url(#${arrTealId})` : undefined}
              />
              <circle
                cx={sx(SR_STEP1.x)}
                cy={sy(SR_STEP1.y)}
                r={step === 1 ? 5.5 : 4.5}
                fill="var(--color-bg)"
                stroke="var(--color-domain-3)"
                strokeWidth="2.2"
              />
              <text
                x={sx(SR_STEP1.x) - 12}
                y={sy(SR_STEP1.y) + 4}
                textAnchor="end"
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-3)"
              >
                Step 1 (Rotate): [-1, 2]
              </text>

              {step >= 2 && (
                <>
                  {/* Horizontal shear hop arrow */}
                  <line
                    x1={sx(SR_STEP1.x)}
                    y1={sy(SR_STEP1.y)}
                    x2={srStep2Hop.x2}
                    y2={srStep2Hop.y2}
                    stroke="var(--color-domain-3)"
                    strokeWidth="2.1"
                    strokeDasharray="4 3"
                    markerEnd={srStep2Hop.showMarker ? `url(#${arrTealHopId})` : undefined}
                  />
                  {/* Final arrow from origin */}
                  <line
                    x1={CX}
                    y1={CY}
                    x2={srFinalVec.x2}
                    y2={srFinalVec.y2}
                    stroke="var(--color-domain-3)"
                    strokeWidth="3.2"
                    strokeLinecap="round"
                    markerEnd={srFinalVec.showMarker ? `url(#${arrTealId})` : undefined}
                  />
                  <text
                    x={sx(SR_FINAL.x) + 12}
                    y={sy(SR_FINAL.y) - 4}
                    textAnchor="start"
                    fontSize="11"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-domain-3)"
                  >
                    Final S·R: [1, 2]
                  </text>
                </>
              )}
            </g>
          )}

          {/* Amber Path (R * S): Step 1 Shear -> [3, 1], Step 2 Rotate -> [-1, 3] */}
          {showRS && step >= 1 && (
            <g>
              {/* Horizontal shear hop arrow */}
              <line
                x1={sx(X.x)}
                y1={sy(X.y)}
                x2={rsStep1Hop.x2}
                y2={rsStep1Hop.y2}
                stroke="var(--color-domain-5)"
                strokeWidth="2.1"
                strokeDasharray="4 3"
                strokeOpacity={step === 1 ? 0.95 : 0.7}
                markerEnd={rsStep1Hop.showMarker ? `url(#${arrAmberHopId})` : undefined}
              />
              {/* Intermediate arrow from origin to Step 1 */}
              <line
                x1={CX}
                y1={CY}
                x2={rsStep1Vec.x2}
                y2={rsStep1Vec.y2}
                stroke="var(--color-domain-5)"
                strokeWidth={step === 1 ? '3.2' : '1.8'}
                strokeOpacity={step === 1 ? 1 : 0.45}
                strokeLinecap="round"
                markerEnd={rsStep1Vec.showMarker ? `url(#${arrAmberId})` : undefined}
              />
              <circle
                cx={sx(RS_STEP1.x)}
                cy={sy(RS_STEP1.y)}
                r={step === 1 ? 5.5 : 4.5}
                fill="var(--color-bg)"
                stroke="var(--color-domain-5)"
                strokeWidth="2.2"
              />
              <text
                x={sx(RS_STEP1.x) + 12}
                y={sy(RS_STEP1.y) - 4}
                textAnchor="start"
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-5)"
              >
                Step 1 (Shear): [3, 1]
              </text>

              {step >= 2 && (
                <>
                  {/* Curved 90-degree rotation hop arrow */}
                  <path
                    d={rsRotateArc}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2.1"
                    strokeDasharray="4 3"
                    markerEnd={`url(#${arrAmberHopId})`}
                  />
                  {/* Final arrow from origin */}
                  <line
                    x1={CX}
                    y1={CY}
                    x2={rsFinalVec.x2}
                    y2={rsFinalVec.y2}
                    stroke="var(--color-domain-5)"
                    strokeWidth="3.2"
                    strokeLinecap="round"
                    markerEnd={rsFinalVec.showMarker ? `url(#${arrAmberId})` : undefined}
                  />
                  <text
                    x={sx(RS_FINAL.x) - 12}
                    y={sy(RS_FINAL.y) - 4}
                    textAnchor="end"
                    fontSize="11"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-domain-5)"
                  >
                    Final R·S: [-1, 3]
                  </text>
                </>
              )}
            </g>
          )}

          {/* Center origin dot */}
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.5" />
        </svg>
      </div>

      {/* Reactive Takeaway Banner */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {step === 0 ? (
            <>
              <strong className="text-[var(--color-text)]">Ready at Start [2, 1]:</strong> Both orders start from the
              exact same arrow pointing 2 steps East and 1 step North. Click{' '}
              <strong className="text-[var(--color-accent-text)]">Run Step 1 →</strong> to apply the first warp!
            </>
          ) : step === 1 ? (
            mode === 'sr' ? (
              <>
                <strong className="text-[var(--color-domain-3)]">Step 1 Complete (Rotate 90° first):</strong> Our arrow
                swung counter-clockwise from <span className="font-mono">[2, 1]</span> into the{' '}
                <strong className="text-[var(--color-text)]">top-left</strong> at{' '}
                <span className="font-mono font-semibold text-[var(--color-text)]">[-1, 2]</span>. Now click{' '}
                <strong className="text-[var(--color-accent-text)]">Apply Step 2 →</strong> to slide it right (Shear)!
              </>
            ) : mode === 'rs' ? (
              <>
                <strong className="text-[var(--color-domain-5)]">Step 1 Complete (Shear first):</strong> Sliding
                sideways pushed <span className="font-mono">[2, 1]</span> farther right to{' '}
                <span className="font-mono font-semibold text-[var(--color-text)]">[3, 1]</span>. Now click{' '}
                <strong className="text-[var(--color-accent-text)]">Apply Step 2 →</strong> to rotate that longer arrow
                90° counter-clockwise!
              </>
            ) : (
              <>
                <strong className="text-[var(--color-text)]">After Step 1, the paths already split!</strong> Rotating
                first swung the teal arrow into the <strong className="text-[var(--color-text)]">top-left</strong> at{' '}
                <span className="font-mono">[-1, 2]</span>, while shearing first slid the amber arrow farther right to{' '}
                <span className="font-mono">[3, 1]</span>. Click{' '}
                <strong className="text-[var(--color-accent-text)]">Apply Step 2 →</strong> to watch where both orders
                finally land!
              </>
            )
          ) : mode === 'sr' ? (
            <>
              <strong className="text-[var(--color-domain-3)]">Final S·R Result = [1, 2] (top-right):</strong> Because
              we rotated first to <span className="font-mono">[-1, 2]</span>, the horizontal shear slid it 2 units right
              across the vertical axis into the <strong className="text-[var(--color-text)]">top-right</strong> at{' '}
              <span className="font-mono font-semibold text-[var(--color-text)]">[1, 2]</span>. Switch to{' '}
              <strong className="text-[var(--color-text)]">Compare Both Orders</strong> to see what happens when you
              reverse the steps!
            </>
          ) : mode === 'rs' ? (
            <>
              <strong className="text-[var(--color-domain-5)]">Final R·S Result = [-1, 3] (top-left):</strong> Because
              we sheared first to <span className="font-mono">[3, 1]</span>, rotating 90° swung that stretched arrow
              high into the <strong className="text-[var(--color-text)]">top-left</strong> at{' '}
              <span className="font-mono font-semibold text-[var(--color-text)]">[-1, 3]</span>. Switch to{' '}
              <strong className="text-[var(--color-text)]">Compare Both Orders</strong> to compare it side by side!
            </>
          ) : (
            <>
              <strong className="text-[var(--color-text)]">Same two warps, totally different destinations!</strong>{' '}
              Just like putting on socks then shoes versus shoes then socks,{' '}
              <strong className="text-[var(--color-domain-3)]">Rotate then Shear (S·R)</strong> finishes in the{' '}
              <strong className="text-[var(--color-text)]">top-right at [1, 2]</strong>, while{' '}
              <strong className="text-[var(--color-domain-5)]">Shear then Rotate (R·S)</strong> finishes in the{' '}
              <strong className="text-[var(--color-text)]">top-left at [-1, 3]</strong>.
            </>
          )}
        </div>
      </div>
    </div>
  );
}
