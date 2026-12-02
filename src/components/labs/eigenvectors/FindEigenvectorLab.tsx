import { useId, useState } from 'react';

const W = 680;
const H = 264;
const CX = 340;
const CY = 140;
const SCALE = 35;

// Symmetric matrix A = [[2, 1], [1, 2]] -> hidden eigenvectors at 45 deg (lambda=3) and 135 deg (lambda=1)
const A = [
  [2, 1],
  [1, 2],
] as const;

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

export function FindEigenvectorLab() {
  const [deg, setDeg] = useState(15);
  const [foundFirst, setFoundFirst] = useState(false);
  const [foundSecond, setFoundSecond] = useState(false);

  const degId = useId();
  const vMarkerId = useId();
  const avMarkerId = useId();

  const updateDeg = (nextDeg: number) => {
    const clamped = Math.max(0, Math.min(180, nextDeg));
    setDeg(clamped);
    if (Math.abs(clamped - 45) <= 1) setFoundFirst(true);
    if (Math.abs(clamped - 135) <= 1) setFoundSecond(true);
  };

  const rad = (deg * Math.PI) / 180;
  const vx = Math.cos(rad);
  const vy = Math.sin(rad);

  const avx = A[0][0] * vx + A[0][1] * vy;
  const avy = A[1][0] * vx + A[1][1] * vy;

  const avMag = Math.hypot(avx, avy);
  const dot = vx * avx + vy * avy;
  const cosGap = Math.max(-1, Math.min(1, dot / avMag));
  const angleGapDeg = Number(((Math.acos(cosGap) * 180) / Math.PI).toFixed(1));

  const isEigen = angleGapDeg <= 0.5;
  const eigenVal = Number(dot.toFixed(2));
  const foundCount = (foundFirst ? 1 : 0) + (foundSecond ? 1 : 0);

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Faint rail line through v
  const lineStart = { x: -3.7 * vx, y: -3.7 * vy };
  const lineEnd = { x: 3.7 * vx, y: 3.7 * vy };

  const vTipX = sx(vx);
  const vTipY = sy(vy);
  const avTipX = sx(avx);
  const avTipY = sy(avy);

  const vEnd = trimArrowLine(CX, CY, vTipX, vTipY, 7);
  const avEnd = trimArrowLine(CX, CY, avTipX, avTipY, 8);

  // Angle wedge between v and A*v when not aligned
  const avRad = Math.atan2(avy, avx);
  let angleDiff = avRad - rad;
  while (angleDiff > Math.PI) angleDiff -= 2 * Math.PI;
  while (angleDiff < -Math.PI) angleDiff += 2 * Math.PI;
  const arcR = 26;
  const arcStartX = Number((CX + arcR * Math.cos(rad)).toFixed(1));
  const arcStartY = Number((CY - arcR * Math.sin(rad)).toFixed(1));
  const arcEndX = Number((CX + arcR * Math.cos(avRad)).toFixed(1));
  const arcEndY = Number((CY - arcR * Math.sin(avRad)).toFixed(1));
  const arcSweep = angleDiff > 0 ? 0 : 1;

  const avColor = isEigen ? 'var(--color-domain-4)' : 'var(--color-domain-5)';
  const isSameLengthMatch = isEigen && Math.abs(avMag - 1) < 0.15;

  const presets = [
    { label: 'Start (15°)', angle: 15 },
    { label: 'Straight up (90°)', angle: 90 },
    { label: 'Far left (165°)', angle: 165 },
  ];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Hunt the Hidden Eigenvectors
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-0.5 font-mono text-[11px] font-medium text-[var(--color-text-muted)]">
            Discovered: <strong className="text-[var(--color-text)]">{foundCount} / 2</strong>
          </span>
          <span
            className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
            style={{
              backgroundColor: isEigen
                ? 'color-mix(in srgb, var(--color-domain-4) 16%, transparent)'
                : 'color-mix(in srgb, var(--color-domain-5) 16%, transparent)',
              color: avColor,
            }}
          >
            {isEigen
              ? `Locked on! λ = ${eigenVal.toFixed(1)}`
              : `Tilted off rail by ${angleGapDeg.toFixed(1)}°`}
          </span>
        </div>
      </div>

      <div className="px-4 pb-3 pt-3">
        {/* Legend + neutral discovery presets */}
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--color-text-muted)]">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
              <strong className="font-medium text-[var(--color-text)]">Your arrow (v)</strong>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: avColor }}
                aria-hidden="true"
              />
              <strong className="font-medium text-[var(--color-text)]">Transformed arrow (A·v)</strong>
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {presets.map((p) => (
              <button
                key={p.angle}
                type="button"
                aria-pressed={deg === p.angle}
                onClick={() => updateDeg(p.angle)}
                className={`min-h-[30px] rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                  deg === p.angle
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Your arrow v at ${deg} degrees compared with transformed arrow A times v, tilt gap ${angleGapDeg} degrees`}
        >
          <defs>
            <marker
              id={vMarkerId}
              viewBox="0 0 9 9"
              refX="2"
              refY="4.5"
              markerWidth="9"
              markerHeight="9"
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M 0 1 L 9 4.5 L 0 8 Z" fill="var(--color-accent)" />
            </marker>
            <marker
              id={avMarkerId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="10"
              markerHeight="10"
              orient="auto"
              markerUnits="userSpaceOnUse"
            >
              <path d="M 0 1 L 10 5 L 0 9 Z" fill={avColor} />
            </marker>
          </defs>

          {/* Axes */}
          <line x1={32} x2={W - 32} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <text x={W - 24} y={CY + 4} fontSize="10.5" fill="var(--color-text-subtle)" fontFamily="var(--font-mono)">
            x
          </text>
          <text x={CX + 6} y={24} fontSize="10.5" fill="var(--color-text-subtle)" fontFamily="var(--font-mono)">
            y
          </text>

          {/* Unit circle reference */}
          <circle cx={CX} cy={CY} r={SCALE} fill="none" stroke="var(--color-border)" strokeDasharray="3 3" />
          <text
            x={CX}
            y={CY + SCALE + 14}
            textAnchor="middle"
            fontSize="9.5"
            fill="var(--color-text-subtle)"
          >
            Length 1 circle
          </text>

          {/* Dashed rail line through v */}
          <line
            x1={sx(lineStart.x)}
            y1={sy(lineStart.y)}
            x2={sx(lineEnd.x)}
            y2={sy(lineEnd.y)}
            stroke={isEigen ? 'var(--color-domain-4)' : 'var(--color-border)'}
            strokeWidth={isEigen ? 2.4 : 1.4}
            strokeDasharray="6 4"
            strokeOpacity={isEigen ? 0.85 : 0.75}
          />

          {/* Angle gap wedge when off rail */}
          {!isEigen && angleGapDeg >= 1 && (
            <g>
              <path
                d={`M ${CX} ${CY} L ${arcStartX} ${arcStartY} A ${arcR} ${arcR} 0 0 ${arcSweep} ${arcEndX} ${arcEndY} Z`}
                fill="var(--color-domain-5)"
                fillOpacity={0.18}
              />
              <path
                d={`M ${arcStartX} ${arcStartY} A ${arcR} ${arcR} 0 0 ${arcSweep} ${arcEndX} ${arcEndY}`}
                fill="none"
                stroke="var(--color-domain-5)"
                strokeWidth="1.6"
              />
            </g>
          )}

          {/* Soft glow ring when A*v and v match at identical length (135 deg) */}
          {isSameLengthMatch && (
            <circle
              cx={avTipX}
              cy={avTipY}
              r={12}
              fill="var(--color-domain-4)"
              fillOpacity={0.22}
              stroke="var(--color-domain-4)"
              strokeWidth="1.5"
            />
          )}

          {/* Transformed arrow A*v */}
          {avEnd.hasShaft && (
            <line
              x1={CX}
              y1={CY}
              x2={avEnd.x}
              y2={avEnd.y}
              stroke={avColor}
              strokeWidth={isSameLengthMatch ? 5.5 : 3.6}
              strokeLinecap="round"
              markerEnd={`url(#${avMarkerId})`}
            />
          )}

          {/* Your arrow v */}
          {vEnd.hasShaft && (
            <line
              x1={CX}
              y1={CY}
              x2={vEnd.x}
              y2={vEnd.y}
              stroke="var(--color-accent)"
              strokeWidth={isSameLengthMatch ? 2.4 : 3.1}
              strokeLinecap="round"
              markerEnd={`url(#${vMarkerId})`}
            />
          )}

          {/* Origin */}
          <circle cx={CX} cy={CY} r={3.6} fill="var(--color-text)" />

          {/* Clean corner readout inside SVG */}
          <text x={20} y={24} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            Matrix A = [[2, 1], [1, 2]]
          </text>
          <text x={20} y={42} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            Your arrow (v) at {deg}°: [{vx.toFixed(2)}, {vy.toFixed(2)}]
          </text>
          <text x={20} y={59} fontSize="10.5" fontWeight="600" fill={avColor}>
            Transformed arrow (A·v): [{avx.toFixed(2)}, {avy.toFixed(2)}] ({avMag.toFixed(2)}× length)
          </text>

          {/* Compact lock-on callout near tip */}
          {isEigen && (
            <text
              x={Number((avTipX + (avx >= 0 ? 12 : -12)).toFixed(1))}
              y={Number((avTipY - 10).toFixed(1))}
              textAnchor={avx >= 0 ? 'start' : 'end'}
              fontSize="11"
              fontWeight="700"
              fill="var(--color-domain-4)"
            >
              Same rail! λ = {eigenVal.toFixed(1)}
            </text>
          )}
        </svg>

        {/* Live plain-English metric cards */}
        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <div className="text-[11px] text-[var(--color-text-subtle)]">Your arrow (v) angle</div>
            <div className="font-mono text-sm font-semibold text-[var(--color-accent-text)]">
              {deg}° (length 1.00)
            </div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <div className="text-[11px] text-[var(--color-text-subtle)]">Transformed arrow (A·v) length</div>
            <div className="font-mono text-sm font-semibold" style={{ color: avColor }}>
              {avMag.toFixed(2)}×
            </div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
            <div className="text-[11px] text-[var(--color-text-subtle)]">Tilt away from rail</div>
            <div className="font-mono text-sm font-semibold" style={{ color: avColor }}>
              {isEigen ? '0.0° (Aligned!)' : `${angleGapDeg.toFixed(1)}°`}
            </div>
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="text-xs">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
            <label htmlFor={degId} className="font-medium text-[var(--color-text)]">
              Step 1: Sweep your arrow angle (0° to 180°) until the transformed arrow locks onto the rail
            </label>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => updateDeg(deg - 5)}
                disabled={deg <= 0}
                aria-label="Decrease angle by 5 degrees"
                className="min-h-[28px] min-w-[34px] rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 font-mono text-xs text-[var(--color-text)] disabled:opacity-40"
              >
                -5°
              </button>
              <span className="min-w-[40px] text-center font-mono font-semibold text-[var(--color-accent-text)]">
                {deg}°
              </span>
              <button
                type="button"
                onClick={() => updateDeg(deg + 5)}
                disabled={deg >= 180}
                aria-label="Increase angle by 5 degrees"
                className="min-h-[28px] min-w-[34px] rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 font-mono text-xs text-[var(--color-text)] disabled:opacity-40"
              >
                +5°
              </button>
            </div>
          </div>
          <input
            id={degId}
            type="range"
            min={0}
            max={180}
            step={5}
            value={deg}
            onChange={(e) => updateDeg(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <div aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isEigen ? (
            foundCount === 2 ? (
              <span>
                <strong className="text-[var(--color-domain-4)]">Both hidden eigenvectors discovered!</strong> At{' '}
                <strong className="text-[var(--color-text)]">{deg}°</strong>, matrix A does not bend your arrow at all:
                it simply scales it by <strong className="text-[var(--color-text)]">λ = {eigenVal.toFixed(1)}</strong>{' '}
                (A·v = {eigenVal.toFixed(1)}·v). Notice that the two eigenvectors (45° with 3.0× stretch and 135° with
                1.0× length) sit exactly 90° apart.
              </span>
            ) : (
              <span>
                <strong className="text-[var(--color-domain-4)]">Eigenvector locked on!</strong> At{' '}
                <strong className="text-[var(--color-text)]">{deg}°</strong>, the transformed arrow (A·v) stays right on
                your arrow&apos;s rail with stretch factor{' '}
                <strong className="text-[var(--color-text)]">λ = {eigenVal.toFixed(1)}</strong> (A·v ={' '}
                {eigenVal.toFixed(1)}·v). You found 1 of 2 hidden directions: keep sweeping the slider to discover the
                second one!
              </span>
            )
          ) : angleGapDeg <= 10 ? (
            <span>
              <strong className="text-[var(--color-text)]">Getting very close!</strong> At{' '}
              <strong className="text-[var(--color-text)]">{deg}°</strong>, the transformed arrow (A·v) is only{' '}
              <strong className="text-[var(--color-text)]">{angleGapDeg.toFixed(1)}°</strong> off your rail. Nudge the
              angle slightly until the rail lights up green!
            </span>
          ) : (
            <span>
              At <strong className="text-[var(--color-text)]">{deg}°</strong>, matrix A knocks the transformed arrow
              (A·v) sideways by <strong className="text-[var(--color-text)]">{angleGapDeg.toFixed(1)}°</strong>, so
              this direction is not an eigenvector. Sweep the slider across the half-circle and watch that amber tilt
              wedge shrink to 0°.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
