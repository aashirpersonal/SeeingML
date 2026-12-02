import { useId, useState } from 'react';

const W = 640;
const H = 274;
const CX = 320;
const CY = 132;
const LEN = 84; // 4.0 units -> 21px per unit

function cleanZero(n: number) {
  return Math.abs(n) < 0.005 ? 0 : n;
}

function fmtCoord(n: number) {
  const c = cleanZero(n);
  return c.toFixed(2);
}

function fmtSignedFactor(n: number) {
  const c = cleanZero(n);
  const str = c.toFixed(2);
  return c < 0 ? `(${str})` : str;
}

function shortenEnd(x1: number, y1: number, x2: number, y2: number, trim: number) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len <= trim) return { x: x1, y: y1, len };
  const ratio = (len - trim) / len;
  return {
    x: Number((x1 + dx * ratio).toFixed(1)),
    y: Number((y1 + dy * ratio).toFixed(1)),
    len,
  };
}

export function DotProductAngleLab() {
  const [deg, setDeg] = useState(45); // 0..360 step 5
  const uid = useId().replace(/:/g, '');
  const sId = `dot-angle-${uid}`;
  const arrowUId = `dot-arrow-u-${uid}`;
  const arrowVId = `dot-arrow-v-${uid}`;

  const rad = (deg * Math.PI) / 180;
  const vx = cleanZero(Number((4 * Math.cos(rad)).toFixed(2)));
  const vy = cleanZero(Number((4 * Math.sin(rad)).toFixed(2)));
  // Fixed u = [4, 0], so u · v = 4 * vx + 0 * vy
  const dot = cleanZero(Number((4 * 4 * Math.cos(rad)).toFixed(1)));
  const cosVal = cleanZero(Number(Math.cos(rad).toFixed(2)));

  const uxPx = CX + LEN;
  const vxPx = Number((CX + Math.cos(rad) * LEN).toFixed(1));
  const vyPx = Number((CY - Math.sin(rad) * LEN).toFixed(1));

  const uShaft = shortenEnd(CX, CY, uxPx, CY, 7.5);
  const vShaft = shortenEnd(CX, CY, vxPx, vyPx, 7.5);

  const isRightAngle = deg === 90 || deg === 270;
  const statusColor =
    Math.abs(dot) < 0.05
      ? 'var(--color-domain-5)'
      : dot > 0
        ? 'var(--color-domain-4)'
        : 'var(--color-domain-6)';

  // Subtle angle arc from 0 deg to deg (counter-clockwise in SVG)
  const arcR = 26;
  const arcEndX = Number((CX + arcR * Math.cos(rad)).toFixed(1));
  const arcEndY = Number((CY - arcR * Math.sin(rad)).toFixed(1));
  const largeArc = deg > 180 ? 1 : 0;

  const cosLabel = cosVal > 0 ? `+${cosVal.toFixed(2)}` : cosVal.toFixed(2);
  const dotLabel = dot > 0 ? `+${dot.toFixed(1)}` : dot.toFixed(1);
  const shadowLabel = vx > 0 ? `+${vx.toFixed(2)}` : vx.toFixed(2);

  const takeaway = (() => {
    if (deg === 0 || deg === 360) {
      return 'Same way (0°): both arrows point in the exact same direction, so the alignment dial cos(0°) hits its max of +1.00. Arrow v casts its full positive shadow (+4.00) onto u, giving the biggest positive Dot Product (+16.0).';
    }
    if (isRightAngle) {
      return `Right angle (${deg}°): the two arrows are perpendicular (also called orthogonal). The alignment dial cos(${deg}°) = 0.00, arrow v casts zero shadow along u, and the Dot Product is exact 0.0, meaning zero shared direction.`;
    }
    if (deg === 180) {
      return 'Opposite directions (180°): the alignment dial cos(180°) hits -1.00. Arrow v casts a full backward shadow (-4.00) opposite to u, giving the biggest negative Dot Product (-16.0).';
    }
    if (dot > 12) {
      return `Nearly the same way (${deg}°): the alignment dial cos(${deg}°) = ${cosLabel} is close to +1, so arrow v casts a long positive shadow (${shadowLabel}) along u and gives a strong positive Dot Product (${dotLabel}).`;
    }
    if (dot > 0) {
      return `Pointing partly the same way (${deg}°): because the angle is narrower than a 90° right angle, the alignment dial cos(${deg}°) = ${cosLabel} stays positive, giving a positive shadow (${shadowLabel}) and Dot Product (${dotLabel}).`;
    }
    if (dot < -12) {
      return `Nearly opposite directions (${deg}°): the alignment dial cos(${deg}°) = ${cosLabel} is close to -1, casting a long backward shadow (${shadowLabel}) and a strong negative Dot Product (${dotLabel}).`;
    }
    return `Pointing partly away (${deg}°): because the angle is wider than a 90° right angle, the alignment dial cos(${deg}°) = ${cosLabel} turns negative, casting a backward shadow (${shadowLabel}) and a negative Dot Product (${dotLabel}).`;
  })();

  // Position v label cleanly outside the circle along its ray
  const vLabelX = Number((CX + Math.cos(rad) * (LEN + 18)).toFixed(1));
  const vLabelY = Number((CY - Math.sin(rad) * (LEN + 16) + 4).toFixed(1));
  const vLabelAnchor =
    Math.cos(rad) > 0.2 ? 'start' : Math.cos(rad) < -0.2 ? 'end' : 'middle';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: statusColor }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Rotate the Dot Product
          </span>
        </div>

        <span className="font-mono text-xs font-bold" style={{ color: statusColor }}>
          u · v = {dotLabel}
        </span>
      </div>

      {/* Live slot-by-slot arithmetic strip right next to u · v and shadow geometry */}
      <div className="grid grid-cols-1 gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 text-xs sm:grid-cols-2 sm:px-5">
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Slot-by-Slot Math (u · v)
          </div>
          <div className="mt-0.5 font-mono text-[var(--color-text)]">
            4 × {fmtSignedFactor(vx)} + 0 × {fmtSignedFactor(vy)} ={' '}
            <strong style={{ color: statusColor }}>{dotLabel}</strong>
          </div>
        </div>

        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Shadow &amp; Alignment Dial (cos of angle)
          </div>
          <div className="mt-0.5 font-mono text-[var(--color-text)]">
            cos({deg}°) = <strong style={{ color: statusColor }}>{cosLabel}</strong> · Shadow:{' '}
            <strong style={{ color: statusColor }}>{shadowLabel}</strong>
          </div>
        </div>
      </div>

      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Dot product between u=[4, 0] and rotated v=[${fmtCoord(vx)}, ${fmtCoord(vy)}] at ${deg} degrees equals ${dotLabel}`}
        >
          <defs>
            <marker id={arrowUId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-domain-3)" />
            </marker>
            <marker id={arrowVId} viewBox="0 0 12 12" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="3.5" refY="6" orient="auto">
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-accent)" />
            </marker>
          </defs>

          {/* Axes & rotation circle */}
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border-subtle)" />
          <line x1={CX} x2={CX} y1={18} y2={H - 22} stroke="var(--color-border-subtle)" />
          <circle
            cx={CX}
            cy={CY}
            r={LEN}
            fill="none"
            stroke="var(--color-border)"
            strokeDasharray="3 3"
            opacity={0.7}
          />

          {/* Angle indicator: right-angle square at 90/270 or smooth arc otherwise */}
          {isRightAngle ? (
            <rect
              x={CX}
              y={deg === 90 ? CY - 13 : CY}
              width={13}
              height={13}
              fill="none"
              stroke="var(--color-domain-5)"
              strokeWidth="1.8"
            />
          ) : (
            deg > 0 &&
            deg < 360 && (
              <path
                d={`M ${CX + arcR} ${CY} A ${arcR} ${arcR} 0 ${largeArc} 0 ${arcEndX} ${arcEndY}`}
                fill="none"
                stroke="var(--color-text-subtle)"
                strokeWidth="1.5"
                opacity={0.8}
              />
            )
          )}

          {/* Drop line and colored shadow along u */}
          <line
            x1={vxPx}
            y1={vyPx}
            x2={vxPx}
            y2={CY}
            stroke={statusColor}
            strokeWidth="1.6"
            strokeDasharray="4 3"
          />
          {Math.abs(vxPx - CX) > 1 && (
            <line
              x1={CX}
              y1={CY}
              x2={vxPx}
              y2={CY}
              stroke={statusColor}
              strokeWidth="6.5"
              opacity={0.38}
              strokeLinecap="round"
            />
          )}

          {/* Fixed u = [4, 0] */}
          <line
            x1={CX}
            y1={CY}
            x2={uShaft.x}
            y2={uShaft.y}
            stroke="var(--color-domain-3)"
            strokeWidth="3.2"
            strokeLinecap="butt"
            markerEnd={`url(#${arrowUId})`}
          />
          <text
            x={uxPx + 10}
            y={CY + 4}
            fontSize="11.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-domain-3)"
          >
            u = [4, 0]
          </text>

          {/* Rotating v */}
          <line
            x1={CX}
            y1={CY}
            x2={vShaft.x}
            y2={vShaft.y}
            stroke="var(--color-accent)"
            strokeWidth="3.4"
            strokeLinecap="butt"
            markerEnd={`url(#${arrowVId})`}
          />
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />

          {/* Direct tip label for v (skip colliding right on top of u at 0/360) */}
          <text
            x={deg === 0 || deg === 360 ? uxPx + 10 : vLabelX}
            y={deg === 0 || deg === 360 ? CY - 14 : vLabelY}
            textAnchor={deg === 0 || deg === 360 ? 'start' : vLabelAnchor}
            fontSize="11.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-accent-text)"
          >
            v = [{fmtCoord(vx)}, {fmtCoord(vy)}]
          </text>

          <text x={W / 2} y={H - 10} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Thick colored shadow along the horizontal axis shows how much of v agrees with u.
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Angle presets">
          {[
            { label: 'Same Way (0°)', v: 0 },
            { label: 'Tilted (45°)', v: 45 },
            { label: 'Right Angle (90°)', v: 90 },
            { label: 'Opposite (180°)', v: 180 },
          ].map((p) => (
            <button
              key={p.v}
              type="button"
              aria-pressed={deg === p.v}
              onClick={() => setDeg(p.v)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                deg === p.v
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="mb-1 flex justify-between text-xs">
          <label htmlFor={sId} className="font-medium text-[var(--color-text)]">
            Rotate arrow v (0° to 360°)
          </label>
          <span className="font-mono font-semibold text-[var(--color-accent-text)]">{deg}°</span>
        </div>
        <input
          id={sId}
          type="range"
          min={0}
          max={360}
          step={5}
          value={deg}
          onChange={(e) => setDeg(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
