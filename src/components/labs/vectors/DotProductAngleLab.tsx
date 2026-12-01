import { useId, useState } from 'react';

const W = 680;
const H = 232;
const CX = 340;
const CY = 122;
const LEN = 88; // length = 4.0 units -> 4*22px

export function DotProductAngleLab() {
  const [deg, setDeg] = useState(45); // integer 0..360 step 5
  const sId = useId();

  const rad = (deg * Math.PI) / 180;
  const vx = Number((4 * Math.cos(rad)).toFixed(2));
  const vy = Number((4 * Math.sin(rad)).toFixed(2));
  // Fixed u = [4, 0]
  const dot = Number((4 * vx).toFixed(2));
  const cosTheta = Number(Math.cos(rad).toFixed(2));

  const uxPx = CX + LEN;
  const vxPx = Number((CX + Math.cos(rad) * LEN).toFixed(1));
  const vyPx = Number((CY - Math.sin(rad) * LEN).toFixed(1));

  const color = dot > 1 ? '#4aaa80' : dot < -1 ? '#c45c5c' : '#d4904a';
  const verdict =
    dot > 12
      ? 'Strongly Aligned (Positive Dot Product): both arrows point in nearly the same direction, casting a long positive shadow!'
      : Math.abs(dot) <= 1.2
        ? 'Perpendicular / Orthogonal (90° -> Dot Product ≈ 0): zero shared direction! Two features or embeddings with dot product 0 are completely unrelated.'
        : dot < -12
          ? 'Opposite Directions (Negative Dot Product): pointing 180° apart gives the maximum negative score (-16).'
          : dot > 0
            ? 'Partially Aligned (Positive Dot Product): they share an acute angle (< 90°), so the shadow projection stays positive.'
            : 'Opposing Angle (> 90°): obtuse angle produces a negative shadow projection.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Rotate the Dot Product (Alignment &amp; Shadow Projection)
          </span>
        </div>

        <span className="font-mono text-xs font-bold" style={{ color }}>
          u · v = {dot.toFixed(1)} (cos {deg}° = {cosTheta.toFixed(2)})
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Dot product between u=[4,0] and rotated v at ${deg} degrees equals ${dot}`}>
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border-subtle)" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border-subtle)" />
          <circle cx={CX} cy={CY} r={LEN} fill="none" stroke="var(--color-border)" strokeDasharray="3 3" opacity={0.6} />

          {/* Orthogonal drop line + shadow on u */}
          <line x1={vxPx} y1={vyPx} x2={vxPx} y2={CY} stroke={color} strokeWidth="1.6" strokeDasharray="4 3" />
          <line x1={CX} y1={CY} x2={vxPx} y2={CY} stroke={color} strokeWidth="5" opacity={0.45} strokeLinecap="round" />

          {/* Fixed u = [4, 0] */}
          <line x1={CX} y1={CY} x2={uxPx} y2={CY} stroke="#4aadbd" strokeWidth="3" strokeLinecap="round" />
          <circle cx={uxPx} cy={CY} r={5.5} fill="#4aadbd" />
          <text x={uxPx + 10} y={CY + 4} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aadbd">u = [4, 0]</text>

          {/* Rotating v */}
          <line x1={CX} y1={CY} x2={vxPx} y2={vyPx} stroke="var(--color-accent)" strokeWidth="3.2" strokeLinecap="round" />
          <circle cx={vxPx} cy={vyPx} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />

          <text x={52} y={32} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
            v = [{vx}, {vy}] · Angle θ = {deg}°
          </text>
          <text x={W / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Thick coloured shadow along the x-axis shows how much of v agrees with u!
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Angle presets">
          {[
            { label: '0° Aligned (+16)', v: 0 },
            { label: '45° Acute (+11.3)', v: 45 },
            { label: '90° Orthogonal (0)', v: 90 },
            { label: '180° Opposite (-16)', v: 180 },
          ].map((p) => (
            <button key={p.v} type="button" aria-pressed={deg === p.v} onClick={() => setDeg(p.v)} className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 text-xs font-medium ${deg === p.v ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white' : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'}`}>
              {p.label}
            </button>
          ))}
        </div>

        <div className="mb-1 flex justify-between text-xs">
          <label htmlFor={sId} className="font-medium text-[var(--color-text)]">Rotate Vector v (0° to 360°)</label>
          <span className="font-mono text-[var(--color-accent-text)]">{deg}°</span>
        </div>
        <input id={sId} type="range" min={0} max={360} step={5} value={deg} onChange={(e) => setDeg(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {verdict}
        </p>
      </div>
    </div>
  );
}
