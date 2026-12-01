import { useId, useState } from 'react';

const W = 680;
const H = 240;
const CX = 340;
const CY = 124;
const SCALE = 34;

export function DeterminantAreaLab() {
  // Integer sliders divided by 2 -> step 0.5 cleanly without float hydration quirks
  const [aInt, setAInt] = useState(4); // 2.0
  const [bInt, setBInt] = useState(2); // 1.0 (shear)
  const [dInt, setDInt] = useState(3); // 1.5
  const aId = useId();
  const bId = useId();
  const dId = useId();

  const a = aInt / 2;
  const b = bInt / 2;
  const d = dInt / 2;
  const det = Number((a * d).toFixed(2));
  const area = Math.abs(det);

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Unit square corners mapped by [[a, b], [0, d]]
  const p0 = { x: 0, y: 0 };
  const p1 = { x: a, y: 0 };
  const p2 = { x: a + b, y: d };
  const p3 = { x: b, y: d };
  const poly = `${sx(p0.x)},${sy(p0.y)} ${sx(p1.x)},${sy(p1.y)} ${sx(p2.x)},${sy(p2.y)} ${sx(p3.x)},${sy(p3.y)}`;

  const statusTone =
    det === 0
      ? { badge: 'SINGULAR (det = 0, Non-Invertible!)', color: '#e06c60' }
      : det < 0
        ? { badge: `MIRROR FLIPPED (det = ${det.toFixed(2)})`, color: '#d97757' }
        : { badge: `INVERTIBLE (Area × ${area.toFixed(2)})`, color: '#4aaa80' };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: The Determinant = Area Multiplier &amp; Invertibility Check
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{
            backgroundColor: `${statusTone.color}20`,
            color: statusTone.color,
          }}
        >
          {statusTone.badge}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Transformed unit square with determinant ${det.toFixed(2)} and area ${area.toFixed(2)}`}
        >
          {/* Axes */}
          <line x1={32} x2={W - 32} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.2" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border)" strokeWidth="1.2" />

          {/* Original 1x1 unit square reference */}
          <rect
            x={sx(0)}
            y={sy(1)}
            width={SCALE}
            height={SCALE}
            fill="none"
            stroke="var(--color-text-muted)"
            strokeWidth="1.5"
            strokeDasharray="4 3"
          />

          {/* Transformed unit square parallelogram */}
          <polygon
            points={poly}
            fill={statusTone.color}
            fillOpacity={det === 0 ? 0.1 : 0.24}
            stroke={statusTone.color}
            strokeWidth="2.4"
          />

          {/* Basis arrows */}
          <line x1={CX} y1={CY} x2={sx(p1.x)} y2={sy(p1.y)} stroke="#4aadbd" strokeWidth="3.2" strokeLinecap="round" />
          <line x1={CX} y1={CY} x2={sx(p3.x)} y2={sy(p3.y)} stroke="#4aaa80" strokeWidth="3.2" strokeLinecap="round" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Matrix & area readout */}
          <text x={24} y={28} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            A = [[{a.toFixed(1)}, {b.toFixed(1)}], [0.0, {d.toFixed(1)}]]
          </text>
          <text x={24} y={46} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill={statusTone.color}>
            det(A) = ({a.toFixed(1)})({d.toFixed(1)}) - 0 = {det.toFixed(2)}
          </text>
          <text x={24} y={63} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            Dashed 1×1 Square (Area 1.0) → Shaded Shape (Area {area.toFixed(2)})
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={aId} className="font-medium text-[var(--color-text)]">Width scale (a)</label>
              <span className="font-mono text-[#4aadbd]">{a.toFixed(1)}</span>
            </div>
            <input id={aId} type="range" min={-4} max={4} step={1} value={aInt} onChange={(e) => setAInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={dId} className="font-medium text-[var(--color-text)]">Height scale (d)</label>
              <span className="font-mono text-[var(--color-domain-4)]">{d.toFixed(1)}</span>
            </div>
            <input id={dId} type="range" min={-4} max={4} step={1} value={dInt} onChange={(e) => setDInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={bId} className="font-medium text-[var(--color-text)]">Horizontal shear (b)</label>
              <span className="font-mono text-[var(--color-text-muted)]">{b.toFixed(1)}</span>
            </div>
            <input id={bId} type="range" min={-4} max={4} step={1} value={bInt} onChange={(e) => setBInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {det === 0 ? (
            <>
              <strong>Zero Determinant!</strong> The 2D square just flattened into a 1D line (Area = 0.0). Because infinitely many points were crushed on top of each other, no inverse matrix <strong>A⁻¹</strong> can ever un-crush them!
            </>
          ) : det < 0 ? (
            <>
              <strong>Negative Determinant ({det.toFixed(2)})!</strong> The area scaled by <strong>{area.toFixed(2)}×</strong> AND space flipped inside-out like a mirror reflection. Notice sliding Shear (b) leans the parallelogram without changing its area!
            </>
          ) : (
            <>
              Every 2D region expands by <strong>{area.toFixed(2)}×</strong>. Try dragging <strong>Shear (b)</strong> back and forth: the shape tilts dramatically, yet <strong>det(A) stays glued at {det.toFixed(2)}</strong>! Now try setting a or d to 0 to collapse space.
            </>
          )}
        </p>
      </div>
    </div>
  );
}
