import { useId, useState } from 'react';

const W = 680;
const H = 225;

interface GearProps {
  cx: number;
  cy: number;
  r: number;
  angleDeg: number;
  color: string;
  label: string;
  sublabel: string;
}

function GearSvg({ cx, cy, r, angleDeg, color, label, sublabel }: GearProps) {
  const spokes = [0, 60, 120, 180, 240, 300];
  return (
    <g>
      <circle cx={cx} cy={cy} r={r} fill={color} fillOpacity={0.14} stroke={color} strokeWidth="2.6" strokeDasharray="7 4" />
      <g transform={`rotate(${Number(angleDeg.toFixed(1))} ${cx} ${cy})`}>
        {spokes.map((s) => {
          const rad = (s * Math.PI) / 180;
          const x2 = Number((cx + Math.cos(rad) * (r - 6)).toFixed(1));
          const y2 = Number((cy + Math.sin(rad) * (r - 6)).toFixed(1));
          return (
            <line
              key={`sp-${s}`}
              x1={cx}
              y1={cy}
              x2={x2}
              y2={y2}
              stroke={color}
              strokeWidth={s === 0 ? 3.2 : 1.5}
              strokeOpacity={s === 0 ? 1 : 0.45}
              strokeLinecap="round"
            />
          );
        })}
        <circle cx={Number((cx + (r - 10)).toFixed(1))} cy={cy} r={4} fill={color} />
      </g>
      <circle cx={cx} cy={cy} r={7} fill="var(--color-bg)" stroke={color} strokeWidth="2.2" />
      <text x={cx} y={Number((cy + r + 20).toFixed(1))} textAnchor="middle" fontSize="11.5" fontWeight="700" fontFamily="var(--font-mono)" fill={color}>
        {label}
      </text>
      <text x={cx} y={Number((cy + r + 35).toFixed(1))} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
        {sublabel}
      </text>
    </g>
  );
}

export function LinkedGearsLab() {
  const [r1, setR1] = useState(3); // du/dx
  const [r2, setR2] = useState(2); // dy/du
  const [dx, setDx] = useState(1); // input turns
  const r1Id = useId();
  const r2Id = useId();
  const dxId = useId();

  const totalRatio = r1 * r2;
  const du = dx * r1;
  const dy = dx * totalRatio;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Chain Rule = Multiplying Linked Gear Ratios
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          dy/dx = ({r2}) × ({r1}) = <strong className="text-[var(--color-domain-4)]">{totalRatio}×</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Three linked gears showing du/dx = ${r1}, dy/du = ${r2}, and total ratio dy/dx = ${totalRatio}`}
        >
          {/* Connecting ratio arrows */}
          <line x1={188} y1={104} x2={278} y2={104} stroke="#4aadbd" strokeWidth="2.4" strokeDasharray="5 3" />
          <text x={233} y={92} textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aadbd">
            du/dx = {r1}×
          </text>

          <line x1={396} y1={104} x2={486} y2={104} stroke="#4aaa80" strokeWidth="2.4" strokeDasharray="5 3" />
          <text x={441} y={92} textAnchor="middle" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
            dy/du = {r2}×
          </text>

          {/* Three interlocking gears */}
          <GearSvg
            cx={126}
            cy={104}
            r={50}
            angleDeg={dx * 35}
            color="#d97757"
            label={`Input x (Δx = ${dx})`}
            sublabel="You nudge this knob"
          />
          <GearSvg
            cx={336}
            cy={104}
            r={46}
            angleDeg={-du * 35}
            color="#4aadbd"
            label={`Middle u (Δu = ${du})`}
            sublabel={`${r1}× faster than x`}
          />
          <GearSvg
            cx={548}
            cy={104}
            r={42}
            angleDeg={dy * 35}
            color="#4aaa80"
            label={`Output y (Δy = ${dy})`}
            sublabel={`${totalRatio}× faster than x`}
          />

          {/* Top headline formula */}
          <text x={W / 2} y={26} textAnchor="middle" fontSize="11.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            Total Sensitivity: dy/dx = (dy/du) · (du/dx) = {r2} × {r1} = {totalRatio}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={dxId} className="font-medium text-[var(--color-text)]">Spin Input (Δx)</label>
              <span className="font-mono text-[#d97757]">{dx} turn{dx > 1 ? 's' : ''}</span>
            </div>
            <input id={dxId} type="range" min={1} max={4} step={1} value={dx} onChange={(e) => setDx(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={r1Id} className="font-medium text-[var(--color-text)]">Gear Ratio 1 (du/dx)</label>
              <span className="font-mono text-[#4aadbd]">{r1}×</span>
            </div>
            <input id={r1Id} type="range" min={1} max={5} step={1} value={r1} onChange={(e) => setR1(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={r2Id} className="font-medium text-[var(--color-text)]">Gear Ratio 2 (dy/du)</label>
              <span className="font-mono text-[var(--color-domain-4)]">{r2}×</span>
            </div>
            <input id={r2Id} type="range" min={1} max={5} step={1} value={r2} onChange={(e) => setR2(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          If Gear u spins <strong>{r1}×</strong> as fast as x, and Gear y spins <strong>{r2}×</strong> as fast as u, then y MUST spin <strong>{r2} × {r1} = {totalRatio}×</strong> as fast as x! Spinning x by {dx} spins y by <strong>{dy}</strong>. That single multiplication law IS the entire Chain Rule!
        </p>
      </div>
    </div>
  );
}
