import { useId, useState } from 'react';

const W = 680;
const H = 240;
const CX = 340;
const CY = 120;
const SCALE = 20; // 20px per grid unit (-6..+6 y, -14..+14 x)

export function VectorArrowLab() {
  const [vx, setVx] = useState(4);
  const [vy, setVy] = useState(3);
  const xId = useId();
  const yId = useId();

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const mag = Number(Math.hypot(vx, vy).toFixed(2));
  const deg = vx === 0 && vy === 0 ? 0 : Math.round((Math.atan2(vy, vx) * 180) / Math.PI);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: One Vector, Two Views (Arrow in Space = List of Numbers)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          v = <strong className="text-[var(--color-accent-text)]">[{vx}, {vy}]</strong> · Length ‖v‖ ={' '}
          <strong className="text-[var(--color-text)]">{mag.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`2D vector arrow [${vx}, ${vy}] with magnitude ${mag}`}>
          {/* Coordinate grid */}
          {[-10, -8, -6, -4, -2, 2, 4, 6, 8, 10].map((gx) => (
            <line key={`gx-${gx}`} x1={sx(gx)} x2={sx(gx)} y1={16} y2={H - 16} stroke="var(--color-border-subtle)" />
          ))}
          {[-5, -4, -3, -2, -1, 1, 2, 3, 4, 5].map((gy) => (
            <line key={`gy-${gy}`} x1={40} x2={W - 40} y1={sy(gy)} y2={sy(gy)} stroke="var(--color-border-subtle)" />
          ))}
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.5" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border)" strokeWidth="1.5" />

          {/* Right-triangle component legs */}
          <line x1={CX} y1={CY} x2={sx(vx)} y2={CY} stroke="#4aadbd" strokeWidth="2" strokeDasharray="4 3" />
          <line x1={sx(vx)} y1={CY} x2={sx(vx)} y2={sy(vy)} stroke="#4aaa80" strokeWidth="2" strokeDasharray="4 3" />

          {/* Main vector arrow */}
          <line x1={CX} y1={CY} x2={sx(vx)} y2={sy(vy)} stroke="var(--color-accent)" strokeWidth="3.2" strokeLinecap="round" />
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />
          <circle cx={sx(vx)} cy={sy(vy)} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />

          <text x={sx(vx) + (vx >= 0 ? 12 : -12)} y={sy(vy) - 6} textAnchor={vx >= 0 ? 'start' : 'end'} fontSize="11.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-accent-text)">
            [{vx}, {vy}] ({deg}°)
          </text>
          <text x={52} y={32} fontSize="10.5" fontWeight="600" fill="#4aadbd">Dashed Teal: East/West step (x = {vx})</text>
          <text x={52} y={48} fontSize="10.5" fontWeight="600" fill="#4aaa80">Dashed Green: North/South step (y = {vy})</text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={xId} className="font-medium text-[var(--color-text)]">First Coordinate (v₁ / x)</label>
              <span className="font-mono text-[#4aadbd]">{vx}</span>
            </div>
            <input id={xId} type="range" min={-8} max={8} step={1} value={vx} onChange={(e) => setVx(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={yId} className="font-medium text-[var(--color-text)]">Second Coordinate (v₂ / y)</label>
              <span className="font-mono text-[var(--color-domain-4)]">{vy}</span>
            </div>
            <input id={yId} type="range" min={-5} max={5} step={1} value={vy} onChange={(e) => setVy(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          To a physicist, <strong>[{vx}, {vy}]</strong> is an arrow of length <strong>{mag.toFixed(2)}</strong> pointing at <strong>{deg}°</strong> (by Pythagoras: √({vx}² + {vy}²) = {mag.toFixed(2)}). To a machine learning engineer, that exact same arrow is a 2-column data row (e.g., [House Size, Bedrooms]) or a 2D slice of an LLM embedding!
        </p>
      </div>
    </div>
  );
}
