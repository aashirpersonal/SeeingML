import { useId, useState } from 'react';

const W = 680;
const H = 232;
const CX = 340;
const CY = 122;
const SCALE = 22;

export function VectorAddScaleLab() {
  const [mode, setMode] = useState<'add' | 'scale'>('add');
  const [scalarInt, setScalarInt] = useState(15); // -20..25 -> /10 => -2.0..+2.5
  const sId = useId();
  const c = scalarInt / 10;

  const u = { x: 3, y: 2 };
  const v = { x: 2, y: -3 };
  const sum = { x: u.x + v.x, y: u.y + v.y };
  const scaled = { x: Number((u.x * c).toFixed(2)), y: Number((u.y * c).toFixed(2)) };

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Adding Arrows Tip-to-Tail &amp; Scaling / Flipping
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose vector operation">
          <button type="button" aria-pressed={mode === 'add'} onClick={() => setMode('add')} className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium ${mode === 'add' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'}`}>
            Tip-to-Tail Addition (u + v)
          </button>
          <button type="button" aria-pressed={mode === 'scale'} onClick={() => setMode('scale')} className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium ${mode === 'scale' ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'}`}>
            Scalar Stretch &amp; Flip (c · u)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Vector addition and scalar multiplication geometric diagram">
          <line x1={40} x2={W - 40} y1={CY} y2={CY} stroke="var(--color-border)" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border)" />

          {mode === 'add' ? (
            <>
              {/* u from origin */}
              <line x1={CX} y1={CY} x2={sx(u.x)} y2={sy(u.y)} stroke="#4aadbd" strokeWidth="3" strokeLinecap="round" />
              {/* v slid tip-to-tail starting at u */}
              <line x1={sx(u.x)} y1={sy(u.y)} x2={sx(sum.x)} y2={sy(sum.y)} stroke="#d4904a" strokeWidth="3" strokeDasharray="5 3" strokeLinecap="round" />
              {/* Resultant u + v */}
              <line x1={CX} y1={CY} x2={sx(sum.x)} y2={sy(sum.y)} stroke="#4aaa80" strokeWidth="3.5" strokeLinecap="round" />
              <circle cx={sx(u.x)} cy={sy(u.y)} r={5} fill="#4aadbd" />
              <circle cx={sx(sum.x)} cy={sy(sum.y)} r={6.5} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="2" />
              <text x={sx(u.x) - 4} y={sy(u.y) - 10} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aadbd">u = [3, 2]</text>
              <text x={sx(sum.x) + 10} y={sy(sum.y) + 4} fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill="#4aaa80">u + v = [5, -1]</text>
              <text x={52} y={32} fontSize="10.5" fill="var(--color-text-muted)">Walk along u ([3, 2]), then walk along v ([2, -3]) → land at [5, -1]!</text>
            </>
          ) : (
            <>
              {/* Original reference u */}
              <line x1={CX} y1={CY} x2={sx(u.x)} y2={sy(u.y)} stroke="var(--color-border)" strokeWidth="2.4" strokeDasharray="4 3" />
              <circle cx={sx(u.x)} cy={sy(u.y)} r={4.5} fill="var(--color-text-muted)" />
              {/* Scaled c*u */}
              <line x1={CX} y1={CY} x2={sx(scaled.x)} y2={sy(scaled.y)} stroke={c < 0 ? '#c45c5c' : 'var(--color-accent)'} strokeWidth="3.5" strokeLinecap="round" />
              <circle cx={sx(scaled.x)} cy={sy(scaled.y)} r={6.5} fill={c < 0 ? '#c45c5c' : 'var(--color-accent)'} stroke="var(--color-bg)" strokeWidth="2" />
              <text x={52} y={32} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill={c < 0 ? '#c45c5c' : 'var(--color-accent-text)'}>
                {c.toFixed(1)} · [3, 2] = [{scaled.x}, {scaled.y}]
              </text>
            </>
          )}
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        {mode === 'scale' && (
          <div className="mb-3">
            <div className="mb-1 flex justify-between text-xs">
              <label htmlFor={sId} className="font-medium text-[var(--color-text)]">Scalar Multiplier (c)</label>
              <span className="font-mono text-[var(--color-accent-text)]">c = {c.toFixed(1)}</span>
            </div>
            <input id={sId} type="range" min={-20} max={25} step={1} value={scalarInt} onChange={(e) => setScalarInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        )}

        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'add'
            ? 'Vector addition simply adds coordinates slot-by-slot ([3+2, 2+(-3)] = [5, -1]) and looks like walking tip-to-tail on a map. That exact tip-to-tail arrow is what powers Gradient Descent updates (w_new = w - lr·grad) and Transformer Residual Skip connections!'
            : c < 0
              ? 'Negative scalar! Multiplying by a negative number flips the arrow 180 degrees in the exact opposite direction (just like subtracting the uphill gradient sends you straight downhill!).'
              : 'Multiplying a vector by a positive scalar stretches or shrinks its length while keeping its exact line of direction unchanged! Dividing by ‖u‖ shrinks any arrow cleanly to unit length 1.0.'}
        </p>
      </div>
    </div>
  );
}
