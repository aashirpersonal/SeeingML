import { useState } from 'react';

const W = 680;
const H = 250;
const CX = 340;
const CY = 152;
const SCALE = 30;

type OrderMode = 'both' | 'sr' | 'rs';

// Fixed starting vector x = [2, 1]
const X = { x: 2, y: 1 };
// Path 1: S * (R * x) -> Rotate 90° CCW first: [-1, 2], then Shear: [1, 2]
const SR_STEP1 = { x: -1, y: 2 };
const SR_FINAL = { x: 1, y: 2 };
// Path 2: R * (S * x) -> Shear first: [3, 1], then Rotate 90° CCW: [-1, 3]
const RS_STEP1 = { x: 3, y: 1 };
const RS_FINAL = { x: -1, y: 3 };

export function NonCommutativeCompLab() {
  const [mode, setMode] = useState<OrderMode>('both');

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const showSR = mode === 'both' || mode === 'sr';
  const showRS = mode === 'both' || mode === 'rs';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Chaining Transforms (Why S·R ≠ R·S!)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Start x = <strong className="text-[var(--color-text)]">[2, 1]</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2">
          {[
            { id: 'both' as const, label: 'Compare Both Orders (S·R vs R·S)' },
            { id: 'sr' as const, label: 'S·R·x (Rotate 1st → Shear 2nd)' },
            { id: 'rs' as const, label: 'R·S·x (Shear 1st → Rotate 2nd)' },
          ].map((btn) => (
            <button
              key={btn.id}
              type="button"
              onClick={() => setMode(btn.id)}
              className={`rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
                mode === btn.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {btn.label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Comparison showing S times R times [2, 1] lands at [1, 2], while R times S times [2, 1] lands at [-1, 3]"
        >
          {/* Faint grid */}
          {[-4, -3, -2, -1, 1, 2, 3, 4].map((g) => (
            <line key={`gx-${g}`} x1={sx(g)} x2={sx(g)} y1={16} y2={H - 16} stroke="var(--color-border-subtle)" />
          ))}
          {[-2, -1, 1, 2, 3, 4].map((g) => (
            <line key={`gy-${g}`} x1={48} x2={W - 48} y1={sy(g)} y2={sy(g)} stroke="var(--color-border-subtle)" />
          ))}
          <line x1={48} x2={W - 48} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.4" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border)" strokeWidth="1.4" />

          {/* Starting vector x = [2, 1] */}
          <line x1={CX} y1={CY} x2={sx(X.x)} y2={sy(X.y)} stroke="var(--color-text)" strokeWidth="2.8" strokeLinecap="round" />
          <circle cx={sx(X.x)} cy={sy(X.y)} r={5} fill="var(--color-text)" />
          <text x={Number((sx(X.x) + 10).toFixed(1))} y={Number((sy(X.y) + 14).toFixed(1))} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            Start x = [2, 1]
          </text>

          {/* Path 1: S * R (Rotate first -> [-1, 2], then Shear -> [1, 2]) */}
          {showSR && (
            <g>
              <line x1={sx(X.x)} y1={sy(X.y)} x2={sx(SR_STEP1.x)} y2={sy(SR_STEP1.y)} stroke="#4aadbd" strokeWidth="1.8" strokeDasharray="4 3" strokeOpacity={0.7} />
              <circle cx={sx(SR_STEP1.x)} cy={sy(SR_STEP1.y)} r={4} fill="#4aadbd" fillOpacity={0.5} />
              <line x1={sx(SR_STEP1.x)} y1={sy(SR_STEP1.y)} x2={sx(SR_FINAL.x)} y2={sy(SR_FINAL.y)} stroke="#4aadbd" strokeWidth="2" strokeDasharray="4 3" />
              <line x1={CX} y1={CY} x2={sx(SR_FINAL.x)} y2={sy(SR_FINAL.y)} stroke="#4aadbd" strokeWidth="3.2" strokeLinecap="round" />
              <circle cx={sx(SR_FINAL.x)} cy={sy(SR_FINAL.y)} r={6.5} fill="#4aadbd" stroke="var(--color-bg)" strokeWidth="2" />
              <text x={Number((sx(SR_FINAL.x) + 10).toFixed(1))} y={Number((sy(SR_FINAL.y) - 6).toFixed(1))} fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aadbd">
                S·R·x = [1, 2]
              </text>
            </g>
          )}

          {/* Path 2: R * S (Shear first -> [3, 1], then Rotate -> [-1, 3]) */}
          {showRS && (
            <g>
              <line x1={sx(X.x)} y1={sy(X.y)} x2={sx(RS_STEP1.x)} y2={sy(RS_STEP1.y)} stroke="#d97757" strokeWidth="1.8" strokeDasharray="4 3" strokeOpacity={0.7} />
              <circle cx={sx(RS_STEP1.x)} cy={sy(RS_STEP1.y)} r={4} fill="#d97757" fillOpacity={0.5} />
              <line x1={sx(RS_STEP1.x)} y1={sy(RS_STEP1.y)} x2={sx(RS_FINAL.x)} y2={sy(RS_FINAL.y)} stroke="#d97757" strokeWidth="2" strokeDasharray="4 3" />
              <line x1={CX} y1={CY} x2={sx(RS_FINAL.x)} y2={sy(RS_FINAL.y)} stroke="#d97757" strokeWidth="3.2" strokeLinecap="round" />
              <circle cx={sx(RS_FINAL.x)} cy={sy(RS_FINAL.y)} r={6.5} fill="#d97757" stroke="var(--color-bg)" strokeWidth="2" />
              <text x={Number((sx(RS_FINAL.x) - 10).toFixed(1))} y={Number((sy(RS_FINAL.y) - 8).toFixed(1))} textAnchor="end" fontSize="11" fontWeight="700" fontFamily="var(--font-mono)" fill="#d97757">
                R·S·x = [-1, 3]
              </text>
            </g>
          )}

          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Matrix formula callouts */}
          <text x={22} y={26} fontSize="10.5" fontWeight="600" fill="#4aadbd">
            Teal S·R = [[1, -1], [1, 0]] → lands at [1, 2]
          </text>
          <text x={22} y={42} fontSize="10.5" fontWeight="600" fill="#d97757">
            Coral R·S = [[0, -1], [1, 1]] → lands at [-1, 3]
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          Matrix multiplication is simply <strong>applying two space warps one after another (right-to-left)</strong>! Putting on socks then shoes gives a very different result from putting on shoes then socks: <strong>S·R lands in Quadrant I ([1, 2])</strong>, while <strong>R·S lands in Quadrant II ([-1, 3])</strong>.
        </p>
      </div>
    </div>
  );
}
