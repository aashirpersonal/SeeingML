import { useState } from 'react';
import { SVM_RINGS } from '@lib/utils/svm';

const W = 680;
const H = 286;
const PAD = { top: 22, right: 24, bottom: 44, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type ViewMode = 'flat-linear' | 'lifted-z' | 'rbf-2d';

export function KernelTrickLab() {
  const [view, setView] = useState<ViewMode>('flat-linear');

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  // Side view height: higher when farther from center (50, 50)
  const sz = (x: number, y: number) => {
    const dx = x - 50;
    const dy = y - 50;
    const lift = (dx * dx + dy * dy) / 18;
    return sy(Math.min(95, Math.max(6, lift)));
  };

  const accuracyBadge =
    view === 'flat-linear'
      ? '58% (Stuck)'
      : view === 'lifted-z'
        ? '100% (Flat Cut!)'
        : '100% (Curved Loop!)';

  const explain =
    view === 'flat-linear'
      ? 'Step 1 (Flat 2D Ring): Stuck on a flat chart with a straight ruler. Put a straight line anywhere across these concentric circles and it slices right through both groups, topping out near 58% accuracy!'
      : view === 'lifted-z'
        ? 'Step 2 (Lift Outer Ring Higher): Imagine raising the rim of a trampoline while the center stays low. Lifting each dot by how far it sits from the center floats the outer Defect ring high above the inner Pass core, so ONE flat horizontal sheet separates them with 100% accuracy!'
        : 'Step 3 (Smooth Curved Cut): Project that flat cut back down onto the original 2D map and you get a crisp closed loop (100% accuracy)! The RBF Kernel Trick achieves this curved boundary using a quick closeness shortcut between pairs of 2D dots, without ever building expensive extra height columns in memory.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: The Kernel Trick (Turning Circles Into a Flat Cut)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Separation:{' '}
          <strong className={view === 'flat-linear' ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
            {accuracyBadge}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`SVM Kernel Trick demonstration in ${view} mode`}
        >
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={sx(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                {v}
              </text>
              {view !== 'lifted-z' && (
                <text x={PAD.left - 8} y={sy(v) + 3.5} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                  {v}
                </text>
              )}
            </g>
          ))}

          {view === 'lifted-z' && (
            <>
              <text x={PAD.left - 8} y={sy(92) + 3.5} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                Far
              </text>
              <text x={PAD.left - 8} y={sy(50) + 3.5} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                Mid
              </text>
              <text x={PAD.left - 8} y={sy(8) + 3.5} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                Center
              </text>
            </>
          )}

          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="var(--color-border)" strokeWidth="1" />

          {view === 'flat-linear' && (
            <>
              <rect x={PAD.left} y={PAD.top} width={Number((PW / 2).toFixed(1))} height={PH} fill="var(--color-domain-6)" fillOpacity={0.1} />
              <rect x={Number((PAD.left + PW / 2).toFixed(1))} y={PAD.top} width={Number((PW / 2).toFixed(1))} height={PH} fill="var(--color-domain-4)" fillOpacity={0.1} />
              <line x1={sx(50)} y1={PAD.top} x2={sx(50)} y2={PAD.top + PH} stroke="var(--color-domain-6)" strokeWidth="2.6" strokeDasharray="6 4" />
              <text x={sx(50) + 8} y={PAD.top + 16} fontSize="10" fontWeight="700" fill="var(--color-domain-6)">
                Straight cut slices through both groups
              </text>
              {SVM_RINGS.map((p) => (
                <circle
                  key={p.id}
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={5.2}
                  fill={p.label === 1 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
              ))}
            </>
          )}

          {view === 'lifted-z' && (
            <>
              <rect x={PAD.left} y={PAD.top} width={PW} height={Number((sy(42) - PAD.top).toFixed(1))} fill="var(--color-domain-6)" fillOpacity={0.11} />
              <rect x={PAD.left} y={sy(42)} width={PW} height={Number((PAD.top + PH - sy(42)).toFixed(1))} fill="var(--color-domain-4)" fillOpacity={0.11} />
              {SVM_RINGS.filter((p) => p.label === -1).map((p) => (
                <line
                  key={`lift-${p.id}`}
                  x1={sx(p.x)}
                  y1={PAD.top + PH}
                  x2={sx(p.x)}
                  y2={sz(p.x, p.y)}
                  stroke="var(--color-domain-6)"
                  strokeOpacity={0.22}
                  strokeWidth="1"
                  strokeDasharray="2 3"
                />
              ))}
              <line x1={PAD.left} y1={sy(42)} x2={PAD.left + PW} y2={sy(42)} stroke="var(--color-accent)" strokeWidth="2.8" />
              <text x={PAD.left + 10} y={sy(42) - 8} fontSize="10.5" fontWeight="700" fill="var(--color-accent-text)">
                One flat sheet cleanly slices between the lifted outer ring and low inner core (100%)
              </text>
              {SVM_RINGS.map((p) => (
                <circle
                  key={p.id}
                  cx={sx(p.x)}
                  cy={sz(p.x, p.y)}
                  r={5.2}
                  fill={p.label === 1 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
              ))}
            </>
          )}

          {view === 'rbf-2d' && (
            <>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="var(--color-domain-6)" fillOpacity={0.1} />
              <ellipse
                cx={sx(50)}
                cy={sy(50)}
                rx={Number((0.26 * PW).toFixed(1))}
                ry={Number((0.26 * PH).toFixed(1))}
                fill="var(--color-domain-4)"
                fillOpacity={0.22}
                stroke="var(--color-accent)"
                strokeWidth="2.8"
              />
              <text x={PAD.left + 10} y={PAD.top + 16} fontSize="10" fontWeight="700" fill="var(--color-accent-text)">
                Flat cut projected back to 2D = smooth closed loop (100%)
              </text>
              {SVM_RINGS.map((p) => (
                <circle
                  key={p.id}
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={5.2}
                  fill={p.label === 1 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
              ))}
            </>
          )}

          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            {view === 'lifted-z' ? 'Chip Voltage (Side View)' : 'Chip Voltage'}
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            {view === 'lifted-z' ? 'Height = Distance From Center' : 'Chip Temperature'}
          </text>
        </svg>

        <div className="mt-2.5 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
            Pass Chip (Inner Core)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
            Defect Chip (Outer Ring)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            Clean Separation Cut
          </span>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Click Step 1 to Step 3 to lift the ring, slice it flat, and project the loop back into 2D:
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose kernel trick step">
          {([
            { id: 'flat-linear' as const, label: '1. Flat 2D Ring (Impossible)' },
            { id: 'lifted-z' as const, label: '2. Lift Outer Ring Higher (Side View)' },
            { id: 'rbf-2d' as const, label: '3. Smooth Curved Cut (RBF Shortcut)' },
          ]).map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={view === opt.id}
              onClick={() => setView(opt.id)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors ${
                view === opt.id
                  ? opt.id === 'flat-linear'
                    ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                    : 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div
          role="status"
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {explain}
        </div>
      </div>
    </div>
  );
}
