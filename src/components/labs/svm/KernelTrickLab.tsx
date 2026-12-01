import { useState } from 'react';
import { SVM_RINGS } from '@lib/utils/svm';

const W = 680;
const H = 250;
const PAD = { top: 20, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type ViewMode = 'flat-linear' | 'lifted-z' | 'rbf-2d';

export function KernelTrickLab() {
  const [view, setView] = useState<ViewMode>('flat-linear');

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  // For the lifted side-view: horizontal axis = original X, vertical axis = Radial Height z = (dx^2 + dy^2) / 20
  const sz = (x: number, y: number) => {
    const dx = x - 50;
    const dy = y - 50;
    const r2 = (dx * dx + dy * dy) / 18; // inner points ~5..18, outer points ~65..95
    return sy(Math.min(96, Math.max(4, r2)));
  };

  const explain =
    view === 'flat-linear'
      ? 'Stuck in 2D with a straight line: try putting a ruler anywhere across concentric circles. Every straight cut slices straight through both groups, topping out near 58% accuracy!'
      : view === 'lifted-z'
        ? 'The Aha! Moment: add ONE extra height dimension z = distance² from the center. Instantly the outer coral ring floats high in the air while the inner green core stays near the floor, separated effortlessly by a flat horizontal sheet (100%)!'
        : 'Back in 2D with the RBF Kernel Trick: projecting that flat elevated sheet back down onto the original 2D map yields a smooth circular boundary (100% accuracy), computed mathematically via K(x, z) without ever storing giant extra columns!';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: The Kernel Trick (Turning Circles Into a Flat Cut!)
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose kernel view">
          {([
            { id: 'flat-linear' as const, label: '1. Straight Line (58%)' },
            { id: 'lifted-z' as const, label: '2. Lift Height z = r² (100%)' },
            { id: 'rbf-2d' as const, label: '3. 2D RBF Kernel (100%)' },
          ]).map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={view === opt.id}
              onClick={() => setView(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                view === opt.id
                  ? opt.id === 'flat-linear'
                    ? 'bg-[#c45c5c] text-white'
                    : 'bg-[#4aaa80] text-white'
                  : 'text-[var(--color-text-muted)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`SVM Kernel Trick demonstration in ${view} mode`}>
          {view === 'flat-linear' && (
            <>
              <rect x={PAD.left} y={PAD.top} width={Number((PW / 2).toFixed(1))} height={PH} fill="#c45c5c" fillOpacity={0.1} />
              <rect x={Number((PAD.left + PW / 2).toFixed(1))} y={PAD.top} width={Number((PW / 2).toFixed(1))} height={PH} fill="#4aaa80" fillOpacity={0.1} />
              <line x1={sx(50)} y1={PAD.top} x2={sx(50)} y2={PAD.top + PH} stroke="#c45c5c" strokeWidth="2.6" strokeDasharray="6 4" />
              {SVM_RINGS.map((p) => (
                <circle key={p.id} cx={sx(p.x)} cy={sy(p.y)} r={5.2} fill={p.label === 1 ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="1.8" />
              ))}
              <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
                No straight line in 2D can separate an inner green core from a surrounding coral ring!
              </text>
            </>
          )}

          {view === 'lifted-z' && (
            <>
              <rect x={PAD.left} y={PAD.top} width={PW} height={Number((sy(42) - PAD.top).toFixed(1))} fill="#c45c5c" fillOpacity={0.12} />
              <rect x={PAD.left} y={sy(42)} width={PW} height={Number((PAD.top + PH - sy(42)).toFixed(1))} fill="#4aaa80" fillOpacity={0.12} />
              <line x1={PAD.left} y1={sy(42)} x2={PAD.left + PW} y2={sy(42)} stroke="var(--color-accent)" strokeWidth="2.8" />
              <text x={PAD.left + 10} y={sy(42) - 8} fontSize="10.5" fontWeight="700" fill="var(--color-accent-text)">
                Flat linear hyperplane cleanly splits High z (outer ring) vs. Low z (inner core)!
              </text>
              {SVM_RINGS.map((p) => (
                <circle key={p.id} cx={sx(p.x)} cy={sz(p.x, p.y)} r={5.2} fill={p.label === 1 ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="1.8" />
              ))}
              <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
                Side View: Horizontal = X · Vertical Height = Radial Score z = x² + y²
              </text>
            </>
          )}

          {view === 'rbf-2d' && (
            <>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="#c45c5c" fillOpacity={0.11} />
              <ellipse
                cx={sx(50)}
                cy={sy(50)}
                rx={Number((0.26 * PW).toFixed(1))}
                ry={Number((0.26 * PH).toFixed(1))}
                fill="#4aaa80"
                fillOpacity={0.22}
                stroke="var(--color-accent)"
                strokeWidth="2.8"
              />
              {SVM_RINGS.map((p) => (
                <circle key={p.id} cx={sx(p.x)} cy={sy(p.y)} r={5.2} fill={p.label === 1 ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="1.8" />
              ))}
              <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
                RBF Kernel Boundary back in 2D: a crisp closed loop with 100% separation!
              </text>
            </>
          )}
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </p>
      </div>
    </div>
  );
}
