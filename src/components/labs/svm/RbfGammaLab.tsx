import { useMemo, useState } from 'react';
import { rbfDecisionScore, SVM_CURVED } from '@lib/utils/svm';

const W = 680;
const H = 282;
const PAD = { top: 20, right: 24, bottom: 44, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const COLS = 34;
const ROWS = 17;

const GAMMA_MODES = {
  low: {
    buttonLabel: '1. Small γ (Too Broad)',
    hillStatus: 'Wide & Flat (Underfit)',
    gammaScaled: 0.6,
    note: 'Small gamma gives every dot a wide, overlapping bell hill: the boundary barely curves at all, slicing straight through the curved arches (underfitting). Click Step 2 to find the sweet spot!',
  },
  sweet: {
    buttonLabel: '2. Balanced γ (Sweet Spot)',
    hillStatus: 'Smooth Curve (Sweet Spot)',
    gammaScaled: 12,
    note: 'Balanced gamma gives each dot a medium bell hill that traces smoothly through the gap between the two curved arches while calmly ignoring the ringed green outlier in the bottom-right corner!',
  },
  high: {
    buttonLabel: '3. Huge γ (Overfit Bubbles)',
    hillStatus: 'Needle-Sharp (Overfit!)',
    gammaScaled: 140,
    note: 'Huge gamma shrinks each dot into a needle-sharp private hill! Look at the ringed green outlier in the bottom-right corner: the model wraps a tiny green island right around that one noisy dot (100% training score, poor generalization).',
  },
} as const;

type GKey = keyof typeof GAMMA_MODES;

export function RbfGammaLab() {
  const [gKey, setGKey] = useState<GKey>('low');
  const active = GAMMA_MODES[gKey];

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const cells = useMemo(() => {
    const cw = PW / COLS;
    const ch = PH / ROWS;
    const out: Array<{ x: number; y: number; w: number; h: number; pos: boolean; opacity: number }> = [];
    for (let r = 0; r < ROWS; r++) {
      const y = 100 - ((r + 0.5) / ROWS) * 100;
      for (let c = 0; c < COLS; c++) {
        const x = ((c + 0.5) / COLS) * 100;
        const s = rbfDecisionScore(x, y, active.gammaScaled);
        out.push({
          x: Number((PAD.left + c * cw).toFixed(1)),
          y: Number((PAD.top + r * ch).toFixed(1)),
          w: Number((cw + 0.6).toFixed(1)),
          h: Number((ch + 0.6).toFixed(1)),
          pos: s >= 0,
          opacity: Number(Math.min(0.32, 0.08 + Math.abs(s) * 0.14).toFixed(2)),
        });
      }
    }
    return out;
  }, [active.gammaScaled]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: How RBF Gamma (γ) Controls Bell-Hill Width
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Bell Hills:{' '}
          <strong
            className={
              gKey === 'high'
                ? 'text-[var(--color-domain-6)]'
                : gKey === 'sweet'
                  ? 'text-[var(--color-domain-4)]'
                  : 'text-[var(--color-domain-5)]'
            }
          >
            {active.hillStatus}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`RBF SVM decision regions for ${active.buttonLabel} plotting Chip Voltage versus Chip Temperature`}
        >
          <defs>
            <clipPath id="svm-gamma-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          <g clipPath="url(#svm-gamma-clip)">
            {cells.map((c, i) => (
              <rect
                key={i}
                x={c.x}
                y={c.y}
                width={c.w}
                height={c.h}
                fill={c.pos ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                fillOpacity={c.opacity}
              />
            ))}
          </g>

          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" strokeOpacity={0.6} />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" strokeOpacity={0.6} />
              <text x={sx(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                {v}
              </text>
              <text x={PAD.left - 8} y={sy(v) + 3.5} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="var(--color-border)" strokeWidth="1" />

          {SVM_CURVED.map((p) => (
            <g key={p.id}>
              {p.id === 'g8' && (
                <>
                  <circle
                    cx={sx(p.x)}
                    cy={sy(p.y)}
                    r={11.5}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2.2"
                    strokeDasharray="3 2"
                  />
                  <text
                    x={sx(p.x) + 15}
                    y={sy(p.y) + 3.5}
                    fontSize="10"
                    fontWeight="700"
                    fill="var(--color-domain-5)"
                  >
                    Outlier
                  </text>
                </>
              )}
              <circle
                cx={sx(p.x)}
                cy={sy(p.y)}
                r={5.2}
                fill={p.label === 1 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                stroke="var(--color-bg)"
                strokeWidth="1.8"
              />
            </g>
          ))}

          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Chip Voltage
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Chip Temperature
          </text>
        </svg>

        <div className="mt-2.5 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
            Pass Arch (Green Zone)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
            Defect Arch (Coral Zone)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-full border-2 border-dashed border-[var(--color-domain-5)]" aria-hidden="true" />
            Noisy Outlier Dot
          </span>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Step through Small, Balanced, and Huge gamma while keeping your eyes on the ringed bottom-right outlier:
        </div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose RBF gamma preset">
          {(['low', 'sweet', 'high'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={gKey === k}
              onClick={() => setGKey(k)}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-medium transition-colors ${
                gKey === k
                  ? k === 'high'
                    ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                    : k === 'sweet'
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                      : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {GAMMA_MODES[k].buttonLabel}
            </button>
          ))}
        </div>

        <div
          role="status"
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {active.note}
        </div>
      </div>
    </div>
  );
}
