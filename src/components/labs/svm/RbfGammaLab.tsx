import { useMemo, useState } from 'react';
import { rbfDecisionScore, SVM_CURVED } from '@lib/utils/svm';

const W = 680;
const H = 250;
const PAD = { top: 20, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const COLS = 26;
const ROWS = 13;

const GAMMA_MODES = {
  low: {
    label: 'Small γ = 0.05 (Too Broad)',
    gammaScaled: 0.6,
    note: 'Small gamma gives every dot a wide, flat hill of influence: the boundary barely curves at all, underfitting the curved arches just like a straight line.',
  },
  sweet: {
    label: 'Balanced γ = 0.5 (Sweet Spot)',
    gammaScaled: 12,
    note: 'Balanced gamma curves gracefully right through the gap between the two interlocking arches while smoothly ignoring the lone noisy green outlier in the bottom-right corner!',
  },
  high: {
    label: 'Huge γ = 5.0 (Overfit Bubbles)',
    gammaScaled: 140,
    note: 'Huge gamma shrinks each dot into a tiny needle-sharp island! Notice the green bubble wrapped tightly around the lone bottom-right outlier: 100% Training accuracy, terrible generalization.',
  },
} as const;

type GKey = keyof typeof GAMMA_MODES;

export function RbfGammaLab() {
  const [gKey, setGKey] = useState<GKey>('sweet');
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
            Interactive Lab 4: How RBF Gamma (γ) Controls Curve Tightness
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose RBF gamma">
          {(['low', 'sweet', 'high'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={gKey === k}
              onClick={() => setGKey(k)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                gKey === k
                  ? k === 'high'
                    ? 'bg-[#c45c5c] text-white'
                    : 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)]'
              }`}
            >
              {GAMMA_MODES[k].label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`RBF SVM decision contours for ${active.label}`}>
          {cells.map((c, i) => (
            <rect key={i} x={c.x} y={c.y} width={c.w} height={c.h} fill={c.pos ? '#4aaa80' : '#c45c5c'} fillOpacity={c.opacity} />
          ))}

          {SVM_CURVED.map((p) => (
            <circle key={p.id} cx={sx(p.x)} cy={sy(p.y)} r={5} fill={p.label === 1 ? '#4aaa80' : '#c45c5c'} stroke="var(--color-bg)" strokeWidth="1.8" />
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Watch the lone green dot in the bottom-right corner at Huge γ = 5.0!
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
