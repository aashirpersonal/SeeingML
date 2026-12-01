import { useMemo, useState } from 'react';

const W = 680;
const H = 220;
const PAD = { top: 20, right: 24, bottom: 36, left: 50 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const POINTS = [
  { x: 1, y: 24 }, { x: 2, y: 39 }, { x: 3, y: 66 }, { x: 4, y: 58 },
  { x: 5, y: 74 }, { x: 6, y: 80 }, { x: 7, y: 64 }, { x: 8, y: 44 }, { x: 9, y: 28 },
];

const WD_PRESETS = {
  zero: {
    label: 'λ = 0 (No Weight Decay)',
    weights: [8.4, -7.2, 6.9, -5.8],
    valLoss: '14.8 (Overfitted Wiggles)',
    color: '#c45c5c',
    note: 'With zero Weight Decay, neural weights grow huge (+8.4, -7.2) to cancel each other out and chase every noisy bump, hurting unseen Validation loss!',
  },
  sweet: {
    label: 'λ = 0.01 (AdamW Sweet Spot)',
    weights: [1.4, -1.1, 0.9, -0.8],
    valLoss: '4.1 (Smooth & Generalisable!)',
    color: '#4aaa80',
    note: 'Gentle Weight Decay (λ = 0.01) nudges weights slightly toward zero at every step, keeping weights compact and smoothing the prediction curve cleanly across the true trend!',
  },
  heavy: {
    label: 'λ = 0.50 (Too Heavy)',
    weights: [0.2, -0.1, 0.1, -0.1],
    valLoss: '19.6 (Underfitted Flat Line)',
    color: '#d4904a',
    note: 'Cranking Weight Decay way too high crushes almost every weight toward zero, starving the network of enough flexibility to bend around the real arch (Underfitting).',
  },
} as const;

type WdKey = keyof typeof WD_PRESETS;

export function WeightDecayLab() {
  const [wd, setWd] = useState<WdKey>('zero');
  const active = WD_PRESETS[wd];

  const sx = (x: number) => Number((PAD.left + (x / 10) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((100 - y) / 100) * PH).toFixed(1));

  const curve = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 80; i++) {
      const x = 0.5 + (i / 80) * 9;
      let y = 52;
      if (wd === 'zero') {
        // Wiggles wildly to hit every noisy dot
        y = 14 + 62 * Math.sin(((x - 0.5) / 9) * Math.PI) + 12 * Math.sin(x * 2.8) - 8 * Math.cos(x * 4.2);
      } else if (wd === 'sweet') {
        y = 16 + 62 * Math.sin(((x - 0.5) / 9) * Math.PI);
      } else {
        y = 48 + 10 * Math.sin(((x - 0.5) / 9) * Math.PI);
      }
      pts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(Math.max(4, Math.min(96, y)))}`);
    }
    return pts.join(' ');
  }, [wd]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: active.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: How Weight Decay (L2 Shrinkage) Calms Giant Weights
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose weight decay strength">
          {(['zero', 'sweet', 'heavy'] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={wd === k}
              onClick={() => setWd(k)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                wd === k ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              {k === 'zero' ? 'λ = 0' : k === 'sweet' ? 'λ = 0.01' : 'λ = 0.50'}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Neural network curve fit under ${active.label}`}>
          {[20, 50, 80].map((v) => (
            <line key={v} x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
          ))}

          <path d={curve} fill="none" stroke={active.color} strokeWidth="2.8" />
          {POINTS.map((p) => (
            <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={5} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.6" />
          ))}

          <text x={PAD.left + PW - 8} y={PAD.top + 14} textAnchor="end" fontSize="10.5" fontWeight="700" fill={active.color}>
            Val Loss: {active.valLoss}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-4 gap-2 text-center font-mono text-xs">
          {active.weights.map((w, i) => (
            <div key={i} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2">
              <span className="block text-[10px] text-[var(--color-text-subtle)]">Weight w{i + 1}</span>
              <strong style={{ color: active.color }}>{w > 0 ? `+${w.toFixed(1)}` : w.toFixed(1)}</strong>
            </div>
          ))}
        </div>

        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
