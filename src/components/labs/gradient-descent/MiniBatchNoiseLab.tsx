import { useMemo, useState } from 'react';

const W = 680;
const H = 216;
const PAD = { top: 22, right: 24, bottom: 36, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type BatchMode = 'full' | 'mini' | 'sgd1';

const BATCH_META: Record<
  BatchMode,
  {
    label: string;
    stepCost: string;
    gpuFit: string;
    color: string;
    note: string;
  }
> = {
  full: {
    label: 'Full-Batch GD (All 1M Rows)',
    stepCost: '1 update per entire epoch (super slow!)',
    gpuFit: 'Crashes GPU RAM on big data',
    color: '#4aadbd',
    note: 'Full-Batch GD computes the exact average gradient over every single training example before taking ONE step. The curve is glass-smooth, yet it crawls painfully and gets stuck easily in shallow sharp traps.',
  },
  mini: {
    label: 'Mini-Batch (32 to 256 Rows: Sweet Spot)',
    stepCost: 'Thousands of fast matrix updates per epoch',
    gpuFit: 'Maxes out GPU parallel Tensor Cores!',
    color: '#4aaa80',
    note: 'Mini-Batch SGD is the universal standard of Deep Learning! Batches of 32 to 256 saturate GPU matrix parallelism while injecting just enough gentle stochastic jitter to bounce out of bad sharp local minima.',
  },
  sgd1: {
    label: 'Pure Stochastic SGD (Batch = 1 Row)',
    stepCost: 'Noisy update after every single row',
    gpuFit: 'Wastes 99% of GPU parallel cores',
    color: '#d4904a',
    note: 'Updating weights after EVERY individual row produces wild zig-zagging loss curves (one mislabelled row yanks the weights sideways!) and starves modern GPUs of vectorised work.',
  },
};

export function MiniBatchNoiseLab() {
  const [mode, setMode] = useState<BatchMode>('mini');
  const active = BATCH_META[mode];

  const sx = (t: number) => Number((PAD.left + (t / 40) * PW).toFixed(1));
  const sy = (loss: number) => Number((PAD.top + (1 - Math.min(100, Math.max(0, loss)) / 100) * PH).toFixed(1));

  const path = useMemo(() => {
    const pts: string[] = [];
    for (let t = 0; t <= 40; t++) {
      let val = 88 * Math.exp(-t / 13) + 8;
      if (mode === 'full') {
        // Slower wall-clock convergence, super smooth
        val = 84 * Math.exp(-t / 24) + 14;
      } else if (mode === 'mini') {
        // Fast convergence + gentle healthy ripple
        const ripple = Math.sin(t * 1.9) * 3.2 * Math.exp(-t / 35);
        val = 86 * Math.exp(-t / 10) + 7 + ripple;
      } else {
        // Heavy stochastic oscillation around the trend
        const jitter = (Math.sin(t * 2.7) * 11 + Math.cos(t * 4.1) * 7) * Math.exp(-t / 48);
        val = 86 * Math.exp(-t / 12) + 12 + jitter;
      }
      pts.push(`${t === 0 ? 'M' : 'L'} ${sx(t)} ${sy(val)}`);
    }
    return pts.join(' ');
  }, [mode]);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full" style={{ background: active.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Full-Batch vs. Mini-Batch vs. Batch-1 SGD
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose batch size strategy">
          {([
            { id: 'full' as const, label: 'Full Batch' },
            { id: 'mini' as const, label: 'Mini-Batch (64)' },
            { id: 'sgd1' as const, label: 'Pure SGD (1)' },
          ]).map((o) => (
            <button
              key={o.id}
              type="button"
              aria-pressed={mode === o.id}
              onClick={() => setMode(o.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                mode === o.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)]'
              }`}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Loss curve over wall-clock time for ${active.label}`}>
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}

          <path d={path} fill="none" stroke={active.color} strokeWidth="2.8" strokeLinejoin="round" />

          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10.5" fontWeight="700" fill={active.color}>
            {active.label}
          </text>
          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Training Wall-Clock Time (Same GPU Hardware)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Update Cadence</span>
            <p className="mt-0.5 font-semibold text-[var(--color-text)]">{active.stepCost}</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Hardware Fit</span>
            <p className="mt-0.5 font-semibold text-[var(--color-text)]">{active.gpuFit}</p>
          </div>
        </div>

        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
