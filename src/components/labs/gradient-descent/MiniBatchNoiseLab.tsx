import { useMemo, useState } from 'react';

const W = 680;
const H = 240;
const PAD = { top: 28, right: 26, bottom: 42, left: 62 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type BatchMode = 'full' | 'mini' | 'sgd1';

const MODES: readonly BatchMode[] = ['full', 'mini', 'sgd1'];

const BATCH_META: Record<
  BatchMode,
  {
    shortLabel: string;
    label: string;
    stepCost: string;
    gpuFit: string;
    color: string;
    note: string;
  }
> = {
  full: {
    shortLabel: 'Full Batch',
    label: 'Full Batch (All 1M Photos per Step)',
    stepCost: 'Just 1 slow step per full pass (epoch)',
    gpuFit: 'Overflows GPU memory on large datasets',
    color: '#4aadbd',
    note: 'Full Batch averages the slope over every single photo before taking ONE slow step per full pass (epoch). The line is glass-smooth, yet on the same GPU clock it crawls far behind Mini-Batch (dashed green) and can settle into narrow dead-end traps.',
  },
  mini: {
    shortLabel: 'Mini-Batch (64)',
    label: 'Mini-Batch (64 Photos: Sweet Spot)',
    stepCost: 'Thousands of fast steps per full pass (epoch)',
    gpuFit: 'Fits GPU memory & keeps parallel math lanes busy!',
    color: '#4aaa80',
    note: 'Mini-Batch is the universal standard of Deep Learning! Grabbing 32 to 256 photos at a time keeps parallel GPU math lanes running at full speed while adding just enough gentle random wobble to shake loose from narrow dead-end traps.',
  },
  sgd1: {
    shortLabel: 'Single Example (1)',
    label: 'Single Example (1 Photo per Step)',
    stepCost: '1 noisy step after every individual photo',
    gpuFit: 'Leaves almost all parallel GPU math lanes idle',
    color: '#d4904a',
    note: 'Updating weights after EVERY individual photo causes wild zig-zagging error curves (one mislabeled photo yanks the weights sideways!) and leaves almost all parallel GPU math lanes sitting idle instead of crunching batches together.',
  },
};

function computeLoss(mode: BatchMode, t: number): number {
  if (mode === 'full') {
    return 80 * Math.exp(-t / 25) + 14;
  }
  if (mode === 'mini') {
    const wobble = Math.sin(t * 1.9) * 3.0 * Math.exp(-t / 35);
    return 86 * Math.exp(-t / 10) + 8 + wobble;
  }
  const swing = (Math.sin(t * 2.7) * 10.5 + Math.sin(t * 4.3) * 6.5) * Math.exp(-t / 48);
  return 76 * Math.exp(-t / 14) + 18 + swing;
}

export function MiniBatchNoiseLab() {
  const [mode, setMode] = useState<BatchMode>('full');
  const active = BATCH_META[mode];

  const sx = (t: number) => Number((PAD.left + (t / 40) * PW).toFixed(1));
  const sy = (loss: number) => Number((PAD.top + (1 - Math.min(100, Math.max(0, loss)) / 100) * PH).toFixed(1));

  const curves = useMemo(() => {
    const out = {} as Record<BatchMode, { d: string; endLoss: number }>;
    for (const m of MODES) {
      const pts: string[] = [];
      let lastVal = 94;
      for (let t = 0; t <= 40; t++) {
        const val = computeLoss(m, t);
        lastVal = val;
        pts.push(`${t === 0 ? 'M' : 'L'} ${sx(t)} ${sy(val)}`);
      }
      out[m] = { d: pts.join(' '), endLoss: lastVal };
    }
    return out;
  }, []);

  const startY = sy(computeLoss('full', 0));
  const activeEndY = sy(curves[mode].endLoss);
  const ghostModes = MODES.filter((m) => m !== mode);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: active.color }} aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Full Batch vs. Mini-Batch vs. Single Example
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose batch size strategy">
          {([
            { id: 'full' as const, label: 'Full Batch' },
            { id: 'mini' as const, label: 'Mini-Batch (64)' },
            { id: 'sgd1' as const, label: 'Single Example (1)' },
          ]).map((o) => (
            <button
              key={o.id}
              type="button"
              aria-pressed={mode === o.id}
              onClick={() => setMode(o.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                mode === o.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Training error over time on the same GPU for ${active.label}, with dashed comparison curves for the other two strategies`}
        >
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Training Error
          </text>

          {/* Faint dashed ghost curves of the two inactive strategies for instant comparison */}
          {ghostModes.map((m) => (
            <path
              key={`ghost-${m}`}
              d={curves[m].d}
              fill="none"
              stroke={BATCH_META[m].color}
              strokeWidth="1.8"
              strokeDasharray="5 4"
              strokeOpacity={0.38}
              strokeLinejoin="round"
            />
          ))}

          {/* Active strategy curve */}
          <path d={curves[mode].d} fill="none" stroke={active.color} strokeWidth="3" strokeLinejoin="round" />

          {/* Shared start dot & active endpoint marker */}
          <circle cx={sx(0)} cy={startY} r={4} fill="var(--color-text-muted)" stroke="var(--color-bg)" strokeWidth="1.5" />
          <circle cx={sx(40)} cy={activeEndY} r={5.5} fill={active.color} stroke="var(--color-bg)" strokeWidth="2" />

          {/* Compact legend showing active solid line vs. dashed reference curves */}
          {MODES.map((m, idx) => {
            const isActive = m === mode;
            const ly = PAD.top + 13 + idx * 15;
            const lx = PAD.left + PW - 134;
            return (
              <g key={`legend-${m}`} opacity={isActive ? 1 : 0.62}>
                <line
                  x1={lx}
                  x2={lx + 18}
                  y1={ly - 3}
                  y2={ly - 3}
                  stroke={BATCH_META[m].color}
                  strokeWidth={isActive ? 2.8 : 1.8}
                  strokeDasharray={isActive ? undefined : '4 3'}
                />
                <text
                  x={lx + 24}
                  y={ly}
                  fontSize="10"
                  fontWeight={isActive ? '700' : '500'}
                  fill={isActive ? BATCH_META[m].color : 'var(--color-text-subtle)'}
                >
                  {BATCH_META[m].shortLabel}
                </text>
              </g>
            );
          })}

          <text x={PAD.left + PW / 2} y={H - 10} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Training Time on the Same GPU (Dashed Lines = Other Strategies)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 text-xs text-[var(--color-text-muted)]">
          Tap <span className="font-semibold text-[var(--color-text)]">Full Batch</span>,{' '}
          <span className="font-semibold text-[var(--color-text)]">Mini-Batch (64)</span>, and{' '}
          <span className="font-semibold text-[var(--color-text)]">Single Example (1)</span> above to compare speed and smoothness on the same GPU clock:
        </div>

        <div className="mb-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Steps per Full Pass (Epoch)</span>
            <div className="mt-0.5 font-semibold text-[var(--color-text)]">{active.stepCost}</div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">GPU Memory &amp; Speed</span>
            <div className="mt-0.5 font-semibold text-[var(--color-text)]">{active.gpuFit}</div>
          </div>
        </div>

        <div aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </div>
      </div>
    </div>
  );
}
