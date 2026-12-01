import { useId, useMemo, useState } from 'react';
import { scheduleLr } from '@lib/utils/optimisers';

const W = 680;
const H = 212;
const PAD = { top: 22, right: 24, bottom: 36, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LrScheduleLab() {
  const [mode, setMode] = useState<'constant' | 'step' | 'cosine'>('cosine');
  const [epoch, setEpoch] = useState(12);
  const sliderId = useId();

  const sx = (e: number) => Number((PAD.left + (e / 100) * PW).toFixed(1));
  const sy = (lr: number) => Number((PAD.top + (1 - lr / 0.0034) * PH).toFixed(1));

  const path = useMemo(() => {
    const pts: string[] = [];
    for (let e = 0; e <= 100; e++) {
      pts.push(`${e === 0 ? 'M' : 'L'} ${sx(e)} ${sy(scheduleLr(mode, e))}`);
    }
    return pts.join(' ');
  }, [mode]);

  const curLr = scheduleLr(mode, epoch);

  const note =
    mode === 'constant'
      ? 'Constant Learning Rate: easy to code, yet a rate fast enough for early progress keeps bouncing noisily around the bottom of the valley at Epoch 90 instead of settling cleanly.'
      : mode === 'step'
        ? 'Step Decay: drops the learning rate sharply at Epochs 40 and 75. Works well on classic CNNs, though you have to hand-pick the drop milestones.'
        : epoch <= 12
          ? 'Warmup Phase (Epochs 0 to 12): starts gently while freshly initialised weights and Adam variance estimates stabilise, preventing violent early gradient spikes!'
          : 'Cosine Decay Phase (Epochs 12 to 100): smoothly cools the learning rate down toward zero like a landing aircraft so weights glide into the deepest, flattest valley floor (the standard LLM schedule!).';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Learning Rate Schedules (Warmup + Cosine Decay)
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose learning rate schedule">
          {([
            { id: 'constant' as const, label: 'Constant' },
            { id: 'step' as const, label: 'Step Decay' },
            { id: 'cosine' as const, label: 'Warmup + Cosine' },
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
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Learning rate schedule curve for ${mode}`}>
          {[0, 0.001, 0.002, 0.003].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v.toFixed(3)}</text>
            </g>
          ))}
          {[0, 25, 50, 75, 100].map((e) => (
            <text key={e} x={sx(e)} y={H - 14} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">Ep {e}</text>
          ))}

          {mode === 'cosine' && (
            <rect x={PAD.left} y={PAD.top} width={Number((sx(12) - PAD.left).toFixed(1))} height={PH} fill="#4aaa80" fillOpacity={0.12} />
          )}

          <path d={path} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" />

          <line x1={sx(epoch)} x2={sx(epoch)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-text-subtle)" strokeDasharray="3 2" />
          <circle cx={sx(epoch)} cy={sy(curLr)} r={6} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />

          <text x={PAD.left + PW - 8} y={PAD.top + 14} textAnchor="end" fontSize="10.5" fontFamily="var(--font-mono)" fontWeight="700" fill="var(--color-accent-text)">
            Epoch {epoch} → lr = {curLr.toFixed(5)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex justify-between text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">Inspect Training Progress (Epoch 0 to 100)</label>
          <span className="font-mono text-[var(--color-accent-text)]">Epoch {epoch}</span>
        </div>
        <input id={sliderId} type="range" min={0} max={100} step={1} value={epoch} onChange={(e) => setEpoch(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {note}
        </p>
      </div>
    </div>
  );
}
