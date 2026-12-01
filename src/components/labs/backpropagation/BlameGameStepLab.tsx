import { useMemo, useState } from 'react';
import { runBackpropTrajectory } from '@lib/utils/backprop';

const W = 680;
const H = 200;
const PAD = { top: 22, right: 24, bottom: 34, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function BlameGameStepLab() {
  const history = useMemo(() => runBackpropTrajectory(10, 0.04), []);
  const [step, setStep] = useState(0);
  const cur = history[step];
  const maxLoss = history[0].loss;

  const sx = (s: number) => Number((PAD.left + (s / 10) * PW).toFixed(1));
  const sy = (l: number) => Number((PAD.top + (1 - l / Math.max(1, maxLoss)) * PH).toFixed(1));

  const path = history
    .slice(0, step + 1)
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${sx(i)} ${sy(h.loss)}`)
    .join(' ');

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Watch Backprop Update Weights Step by Step
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Step <strong className="text-[var(--color-accent-text)]">{step}/10</strong> · Loss:{' '}
          <strong className={cur.loss < 0.2 ? 'text-[var(--color-domain-4)]' : 'text-[#c45c5c]'}>{cur.loss.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="Training loss dropping across 10 backpropagation update steps">
          {[0, 0.5, 1].map((frac) => {
            const v = Number((frac * maxLoss).toFixed(1));
            return (
              <g key={frac}>
                <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
                <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
              </g>
            );
          })}
          {[0, 2, 4, 6, 8, 10].map((s) => (
            <text key={s} x={sx(s)} y={H - 12} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">Step {s}</text>
          ))}

          {/* Full faint ghost trajectory */}
          <path
            d={history.map((h, i) => `${i === 0 ? 'M' : 'L'} ${sx(i)} ${sy(h.loss)}`).join(' ')}
            fill="none"
            stroke="var(--color-border)"
            strokeWidth="1.6"
            strokeDasharray="4 4"
          />

          {/* Active traced trajectory */}
          <path d={path} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" />
          <circle cx={sx(step)} cy={sy(cur.loss)} r={6} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />

          <text x={PAD.left + PW - 8} y={PAD.top + 14} textAnchor="end" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            Prediction ŷ = {cur.yHat.toFixed(2)} (Target = 8.00)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-3 gap-2.5 text-center font-mono text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">w₁ (grad {cur.dW1.toFixed(1)})</span>
            <strong className="mt-0.5 block text-sm text-[var(--color-text)]">{cur.w1.toFixed(2)}</strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">b₁ (grad {cur.dB1.toFixed(1)})</span>
            <strong className="mt-0.5 block text-sm text-[var(--color-text)]">{cur.b1.toFixed(2)}</strong>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
            <span className="block text-[10px] uppercase text-[var(--color-text-subtle)]">w₂ (grad {cur.dW2.toFixed(1)})</span>
            <strong className="mt-0.5 block text-sm text-[var(--color-text)]">{cur.w2.toFixed(2)}</strong>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex gap-1.5">
            <button
              type="button"
              onClick={() => setStep(0)}
              disabled={step === 0}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-xs font-medium text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              Reset
            </button>
            <button
              type="button"
              onClick={() => setStep((s) => (s < 10 ? s + 1 : 0))}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
            >
              {step === 10 ? 'Restart Loop' : 'Run 1 Backprop Step →'}
            </button>
          </div>
          <button
            type="button"
            onClick={() => setStep(10)}
            className="min-h-[30px] cursor-pointer rounded border border-[var(--color-border)] px-2.5 py-1 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
          >
            Jump to Step 10
          </button>
        </div>
      </div>
    </div>
  );
}
