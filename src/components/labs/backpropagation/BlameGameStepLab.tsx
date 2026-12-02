import { useMemo, useState } from 'react';
import { runBackpropTrajectory } from '@lib/utils/backprop';

const W = 680;
const H = 208;
const PAD = { top: 28, right: 24, bottom: 36, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;
const LR = 0.04;
const TARGET = 8.0;

function formatSigned(v: number, digits = 2): string {
  const fixed = v.toFixed(digits);
  return v > 0 ? `+${fixed}` : fixed;
}

export function BlameGameStepLab() {
  const history = useMemo(() => runBackpropTrajectory(10, LR), []);
  const [step, setStep] = useState(0);
  const cur = history[step];
  const prev = step > 0 ? history[step - 1] : null;
  const maxLoss = history[0].loss;

  const sx = (s: number) => Number((PAD.left + (s / 10) * PW).toFixed(1));
  const sy = (l: number) => Number((PAD.top + (1 - l / Math.max(1, maxLoss)) * PH).toFixed(1));

  const path = history
    .slice(0, step + 1)
    .map((h, i) => `${i === 0 ? 'M' : 'L'} ${sx(i)} ${sy(h.loss)}`)
    .join(' ');

  const predPct = Math.min(100, Math.max(0, (cur.yHat / 10) * 100));
  const targetPct = (TARGET / 10) * 100;
  const onTarget = Math.abs(cur.err) <= 0.05;
  const overshot = cur.err > 0.05;

  const w1Delta = prev ? cur.w1 - prev.w1 : 0;
  const b1Delta = prev ? cur.b1 - prev.b1 : 0;
  const w2Delta = prev ? cur.w2 - prev.w2 : 0;

  const prevBlameText = prev
    ? prev.dW1 < 0
      ? `(${prev.dW1.toFixed(1)})`
      : prev.dW1.toFixed(1)
    : '';
  const stepEquation = prev
    ? `${prev.w1.toFixed(2)} - ${LR} × ${prevBlameText} = ${cur.w1.toFixed(2)}`
    : '';

  const takeaway = !prev
    ? `Starting state (Step 0): Prediction is ${cur.yHat.toFixed(2)}, far below Target 8.00 (Error = ${cur.loss.toFixed(2)}). All three blame scores are negative (${cur.dW1.toFixed(1)}, ${cur.dB1.toFixed(1)}, ${cur.dW2.toFixed(1)}). Using the rule new weight = old weight - step size × blame (step size = ${LR}), subtracting negative blame will lift every knob upward. Click "Run 1 Backprop Step ->" to see the first move!`
    : onTarget
      ? `Converged at Step ${step}! Because blame shrank near 0.0, w1 barely moved (${stepEquation}). Prediction is locked onto ${cur.yHat.toFixed(2)} (Target 8.00) and Error dropped to ${cur.loss.toFixed(2)}, so the knobs naturally come to rest.`
      : prev.dW1 > 0
        ? `Step ${step} self-correction: because Step ${step - 1}'s blame was positive (+${prev.dW1.toFixed(1)}), subtracting a positive nudge pulled w1 gently down from ${prev.w1.toFixed(2)} to ${cur.w1.toFixed(2)} (${stepEquation}). Prediction settled back from ${prev.yHat.toFixed(2)} to ${cur.yHat.toFixed(2)} while Error dropped from ${prev.loss.toFixed(2)} to ${cur.loss.toFixed(2)}!`
        : overshot
          ? `Step ${step} update: subtracting negative blame lifted w1 from ${prev.w1.toFixed(2)} to ${cur.w1.toFixed(2)} (${stepEquation}). Prediction climbed from ${prev.yHat.toFixed(2)} to ${cur.yHat.toFixed(2)}, slightly overshooting Target 8.00! Notice all three blame scores just flipped positive (${formatSigned(cur.dW1, 1)}, ${formatSigned(cur.dB1, 1)}, ${formatSigned(cur.dW2, 1)}), so the next step will gently pull the knobs back down.`
          : `Step ${step} update: subtracting negative blame lifted w1 from ${prev.w1.toFixed(2)} to ${cur.w1.toFixed(2)} (${stepEquation}), lifting Prediction from ${prev.yHat.toFixed(2)} to ${cur.yHat.toFixed(2)} and slashing Error from ${prev.loss.toFixed(2)} down to ${cur.loss.toFixed(2)}. Click again to keep walking downhill!`;

  const knobs = [
    {
      label: 'Layer 1 Weight (w1)',
      val: cur.w1,
      blame: cur.dW1,
      delta: w1Delta,
    },
    {
      label: 'Bias (b1)',
      val: cur.b1,
      blame: cur.dB1,
      delta: b1Delta,
    },
    {
      label: 'Layer 2 Weight (w2)',
      val: cur.w2,
      blame: cur.dW2,
      delta: w2Delta,
    },
  ] as const;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Watch Backprop Update Weights Step by Step
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Step <strong className="text-[var(--color-accent-text)]">{step}/10</strong> | Error:{' '}
          <strong className={cur.loss < 0.2 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}>
            {cur.loss.toFixed(2)}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Error curve dropping toward zero across 10 backpropagation weight update steps"
        >
          <text
            x={PAD.left}
            y={16}
            textAnchor="start"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Error (Loss)
          </text>

          {[0, 0.5, 1].map((frac) => {
            const v = Number((frac * maxLoss).toFixed(1));
            return (
              <g key={frac}>
                <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
                <text
                  x={PAD.left - 8}
                  y={sy(v) + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {v.toFixed(1)}
                </text>
              </g>
            );
          })}

          {[0, 2, 4, 6, 8, 10].map((s) => (
            <text
              key={s}
              x={sx(s)}
              y={H - 12}
              textAnchor="middle"
              fontSize="10"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              Step {s}
            </text>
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

          {history.slice(0, step).map((h, i) => (
            <circle
              key={i}
              cx={sx(i)}
              cy={sy(h.loss)}
              r={3.2}
              fill="var(--color-accent)"
              opacity={0.75}
            />
          ))}

          <circle
            cx={sx(step)}
            cy={sy(cur.loss)}
            r={6.5}
            fill="var(--color-accent)"
            stroke="var(--color-bg)"
            strokeWidth="2.2"
          />

          <text
            x={PAD.left + PW - 6}
            y={16}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            fill={onTarget ? 'var(--color-domain-4)' : overshot ? 'var(--color-domain-5)' : 'var(--color-text-muted)'}
          >
            Prediction = {cur.yHat.toFixed(2)} (Target = 8.00)
          </text>
        </svg>

        {/* Visual Prediction Progress Meter toward Target 8.00 */}
        <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-medium text-[var(--color-text-muted)]">
              Prediction Progress (0.00 to 10.00)
            </span>
            <span className="font-mono text-[var(--color-text)]">
              Current:{' '}
              <strong
                style={{
                  color: onTarget
                    ? 'var(--color-domain-4)'
                    : overshot
                      ? 'var(--color-domain-5)'
                      : 'var(--color-accent-text)',
                }}
              >
                {cur.yHat.toFixed(2)}
              </strong>{' '}
              | Target: <strong className="text-[var(--color-domain-4)]">8.00</strong>
            </span>
          </div>
          <div className="relative h-2.5 w-full rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full transition-all duration-200"
              style={{
                width: `${predPct.toFixed(1)}%`,
                background: onTarget
                  ? 'var(--color-domain-4)'
                  : overshot
                    ? 'var(--color-domain-5)'
                    : 'var(--color-accent)',
              }}
            />
            <div
              className="absolute -top-1 h-4 w-0.5 bg-[var(--color-domain-4)]"
              style={{ left: `${targetPct}%` }}
              aria-hidden="true"
            />
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-1 gap-2.5 text-center font-mono text-xs sm:grid-cols-3">
          {knobs.map((k) => (
            <div
              key={k.label}
              className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5"
            >
              <span className="block text-[10px] font-sans font-semibold text-[var(--color-text-muted)]">
                {k.label}
              </span>
              <div className="mt-1 flex items-baseline justify-center gap-1.5">
                <strong className="text-sm text-[var(--color-text)]">{k.val.toFixed(2)}</strong>
                {prev && Math.abs(k.delta) >= 0.005 && (
                  <span
                    className="text-[10px] font-semibold"
                    style={{ color: k.delta > 0 ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
                  >
                    ({formatSigned(k.delta, 2)})
                  </span>
                )}
              </div>
              <span className="mt-0.5 block text-[10px] text-[var(--color-text-subtle)]">
                Blame: {formatSigned(k.blame, 1)}
              </span>
            </div>
          ))}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5">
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
              {step === 10 ? 'Restart Loop' : 'Run 1 Backprop Step ->'}
            </button>
          </div>
          <button
            type="button"
            onClick={() => setStep(10)}
            disabled={step === 10}
            className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
          >
            Jump to Step 10
          </button>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
