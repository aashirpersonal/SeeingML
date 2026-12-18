import { useId, useMemo, useState } from 'react';

const W = 680;
const H = 248;
const PAD = { top: 20, right: 24, bottom: 44, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LearningCurvesLab() {
  const [scenario, setScenario] = useState<'overfit' | 'underfit'>('overfit');
  const [sampleSize, setSampleSize] = useState(120);
  const sizeId = useId();

  // Smooth, realistic diagnostic learning curves as training size N grows from 20 to 500
  const curveFn = (n: number, mode: 'overfit' | 'underfit') => {
    const t = (n - 20) / 480; // 0..1
    if (mode === 'underfit') {
      // High bias: both train and val plateau high together around ~26 to 28 cups
      const train = 20 + 6.5 * (1 - Math.exp(-3.5 * t));
      const val = 31 - 3.0 * (1 - Math.exp(-3.5 * t));
      return { train, val };
    }
    // High variance: train stays low, val drops sharply as N grows
    const train = 3 + 7.5 * (1 - Math.exp(-2.8 * t));
    const val = 38 - 25.5 * (1 - Math.exp(-3.2 * t));
    return { train, val };
  };

  const sx = (n: number) => PAD.left + ((n - 20) / 480) * PW;
  const sy = (err: number) => PAD.top + (1 - err / 44) * PH;

  const { trainPath, valPath, current } = useMemo(() => {
    const tCmds: string[] = [];
    const vCmds: string[] = [];
    for (let i = 0; i <= 48; i++) {
      const n = 20 + i * 10;
      const pt = curveFn(n, scenario);
      tCmds.push(`${i === 0 ? 'M' : 'L'} ${sx(n).toFixed(1)},${sy(pt.train).toFixed(1)}`);
      vCmds.push(`${i === 0 ? 'M' : 'L'} ${sx(n).toFixed(1)},${sy(pt.val).toFixed(1)}`);
    }
    return {
      trainPath: tCmds.join(' '),
      valPath: vCmds.join(' '),
      current: curveFn(sampleSize, scenario),
    };
  }, [scenario, sampleSize]);

  const gap = current.val - current.train;

  const reaction = (() => {
    if (scenario === 'overfit') {
      if (sampleSize >= 350) {
        return `Overfitting tamed! With ${sampleSize} training examples, Validation Error dropped all the way down to ${current.val.toFixed(1)} cups and the gap shrank to just ${gap.toFixed(1)} cups, right near the ~11-cup target. Collecting more examples genuinely paid off here!`;
      }
      if (sampleSize >= 200) {
        return `Closing the gap! At ${sampleSize} examples, extra training data has pulled Validation Error down to ${current.val.toFixed(1)} cups and trimmed the gap to ${gap.toFixed(1)} cups. Drag past 350 examples to watch the two curves meet near the target line.`;
      }
      return `Wide overfitting gap at ${sampleSize} examples: Training Error is tiny (${current.train.toFixed(1)} cups), while Validation Error sits much higher (${current.val.toFixed(1)} cups, a ${gap.toFixed(1)}-cup gap). Drag Training Examples right toward 350 to 500 to test whether more data cures it!`;
    }

    if (sampleSize >= 350) {
      return `Still stuck at ${sampleSize} examples! Even with hundreds of extra rows, both Training Error (${current.train.toFixed(1)} cups) and Validation Error (${current.val.toFixed(1)} cups) stay painfully flat far above the ~11-cup target. Stop collecting more data for an underfitting model: add richer clues or use a more flexible model instead.`;
    }
    return `Classic underfitting plateau at ${sampleSize} examples: both Training Error (${current.train.toFixed(1)} cups) and Validation Error (${current.val.toFixed(1)} cups) sit high together with only a ${gap.toFixed(1)}-cup gap. Try dragging all the way to 500 examples to prove whether more data moves the needle.`;
  })();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Reading Learning Curves (More Data vs. Smarter Model)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose diagnostic scenario"
        >
          <button
            type="button"
            aria-pressed={scenario === 'overfit'}
            onClick={() => setScenario('overfit')}
            className={`inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scenario === 'overfit'
                ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{
                backgroundColor: scenario === 'overfit' ? 'var(--color-bg)' : 'var(--color-domain-6)',
              }}
              aria-hidden="true"
            />
            Overfitting Model
          </button>
          <button
            type="button"
            aria-pressed={scenario === 'underfit'}
            onClick={() => setScenario('underfit')}
            className={`inline-flex min-h-[30px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scenario === 'underfit'
                ? 'bg-[var(--color-accent)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            <span
              className="inline-block h-2 w-2 rounded-full"
              style={{
                backgroundColor: scenario === 'underfit' ? 'var(--color-bg)' : 'var(--color-domain-5)',
              }}
              aria-hidden="true"
            />
            Underfitting Model
          </button>
        </div>
      </div>

      {/* Crisp Chart Legend + Live Readouts */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-[11px] text-[var(--color-text-muted)]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-domain-6)]"
              aria-hidden="true"
            />
            <strong className="font-medium text-[var(--color-text)]">Validation Error:</strong>{' '}
            <span className="font-mono font-semibold text-[var(--color-domain-6)]">
              {current.val.toFixed(1)} cups
            </span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-accent)]"
              aria-hidden="true"
            />
            <strong className="font-medium text-[var(--color-text)]">Training Error:</strong>{' '}
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              {current.train.toFixed(1)} cups
            </span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-1.5 rounded-sm bg-[var(--color-domain-5)]"
              aria-hidden="true"
            />
            <strong className="font-medium text-[var(--color-text)]">Gap:</strong>{' '}
            <span className="font-mono font-semibold text-[var(--color-domain-5)]">
              {gap.toFixed(1)} cups
            </span>
          </span>
        </div>

        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <span>Target (~11 cups)</span>
        </span>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Learning curves plotting training and validation prediction error in cups as dataset size grows"
        >
          {[0, 10, 20, 30, 40].map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke="var(--color-border-subtle)"
              />
              <text
                x={PAD.left - 10}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="10.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {v}
              </text>
            </g>
          ))}

          {/* Explicit Y-axis label */}
          <text
            x={18}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 18 ${PAD.top + PH / 2})`}
          >
            Prediction Error (cups)
          </text>

          {[20, 100, 200, 300, 400, 500].map((n) => (
            <text
              key={n}
              x={sx(n)}
              y={H - 20}
              textAnchor="middle"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {n}
            </text>
          ))}
          <text
            x={PAD.left + PW / 2}
            y={H - 4}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            Number of Training Examples Collected
          </text>

          {/* Target human-level baseline */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={sy(11)}
            y2={sy(11)}
            stroke="var(--color-domain-4)"
            strokeDasharray="4 4"
            opacity={0.75}
          />
          <text
            x={PAD.left + PW - 6}
            y={sy(11) + 14}
            textAnchor="end"
            fontSize="10"
            fill="var(--color-domain-4)"
            fontWeight="600"
          >
            Desired target error (~11 cups)
          </text>

          {/* Vertical inspection cursor */}
          <line
            x1={sx(sampleSize)}
            x2={sx(sampleSize)}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-text-subtle)"
            strokeDasharray="3 3"
          />

          {/* Gap bracket */}
          <line
            x1={sx(sampleSize)}
            x2={sx(sampleSize)}
            y1={sy(current.val)}
            y2={sy(current.train)}
            stroke="var(--color-domain-5)"
            strokeWidth="3.2"
            opacity={0.75}
          />

          <path d={trainPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.6" />
          <path d={valPath} fill="none" stroke="var(--color-domain-6)" strokeWidth="2.8" />

          <circle
            cx={sx(sampleSize)}
            cy={sy(current.train)}
            r={5.5}
            fill="var(--color-accent)"
            stroke="var(--color-bg)"
            strokeWidth="2"
          />
          <circle
            cx={sx(sampleSize)}
            cy={sy(current.val)}
            r={5.5}
            fill="var(--color-domain-6)"
            stroke="var(--color-bg)"
            strokeWidth="2"
          />
        </svg>
      </div>

      {/* Slider */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={sizeId} className="font-medium text-[var(--color-text)]">
            Training Examples Available
          </label>
          <span className="font-mono font-semibold text-[var(--color-accent-text)]">
            {sampleSize} examples
          </span>
        </div>
        <input
          id={sizeId}
          type="range"
          min={20}
          max={500}
          step={10}
          value={sampleSize}
          onChange={(e) => setSampleSize(Number(e.target.value))}
          className="w-full cursor-pointer accent-[var(--color-accent)]"
        />
        <div className="mt-1 flex justify-between text-[10px] text-[var(--color-text-subtle)]">
          <span>20 (Tiny dataset)</span>
          <span>250</span>
          <span>500 (Large dataset)</span>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
