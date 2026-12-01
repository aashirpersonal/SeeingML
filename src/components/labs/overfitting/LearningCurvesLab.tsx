import { useId, useMemo, useState } from 'react';

const W = 680;
const H = 240;
const PAD = { top: 24, right: 24, bottom: 44, left: 60 };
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
      // High bias: both train and val plateau high together around ~26-28 cups
      const train = 20 + 6.5 * (1 - Math.exp(-3.5 * t));
      const val = 31 - 3.0 * (1 - Math.exp(-3.5 * t));
      return { train, val };
    }
    // High variance: train stays very low, val drops dramatically as N grows!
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
  const reaction =
    scenario === 'overfit'
      ? `Classic overfitting signature: huge gap between low Training Error (${current.train.toFixed(1)}) and higher Validation Error (${current.val.toFixed(1)}). Dragging Training Size from 20 to 500 shrinks that gap sharply, proving collecting more data IS worth the budget here!`
      : `Classic underfitting signature: both Training (${current.train.toFixed(1)}) and Validation (${current.val.toFixed(1)}) errors flatten out high together (gap only ${gap.toFixed(1)}). Dragging Training Size to 500 barely moves the needle. Stop collecting data and give the model better clues or more flexibility!`;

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
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose diagnostic scenario"
        >
          <button
            type="button"
            aria-pressed={scenario === 'overfit'}
            onClick={() => setScenario('overfit')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scenario === 'overfit'
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Overfitting Model
          </button>
          <button
            type="button"
            aria-pressed={scenario === 'underfit'}
            onClick={() => setScenario('underfit')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              scenario === 'underfit'
                ? 'bg-[#d4904a] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Underfitting Model
          </button>
        </div>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Learning curves plotting training and validation error as dataset size grows"
        >
          {[0, 10, 20, 30, 40].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 10} y={sy(v) + 4} textAnchor="end" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          {[20, 100, 200, 300, 400, 500].map((n) => (
            <text key={n} x={sx(n)} y={H - 20} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {n}
            </text>
          ))}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Number of Training Examples Collected
          </text>

          {/* Target human-level baseline */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={sy(11)}
            y2={sy(11)}
            stroke="#4aaa80"
            strokeDasharray="4 4"
            opacity={0.7}
          />
          <text x={PAD.left + PW - 6} y={sy(11) - 6} textAnchor="end" fontSize="10" fill="#4aaa80" fontWeight="600">
            Desired target error (~11)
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
            stroke="#d4904a"
            strokeWidth="3"
            opacity={0.65}
          />

          <path d={trainPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.6" />
          <path d={valPath} fill="none" stroke="#c45c5c" strokeWidth="2.8" />

          <circle cx={sx(sampleSize)} cy={sy(current.train)} r={5.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={sx(sampleSize)} cy={sy(current.val)} r={5.5} fill="#c45c5c" stroke="var(--color-bg)" strokeWidth="2" />

          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10.5" fontWeight="600" fill="#c45c5c">
            Red: Validation Error ({current.val.toFixed(1)})
          </text>
          <text x={PAD.left + 10} y={PAD.top + 29} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            Purple: Training Error ({current.train.toFixed(1)})
          </text>
        </svg>
      </div>

      {/* Slider */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={sizeId} className="font-medium text-[var(--color-text)]">
            Training Examples Available
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">{sampleSize} examples</span>
        </div>
        <input
          id={sizeId}
          type="range"
          min={20}
          max={500}
          step={10}
          value={sampleSize}
          onChange={(e) => setSampleSize(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
