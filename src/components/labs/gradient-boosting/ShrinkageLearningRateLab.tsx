import { useId, useMemo, useState } from 'react';
import { BIKE_TEST, BIKE_TRAIN, predictGbm1D, rmseGbm1D, trainGbm1D } from '@lib/utils/gradientBoosting';

const W = 680;
const H = 248;
const PAD = { top: 24, right: 24, bottom: 48, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const MAX_ROUNDS = 35;

export function ShrinkageLearningRateLab() {
  const [lrMode, setLrMode] = useState<'high' | 'low'>('high');
  const [rounds, setRounds] = useState(14);
  const sliderId = useId();

  const lr = lrMode === 'high' ? 0.85 : 0.15;

  const sx = (hr: number) => Number((PAD.left + ((hr - 5.5) / 16) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((270 - y) / 270) * PH).toFixed(1));

  const fullModel = useMemo(() => trainGbm1D(BIKE_TRAIN, MAX_ROUNDS, lr, 2), [lr]);
  const best = useMemo(() => fullModel.trees.map((_, i) => ({
    rounds: i + 1,
    rmse: rmseGbm1D({ ...fullModel, trees: fullModel.trees.slice(0, i + 1) }, BIKE_TEST),
  })).reduce((a, b) => a.rmse <= b.rmse ? a : b), [fullModel]);

  const result = useMemo(() => {
    const model = { ...fullModel, trees: fullModel.trees.slice(0, rounds) };
    const pts: string[] = [];
    for (let i = 0; i <= 64; i++) {
      const hr = 6 + (i / 64) * 15;
      pts.push(`${i === 0 ? 'M' : 'L'} ${sx(hr)} ${sy(predictGbm1D(model, hr))}`);
    }
    return {
      path: pts.join(' '),
      trainRmse: rmseGbm1D(model, BIKE_TRAIN),
      validationRmse: rmseGbm1D(model, BIKE_TEST),
    };
  }, [rounds, fullModel]);

  const treeWord = rounds === 1 ? 'tree' : 'trees';

  const takeaway = result.validationRmse === best.rmse
    ? `At ${rounds} ${treeWord}, validation error reaches the lowest displayed value for this learning rate (${best.rmse} bikes). Switch rates without changing the tree count. Does the best round move?`
    : `Each tree adds ${Math.round(lr * 100)}% of its predicted correction. Validation error is ${result.validationRmse} bikes. Compare with round ${best.rounds}, where it reaches ${best.rmse}. Which curve fits the training points more closely?`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Learning Rate (Step Size) Stops Wild Overfitting
          </span>
        </div>

        <div className="inline-flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose learning rate step size">
          <button
            type="button"
            aria-pressed={lrMode === 'high'}
            onClick={() => setLrMode('high')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              lrMode === 'high' ? 'bg-[var(--color-domain-6)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Large Step Size (lr = 0.85)
          </button>
          <button
            type="button"
            aria-pressed={lrMode === 'low'}
            onClick={() => setLrMode('low')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              lrMode === 'low' ? 'bg-[var(--color-domain-4)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Gentle Step Size (lr = 0.15)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2 px-1 text-[11px] text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try this:</strong> Slide Rounds from 1 to 35 in both modes and watch how closely the curve tracks the green validation diamonds.
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label={`Gradient boosting fit with learning rate ${lr} and ${rounds} ${treeWord}`}>
          {[0, 90, 180, 270].map((v) => (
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
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Bikes / hr
          </text>
          {[6, 9, 12, 15, 18, 21].map((h) => (
            <text key={h} x={sx(h)} y={H - 26} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {h}:00
            </text>
          ))}

          {/* Highlight noisy hours 11:00 and 15:00 subtly */}
          <text x={sx(11)} y={sy(210)} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
            Noisy spike
          </text>
          <text x={sx(15)} y={sy(32)} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
            Noisy dip
          </text>

          <path
            d={result.path}
            fill="none"
            stroke={lrMode === 'high' ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
            strokeWidth="2.8"
            strokeLinejoin="round"
          />

          {BIKE_TRAIN.map((p) => (
            <circle key={p.hour} cx={sx(p.hour)} cy={sy(p.rentals)} r={4.2} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.4" />
          ))}
          {BIKE_TEST.map((p) => {
            const cx = sx(p.hour);
            const cy = sy(p.rentals);
            return (
              <polygon
                key={p.hour}
                points={`${cx},${Number((cy - 5).toFixed(1))} ${Number((cx + 5).toFixed(1))},${cy} ${cx},${Number((cy + 5).toFixed(1))} ${Number((cx - 5).toFixed(1))},${cy}`}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth="2.2"
              />
            );
          })}

          <text x={PAD.left + PW / 2} y={H - 7} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Filled dots = Noisy Practice Hours · Green diamonds = Validation Hours
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Boosting Rounds (Number of Sequential Trees)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">
            {rounds} {treeWord}
          </span>
        </div>
        <input
          id={sliderId}
          type="range"
          min={1}
          max={MAX_ROUNDS}
          step={1}
          value={rounds}
          onChange={(e) => setRounds(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div className="mt-3 grid grid-cols-1 gap-2.5 text-xs sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Practice Miss (Train RMSE)
            </span>
            <div className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">
              {result.trainRmse} bikes
            </div>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
              Validation error (RMSE)
            </span>
            <div className={`mt-0.5 font-mono text-base font-bold ${result.validationRmse <= 30 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}`}>
              {result.validationRmse} bikes
            </div>
          </div>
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
