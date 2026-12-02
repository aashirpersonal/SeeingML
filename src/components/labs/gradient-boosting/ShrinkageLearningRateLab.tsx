import { useId, useMemo, useState } from 'react';
import { BIKE_TEST, BIKE_TRAIN, predictGbm1D, rmseGbm1D, trainGbm1D } from '@lib/utils/gradientBoosting';

const W = 680;
const H = 248;
const PAD = { top: 24, right: 24, bottom: 48, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function ShrinkageLearningRateLab() {
  const [lrMode, setLrMode] = useState<'high' | 'low'>('high');
  const [rounds, setRounds] = useState(14);
  const sliderId = useId();

  const lr = lrMode === 'high' ? 0.85 : 0.15;

  const sx = (hr: number) => Number((PAD.left + ((hr - 5.5) / 16) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((270 - y) / 270) * PH).toFixed(1));

  const result = useMemo(() => {
    const model = trainGbm1D(BIKE_TRAIN, rounds, lr, 2);
    const pts: string[] = [];
    for (let i = 0; i <= 64; i++) {
      const hr = 6 + (i / 64) * 15;
      pts.push(`${i === 0 ? 'M' : 'L'} ${sx(hr)} ${sy(predictGbm1D(model, hr))}`);
    }
    return {
      path: pts.join(' '),
      trainRmse: rmseGbm1D(model, BIKE_TRAIN),
      testRmse: rmseGbm1D(model, BIKE_TEST),
    };
  }, [rounds, lr]);

  const treeWord = rounds === 1 ? 'tree' : 'trees';

  const takeaway =
    lrMode === 'high'
      ? rounds === 1
        ? `After just 1 tree with Reckless Step Size (lr = 0.85), the model has taken one big rough swing (Practice Miss: ${result.trainRmse} bikes, Unseen Test Miss: ${result.testRmse} bikes). Slide Rounds upward to watch big leaps chase noisy blips!`
        : rounds <= 4
          ? `At ${rounds} ${treeWord} with Reckless Step Size (lr = 0.85), each tree jumps 85% of the way onto leftover errors. Practice Miss drops fast (${result.trainRmse} bikes), and the line is already bending toward noisy training hours.`
          : `Overfitting in action! At ${rounds} ${treeWord} with Reckless Step Size (lr = 0.85), Practice Miss plunges to ${result.trainRmse} bikes because the curve snaps straight onto the noisy 11:00 spike and 15:00 dip. On clean unseen hours (green diamonds), Unseen Test Miss stays stuck high at ${result.testRmse} bikes! Switch to Gentle Step Size (lr = 0.15) to compare.`
      : rounds <= 4
        ? `Warming up gently! At ${rounds} ${treeWord} with Gentle Step Size (lr = 0.15), each tree only nudges predictions 15% of the way, so the wave has not reached the full commute peaks yet (Unseen Test Miss: ${result.testRmse} bikes). Keep sliding Rounds toward 14!`
        : rounds <= 9
          ? `Building momentum smoothly! At ${rounds} ${treeWord} with Gentle Step Size (lr = 0.15), small steady steps trace the real morning and evening rush hours without snapping onto noisy outliers. Unseen Test Miss improves to ${result.testRmse} bikes.`
          : rounds <= 22
            ? `Sweet spot! At ${rounds} ${treeWord} with Gentle Step Size (lr = 0.15), small cautious nudges smooth out the noisy 11:00 and 15:00 hours and cut Unseen Test Miss down to ${result.testRmse} bikes (beating Reckless Step Size by a wide margin!).`
            : `Starting to overfit late! Even with Gentle Step Size (lr = 0.15), pushing all the way to ${rounds} ${treeWord} lets later trees chip away at the noisy 11:00 and 15:00 blips. Practice Miss keeps falling (${result.trainRmse} bikes), while Unseen Test Miss creeps up to ${result.testRmse} bikes, showing why we pair gentle steps with Early Stopping.`;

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
            Reckless Step Size (lr = 0.85)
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
          <strong className="text-[var(--color-text)]">Try this:</strong> Slide Rounds from 1 to 35 in both modes and watch how closely the curve tracks the green unseen test diamonds!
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
            Filled dots = Noisy Practice Hours · Green diamonds = Clean Unseen Test Hours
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
          max={35}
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
              Unseen Test Miss (Test RMSE)
            </span>
            <div className={`mt-0.5 font-mono text-base font-bold ${result.testRmse <= 30 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'}`}>
              {result.testRmse} bikes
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
