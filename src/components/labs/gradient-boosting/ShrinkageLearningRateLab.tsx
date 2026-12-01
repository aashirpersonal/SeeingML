import { useId, useMemo, useState } from 'react';
import { BIKE_TEST, BIKE_TRAIN, predictGbm1D, rmseGbm1D, trainGbm1D } from '@lib/utils/gradientBoosting';

const W = 680;
const H = 235;
const PAD = { top: 22, right: 24, bottom: 38, left: 54 };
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

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Learning Rate (Shrinkage) Stops Wild Overfitting
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose learning rate">
          <button
            type="button"
            aria-pressed={lrMode === 'high'}
            onClick={() => setLrMode('high')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              lrMode === 'high' ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Reckless (lr = 0.85)
          </button>
          <button
            type="button"
            aria-pressed={lrMode === 'low'}
            onClick={() => setLrMode('low')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              lrMode === 'low' ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Gentle Shrinkage (lr = 0.15)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label={`Gradient boosting fit with learning rate ${lr} and ${rounds} rounds`}>
          {[0, 90, 180, 270].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}
          {[6, 9, 12, 15, 18, 21].map((h) => (
            <text key={h} x={sx(h)} y={H - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{h}:00</text>
          ))}

          <path d={result.path} fill="none" stroke={lrMode === 'high' ? '#c45c5c' : '#4aaa80'} strokeWidth="2.8" strokeLinejoin="round" />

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
                stroke="#4aaa80"
                strokeWidth="2"
              />
            );
          })}

          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Filled dots = Noisy Training Hours · Green diamonds = Clean Unseen Test Hours
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Boosting Rounds (Number of Sequential Trees)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">{rounds} trees</span>
        </div>
        <input id={sliderId} type="range" min={1} max={35} step={1} value={rounds} onChange={(e) => setRounds(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Train RMSE</span>
            <p className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">{result.trainRmse} bikes</p>
          </div>
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
            <span className="text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">Unseen Test RMSE</span>
            <p className={`mt-0.5 font-mono text-base font-bold ${result.testRmse <= 30 ? 'text-[var(--color-domain-4)]' : 'text-[#c45c5c]'}`}>
              {result.testRmse} bikes
            </p>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {lrMode === 'high'
            ? 'At lr = 0.85, each tree leaps almost all the way onto every noisy spike (like 11:00 and 15:00), crushing Train RMSE quickly while making jagged predictions on unseen test diamonds.'
            : 'At lr = 0.15 (shrinkage), each tree only nudges predictions 15% of the way toward its residuals. Taking smaller, steadier steps lets later trees average out noise and achieve lower Test RMSE!'}
        </p>
      </div>
    </div>
  );
}
