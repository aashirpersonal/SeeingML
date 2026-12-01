import { useMemo, useState } from 'react';
import { BIKE_TRAIN, predictGbm1D, rmseGbm1D, trainGbm1D } from '@lib/utils/gradientBoosting';

const W = 680;
const H1 = 210;
const H2 = 128;
const PAD = { top: 20, right: 24, bottom: 32, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH1 = H1 - PAD.top - PAD.bottom;
const PH2 = H2 - 22 - 26;

const ROUNDS = [0, 1, 2, 4, 8, 18] as const;

export function ResidualRelayLab() {
  const [roundIdx, setRoundIdx] = useState(0);
  const nRounds = ROUNDS[roundIdx];

  const sx = (hr: number) => Number((PAD.left + ((hr - 5.5) / 16) * PW).toFixed(1));
  const sy1 = (y: number) => Number((PAD.top + ((270 - y) / 270) * PH1).toFixed(1));
  const sy2 = (r: number) => Number((22 + ((120 - Math.max(-120, Math.min(120, r))) / 240) * PH2).toFixed(1));

  const state = useMemo(() => {
    const model = trainGbm1D(BIKE_TRAIN, nRounds, 0.35, 2);
    const curvePts: string[] = [];
    for (let i = 0; i <= 64; i++) {
      const hr = 6 + (i / 64) * 15;
      const pred = predictGbm1D(model, hr);
      curvePts.push(`${i === 0 ? 'M' : 'L'} ${sx(hr)} ${sy1(pred)}`);
    }
    const items = BIKE_TRAIN.map((p) => {
      const pred = predictGbm1D(model, p.hour);
      const res = Number((p.rentals - pred).toFixed(1));
      return { ...p, pred, res };
    });
    const rmse = rmseGbm1D(model, BIKE_TRAIN);
    return { path: curvePts.join(' '), items, rmse };
  }, [nRounds]);

  const explain =
    nRounds === 0
      ? 'Round 0 (Base Guess): before growing a single tree, Gradient Boosting starts with one flat horizontal average (148 bikes/hr). Look at the giant red & green leftover errors below!'
      : nRounds === 1
        ? 'Round 1 (Tree #1 joins): Tree #1 does NOT predict raw bike rentals directly; it predicts the leftover errors from Round 0, nudging morning & evening peaks up and early/late hours down!'
        : nRounds <= 4
          ? `Round ${nRounds}: each fresh small tree focuses specifically on whatever mistakes the previous team left behind. Watch the bottom residual bars shrink noticeably toward zero!`
          : `Round ${nRounds}: by chaining tiny corrective trees in sequence, a team of simple depth-2 boxes bends smoothly around both commute peaks, dropping RMSE to ${state.rmse} bikes.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: The Residual Relay (Each New Tree Fixes Leftover Errors)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Trees: <strong className="text-[var(--color-accent-text)]">{nRounds}</strong> · RMSE:{' '}
          <strong className="text-[var(--color-text)]">{state.rmse} bikes</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        {/* Top Chart: Predictions */}
        <svg viewBox={`0 0 ${W} ${H1}`} className="h-auto w-full select-none" aria-label={`Gradient boosting predictions after ${nRounds} trees`}>
          {[0, 90, 180, 270].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy1(v)} y2={sy1(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy1(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}
          {[6, 9, 12, 15, 18, 21].map((h) => (
            <text key={h} x={sx(h)} y={H1 - 10} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{h}:00</text>
          ))}

          {/* Residual stems */}
          {state.items.map((it) => (
            <line
              key={`stem-${it.hour}`}
              x1={sx(it.hour)}
              x2={sx(it.hour)}
              y1={sy1(it.rentals)}
              y2={sy1(it.pred)}
              stroke={it.res >= 0 ? '#4aaa80' : '#c45c5c'}
              strokeWidth="1.8"
              strokeDasharray="3 2"
            />
          ))}

          {/* Boosted step curve */}
          <path d={state.path} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" strokeLinejoin="round" />

          {/* Actual data dots */}
          {state.items.map((it) => (
            <circle key={it.hour} cx={sx(it.hour)} cy={sy1(it.rentals)} r={4.5} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.5" />
          ))}

          <text x={PAD.left + 8} y={PAD.top + 12} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            Ensemble Prediction F_{nRounds}(x) (Bike Rentals per Hour)
          </text>
        </svg>

        {/* Bottom Chart: Leftover Residuals */}
        <svg viewBox={`0 0 ${W} ${H2}`} className="mt-1 h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Leftover residuals after ${nRounds} boosting trees`}>
          <line x1={PAD.left} x2={PAD.left + PW} y1={sy2(0)} y2={sy2(0)} stroke="var(--color-border)" strokeWidth="1.4" />
          <text x={PAD.left - 8} y={sy2(0) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">0</text>
          <text x={PAD.left - 8} y={sy2(100) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="#4aaa80">+100</text>
          <text x={PAD.left - 8} y={sy2(-100) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="#c45c5c">-100</text>

          {state.items.map((it) => {
            const zeroY = sy2(0);
            const valY = sy2(it.res);
            const y = Math.min(zeroY, valY);
            const h = Number(Math.max(1.5, Math.abs(valY - zeroY)).toFixed(1));
            return (
              <rect
                key={`bar-${it.hour}`}
                x={Number((sx(it.hour) - 8).toFixed(1))}
                y={y}
                width={16}
                height={h}
                rx={2}
                fill={it.res >= 0 ? '#4aaa80' : '#c45c5c'}
                fillOpacity={0.8}
              />
            );
          })}

          <text x={PAD.left + 8} y={14} fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
            Leftover Mistakes (Residuals = Actual minus Predicted) fed to the NEXT tree
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1" role="group" aria-label="Choose boosting round">
            {ROUNDS.map((r, i) => (
              <button
                key={r}
                type="button"
                aria-pressed={roundIdx === i}
                onClick={() => setRoundIdx(i)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 font-mono text-xs font-medium transition-colors ${
                  roundIdx === i
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {r === 0 ? 'Start (0)' : `+${r} Trees`}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setRoundIdx((i) => (i + 1) % ROUNDS.length)}
            className="min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent-subtle)] px-3 py-1 text-xs font-semibold text-[var(--color-accent-text)] transition-colors hover:bg-[var(--color-accent)] hover:text-white"
          >
            {roundIdx === ROUNDS.length - 1 ? 'Restart Relay' : 'Add Next Trees →'}
          </button>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {explain}
        </p>
      </div>
    </div>
  );
}
