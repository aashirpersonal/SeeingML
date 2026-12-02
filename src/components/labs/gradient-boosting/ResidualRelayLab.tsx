import { useMemo, useState } from 'react';
import { BIKE_TRAIN, predictGbm1D, rmseGbm1D, trainGbm1D } from '@lib/utils/gradientBoosting';

const W = 680;
const H1 = 222;
const H2 = 138;
const PAD = { top: 24, right: 24, bottom: 38, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH1 = H1 - PAD.top - PAD.bottom;
const PH2 = H2 - 26 - 28;

const ROUNDS = [0, 1, 2, 4, 8, 18] as const;

export function ResidualRelayLab() {
  const [roundIdx, setRoundIdx] = useState(0);
  const nRounds = ROUNDS[roundIdx];

  const sx = (hr: number) => Number((PAD.left + ((hr - 5.5) / 16) * PW).toFixed(1));
  const sy1 = (y: number) => Number((PAD.top + ((270 - y) / 270) * PH1).toFixed(1));
  const sy2 = (r: number) => Number((26 + ((120 - Math.max(-120, Math.min(120, r))) / 240) * PH2).toFixed(1));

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
    return {
      path: curvePts.join(' '),
      items,
      rmse,
      baseGuess: Math.round(model.basePred),
    };
  }, [nRounds]);

  const explain =
    nRounds === 0
      ? `Start (0 Trees): before growing a single tree, Gradient Boosting begins with one flat average guess (${state.baseGuess} bikes/hr). Look at the giant green and red leftover mistake bars below (Avg Miss: ${state.rmse} bikes)!`
      : nRounds === 1
        ? `Tree #1 joins the relay: Tree #1 does NOT predict raw bike rentals directly. It predicts the leftover mistakes from Start (0), lifting morning and evening rush hours up and pulling quiet hours down (Avg Miss drops to ${state.rmse} bikes).`
        : nRounds <= 4
          ? `${nRounds} Trees in the relay: each fresh shallow tree targets only the leftover errors the previous team missed. Watch the bottom mistake bars shrink toward zero (Avg Miss: ${state.rmse} bikes)!`
          : `${nRounds} Trees in the relay: by chaining tiny corrective trees one after another, simple step-shaped trees bend smoothly around both rush-hour peaks, dropping Avg Miss (RMSE) to ${state.rmse} bikes.`;

  const treeWord = nRounds === 1 ? 'Tree' : 'Trees';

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
          Trees: <strong className="text-[var(--color-accent-text)]">{nRounds}</strong> · Avg Miss (RMSE):{' '}
          <strong className="text-[var(--color-text)]">{state.rmse} bikes</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px] text-[var(--color-text-muted)]">
          <span>
            <strong className="text-[var(--color-text)]">Try this:</strong> Step from Start (0) to +18 Trees and watch the bottom error bars flatten!
          </span>
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-text)]" aria-hidden="true" />
              Actual
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-4 rounded bg-[var(--color-accent)]" aria-hidden="true" />
              Team Prediction
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[var(--color-domain-4)]" aria-hidden="true" />
              Too low
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm bg-[var(--color-domain-6)]" aria-hidden="true" />
              Too high
            </span>
          </div>
        </div>

        {/* Top Chart: Predictions */}
        <svg
          viewBox={`0 0 ${W} ${H1}`}
          className="h-auto w-full select-none"
          aria-label={`Team bike rental predictions after ${nRounds} ${treeWord.toLowerCase()}`}
        >
          {[0, 90, 180, 270].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy1(v)} y2={sy1(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy1(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}
          <text
            x={16}
            y={PAD.top + PH1 / 2}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${PAD.top + PH1 / 2})`}
          >
            Bikes / hr
          </text>
          {[6, 9, 12, 15, 18, 21].map((h) => (
            <text key={h} x={sx(h)} y={H1 - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {h}:00
            </text>
          ))}
          <text x={PAD.left + PW / 2} y={H1 - 4} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
            Hour of Day
          </text>

          {/* Residual stems */}
          {state.items.map((it) => (
            <line
              key={`stem-${it.hour}`}
              x1={sx(it.hour)}
              x2={sx(it.hour)}
              y1={sy1(it.rentals)}
              y2={sy1(it.pred)}
              stroke={it.res >= 0 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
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

          <text x={PAD.left + 8} y={PAD.top - 6} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            Team Prediction after {nRounds} {treeWord} (Bikes / hr)
          </text>
        </svg>

        {/* Bottom Chart: Leftover Residuals */}
        <svg
          viewBox={`0 0 ${W} ${H2}`}
          className="mt-1.5 h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Leftover mistakes after ${nRounds} boosting ${treeWord.toLowerCase()}`}
        >
          <line x1={PAD.left} x2={PAD.left + PW} y1={sy2(0)} y2={sy2(0)} stroke="var(--color-border)" strokeWidth="1.4" />
          <text x={PAD.left - 8} y={sy2(0) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            0
          </text>
          <text x={PAD.left - 8} y={sy2(100) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
            +100
          </text>
          <text x={PAD.left - 8} y={sy2(-100) + 4} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
            -100
          </text>
          <text
            x={16}
            y={26 + PH2 / 2}
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="600"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${26 + PH2 / 2})`}
          >
            Miss
          </text>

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
                fill={it.res >= 0 ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                fillOpacity={0.82}
              />
            );
          })}

          <text x={PAD.left + 8} y={16} fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
            Leftover Mistakes (Residuals = Actual minus Predicted) fed to the NEXT tree
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Choose number of trees in the relay">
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
                {r === 0 ? 'Start (0)' : r === 1 ? '+1 Tree' : `+${r} Trees`}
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

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {explain}
        </div>
      </div>
    </div>
  );
}
