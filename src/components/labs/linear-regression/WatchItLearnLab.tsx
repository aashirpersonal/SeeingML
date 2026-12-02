import { useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  LONDON_HOMES,
  buildSlopeBowl,
  evaluateLine,
  fitOLS,
  gradientStepLine,
  predictPrice,
} from '@lib/utils/linearRegression';

type StepMode = 'gentle' | 'balanced' | 'reckless';
const STEP_STRENGTH: Record<StepMode, number> = {
  gentle: 0.14,
  balanced: 0.42,
  reckless: 1.92, // Overshoots and bounces cleanly across the bowl!
};

const START_SLOPE = 0.4;
const START_INTERCEPT = 425;
const MAX_AUTO_STEPS = 40;

// Left chart (Homes + Mistake Squares)
const LVBW = 460;
const LVBH = 330;
const LPAD = { top: 22, right: 18, bottom: 44, left: 62 } as const;
const LPW = LVBW - LPAD.left - LPAD.right;
const LPH = LVBH - LPAD.top - LPAD.bottom;
const X_MIN = 25;
const X_MAX = 145;
const Y_MIN = 150;
const Y_MAX = 750;
const lsx = (x: number) => LPAD.left + ((x - X_MIN) / (X_MAX - X_MIN)) * LPW;
const lsy = (y: number) => LPAD.top + LPH - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * LPH;

// Right chart (Mistake Bowl: slope vs average mistake score)
const RVBW = 310;
const RVBH = 330;
const RPAD = { top: 28, right: 18, bottom: 44, left: 62 } as const;
const RPW = RVBW - RPAD.left - RPAD.right;
const RPH = RVBH - RPAD.top - RPAD.bottom;
const S_MIN = 0;
const S_MAX = 8;
const E_MIN = 0;
const E_MAX = 200;
const rsx = (s: number) => RPAD.left + ((Math.max(S_MIN, Math.min(S_MAX, s)) - S_MIN) / (S_MAX - S_MIN)) * RPW;
const rsy = (e: number) => RPAD.top + RPH - ((Math.min(E_MAX, e) - E_MIN) / (E_MAX - E_MIN)) * RPH;

interface SimState {
  slope: number;
  intercept: number;
  steps: number;
  trail: Array<{ slope: number; rmse: number }>;
}

function createInitialSim(): SimState {
  return {
    slope: START_SLOPE,
    intercept: START_INTERCEPT,
    steps: 0,
    trail: [
      {
        slope: START_SLOPE,
        rmse: evaluateLine(LONDON_HOMES, START_SLOPE, START_INTERCEPT).rmse,
      },
    ],
  };
}

export function WatchItLearnLab() {
  const [sim, setSim] = useState<SimState>(() => createInitialSim());
  const [showSquares, setShowSquares] = useState(true);
  const [stepMode, setStepMode] = useState<StepMode>('balanced');
  const [isPlaying, setIsPlaying] = useState(false);

  const { slope, intercept, steps, trail } = sim;

  const clipId = useId();
  const stepModeRef = useRef(stepMode);
  stepModeRef.current = stepMode;

  const optimal = useMemo(() => fitOLS(LONDON_HOMES), []);
  const bowl = useMemo(() => buildSlopeBowl(LONDON_HOMES, S_MIN, S_MAX, 65), []);
  const metrics = useMemo(
    () => evaluateLine(LONDON_HOMES, slope, intercept),
    [slope, intercept],
  );

  const isSettled =
    Math.abs(slope - optimal.slope) < 0.03 && Math.abs(intercept - optimal.intercept) < 3;

  function stepFrom(prev: SimState, mode: StepMode): SimState {
    const next = gradientStepLine(
      LONDON_HOMES,
      prev.slope,
      prev.intercept,
      STEP_STRENGTH[mode],
    );
    const nextRmse = evaluateLine(LONDON_HOMES, next.slope, next.intercept).rmse;
    return {
      slope: next.slope,
      intercept: next.intercept,
      steps: prev.steps + 1,
      trail: [...prev.trail.slice(-16), { slope: next.slope, rmse: nextRmse }],
    };
  }

  function handleTakeOneStep() {
    setIsPlaying(false);
    setSim((prev) => {
      const settledNow =
        Math.abs(prev.slope - optimal.slope) < 0.03 &&
        Math.abs(prev.intercept - optimal.intercept) < 3;
      const base = settledNow ? createInitialSim() : prev;
      return stepFrom(base, stepModeRef.current);
    });
  }

  function handleTogglePlay() {
    if (isPlaying) {
      setIsPlaying(false);
      return;
    }
    // Automatically restart from the bad initial guess if already settled or at the auto-step cap.
    if (isSettled || steps >= MAX_AUTO_STEPS) {
      setSim(createInitialSim());
    }
    setIsPlaying(true);
  }

  function handleSelectStepMode(mode: StepMode) {
    // Always reset back to START_SLOPE / START_INTERCEPT so switching modes (especially
    // to "Too reckless!" after converging) shows the true learning trajectory from Step 0.
    const shouldAutoPlay = isPlaying || isSettled || mode === 'reckless';
    stepModeRef.current = mode;
    setStepMode(mode);
    setSim(createInitialSim());
    setIsPlaying(shouldAutoPlay);
  }

  // Smooth auto-learning loop with automatic stop on settling and reduced-motion respect.
  useEffect(() => {
    if (!isPlaying) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced && stepMode !== 'reckless') {
      setSim((prev) => ({
        slope: optimal.slope,
        intercept: optimal.intercept,
        steps: prev.steps + 12,
        trail: [...prev.trail, { slope: optimal.slope, rmse: optimal.rmse }],
      }));
      setIsPlaying(false);
      return;
    }

    const id = window.setInterval(() => {
      setSim((prev) => {
        const nextSim = stepFrom(prev, stepModeRef.current);
        const settled =
          Math.abs(nextSim.slope - optimal.slope) < 0.025 &&
          Math.abs(nextSim.intercept - optimal.intercept) < 2.5;
        if (settled || nextSim.steps >= MAX_AUTO_STEPS) {
          queueMicrotask(() => setIsPlaying(false));
        }
        return nextSim;
      });
    }, 240);

    return () => window.clearInterval(id);
  }, [isPlaying, optimal.intercept, optimal.rmse, optimal.slope, stepMode]);

  function resetToBadGuess() {
    setIsPlaying(false);
    setSim(createInitialSim());
  }

  const bowlPath = useMemo(
    () =>
      bowl
        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${rsx(pt.slope).toFixed(1)},${rsy(pt.rmse).toFixed(1)}`)
        .join(' '),
    [bowl],
  );

  // Direction arrow along the bowl showing which way lowers error
  const goRight = slope < optimal.slope - 0.08;
  const goLeft = slope > optimal.slope + 0.08;

  const statusText =
    stepMode === 'reckless' && steps > 0
      ? 'Too reckless! Because the step size (learning rate) is oversized, each update jumps right past the valley, bouncing back and forth instead of settling.'
      : stepMode === 'reckless'
        ? 'Reset to Step 0 in "Too reckless!" mode. Watch oversized steps jump right past the valley instead of settling.'
        : isSettled
          ? `Settled smoothly in ${steps} steps! The computer found the bottom of the Mistake Bowl at £${optimal.slope.toFixed(1)}k per extra m². Try "Too reckless!" next to compare.`
          : steps === 0 && stepMode === 'gentle'
            ? 'Reset to Step 0 in "Too cautious" mode. Click "Let It Learn" to watch tiny steps inch slowly down the Mistake Bowl.'
            : steps === 0
              ? 'Start from a terrible flat line. Click "Take 1 Step" or "Let It Learn" to watch the orange mistake squares shrink.'
              : `Step ${steps}: nudging the line downhill reduced typical miss to £${Math.round(metrics.rmse)}k.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Watch the Computer Learn
          </span>
        </div>

        {/* Visual mode pill: Error Lines vs Mistake Squares */}
        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setShowSquares(true)}
            aria-pressed={showSquares}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
              showSquares
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Mistake Squares
          </button>
          <button
            type="button"
            onClick={() => setShowSquares(false)}
            aria-pressed={!showSquares}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
              !showSquares
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Miss Lines Only
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {/* Two synced visuals: Homes + Squares (left 62%) | Mistake Bowl (right 38%) */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Left SVG */}
          <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] lg:col-span-7">
            <svg viewBox={`0 0 ${LVBW} ${LVBH}`} className="block h-auto w-full" role="img" aria-label="Home sizes and prices with current prediction line and squared error boxes">
              {[200, 350, 500, 650].map((t) => (
                <g key={t}>
                  <line x1={LPAD.left} y1={lsy(t)} x2={LVBW - LPAD.right} y2={lsy(t)} stroke="var(--color-border-subtle)" strokeWidth={1} />
                  <text x={LPAD.left - 8} y={lsy(t) + 4} textAnchor="end" fontSize={10} fill="var(--color-text-subtle)">£{t}k</text>
                </g>
              ))}
              {[40, 70, 100, 130].map((t) => (
                <text key={t} x={lsx(t)} y={LVBH - LPAD.bottom + 16} textAnchor="middle" fontSize={10} fill="var(--color-text-subtle)">{t} m²</text>
              ))}
              <text x={LPAD.left + LPW / 2} y={LVBH - 8} textAnchor="middle" fontSize={10.5} fontWeight={500} fill="var(--color-text-muted)">
                Home size (m²)
              </text>
              <text
                transform={`translate(15, ${LPAD.top + LPH / 2}) rotate(-90)`}
                textAnchor="middle"
                fontSize={10.5}
                fontWeight={500}
                fill="var(--color-text-muted)"
              >
                Sold price (£k)
              </text>

              <defs>
                <clipPath id={`learn-clip-${clipId}`}>
                  <rect x={LPAD.left} y={LPAD.top} width={LPW} height={LPH} />
                </clipPath>
              </defs>

              <g clipPath={`url(#learn-clip-${clipId})`}>
                {/* Squared mistake boxes or vertical error stems */}
                {LONDON_HOMES.map((home) => {
                  const px = lsx(home.sizeSqm);
                  const py = lsy(home.priceK);
                  const predY = lsy(predictPrice(slope, intercept, home.sizeSqm));
                  const sidePx = Math.abs(predY - py);
                  const topY = Math.min(py, predY);
                  const boxLeft = home.sizeSqm > 105 ? px - sidePx : px;

                  return (
                    <g key={`sq-${home.id}`}>
                      {showSquares && sidePx > 1.5 && (
                        <rect
                          x={boxLeft}
                          y={topY}
                          width={sidePx}
                          height={sidePx}
                          fill="var(--color-domain-5)"
                          fillOpacity={0.14}
                          stroke="var(--color-domain-5)"
                          strokeOpacity={0.55}
                          strokeWidth={1}
                        />
                      )}
                      <line
                        x1={px}
                        y1={py}
                        x2={px}
                        y2={predY}
                        stroke="var(--color-domain-5)"
                        strokeWidth={1.6}
                        strokeDasharray="3 2.5"
                      />
                    </g>
                  );
                })}

                {/* Current model line */}
                <line
                  x1={lsx(X_MIN)}
                  y1={lsy(predictPrice(slope, intercept, X_MIN))}
                  x2={lsx(X_MAX)}
                  y2={lsy(predictPrice(slope, intercept, X_MAX))}
                  stroke="var(--color-accent)"
                  strokeWidth={2.75}
                  strokeLinecap="round"
                />

                {/* Home points */}
                {LONDON_HOMES.map((home) => (
                  <circle
                    key={home.id}
                    cx={lsx(home.sizeSqm)}
                    cy={lsy(home.priceK)}
                    r={4.8}
                    fill="var(--color-text)"
                    stroke="var(--color-bg)"
                    strokeWidth={1.75}
                  />
                ))}
              </g>

              {/* Step badge inside top-left */}
              <g transform={`translate(${LPAD.left + 10}, ${LPAD.top + 6})`}>
                <rect width={158} height={24} rx={5} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth={1} />
                <text x={10} y={16} fontSize={10.5} fill="var(--color-text-muted)">
                  Step <tspan fontWeight={700} fill="var(--color-text)">{steps}</tspan> · Miss{' '}
                  <tspan fontWeight={700} fill="var(--color-domain-5)">£{Math.round(metrics.rmse)}k</tspan>
                </text>
              </g>
            </svg>
          </div>

          {/* Right SVG: Mistake Bowl */}
          <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] lg:col-span-5">
            <svg viewBox={`0 0 ${RVBW} ${RVBH}`} className="block h-auto w-full" role="img" aria-label="Bowl-shaped curve showing average mistake score versus line steepness">
              <text x={RPAD.left} y={18} fontSize={11} fontWeight={600} fill="var(--color-text)">
                The Mistake Bowl
              </text>

              {[0, 50, 100, 150].map((e) => (
                <g key={e}>
                  <line x1={RPAD.left} y1={rsy(e)} x2={RVBW - RPAD.right} y2={rsy(e)} stroke="var(--color-border-subtle)" strokeWidth={1} />
                  <text x={RPAD.left - 8} y={rsy(e) + 4} textAnchor="end" fontSize={9.5} fill="var(--color-text-subtle)">£{e}k</text>
                </g>
              ))}
              {[0, 2, 4, 6, 8].map((s) => (
                <text key={s} x={rsx(s)} y={RVBH - RPAD.bottom + 16} textAnchor="middle" fontSize={10} fill="var(--color-text-subtle)">{s}</text>
              ))}
              <text x={RPAD.left + RPW / 2} y={RVBH - 8} textAnchor="middle" fontSize={10.5} fontWeight={500} fill="var(--color-text-muted)">
                Line steepness (£k per m²)
              </text>
              <text
                transform={`translate(14, ${RPAD.top + RPH / 2}) rotate(-90)`}
                textAnchor="middle"
                fontSize={10.5}
                fontWeight={500}
                fill="var(--color-text-muted)"
              >
                Average Mistake Score
              </text>

              {/* Bowl curve */}
              <path d={bowlPath} fill="none" stroke="var(--color-text-muted)" strokeWidth={2.2} strokeLinecap="round" />

              {/* Sweet spot bottom marker */}
              <line
                x1={rsx(optimal.slope)}
                y1={RPAD.top + 10}
                x2={rsx(optimal.slope)}
                y2={RVBH - RPAD.bottom}
                stroke="var(--color-domain-4)"
                strokeDasharray="4 3"
                strokeWidth={1.25}
              />
              <circle cx={rsx(optimal.slope)} cy={rsy(optimal.rmse)} r={4.5} fill="var(--color-domain-4)" />
              <text x={rsx(optimal.slope)} y={rsy(optimal.rmse) + 18} textAnchor="middle" fontSize={9.5} fontWeight={600} fill="var(--color-domain-4)">
                Lowest mistake
              </text>

              {/* Descent / overshoot step trail */}
              {trail.length > 1 && (
                <>
                  <polyline
                    points={trail.map((pt) => `${rsx(pt.slope).toFixed(1)},${rsy(pt.rmse).toFixed(1)}`).join(' ')}
                    fill="none"
                    stroke={stepMode === 'reckless' ? 'var(--color-domain-6)' : 'var(--color-accent)'}
                    strokeWidth={1.75}
                    strokeDasharray="3 2.5"
                    opacity={0.75}
                  />
                  {trail.slice(0, -1).map((pt, idx) => (
                    <circle
                      key={idx}
                      cx={rsx(pt.slope)}
                      cy={rsy(pt.rmse)}
                      r={2.8}
                      fill={stepMode === 'reckless' ? 'var(--color-domain-6)' : 'var(--color-accent)'}
                      opacity={0.25 + (idx / trail.length) * 0.55}
                    />
                  ))}
                </>
              )}

              {/* Downhill nudge hint arrow */}
              {(goRight || goLeft) && (
                <line
                  x1={rsx(slope)}
                  y1={rsy(metrics.rmse)}
                  x2={rsx(slope) + (goRight ? 26 : -26)}
                  y2={rsy(metrics.rmse)}
                  stroke="var(--color-accent)"
                  strokeWidth={2.5}
                  strokeLinecap="round"
                />
              )}

              {/* Current dot on bowl */}
              <circle
                cx={rsx(slope)}
                cy={rsy(metrics.rmse)}
                r={7}
                fill={stepMode === 'reckless' && steps > 0 ? 'var(--color-domain-6)' : 'var(--color-accent)'}
                stroke="var(--color-bg)"
                strokeWidth={2.5}
              />
            </svg>
          </div>
        </div>

        {/* Action buttons & Step Size selector */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleTogglePlay}
              aria-pressed={isPlaying}
              className="min-h-[40px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {isPlaying ? 'Pause Learning ⏸' : isSettled ? 'Let It Learn Again ▶' : 'Let It Learn ▶'}
            </button>
            <button
              type="button"
              onClick={handleTakeOneStep}
              className="min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-4 py-2 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Take 1 Step
            </button>
            <button
              type="button"
              onClick={resetToBadGuess}
              className="min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-2 text-xs text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Reset
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-[var(--color-text-subtle)]">Step size:</span>
            <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5">
              {(
                [
                  ['gentle', 'Too cautious'],
                  ['balanced', 'Just right'],
                  ['reckless', 'Too reckless!'],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => handleSelectStepMode(mode)}
                  aria-pressed={stepMode === mode}
                  className={`min-h-[32px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    stepMode === mode
                      ? mode === 'reckless'
                        ? 'bg-[var(--color-domain-6)] text-white'
                        : 'bg-[var(--color-bg-elevated)] text-[var(--color-text)]'
                      : 'text-[var(--color-text-subtle)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5 text-xs text-[var(--color-text-muted)]"
        >
          {statusText}
        </div>
      </div>
    </div>
  );
}
