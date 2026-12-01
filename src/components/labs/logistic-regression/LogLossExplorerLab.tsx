import { useEffect, useId, useMemo, useState } from 'react';
import {
  CARD_TX_1D,
  computeLogLoss1D,
  fitLogistic1D,
  predictSigmoid1D,
  singleLogLoss,
  stepLogistic1D,
} from '@lib/utils/logisticRegression';

export function LogLossExplorerLab() {
  const [actualY, setActualY] = useState<0 | 1>(1);
  const [predProb, setPredProb] = useState(0.85);
  const probId = useId();

  // Interactive learning stepper on the 1D bank transactions
  const optimal = useMemo(() => fitLogistic1D(CARD_TX_1D), []);
  const [fitState, setFitState] = useState({ steepness: 0.3, midpoint: 600, steps: 0 });
  const [playing, setPlaying] = useState(false);

  const curLoss = useMemo(
    () => computeLogLoss1D(CARD_TX_1D, fitState.steepness, fitState.midpoint),
    [fitState.steepness, fitState.midpoint],
  );
  const settled = curLoss <= optimal.logLoss + 0.015 || fitState.steps >= 45;

  function takeOneStep() {
    setFitState((prev) => {
      const next = stepLogistic1D(CARD_TX_1D, prev.steepness, prev.midpoint, 0.5);
      return { steepness: next.steepness, midpoint: next.midpoint, steps: prev.steps + 1 };
    });
  }

  function handlePlayToggle() {
    if (playing) {
      setPlaying(false);
      return;
    }
    const reduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setFitState({ steepness: optimal.steepness, midpoint: optimal.midpoint, steps: 25 });
      return;
    }
    if (settled) {
      setFitState({ steepness: 0.3, midpoint: 600, steps: 0 });
    }
    setPlaying(true);
  }

  useEffect(() => {
    if (!playing) return;
    if (settled) {
      setPlaying(false);
      return;
    }
    const id = window.setTimeout(() => {
      takeOneStep();
    }, 110);
    return () => window.clearTimeout(id);
  }, [playing, settled, fitState]);

  // Left chart: Log-Loss vs Squared Error curve (p from 0.02 to 0.98)
  const LW = 330;
  const LH = 215;
  const LP = { top: 20, right: 18, bottom: 38, left: 42 };
  const LPW = LW - LP.left - LP.right;
  const LPH = LH - LP.top - LP.bottom;
  const MAX_LOSS = 4.2;

  const lsx = (p: number) => Number((LP.left + p * LPW).toFixed(1));
  const lsy = (v: number) => Number((LP.top + (1 - Math.min(MAX_LOSS, v) / MAX_LOSS) * LPH).toFixed(1));

  const logLossCurve = useMemo(() => {
    const cmds: string[] = [];
    for (let i = 1; i <= 97; i++) {
      const p = i / 98;
      const loss = singleLogLoss(p, actualY);
      if (loss > MAX_LOSS + 0.3) continue;
      cmds.push(`${cmds.length === 0 ? 'M' : 'L'} ${lsx(p).toFixed(1)},${lsy(loss).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, [actualY]);

  const mseCurve = useMemo(() => {
    const cmds: string[] = [];
    for (let i = 0; i <= 50; i++) {
      const p = i / 50;
      const loss = (actualY - p) ** 2;
      cmds.push(`${i === 0 ? 'M' : 'L'} ${lsx(p).toFixed(1)},${lsy(loss).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, [actualY]);

  const currentLogLoss = singleLogLoss(predProb, actualY);
  const currentMse = (actualY - predProb) ** 2;

  // Right chart: Live S-curve training
  const RW = 330;
  const RH = 215;
  const RP = { top: 20, right: 16, bottom: 38, left: 38 };
  const RPW = RW - RP.left - RP.right;
  const RPH = RH - RP.top - RP.bottom;
  const rsx = (amt: number) => Number((RP.left + (amt / 920) * RPW).toFixed(1));
  const rsy = (p: number) => Number((RP.top + (1 - p) * RPH).toFixed(1));

  const trainCurve = useMemo(() => {
    const cmds: string[] = [];
    for (let i = 0; i <= 60; i++) {
      const amt = (i / 60) * 920;
      const p = predictSigmoid1D(amt, fitState.steepness, fitState.midpoint);
      cmds.push(`${i === 0 ? 'M' : 'L'} ${rsx(amt).toFixed(1)},${rsy(p).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, [fitState.steepness, fitState.midpoint]);

  const confidentWrong =
    (actualY === 1 && predProb <= 0.15) || (actualY === 0 && predProb >= 0.85);

  const reaction = confidentWrong
    ? `Ouch! Being this confident and dead wrong spikes Log-Loss to ${currentLogLoss.toFixed(2)}, while Squared Error barely budges (${currentMse.toFixed(2)}). That sharp penalty forces the model to stay honest about uncertainty.`
    : `Predicted ${Math.round(predProb * 100)}% fraud when the transaction was actually ${actualY === 1 ? 'Fraud' : 'Safe'}. Log-Loss penalty: ${currentLogLoss.toFixed(2)} (Squared Error: ${currentMse.toFixed(2)}).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Log-Loss Penalty &amp; Watching It Learn
          </span>
        </div>

        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Actual transaction outcome"
        >
          <button
            type="button"
            aria-pressed={actualY === 1}
            onClick={() => setActualY(1)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              actualY === 1
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Actual: Fraud (1)
          </button>
          <button
            type="button"
            aria-pressed={actualY === 0}
            onClick={() => setActualY(0)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              actualY === 0
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Actual: Safe (0)
          </button>
        </div>
      </div>

      {/* Dual panels */}
      <div className="grid grid-cols-1 gap-4 p-4 md:grid-cols-2">
        {/* Left: Log-Loss vs MSE */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="mb-1 flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--color-text)]">
              Penalty for One Prediction
            </span>
            <span className="font-mono text-[#d4904a]">Log-Loss: {currentLogLoss.toFixed(2)}</span>
          </div>
          <svg
            viewBox={`0 0 ${LW} ${LH}`}
            className="h-auto w-full select-none"
            aria-label="Log-loss curve compared with squared error"
          >
            {[0, 1, 2, 3, 4].map((v) => (
              <g key={v}>
                <line
                  x1={LP.left}
                  x2={LP.left + LPW}
                  y1={lsy(v)}
                  y2={lsy(v)}
                  stroke="var(--color-border-subtle)"
                />
                <text
                  x={LP.left - 8}
                  y={lsy(v) + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {v}
                </text>
              </g>
            ))}

            {[0, 0.5, 1].map((p) => (
              <text
                key={p}
                x={lsx(p)}
                y={LH - 20}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {Math.round(p * 100)}%
              </text>
            ))}
            <text
              x={LP.left + LPW / 2}
              y={LH - 4}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-muted)"
            >
              Model&apos;s Predicted Fraud Chance
            </text>

            {/* MSE line (flat/tiny) */}
            <path
              d={mseCurve}
              fill="none"
              stroke="var(--color-text-subtle)"
              strokeDasharray="4 4"
              strokeWidth="2"
            />
            {/* Log-loss curve */}
            <path d={logLossCurve} fill="none" stroke="#d4904a" strokeWidth="2.8" />

            {/* Current dots */}
            <circle cx={lsx(predProb)} cy={lsy(currentMse)} r={4.5} fill="var(--color-text-subtle)" />
            <circle
              cx={lsx(predProb)}
              cy={lsy(currentLogLoss)}
              r={6}
              fill="#d4904a"
              stroke="var(--color-bg)"
              strokeWidth="2"
            />

            {/* Legend */}
            <text x={LP.left + LPW - 4} y={LP.top + 12} textAnchor="end" fontSize="10" fill="#d4904a" fontWeight="600">
              Solid: Log-Loss
            </text>
            <text x={LP.left + LPW - 4} y={LP.top + 26} textAnchor="end" fontSize="10" fill="var(--color-text-subtle)">
              Dashed: Squared Error
            </text>
          </svg>

          <div className="mt-2">
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={probId} className="font-medium text-[var(--color-text)]">
                Model predicts fraud probability:
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">
                {Math.round(predProb * 100)}%
              </span>
            </div>
            <input
              id={probId}
              type="range"
              min={2}
              max={98}
              step={1}
              value={Math.round(predProb * 100)}
              onChange={(e) => setPredProb(Number(e.target.value) / 100)}
              className="w-full accent-[#d4904a]"
            />
          </div>
        </div>

        {/* Right: Watch S-Curve Learn via Log-Loss */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3">
          <div className="mb-1 flex items-center justify-between text-[11px]">
            <span className="font-semibold text-[var(--color-text)]">
              Shrinking Log-Loss on All 14 Sales
            </span>
            <span className="font-mono text-[var(--color-accent-text)]">
              Step {fitState.steps} · Loss {curLoss.toFixed(2)}
            </span>
          </div>
          <svg
            viewBox={`0 0 ${RW} ${RH}`}
            className="h-auto w-full select-none"
            aria-label="Live gradient descent training of a 1D logistic regression curve"
          >
            {[0, 0.5, 1].map((v) => (
              <g key={v}>
                <line
                  x1={RP.left}
                  x2={RP.left + RPW}
                  y1={rsy(v)}
                  y2={rsy(v)}
                  stroke="var(--color-border-subtle)"
                  strokeDasharray={v === 0.5 ? '4 4' : undefined}
                />
                <text
                  x={RP.left - 6}
                  y={rsy(v) + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {Math.round(v * 100)}%
                </text>
              </g>
            ))}
            {[0, 300, 600, 900].map((t) => (
              <text
                key={t}
                x={rsx(t)}
                y={RH - 20}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                £{t}
              </text>
            ))}
            <text
              x={RP.left + RPW / 2}
              y={RH - 4}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-muted)"
            >
              Transaction Amount (£)
            </text>

            <path d={trainCurve} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" />

            {CARD_TX_1D.map((pt) => (
              <circle
                key={pt.id}
                cx={rsx(pt.amount)}
                cy={rsy(pt.fraud)}
                r={4}
                fill={pt.fraud === 1 ? '#c45c5c' : '#4aaa80'}
                stroke="var(--color-bg)"
                strokeWidth="1.5"
              />
            ))}
          </svg>

          <div className="mt-2 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={takeOneStep}
              disabled={settled}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1.5 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:opacity-45"
            >
              Take 1 Step
            </button>
            <button
              type="button"
              onClick={handlePlayToggle}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] bg-[var(--color-accent)] px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[var(--color-accent-hover)]"
            >
              {playing ? 'Pause' : settled ? 'Replay Learning' : 'Let It Learn'}
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setFitState({ steepness: 0.3, midpoint: 600, steps: 0 });
              }}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
            >
              Reset
            </button>
          </div>
        </div>
      </div>

      {/* Live reaction */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
