import { useEffect, useId, useMemo, useState } from 'react';
import {
  CARD_TX_1D,
  computeLogLoss1D,
  fitLogistic1D,
  predictSigmoid1D,
  singleLogLoss,
  stepLogistic1D,
} from '@lib/utils/logisticRegression';

const INITIAL_STEEPNESS = 0.3;
const INITIAL_MIDPOINT = 600;

export function LogLossExplorerLab() {
  const [actualY, setActualY] = useState<0 | 1>(1);
  const [predProb, setPredProb] = useState(0.85);
  const probId = useId();

  // Interactive learning stepper on the 14 bank transactions
  const optimal = useMemo(() => fitLogistic1D(CARD_TX_1D), []);
  const initialLoss = useMemo(
    () => computeLogLoss1D(CARD_TX_1D, INITIAL_STEEPNESS, INITIAL_MIDPOINT),
    [],
  );
  const [fitState, setFitState] = useState({
    steepness: INITIAL_STEEPNESS,
    midpoint: INITIAL_MIDPOINT,
    steps: 0,
  });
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
      setFitState({ steepness: INITIAL_STEEPNESS, midpoint: INITIAL_MIDPOINT, steps: 0 });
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
  const LW = 340;
  const LH = 215;
  const LP = { top: 18, right: 16, bottom: 38, left: 54 };
  const LPW = LW - LP.left - LP.right;
  const LPH = LH - LP.top - LP.bottom;
  const MAX_LOSS = 4.2;

  const lsx = (p: number) => Number((LP.left + p * LPW).toFixed(1));
  const lsy = (v: number) =>
    Number((LP.top + (1 - Math.min(MAX_LOSS, v) / MAX_LOSS) * LPH).toFixed(1));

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
  const RW = 340;
  const RH = 215;
  const RP = { top: 18, right: 16, bottom: 38, left: 56 };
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
  const confidentRight =
    (actualY === 1 && predProb >= 0.85) || (actualY === 0 && predProb <= 0.15);

  const leftReaction = confidentWrong
    ? `Log loss is ${currentLogLoss.toFixed(2)} and squared error is ${currentMse.toFixed(2)}. Both score the same mistaken prediction. Only log loss can grow without bound as the probability of the true outcome approaches zero.`
    : confidentRight
      ? `Confident and right! Predicted ${Math.round(predProb * 100)}% fraud when the transaction was ${actualY === 1 ? 'Fraud' : 'Safe'}, so Log-Loss stays tiny (${currentLogLoss.toFixed(2)}). Drag the slider toward ${actualY === 1 ? '5%' : '95%'} to feel the sharp penalty spike.`
      : `Predicted ${Math.round(predProb * 100)}% fraud when the transaction was actually ${actualY === 1 ? 'Fraud' : 'Safe'}. Log-Loss penalty: ${currentLogLoss.toFixed(2)} (Squared Error: ${currentMse.toFixed(2)}).`;

  const lossDropPct =
    initialLoss > 0
      ? Math.max(0, Math.round(((initialLoss - curLoss) / initialLoss) * 100))
      : 0;

  const rightReaction =
    fitState.steps === 0
      ? `Starting from a poor flat guess (average Log-Loss ${initialLoss.toFixed(2)}). Click "Take 1 Step" or "Let It Learn" to watch Log-Loss pull the S-curve into place.`
      : playing
        ? `Learning in progress (step ${fitState.steps})... Average Log-Loss has dropped from ${initialLoss.toFixed(2)} down to ${curLoss.toFixed(2)} (${lossDropPct}% lower) as the curve shifts toward the real boundary.`
        : settled
          ? `Settled cleanly in ${fitState.steps} steps! Average Log-Loss dropped by ${lossDropPct}% (from ${initialLoss.toFixed(2)} down to ${curLoss.toFixed(2)}), locking the S-curve neatly between Safe and Fraud spending.`
          : `Step ${fitState.steps}: average Log-Loss fell from ${initialLoss.toFixed(2)} to ${curLoss.toFixed(2)} (${lossDropPct}% lower). Keep stepping or press "Let It Learn" to finish sliding down the loss bowl.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Log-Loss Penalty &amp; Watching It Learn
          </span>
        </div>
        <span className="text-[11px] text-[var(--color-text-subtle)]">
          Left: inspect 1 mistake | Right: watch all 14 sales train
        </span>
      </div>

      {/* Dual panels */}
      <div className="grid grid-cols-1 gap-4 p-4 md:grid-cols-2">
        {/* Left: Log-Loss vs MSE */}
        <div className="flex flex-col rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold text-[var(--color-text)]">
              1. Penalty for One Prediction
            </span>
            <span className="font-mono font-semibold text-[var(--color-domain-5)]">
              Log-Loss: {currentLogLoss.toFixed(2)}
            </span>
          </div>

          {/* Toggle moved cleanly INSIDE the left card */}
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
            <div
              className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-[11px]"
              role="group"
              aria-label="Actual transaction outcome for penalty curve"
            >
              <button
                type="button"
                aria-pressed={actualY === 1}
                onClick={() => setActualY(1)}
                className={`inline-flex min-h-[28px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  actualY === 1
                    ? 'bg-[var(--color-domain-6)] text-white'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Actual: Fraud (1)
              </button>
              <button
                type="button"
                aria-pressed={actualY === 0}
                onClick={() => setActualY(0)}
                className={`inline-flex min-h-[28px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  actualY === 0
                    ? 'border border-[var(--color-domain-4)] bg-[var(--color-tip-subtle)] text-[var(--color-text)]'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                <span
                  className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]"
                  aria-hidden="true"
                />
                Actual: Safe (0)
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-[10px]">
              <span className="inline-flex items-center gap-1 font-semibold text-[var(--color-domain-5)]">
                <span
                  className="inline-block h-0.5 w-3.5 bg-[var(--color-domain-5)]"
                  aria-hidden="true"
                />
                Log-Loss
              </span>
              <span className="inline-flex items-center gap-1 text-[var(--color-text-subtle)]">
                <span
                  className="inline-block h-0.5 w-3.5 border-t-2 border-dashed border-[var(--color-text-subtle)]"
                  aria-hidden="true"
                />
                Squared Error
              </span>
            </div>
          </div>

          <svg
            viewBox={`0 0 ${LW} ${LH}`}
            className="mt-1.5 h-auto w-full select-none"
            aria-label="Log-loss curve compared with squared error"
          >
            {/* Left Y-axis title */}
            <text
              x={13}
              y={LP.top + LPH / 2}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-muted)"
              transform={`rotate(-90, 13, ${LP.top + LPH / 2})`}
            >
              Penalty Score
            </text>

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
            <path d={logLossCurve} fill="none" stroke="var(--color-domain-5)" strokeWidth="2.8" />

            {/* Current dots */}
            <circle cx={lsx(predProb)} cy={lsy(currentMse)} r={4.5} fill="var(--color-text-subtle)" />
            <circle
              cx={lsx(predProb)}
              cy={lsy(currentLogLoss)}
              r={6}
              fill="var(--color-domain-5)"
              stroke="var(--color-bg)"
              strokeWidth="2"
            />
          </svg>

          <div className="mt-2">
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={probId} className="font-medium text-[var(--color-text)]">
                Model predicts fraud chance:
              </label>
              <span className="font-mono font-semibold text-[var(--color-accent-text)]">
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
              className="w-full cursor-pointer accent-[var(--color-domain-5)]"
            />
          </div>

          <div
            role="status"
            aria-live="polite"
            className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-[11px] leading-relaxed text-[var(--color-text-muted)]"
          >
            {leftReaction}
          </div>
        </div>

        {/* Right: Watch S-Curve Learn via Log-Loss */}
        <div className="flex flex-col rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold text-[var(--color-text)]">
              2. Shrinking Log-Loss on All 14 Sales
            </span>
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              Step {fitState.steps} | Loss {curLoss.toFixed(2)}
            </span>
          </div>

          <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[10px] text-[var(--color-text-subtle)]">
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1">
                <span
                  className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]"
                  aria-hidden="true"
                />
                Safe (0)
              </span>
              <span className="inline-flex items-center gap-1">
                <span
                  className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]"
                  aria-hidden="true"
                />
                Fraud (1)
              </span>
            </div>
            <span>Goal: lowest average Log-Loss</span>
          </div>

          <svg
            viewBox={`0 0 ${RW} ${RH}`}
            className="mt-1.5 h-auto w-full select-none"
            aria-label="Live gradient descent training of a 1D logistic regression curve"
          >
            {/* Right Y-axis title */}
            <text
              x={13}
              y={RP.top + RPH / 2}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-muted)"
              transform={`rotate(-90, 13, ${RP.top + RPH / 2})`}
            >
              Fraud Chance
            </text>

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
                fill={pt.fraud === 1 ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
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
                setFitState({ steepness: INITIAL_STEEPNESS, midpoint: INITIAL_MIDPOINT, steps: 0 });
              }}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] px-3 py-1.5 text-xs text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
            >
              Reset
            </button>
          </div>

          <div
            role="status"
            aria-live="polite"
            className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3 py-2 text-[11px] leading-relaxed text-[var(--color-text-muted)]"
          >
            {rightReaction}
          </div>
        </div>
      </div>
    </div>
  );
}
