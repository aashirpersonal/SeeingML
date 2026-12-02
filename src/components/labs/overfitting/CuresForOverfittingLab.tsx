import { useId, useMemo, useState } from 'react';
import {
  COFFEE_EXTRA_24,
  COFFEE_TEST_11,
  COFFEE_TRAIN_11,
  fitPolyRidge,
  predictPoly,
  trueCoffeeDemand,
} from '@lib/utils/overfitting';

const W = 680;
const H = 274;
const PAD = { top: 20, right: 24, bottom: 44, left: 62 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_MIN = 6;
const X_MAX = 34;
const Y_MIN = 10;
const Y_MAX = 205;

const PENALTY_STEPS = [
  { id: 'off', label: 'Off', value: 1e-7, hint: '0' },
  { id: 'tiny', label: 'Tiny', value: 0.001, hint: '0.001' },
  { id: 'mild', label: 'Mild', value: 0.08, hint: '0.08' },
  { id: 'strong', label: 'Strong', value: 4.0, hint: '4.0' },
] as const;

const DEGREE_SHORT_LABELS: Record<number, string> = {
  2: 'Degree 2 (Gentle Curve)',
  3: 'Degree 3 (Smooth Curve)',
  4: 'Degree 4 (Extra Bends)',
  5: 'Degree 5 (Wiggly)',
  6: 'Degree 6 (Wiggly)',
  7: 'Degree 7 (Very Wiggly)',
  8: 'Degree 8 (Rollercoaster)',
  9: 'Degree 9 (Rollercoaster)',
};

export function CuresForOverfittingLab() {
  const [dataLevel, setDataLevel] = useState<'small' | 'medium' | 'large'>('small');
  const [penaltyIdx, setPenaltyIdx] = useState(0);
  const [degree, setDegree] = useState(9);

  const degId = useId();
  const clipId = useId();

  const penaltyStep = PENALTY_STEPS[penaltyIdx];

  const trainData = useMemo(() => {
    if (dataLevel === 'small') return COFFEE_TRAIN_11;
    // Sample every second extra day so 23 days span the full temperature range evenly
    if (dataLevel === 'medium') {
      return [...COFFEE_TRAIN_11, ...COFFEE_EXTRA_24.filter((_, i) => i % 2 === 0)];
    }
    return [...COFFEE_TRAIN_11, ...COFFEE_EXTRA_24];
  }, [dataLevel]);

  const baselineOverfit = useMemo(() => fitPolyRidge(COFFEE_TRAIN_11, 9, 1e-7, COFFEE_TEST_11), []);
  const fit = useMemo(
    () => fitPolyRidge(trainData, degree, penaltyStep.value, COFFEE_TEST_11),
    [trainData, degree, penaltyStep.value],
  );

  const sx = (t: number) => PAD.left + ((t - X_MIN) / (X_MAX - X_MIN)) * PW;
  const sy = (c: number) => PAD.top + ((Y_MAX - c) / (Y_MAX - Y_MIN)) * PH;

  const curvePath = useMemo(() => {
    const cmds: string[] = [];
    for (let i = 0; i <= 95; i++) {
      const t = X_MIN + (i / 95) * (X_MAX - X_MIN);
      const y = Math.max(Y_MIN - 35, Math.min(Y_MAX + 35, predictPoly(fit.weights, t)));
      cmds.push(`${i === 0 ? 'M' : 'L'} ${sx(t).toFixed(1)},${sy(y).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, [fit.weights]);

  const truthPath = useMemo(() => {
    const cmds: string[] = [];
    for (let i = 0; i <= 70; i++) {
      const t = X_MIN + (i / 70) * (X_MAX - X_MIN);
      cmds.push(`${i === 0 ? 'M' : 'L'} ${sx(t).toFixed(1)},${sy(trueCoffeeDemand(t)).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, []);

  const isCured = fit.testRmse <= 10;
  const isOverRegularized = penaltyStep.id === 'strong' && fit.testRmse > 10;
  // Distinct warm amber for cured fit vs dashed green True Curve so both lines stay unmistakably separate
  const fittedStroke = isCured ? 'var(--color-domain-5)' : 'var(--color-domain-6)';
  const improvement = baselineOverfit.testRmse - fit.testRmse;
  const improvementPct = Math.round((improvement / baselineOverfit.testRmse) * 100);

  const reaction = (() => {
    if (dataLevel === 'small' && penaltyIdx === 0 && degree === 9) {
      return `Starting state: wildly overfit Degree-9 rollercoaster on 11 days. Unseen Test Error is ${fit.testRmse.toFixed(1)} cups and Weight Magnitude is ${Math.round(fit.weightNorm).toLocaleString()}. Try any of the three cures below to calm it down!`;
    }
    if (isOverRegularized) {
      return `Too much penalty! Setting the weight-shrinking penalty to Strong squashed weights all the way down to ${Math.round(fit.weightNorm).toLocaleString()}, flattening the curve so hard it started underfitting (Unseen Test Error bounced up to ${fit.testRmse.toFixed(1)} cups). Dial back to Mild for the sweet spot.`;
    }
    if (fit.testRmse <= 9.5) {
      return `Cured! Unseen Test Error dropped from ${baselineOverfit.testRmse.toFixed(1)} down to ${fit.testRmse.toFixed(1)} cups (a ${improvementPct}% drop), and Weight Magnitude calmed down from ${Math.round(baselineOverfit.weightNorm).toLocaleString()} to ${Math.round(fit.weightNorm).toLocaleString()}. Notice how closely the solid amber Fitted Curve now hugs the dashed green True Curve.`;
    }
    return `Getting calmer! Unseen Test Error fell from ${baselineOverfit.testRmse.toFixed(1)} down to ${fit.testRmse.toFixed(1)} cups, and Weight Magnitude shrank to ${Math.round(fit.weightNorm).toLocaleString()}. Try stepping up to 35 days, turning the penalty to Tiny or Mild, or lowering the model degree to smooth out the remaining wiggles.`;
  })();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Three Real Cures for an Overfit Model
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            setDataLevel('small');
            setPenaltyIdx(0);
            setDegree(9);
          }}
          className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
        >
          Reset to Wild Overfit
        </button>
      </div>

      {/* Crisp Chart Legend */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-[11px] text-[var(--color-text-muted)]">
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-1 w-4 rounded-full"
            style={{ backgroundColor: fittedStroke }}
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">Fitted Curve</strong>{' '}
          {isCured ? '(calm amber)' : '(wild red)'}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">True Curve</strong> (dashed green)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]"
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">Training dots</strong> (
          {trainData.length} days)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">Unseen Test dots</strong> (11
          days)
        </span>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Overfit degree-9 curve responding to more training data, Ridge regularization, or simpler degree"
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[40, 80, 120, 160, 200].map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke="var(--color-border-subtle)"
              />
              <text
                x={PAD.left - 8}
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

          {/* Y-axis label */}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Iced Coffees Sold (cups)
          </text>

          {[8, 14, 20, 26, 32].map((t) => (
            <text
              key={t}
              x={sx(t)}
              y={H - 20}
              textAnchor="middle"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
              fill="var(--color-text-subtle)"
            >
              {t}°C
            </text>
          ))}
          <text
            x={PAD.left + PW / 2}
            y={H - 4}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            Outside Temperature (°C) · Training Size: {trainData.length} Days
          </text>

          <g clipPath={`url(#${clipId})`}>
            <path
              d={truthPath}
              fill="none"
              stroke="var(--color-domain-4)"
              strokeWidth="2.2"
              strokeDasharray="6 4"
              opacity={0.85}
            />
            <path
              d={curvePath}
              fill="none"
              stroke={fittedStroke}
              strokeWidth="3.2"
              strokeLinecap="round"
            />
          </g>

          {trainData.map((p, idx) => (
            <circle
              key={`tr-${idx}`}
              cx={sx(p.tempC)}
              cy={sy(p.cups)}
              r={4.2}
              fill="var(--color-accent)"
              opacity={idx < 11 ? 0.95 : 0.65}
              stroke="var(--color-bg)"
              strokeWidth="1.4"
            />
          ))}

          {COFFEE_TEST_11.map((p, idx) => (
            <circle
              key={`te-${idx}`}
              cx={sx(p.tempC)}
              cy={sy(p.cups)}
              r={4.2}
              fill="var(--color-domain-4)"
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
          ))}
        </svg>
      </div>

      {/* Metrics Strip */}
      <div className="grid grid-cols-1 gap-2.5 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 pt-4 sm:grid-cols-3">
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Train Error
          </div>
          <div className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">
            {fit.trainRmse.toFixed(1)} cups
          </div>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Unseen Test Error
          </div>
          <div
            className="mt-0.5 font-mono text-base font-bold"
            style={{
              color: isCured ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
            }}
          >
            {fit.testRmse.toFixed(1)} cups
          </div>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Weight Magnitude
          </div>
          <div className="mt-0.5 font-mono text-base font-bold text-[var(--color-domain-5)]">
            {Math.round(fit.weightNorm).toLocaleString()}
          </div>
        </div>
      </div>

      {/* Three Cure Controls */}
      <div className="space-y-4 bg-[var(--color-bg)] px-5 pb-4 pt-3">
        {/* Friendly 1-line reset/hint note */}
        <div className="text-[11px] text-[var(--color-text-subtle)]">
          Tip: Test one cure at a time, then click &ldquo;Reset to Wild Overfit&rdquo; above to
          compare all three from the same broken curve.
        </div>

        {/* Cure 1: More Data */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-medium text-[var(--color-text)]">
            Cure 1: Collect More Training Days
          </span>
          <div
            className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-xs"
            role="group"
            aria-label="Choose training dataset size"
          >
            {[
              { id: 'small' as const, label: '11 days (Scarce)' },
              { id: 'medium' as const, label: '23 days (2x)' },
              { id: 'large' as const, label: '35 days (3x)' },
            ].map((opt) => (
              <button
                key={opt.id}
                type="button"
                aria-pressed={dataLevel === opt.id}
                onClick={() => setDataLevel(opt.id)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                  dataLevel === opt.id
                    ? 'bg-[var(--color-accent)] text-white'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Cure 2 (Stepped Friendly Penalty) & Cure 3 (Model Degree) */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-1.5 flex items-center justify-between gap-2 text-xs">
              <span className="font-medium text-[var(--color-text)]">
                Cure 2: Weight-Shrinking Penalty (Ridge L2)
              </span>
              <span className="font-mono font-semibold text-[var(--color-domain-5)]">
                {penaltyStep.label}
              </span>
            </div>
            <div
              className="grid grid-cols-4 gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5"
              role="group"
              aria-label="Choose weight-shrinking Ridge L2 penalty strength"
            >
              {PENALTY_STEPS.map((step, idx) => (
                <button
                  key={step.id}
                  type="button"
                  aria-pressed={penaltyIdx === idx}
                  onClick={() => setPenaltyIdx(idx)}
                  className={`flex min-h-[40px] cursor-pointer flex-col items-center justify-center rounded-[var(--radius-sm)] px-1.5 py-1 transition-colors ${
                    penaltyIdx === idx
                      ? 'bg-[var(--color-accent)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  <span className="text-xs font-semibold leading-tight">{step.label}</span>
                  <span
                    className={`font-mono text-[10px] leading-tight ${
                      penaltyIdx === idx ? 'text-white/80' : 'text-[var(--color-text-subtle)]'
                    }`}
                  >
                    {step.hint}
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col justify-center">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1 text-xs">
              <label htmlFor={degId} className="font-medium text-[var(--color-text)]">
                Cure 3: Simplify Curve Bends
              </label>
              <span className="font-mono font-semibold text-[var(--color-accent-text)]">
                {DEGREE_SHORT_LABELS[degree]}
              </span>
            </div>
            <input
              id={degId}
              type="range"
              min={2}
              max={9}
              step={1}
              value={degree}
              onChange={(e) => setDegree(Number(e.target.value))}
              className="w-full cursor-pointer accent-[var(--color-accent)]"
            />
            <div className="mt-1 flex justify-between text-[10px] text-[var(--color-text-subtle)]">
              <span>Simpler (Deg 2)</span>
              <span>Wilder (Deg 9)</span>
            </div>
          </div>
        </div>

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
