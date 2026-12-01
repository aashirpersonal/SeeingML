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
const H = 270;
const PAD = { top: 24, right: 24, bottom: 44, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_MIN = 6;
const X_MAX = 34;
const Y_MIN = 10;
const Y_MAX = 205;

export function CuresForOverfittingLab() {
  const [dataLevel, setDataLevel] = useState<'small' | 'medium' | 'large'>('small');
  const [lambdaIdx, setLambdaIdx] = useState(0); // maps to log-spaced ridge penalties
  const [degree, setDegree] = useState(9);

  const lamId = useId();
  const degId = useId();

  const LAMBDAS = [1e-7, 0.0005, 0.005, 0.03, 0.15, 0.6, 2.0, 6.0];
  const lambda = LAMBDAS[lambdaIdx];

  const trainData = useMemo(() => {
    if (dataLevel === 'small') return COFFEE_TRAIN_11;
    if (dataLevel === 'medium') return [...COFFEE_TRAIN_11, ...COFFEE_EXTRA_24.slice(0, 12)];
    return [...COFFEE_TRAIN_11, ...COFFEE_EXTRA_24];
  }, [dataLevel]);

  const baselineOverfit = useMemo(() => fitPolyRidge(COFFEE_TRAIN_11, 9, 1e-7, COFFEE_TEST_11), []);
  const fit = useMemo(
    () => fitPolyRidge(trainData, degree, lambda, COFFEE_TEST_11),
    [trainData, degree, lambda],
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

  const improvement = baselineOverfit.testRmse - fit.testRmse;

  const reaction =
    dataLevel === 'small' && lambdaIdx === 0 && degree === 9
      ? `Starting state: wildly overfit Degree-9 curve on 11 days. Unseen Test Error is ${fit.testRmse.toFixed(1)} cups and weight size is ${Math.round(fit.weightNorm)}. Try ANY of the three cures below!`
      : fit.testRmse <= 9.5
        ? `Cured! Unseen Test Error dropped from ${baselineOverfit.testRmse.toFixed(1)} down to ${fit.testRmse.toFixed(1)} cups (a ${Math.round((improvement / baselineOverfit.testRmse) * 100)}% reduction) and weight size calmed down to ${Math.round(fit.weightNorm)}.`
        : `Getting calmer! Unseen Test Error is now ${fit.testRmse.toFixed(1)} cups (down from ${baselineOverfit.testRmse.toFixed(1)}). Try nudging the Ridge penalty or adding more days to smooth out the remaining wiggles.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Three Real Cures for an Overfit Model
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            setDataLevel('small');
            setLambdaIdx(0);
            setDegree(9);
          }}
          className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
        >
          Reset to Wild Overfit
        </button>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Overfit degree-9 curve responding to more training data, Ridge regularization, or simpler degree"
        >
          <defs>
            <clipPath id="ovf-cure-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[40, 80, 120, 160, 200].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}
          {[8, 14, 20, 26, 32].map((t) => (
            <text key={t} x={sx(t)} y={H - 20} textAnchor="middle" fontSize="10.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {t}°C
            </text>
          ))}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Outside Temperature (°C) · Training Size: {trainData.length} Days
          </text>

          <g clipPath="url(#ovf-cure-clip)">
            <path d={truthPath} fill="none" stroke="#4aaa80" strokeWidth="2" strokeDasharray="5 4" opacity={0.7} />
            <path
              d={curvePath}
              fill="none"
              stroke={fit.testRmse <= 10 ? '#4aaa80' : '#c45c5c'}
              strokeWidth="3"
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
              fill="#4aaa80"
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
          ))}
        </svg>
      </div>

      {/* Metrics Strip */}
      <div className="grid grid-cols-3 gap-2.5 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 pt-4">
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Train Error
          </p>
          <p className="mt-0.5 font-mono text-base font-bold text-[var(--color-text)]">
            {fit.trainRmse.toFixed(1)} cups
          </p>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Unseen Test Error
          </p>
          <p
            className={`mt-0.5 font-mono text-base font-bold ${
              fit.testRmse <= 10 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-domain-6)]'
            }`}
          >
            {fit.testRmse.toFixed(1)} cups
          </p>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Weight Magnitude
          </p>
          <p className="mt-0.5 font-mono text-base font-bold text-[#d4904a]">
            {Math.round(fit.weightNorm).toLocaleString()}
          </p>
        </div>
      </div>

      {/* Three Cure Controls */}
      <div className="space-y-4 bg-[var(--color-bg)] px-5 pb-4 pt-4">
        {/* Cure 1: More Data */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-medium text-[var(--color-text)]">
            Cure 1: Collect More Training Days
          </span>
          <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-xs">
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

        {/* Cure 2 & Cure 3 sliders */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={lamId} className="font-medium text-[var(--color-text)]">
                Cure 2: Ridge Regularization Penalty (λ)
              </label>
              <span className="font-mono text-[#d4904a]">
                {lambdaIdx === 0 ? '0 (Off)' : lambda.toString()}
              </span>
            </div>
            <input
              id={lamId}
              type="range"
              min={0}
              max={LAMBDAS.length - 1}
              step={1}
              value={lambdaIdx}
              onChange={(e) => setLambdaIdx(Number(e.target.value))}
              className="w-full accent-[#d4904a]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={degId} className="font-medium text-[var(--color-text)]">
                Cure 3: Simplify Model Degree
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">Degree {degree}</span>
            </div>
            <input
              id={degId}
              type="range"
              min={2}
              max={9}
              step={1}
              value={degree}
              onChange={(e) => setDegree(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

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
