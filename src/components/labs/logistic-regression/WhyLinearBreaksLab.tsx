import { useMemo, useState } from 'react';
import {
  CARD_TX_1D,
  EXTREME_FRAUD_WIRE,
  fitLinear1D,
  fitLogistic1D,
  predictSigmoid1D,
  type CardTx1D,
} from '@lib/utils/logisticRegression';

const W = 680;
const H = 310;
const PAD = { top: 44, right: 28, bottom: 48, left: 66 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function WhyLinearBreaksLab() {
  const [modelType, setModelType] = useState<'linear' | 'logistic'>('linear');
  const [includeExtreme, setIncludeExtreme] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const points: readonly CardTx1D[] = useMemo(
    () => (includeExtreme ? [...CARD_TX_1D, EXTREME_FRAUD_WIRE] : CARD_TX_1D),
    [includeExtreme],
  );

  const xMax = includeExtreme ? 2400 : 950;
  const yMin = -0.35;
  const yMax = 1.35;

  const sx = (amt: number) => Number((PAD.left + (amt / xMax) * PW).toFixed(1));
  const sy = (prob: number) => Number((PAD.top + ((yMax - prob) / (yMax - yMin)) * PH).toFixed(1));

  const linearFit = useMemo(() => fitLinear1D(points), [points]);
  const logisticFit = useMemo(() => fitLogistic1D(points), [points]);

  // Build curve path
  const curvePath = useMemo(() => {
    const steps = 90;
    const cmds: string[] = [];
    for (let i = 0; i <= steps; i++) {
      const amt = (i / steps) * xMax;
      const val =
        modelType === 'linear'
          ? linearFit.intercept + linearFit.slope * amt
          : predictSigmoid1D(amt, logisticFit.steepness, logisticFit.midpoint);
      const clampedY = Math.max(yMin - 0.1, Math.min(yMax + 0.1, val));
      cmds.push(`${i === 0 ? 'M' : 'L'} ${sx(amt).toFixed(1)},${sy(clampedY).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, [modelType, linearFit, logisticFit, xMax]);

  // Metrics & impossible probability count
  const stats = useMemo(() => {
    let impossible = 0;
    let caughtFrauds = 0;
    let totalFrauds = 0;
    let falseAlarms = 0;
    for (const pt of points) {
      const pred =
        modelType === 'linear'
          ? linearFit.intercept + linearFit.slope * pt.amount
          : predictSigmoid1D(pt.amount, logisticFit.steepness, logisticFit.midpoint);
      if (pred < 0 || pred > 1) impossible++;
      const flagged = pred >= 0.5;
      if (pt.fraud === 1) {
        totalFrauds++;
        if (flagged) caughtFrauds++;
      } else if (flagged) {
        falseAlarms++;
      }
    }
    const checkAmt = 380;
    const pred380 =
      modelType === 'linear'
        ? linearFit.intercept + linearFit.slope * checkAmt
        : predictSigmoid1D(checkAmt, logisticFit.steepness, logisticFit.midpoint);
    const pred18 =
      modelType === 'linear'
        ? linearFit.intercept + linearFit.slope * 18
        : predictSigmoid1D(18, logisticFit.steepness, logisticFit.midpoint);
    return { impossible, caughtFrauds, totalFrauds, falseAlarms, pred380, pred18 };
  }, [points, modelType, linearFit, logisticFit]);

  const activePoint = selectedId ? points.find((p) => p.id === selectedId) ?? null : null;
  const activePred = activePoint
    ? modelType === 'linear'
      ? linearFit.intercept + linearFit.slope * activePoint.amount
      : predictSigmoid1D(activePoint.amount, logisticFit.steepness, logisticFit.midpoint)
    : null;

  const xTicks = includeExtreme ? [0, 400, 800, 1200, 1600, 2000, 2400] : [0, 200, 400, 600, 800];

  const reaction =
    modelType === 'linear'
      ? includeExtreme
        ? `Disaster! One huge £2,200 fraud flattened the straight line so hard that a real £380 fraud only gets ${Math.round(stats.pred380 * 100)}% risk and slips right past the 50% alarm (only ${stats.caughtFrauds}/${stats.totalFrauds} caught).`
        : `Look at the shaded red danger bands: linear regression predicts ${Math.round(stats.pred18 * 100)}% fraud chance on an £18 coffee (impossible!) and shoots past 100% on larger purchases.`
      : includeExtreme
        ? `Rock solid! Because the S-curve already levels off at 100% for large frauds, adding the £2,200 luxury wire barely moves it at all. Zero impossible outputs and ${stats.caughtFrauds} of ${stats.totalFrauds} frauds caught!`
        : `Clean probabilities from 0% to 100%! The S-curve hugs 0% for everyday spending, rises smoothly through the grey zone around £300, and levels off near 100% for risky amounts.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Why a Straight Line Breaks on Yes/No
          </span>
        </div>

        {/* Toggle Linear vs Logistic */}
        <div
          className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose prediction curve type"
        >
          <button
            type="button"
            aria-pressed={modelType === 'linear'}
            onClick={() => setModelType('linear')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              modelType === 'linear'
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Straight Line (Linear)
          </button>
          <button
            type="button"
            aria-pressed={modelType === 'logistic'}
            onClick={() => setModelType('logistic')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              modelType === 'logistic'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            S-Curve (Logistic)
          </button>
        </div>
      </div>

      {/* SVG Plot */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Bank card transactions comparing straight-line linear regression against an S-shaped logistic curve"
        >
          <defs>
            <clipPath id="lr-break-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {/* Impossible probability zones (> 100% and < 0%) */}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={PW}
            height={Number((sy(1) - PAD.top).toFixed(1))}
            fill="#c45c5c"
            fillOpacity={modelType === 'linear' ? 0.12 : 0.04}
          />
          <rect
            x={PAD.left}
            y={sy(0)}
            width={PW}
            height={Number((PAD.top + PH - sy(0)).toFixed(1))}
            fill="#c45c5c"
            fillOpacity={modelType === 'linear' ? 0.12 : 0.04}
          />

          <text
            x={PAD.left + PW - 6}
            y={PAD.top + 14}
            textAnchor="end"
            fontSize="10"
            fontWeight="600"
            fill="#c45c5c"
            opacity={modelType === 'linear' ? 0.95 : 0.45}
          >
            Impossible (&gt; 100% probability)
          </text>
          <text
            x={PAD.left + PW - 6}
            y={PAD.top + PH - 8}
            textAnchor="end"
            fontSize="10"
            fontWeight="600"
            fill="#c45c5c"
            opacity={modelType === 'linear' ? 0.95 : 0.45}
          >
            Impossible (&lt; 0% probability)
          </text>

          {/* Horizontal reference lines: 0%, 50%, 100% */}
          {[0, 0.5, 1].map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke={v === 0.5 ? 'var(--color-accent)' : 'var(--color-border)'}
                strokeDasharray={v === 0.5 ? '5 4' : undefined}
                strokeWidth={v === 0.5 ? 1.25 : 1}
                opacity={v === 0.5 ? 0.65 : 0.85}
              />
              <text
                x={PAD.left - 10}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill={v === 0.5 ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}
              >
                {v === 1 ? '100% Fraud' : v === 0 ? '0% Safe' : '50% Cut'}
              </text>
            </g>
          ))}

          {/* X grid & ticks */}
          {xTicks.map((t) => (
            <g key={t}>
              <line
                x1={sx(t)}
                x2={sx(t)}
                y1={PAD.top}
                y2={PAD.top + PH}
                stroke="var(--color-border-subtle)"
                strokeWidth="1"
              />
              <text
                x={sx(t)}
                y={H - 22}
                textAnchor="middle"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                £{t}
              </text>
            </g>
          ))}

          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="11"
            fill="var(--color-text-muted)"
          >
            Card Transaction Amount (£)
          </text>

          {/* Prediction curve */}
          <g clipPath="url(#lr-break-clip)">
            <path
              d={curvePath}
              fill="none"
              stroke={modelType === 'linear' ? '#c45c5c' : 'var(--color-accent)'}
              strokeWidth="3"
              strokeLinecap="round"
            />
          </g>

          {/* Data points */}
          {points.map((pt) => {
            const cx = sx(pt.amount);
            const cy = sy(pt.fraud);
            const isSelected = pt.id === selectedId;
            const isExtreme = pt.id === EXTREME_FRAUD_WIRE.id;
            const color = pt.fraud === 1 ? '#c45c5c' : '#4aaa80';
            return (
              <g
                key={pt.id}
                onMouseEnter={() => setSelectedId(pt.id)}
                onMouseLeave={() => setSelectedId((cur) => (cur === pt.id ? null : cur))}
                onClick={() => setSelectedId((cur) => (cur === pt.id ? null : pt.id))}
                className="cursor-pointer"
              >
                <circle cx={cx} cy={cy} r={14} fill="transparent" />
                {isExtreme && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={11}
                    fill="none"
                    stroke="#d4904a"
                    strokeWidth="2"
                    strokeDasharray="3 2"
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={isSelected ? 7.5 : 5.5}
                  fill={color}
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
              </g>
            );
          })}

          {/* Inspect badge */}
          {activePoint && activePred !== null && (
            <g>
              <rect
                x={PAD.left + 8}
                y={PAD.top + 6}
                width={315}
                height={34}
                rx={7}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-border)"
              />
              <text
                x={PAD.left + 18}
                y={PAD.top + 27}
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--color-text)"
              >
                {activePoint.label} · Model: {Math.round(activePred * 100)}%
              </text>
            </g>
          )}
        </svg>
      </div>

      {/* Controls & Metrics */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            aria-pressed={includeExtreme}
            onClick={() => setIncludeExtreme((v) => !v)}
            className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-2 text-xs font-semibold transition-colors ${
              includeExtreme
                ? 'border-[#d4904a] bg-[#d4904a]/15 text-[var(--color-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
            }`}
          >
            {includeExtreme
              ? 'Remove £2,200 Luxury Wire Fraud'
              : '+ Add £2,200 Luxury Wire Fraud'}
          </button>

          <div className="flex flex-wrap items-center gap-4 font-mono text-xs">
            <span className="text-[var(--color-text-muted)]">
              Impossible outputs:{' '}
              <strong className={stats.impossible > 0 ? 'text-[var(--color-domain-6)]' : 'text-[var(--color-domain-4)]'}>
                {stats.impossible}
              </strong>
            </span>
            <span className="text-[var(--color-text-muted)]">
              Frauds caught:{' '}
              <strong className="text-[var(--color-text)]">
                {stats.caughtFrauds}/{stats.totalFrauds}
              </strong>
            </span>
          </div>
        </div>

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </p>
      </div>
    </div>
  );
}
