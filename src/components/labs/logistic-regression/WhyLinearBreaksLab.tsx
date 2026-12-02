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
const H = 316;
const PAD = { top: 44, right: 28, bottom: 48, left: 78 };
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

  const predict = (amt: number) =>
    modelType === 'linear'
      ? linearFit.intercept + linearFit.slope * amt
      : predictSigmoid1D(amt, logisticFit.steepness, logisticFit.midpoint);

  // Amount (£) where the active curve crosses the 50% alarm cutoff
  const cutoffAmount = useMemo(() => {
    if (modelType === 'logistic') return logisticFit.midpoint;
    if (Math.abs(linearFit.slope) < 1e-6) return 350;
    return (0.5 - linearFit.intercept) / linearFit.slope;
  }, [modelType, linearFit, logisticFit]);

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
    const pred380 =
      modelType === 'linear'
        ? linearFit.intercept + linearFit.slope * 380
        : predictSigmoid1D(380, logisticFit.steepness, logisticFit.midpoint);
    const pred18 =
      modelType === 'linear'
        ? linearFit.intercept + linearFit.slope * 18
        : predictSigmoid1D(18, logisticFit.steepness, logisticFit.midpoint);
    const pred850 =
      modelType === 'linear'
        ? linearFit.intercept + linearFit.slope * 850
        : predictSigmoid1D(850, logisticFit.steepness, logisticFit.midpoint);
    return { impossible, caughtFrauds, totalFrauds, falseAlarms, pred380, pred18, pred850 };
  }, [points, modelType, linearFit, logisticFit]);

  const activePoint = selectedId ? points.find((p) => p.id === selectedId) ?? null : null;
  const activePred = activePoint ? predict(activePoint.amount) : null;
  const badgeText =
    activePoint && activePred !== null
      ? `${activePoint.label} | Model: ${Math.round(activePred * 100)}%`
      : '';
  const badgeWidth = Math.min(PW - 16, Math.max(250, Math.round(badgeText.length * 6.7 + 22)));

  const xTicks = includeExtreme ? [0, 400, 800, 1200, 1600, 2000, 2400] : [0, 200, 400, 600, 800];
  const clampedCutoffX = Math.max(0, Math.min(xMax, cutoffAmount));

  const reaction =
    modelType === 'linear'
      ? includeExtreme
        ? `Disaster! One huge £2,200 fraud flattened the straight line so hard that its 50% alarm cutoff slid to £${Math.round(cutoffAmount)}. A real £380 fraud only gets ${Math.round(stats.pred380 * 100)}% risk and slips right past the alarm (only ${stats.caughtFrauds} of ${stats.totalFrauds} frauds caught). Now switch to S-Curve (Logistic) to see the fix.`
        : `Look at the shaded red danger bands: linear regression predicts ${Math.round(stats.pred18 * 100)}% fraud chance on an £18 coffee and ${Math.round(stats.pred850 * 100)}% on an £850 purchase (both impossible!). Next, click "+ Add £2,200 Luxury Wire Fraud" to see what one extreme fraud does to the line.`
      : includeExtreme
        ? `Rock solid! Because the S-curve levels off smoothly at 100% for large frauds, adding the £2,200 luxury wire barely moves its 50% cutoff (around £${Math.round(cutoffAmount)}). Zero impossible outputs and ${stats.caughtFrauds} of ${stats.totalFrauds} frauds caught!`
        : `Clean probabilities from 0% to 100%! The S-curve hugs 0% for everyday spending, rises smoothly through the gray zone around £${Math.round(cutoffAmount)}, and levels off near 100% for risky amounts. Try adding the £2,200 fraud to stress-test it.`;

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
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose prediction curve type"
        >
          <button
            type="button"
            aria-pressed={modelType === 'linear'}
            onClick={() => setModelType('linear')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              modelType === 'linear'
                ? 'bg-[var(--color-domain-6)] text-white'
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

      {/* Legend strip */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2 text-[11px] text-[var(--color-text-muted)]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]"
              aria-hidden="true"
            />
            Safe (0)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-6)]"
              aria-hidden="true"
            />
            Fraud (1)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-3 w-3 rounded-full border-2 border-[var(--color-domain-5)]"
              aria-hidden="true"
            />
            Mistake at 50% cut
          </span>
        </div>
        <span className="text-[var(--color-text-subtle)]">
          Hover or click any dot to inspect its score
        </span>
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
            fill="var(--color-domain-6)"
            fillOpacity={modelType === 'linear' ? 0.13 : 0.04}
          />
          <rect
            x={PAD.left}
            y={sy(0)}
            width={PW}
            height={Number((PAD.top + PH - sy(0)).toFixed(1))}
            fill="var(--color-domain-6)"
            fillOpacity={modelType === 'linear' ? 0.13 : 0.04}
          />

          <text
            x={PAD.left + PW - 6}
            y={PAD.top + 14}
            textAnchor="end"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-domain-6)"
            opacity={modelType === 'linear' ? 0.95 : 0.45}
          >
            Impossible (&gt; 100% chance)
          </text>
          <text
            x={PAD.left + PW - 6}
            y={PAD.top + PH - 8}
            textAnchor="end"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-domain-6)"
            opacity={modelType === 'linear' ? 0.95 : 0.45}
          >
            Impossible (&lt; 0% chance)
          </text>

          {/* Y-axis title */}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fill="var(--color-text-muted)"
            transform={`rotate(-90, 16, ${PAD.top + PH / 2})`}
          >
            Predicted Score / Risk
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
                opacity={v === 0.5 ? 0.7 : 0.85}
              />
              <text
                x={PAD.left - 10}
                y={sy(v) + 4}
                textAnchor="end"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill={v === 0.5 ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}
              >
                {Math.round(v * 100)}%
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

          {/* Vertical marker showing where the 50% alarm cutoff lands */}
          <line
            x1={sx(clampedCutoffX)}
            x2={sx(clampedCutoffX)}
            y1={sy(0.5)}
            y2={sy(0)}
            stroke="var(--color-accent)"
            strokeDasharray="3 3"
            strokeWidth="1.5"
            opacity="0.75"
          />
          <text
            x={Math.min(PAD.left + PW - 44, Math.max(PAD.left + 44, sx(clampedCutoffX)))}
            y={sy(0.5) - 7}
            textAnchor="middle"
            fontSize="10"
            fontFamily="var(--font-mono)"
            fontWeight="600"
            fill="var(--color-accent-text)"
          >
            50% cut: £{Math.round(cutoffAmount)}
          </text>

          {/* Prediction curve */}
          <g clipPath="url(#lr-break-clip)">
            <path
              d={curvePath}
              fill="none"
              stroke={modelType === 'linear' ? 'var(--color-domain-6)' : 'var(--color-accent)'}
              strokeWidth="3"
              strokeLinecap="round"
            />
          </g>

          {/* Data points */}
          {points.map((pt) => {
            const cx = sx(pt.amount);
            const cy = sy(pt.fraud);
            const pred = predict(pt.amount);
            const wrong = (pred >= 0.5 ? 1 : 0) !== pt.fraud;
            const isSelected = pt.id === selectedId;
            const isExtreme = pt.id === EXTREME_FRAUD_WIRE.id;
            const color = pt.fraud === 1 ? 'var(--color-domain-6)' : 'var(--color-domain-4)';
            return (
              <g
                key={pt.id}
                role="button"
                tabIndex={0}
                aria-label={`${pt.label}. Predicted ${Math.round(pred * 100)}% fraud risk.`}
                onMouseEnter={() => setSelectedId(pt.id)}
                onMouseLeave={() => setSelectedId((cur) => (cur === pt.id ? null : cur))}
                onFocus={() => setSelectedId(pt.id)}
                onBlur={() => setSelectedId((cur) => (cur === pt.id ? null : cur))}
                onClick={() => setSelectedId((cur) => (cur === pt.id ? null : pt.id))}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelectedId((cur) => (cur === pt.id ? null : pt.id));
                  }
                }}
                className="cursor-pointer outline-none"
              >
                <circle cx={cx} cy={cy} r={14} fill="transparent" />
                {wrong && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={10}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2"
                  />
                )}
                {isExtreme && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={12}
                    fill="none"
                    stroke="var(--color-domain-5)"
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
                width={badgeWidth}
                height={32}
                rx={7}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-border)"
              />
              <text
                x={PAD.left + 18}
                y={PAD.top + 26}
                fontSize="11"
                fontFamily="var(--font-mono)"
                fill="var(--color-text)"
              >
                {badgeText}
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
                ? 'border-[var(--color-domain-5)] bg-[var(--color-warning-subtle)] text-[var(--color-text)]'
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
              <strong
                className={
                  stats.impossible > 0
                    ? 'text-[var(--color-domain-6)]'
                    : 'text-[var(--color-domain-4)]'
                }
              >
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

        <div
          role="status"
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
