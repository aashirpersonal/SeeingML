import { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import {
  CARD_TX_1D,
  evaluateConfusion1D,
  fitLogistic1D,
  predictSigmoid1D,
} from '@lib/utils/logisticRegression';

const H = 304;
const PAD = { top: 34, right: 14, bottom: 46, left: 60 };
const PH = H - PAD.top - PAD.bottom;

const X_MIN = 0;
const X_MAX = 920;

function describeSteepness(k: number): string {
  if (k < 0.7) return 'Gentle slope';
  if (k < 1.3) return 'Smooth S-curve';
  if (k < 2.2) return 'Steep S-curve';
  return 'Sharp cliff';
}

export function SigmoidThresholdLab() {
  const optimal = useMemo(() => fitLogistic1D(CARD_TX_1D), []);
  const snappedSteepness = Math.round(optimal.steepness * 10) / 10;
  const snappedMidpoint = Math.round(optimal.midpoint / 10) * 10;

  const [steepness, setSteepness] = useState(snappedSteepness);
  const [midpoint, setMidpoint] = useState(snappedMidpoint);
  const [threshold, setThreshold] = useState(0.5);
  const [draggingThreshold, setDraggingThreshold] = useState(false);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const steepId = useId();
  const midId = useId();
  const threshId = useId();
  const clipId = useId();

  // Match the viewBox to the available width so tick labels keep the same size on phones.
  const [chartWidth, setChartWidth] = useState(460);
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry.contentRect.width > 0) setChartWidth(entry.contentRect.width);
    });
    observer.observe(svg);
    return () => observer.disconnect();
  }, []);

  const PW = Math.max(1, chartWidth - PAD.left - PAD.right);
  const sx = useCallback(
    (amt: number) => Number((PAD.left + ((amt - X_MIN) / (X_MAX - X_MIN)) * PW).toFixed(1)),
    [PW],
  );
  const sy = (p: number) => Number((PAD.top + (1 - p) * PH).toFixed(1));

  // Amount (£) at which curve hits current threshold
  const decisionAmount = useMemo(() => {
    const logit = Math.log(threshold / (1 - threshold));
    return midpoint + (logit / Math.max(0.15, steepness)) * 100;
  }, [steepness, midpoint, threshold]);

  const curvePath = useMemo(() => {
    const steps = 90;
    const cmds: string[] = [];
    for (let i = 0; i <= steps; i++) {
      const amt = X_MIN + (i / steps) * (X_MAX - X_MIN);
      const p = predictSigmoid1D(amt, steepness, midpoint);
      cmds.push(`${i === 0 ? 'M' : 'L'} ${sx(amt).toFixed(1)},${sy(p).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, [steepness, midpoint, sx]);

  const counts = useMemo(
    () => evaluateConfusion1D(CARD_TX_1D, steepness, midpoint, threshold),
    [steepness, midpoint, threshold],
  );

  function updateThresholdFromPointer(clientY: number) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const svgY = ((clientY - rect.top) / rect.height) * H;
    const p = 1 - (svgY - PAD.top) / PH;
    const clamped = Math.max(0.1, Math.min(0.9, p));
    setThreshold(Math.round(clamped * 20) / 20);
  }

  function snapToBest() {
    setSteepness(snappedSteepness);
    setMidpoint(snappedMidpoint);
    setThreshold(0.5);
  }

  const cutClamped = Math.max(X_MIN, Math.min(X_MAX, decisionAmount));
  const threshPct = Math.round(threshold * 100);
  const steepLabel = describeSteepness(steepness);
  const amountLabel = decisionAmount <= 0 ? 'all amounts' : `≈ £${Math.round(decisionAmount)}`;
  const pointRadius = Math.min(5.5, (12 * PW) / X_MAX);
  const safeWidth = sx(cutClamped) - PAD.left;
  const alertWidth = PW - safeWidth;
  // Keep the alarm handle clear of the intersection with the curve.
  const gripWidth = PW < 240 ? 78 : 108;
  const gripX = safeWidth > alertWidth ? PAD.left + 4 : PAD.left + PW - gripWidth - 4;

  const alertRule =
    decisionAmount <= X_MIN
      ? 'alerts on every amount shown'
      : decisionAmount > X_MAX
        ? 'triggers no alerts in the range shown'
        : `triggers alerts from about £${Math.round(decisionAmount)}`;
  const misses = `${counts.fn} missed fraud${counts.fn === 1 ? '' : 's'} (false negative${counts.fn === 1 ? '' : 's'})`;
  const alarms = `${counts.fp} false alarm${counts.fp === 1 ? '' : 's'} (false positive${counts.fp === 1 ? '' : 's'})`;
  const reaction =
    counts.fn + counts.fp === 0
      ? 'The bank catches every fraud with zero false alarms. There are no amber rings.'
      : counts.fp === 0
        ? `There are no false alarms, but the rings show ${misses}. ${threshold > 0.1 ? 'Try lowering the amber bar.' : 'The cutoff is at its minimum.'}`
        : counts.fn === 0
          ? `The bank catches every fraud. The amber rings show ${alarms}.`
          : `The bank catches ${counts.tp} frauds. The rings show ${misses} and ${alarms}.`;

  return (
    <div className="@container my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-3 py-2 @lg:px-4">
        <div className="flex items-center gap-2.5 text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
          <span
            className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          Interactive Lab 2: Decision Threshold vs. Learned S-Curve
        </div>
        <button
          type="button"
          onClick={snapToBest}
          className="min-h-11 w-20 shrink-0 cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] @lg:min-h-8 @lg:w-auto @lg:px-3"
        >
          Reset to Best Fit
        </button>
      </div>
      <div className="grid @2xl:grid-cols-[minmax(0,1fr)_20.5rem]">
        <div className="flex min-w-0 flex-col justify-between">
          <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1 px-2 pt-3 text-xs text-[var(--color-text-muted)]">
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
              Amber ring = mistake
            </span>
          </div>

          {/* SVG */}
          <div className="px-2 py-1">
            <svg
              ref={svgRef}
              viewBox={`0 0 ${chartWidth} ${H}`}
              className="block w-full select-none"
              height={H}
              aria-label="Interactive sigmoid curve with draggable probability threshold"
              onPointerMove={(e) => {
                if (draggingThreshold) updateThresholdFromPointer(e.clientY);
              }}
              onPointerUp={() => setDraggingThreshold(false)}
              onPointerCancel={() => setDraggingThreshold(false)}
              onPointerLeave={() => setDraggingThreshold(false)}
            >
              <defs>
                <clipPath id={clipId}>
                  <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
                </clipPath>
              </defs>

              {/* Left safe zone / Right alert zone shaded softly */}
              <rect
                x={PAD.left}
                y={PAD.top}
                width={safeWidth}
                height={PH}
                fill="var(--color-domain-4)"
                fillOpacity={0.08}
              />
              <rect
                x={sx(cutClamped)}
                y={PAD.top}
                width={Math.max(0, alertWidth)}
                height={PH}
                fill="var(--color-domain-6)"
                fillOpacity={0.09}
              />

              {/* Zone labels */}
              {safeWidth > 56 && (
                <text
                  x={PAD.left}
                  y={PAD.top - 16}
                  fontSize="11"
                  fontWeight="600"
                  fill="var(--color-domain-4)"
                >
                  {safeWidth > 104 ? 'APPROVE AS SAFE' : 'APPROVE'}
                </text>
              )}
              {alertWidth > 44 && (
                <text
                  x={PAD.left + PW}
                  y={PAD.top - 16}
                  textAnchor="end"
                  fontSize="11"
                  fontWeight="600"
                  fill="var(--color-domain-6)"
                >
                  {alertWidth > 114 ? 'SEND FRAUD ALERT' : 'ALERT'}
                </text>
              )}

              {/* Y-axis title */}
              <text
                x={16}
                y={PAD.top + PH / 2}
                textAnchor="middle"
                fontSize="12"
                fill="var(--color-text-muted)"
                transform={`rotate(-90, 16, ${PAD.top + PH / 2})`}
              >
                Predicted Fraud Chance
              </text>

              {/* Y axis grid */}
              {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                <g key={v}>
                  <line
                    x1={PAD.left}
                    x2={PAD.left + PW}
                    y1={sy(v)}
                    y2={sy(v)}
                    stroke="var(--color-border-subtle)"
                    strokeWidth="1"
                  />
                  <text
                    x={PAD.left - 10}
                    y={sy(v) + 4}
                    textAnchor="end"
                    fontSize="12"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-subtle)"
                  >
                    {Math.round(v * 100)}%
                  </text>
                </g>
              ))}

              {/* X axis ticks */}
              {[0, 200, 400, 600, 800].map((t) => (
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
                    fontSize="12"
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
                fontSize="12"
                fill="var(--color-text-muted)"
              >
                Card Transaction Amount (£)
              </text>

              {/* A cutoff outside the plotted amounts has no visible intersection. */}
              {cutClamped === decisionAmount && (
                <line
                  x1={sx(cutClamped)}
                  x2={sx(cutClamped)}
                  y1={sy(threshold)}
                  y2={PAD.top + PH}
                  stroke="var(--color-domain-5)"
                  strokeDasharray="4 4"
                  strokeWidth="1.5"
                />
              )}

              {/* Sigmoid curve */}
              <g clipPath={`url(#${clipId})`}>
                <path
                  d={curvePath}
                  fill="none"
                  stroke="var(--color-accent)"
                  strokeWidth="3"
                  strokeLinecap="round"
                />
              </g>

              {/* Limit touch handling to the bar’s hit targets so the rest of the chart scrolls. */}
              <g
                onPointerDown={(e) => {
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDraggingThreshold(true);
                }}
                className="cursor-ns-resize [&>*]:touch-none"
              >
                <line
                  x1={PAD.left}
                  x2={PAD.left + PW}
                  y1={sy(threshold)}
                  y2={sy(threshold)}
                  stroke="transparent"
                  strokeWidth="32"
                />
                <line
                  x1={PAD.left}
                  x2={PAD.left + PW}
                  y1={sy(threshold)}
                  y2={sy(threshold)}
                  stroke="var(--color-domain-5)"
                  strokeWidth="2"
                  strokeDasharray="6 4"
                />
                {/* Drag grip */}
                <rect
                  x={gripX}
                  y={sy(threshold) - 13}
                  width={gripWidth}
                  height={26}
                  rx={13}
                  fill="var(--color-warning-subtle)"
                  stroke="var(--color-domain-5)"
                  strokeWidth="1.75"
                />
                <text
                  x={gripX + gripWidth / 2}
                  y={sy(threshold) + 4}
                  textAnchor="middle"
                  fontSize="12"
                  fontWeight="700"
                  fill="var(--color-text)"
                >
                  ↕ {gripWidth < 100 ? 'Alarm' : 'Alarm at'} {threshPct}%
                </text>
              </g>

              {/* Transaction points with wrong-prediction halos */}
              {CARD_TX_1D.map((pt) => {
                const p = predictSigmoid1D(pt.amount, steepness, midpoint);
                const flagged = p >= threshold ? 1 : 0;
                const wrong = flagged !== pt.fraud;
                const cx = sx(pt.amount);
                const cy = sy(pt.fraud);
                return (
                  <g key={pt.id}>
                    {wrong && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={pointRadius + 3.5}
                        fill="none"
                        stroke="var(--color-domain-5)"
                        strokeWidth="2"
                      />
                    )}
                    <circle
                      cx={cx}
                      cy={cy}
                      r={pointRadius}
                      fill={pt.fraud === 1 ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                      stroke="var(--color-bg)"
                      strokeWidth={pointRadius < 4 ? 1 : 2}
                    />
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="pb-2 text-center text-xs text-[var(--color-text-muted)]">
            Drag the amber alarm bar up or down.
          </div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1 border-t border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text-muted)] @lg:px-4">
            {[
              ['Frauds caught', counts.tp, 'text-[var(--color-domain-4)]'],
              ['Missed frauds (FN)', counts.fn, 'text-[var(--color-domain-6)]'],
              ['Safe approved', counts.tn, 'text-[var(--color-text)]'],
              ['False alarms (FP)', counts.fp, 'text-[var(--color-domain-5)]'],
            ].map(([label, count, color]) => (
              <div key={label} className="flex items-center justify-between gap-1">
                {label}
                <span className={`font-mono text-base font-bold ${color}`}>{count}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="flex flex-col border-t border-[var(--color-border)] bg-[var(--color-bg)] text-[13px] leading-snug @2xl:border-l @2xl:border-t-0">
          <div className="flex grow flex-col justify-center gap-2 border-b border-[var(--color-border)] bg-[var(--color-warning-subtle)]/50 px-3 py-3 @lg:px-4">
            <div>
              <div className="font-semibold text-[var(--color-domain-5)]">
                1. The bank’s decision threshold
              </div>
              <div className="mt-1 leading-snug text-[var(--color-text-muted)]">
                The bank balances missed frauds against false alarms. Changing the cutoff leaves the
                curve fixed.
              </div>
            </div>
            <div>
              <div className="flex flex-wrap items-center justify-between gap-x-2">
                <label htmlFor={threshId} className="font-medium text-[var(--color-text)]">
                  Send an alert at
                </label>
                <span className="font-mono font-semibold text-[var(--color-domain-5)]">
                  {threshPct}% ({amountLabel})
                </span>
              </div>
              <input
                id={threshId}
                type="range"
                min={10}
                max={90}
                step={5}
                value={threshPct}
                aria-valuetext={`${threshPct}% (${amountLabel})`}
                onChange={(e) => setThreshold(Number(e.target.value) / 100)}
                className="block h-11 w-full cursor-pointer accent-[var(--color-domain-5)] @2xl:h-7"
              />
            </div>
            <div
              className="grid grid-cols-3 items-stretch gap-1.5"
              role="group"
              aria-label="Quick threshold presets"
            >
              {[
                { label: 'Cautious 25%', val: 0.25 },
                { label: 'Balanced 50%', val: 0.5 },
                { label: 'Strict 75%', val: 0.75 },
              ].map((preset) => (
                <button
                  key={preset.val}
                  type="button"
                  aria-pressed={threshold === preset.val}
                  onClick={() => setThreshold(preset.val)}
                  className={`min-h-11 cursor-pointer rounded-[var(--radius-sm)] border px-1 py-1 text-xs font-medium transition-colors @2xl:min-h-9 ${
                    threshold === preset.val
                      ? 'border-[var(--color-domain-5)] bg-[var(--color-bg-elevated)] text-[var(--color-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>
          <div className="flex grow flex-col justify-center gap-2 px-3 py-3 @lg:px-4">
            <div>
              <div className="font-semibold text-[var(--color-accent-text)]">
                2. The model’s learned S-curve
              </div>
              <div className="mt-1 leading-snug text-[var(--color-text-muted)]">
                The model learns the midpoint and steepness from data. Change either to see how
                predicted probabilities move.
              </div>
            </div>
            <div>
              <div className="flex flex-wrap items-center justify-between gap-x-2">
                <label htmlFor={midId} className="font-medium text-[var(--color-text)]">
                  50% Tipping Point
                </label>
                <span className="font-mono text-[var(--color-accent-text)]">£{midpoint}</span>
              </div>
              <input
                id={midId}
                type="range"
                min={100}
                max={650}
                step={10}
                value={midpoint}
                aria-valuetext={`£${midpoint}`}
                onChange={(e) => setMidpoint(Number(e.target.value))}
                className="block h-11 w-full cursor-pointer accent-[var(--color-accent)] @2xl:h-7"
              />
              <div className="flex justify-between text-xs text-[var(--color-text-subtle)]">
                <span>Lower spend (£100)</span>
                <span>Higher spend (£650)</span>
              </div>
            </div>

            <div>
              <div className="flex flex-wrap items-center justify-between gap-x-2">
                <label htmlFor={steepId} className="font-medium text-[var(--color-text)]">
                  Curve Steepness
                </label>
                <span className="font-medium text-[var(--color-accent-text)]">{steepLabel}</span>
              </div>
              <input
                id={steepId}
                type="range"
                min={3}
                max={35}
                step={1}
                value={Math.round(steepness * 10)}
                aria-valuetext={`${steepness}, ${steepLabel}`}
                onChange={(e) => setSteepness(Number(e.target.value) / 10)}
                className="block h-11 w-full cursor-pointer accent-[var(--color-accent)] @2xl:h-7"
              />
              <div className="flex justify-between text-xs text-[var(--color-text-subtle)]">
                <span>Gentle slope</span>
                <span>Sharp cliff</span>
              </div>
            </div>
          </div>
        </div>
      </div>
      <div
        role="status"
        aria-live="polite"
        className="border-t border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-3 py-2.5 text-[13px] leading-normal text-[var(--color-text-muted)] @lg:px-4"
      >
        At {threshPct}%, this {steepLabel[0].toLowerCase() + steepLabel.slice(1)} {alertRule}.{' '}
        {reaction}
      </div>
    </div>
  );
}
