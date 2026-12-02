import { useId, useMemo, useRef, useState } from 'react';
import {
  CARD_TX_1D,
  evaluateConfusion1D,
  fitLogistic1D,
  predictSigmoid1D,
} from '@lib/utils/logisticRegression';

const W = 680;
const H = 304;
const PAD = { top: 28, right: 28, bottom: 48, left: 76 };
const PW = W - PAD.left - PAD.right;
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

  const sx = (amt: number) =>
    Number((PAD.left + ((amt - X_MIN) / (X_MAX - X_MIN)) * PW).toFixed(1));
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
  }, [steepness, midpoint]);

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
  const totalMistakes = counts.fn + counts.fp;

  const reaction =
    totalMistakes === 0
      ? `Zero amber mistake rings! At a ${threshPct}% threshold, the alarm trips around £${Math.round(decisionAmount)}, catching every real fraud with zero false alarms.`
      : counts.fn > 0 && counts.fp === 0
        ? `High threshold (${threshPct}%): zero false alarms on innocent shoppers, but ${counts.fn} real fraud${counts.fn > 1 ? 's' : ''} (false negative${counts.fn > 1 ? 's' : ''}) slipped through unblocked. Try lowering the amber threshold bar.`
        : counts.fp > 0 && counts.fn === 0
          ? `Cautious threshold (${threshPct}%): caught every single real fraud, at the cost of ${counts.fp} false alarm${counts.fp > 1 ? 's' : ''} (false positive${counts.fp > 1 ? 's' : ''}) for innocent shoppers. Notice the amber ring marking each mistake.`
          : `At a ${threshPct}% alarm threshold (curve shape: ${steepLabel.toLowerCase()}), transactions above £${Math.round(decisionAmount)} trigger an alert: ${counts.tp} frauds caught, ${counts.fn} missed fraud${counts.fn !== 1 ? 's' : ''} (false negatives), and ${counts.fp} false alarm${counts.fp !== 1 ? 's' : ''} (false positives).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Decision Threshold vs. Learned S-Curve
          </span>
        </div>

        <button
          type="button"
          onClick={snapToBest}
          className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
        >
          Reset to Best Fit
        </button>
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
            Amber ring = mistake
          </span>
        </div>
        <span className="text-[var(--color-text-subtle)]">
          Drag the amber alarm bar up or down on the chart
        </span>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Interactive sigmoid curve with draggable probability threshold"
          onPointerMove={(e) => {
            if (draggingThreshold) updateThresholdFromPointer(e.clientY);
          }}
          onPointerUp={() => setDraggingThreshold(false)}
          onPointerCancel={() => setDraggingThreshold(false)}
          onPointerLeave={() => setDraggingThreshold(false)}
        >
          <defs>
            <clipPath id="sig-thresh-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {/* Left safe zone / Right alert zone shaded softly */}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={Math.max(0, sx(cutClamped) - PAD.left)}
            height={PH}
            fill="var(--color-domain-4)"
            fillOpacity={0.08}
          />
          <rect
            x={sx(cutClamped)}
            y={PAD.top}
            width={Math.max(0, PAD.left + PW - sx(cutClamped))}
            height={PH}
            fill="var(--color-domain-6)"
            fillOpacity={0.09}
          />

          {/* Zone labels */}
          {sx(cutClamped) - PAD.left > 95 && (
            <text
              x={PAD.left + 10}
              y={PAD.top + 18}
              fontSize="10"
              fontWeight="600"
              fill="var(--color-domain-4)"
            >
              APPROVE AS SAFE
            </text>
          )}
          {PAD.left + PW - sx(cutClamped) > 110 && (
            <text
              x={PAD.left + PW - 10}
              y={PAD.top + 18}
              textAnchor="end"
              fontSize="10"
              fontWeight="600"
              fill="var(--color-domain-6)"
            >
              SEND FRAUD ALERT
            </text>
          )}

          {/* Y-axis title */}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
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
                fontSize="11"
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

          {/* Vertical decision drop line */}
          <line
            x1={sx(cutClamped)}
            x2={sx(cutClamped)}
            y1={sy(threshold)}
            y2={PAD.top + PH}
            stroke="var(--color-domain-5)"
            strokeDasharray="4 4"
            strokeWidth="1.5"
          />

          {/* Sigmoid curve */}
          <g clipPath="url(#sig-thresh-clip)">
            <path
              d={curvePath}
              fill="none"
              stroke="var(--color-accent)"
              strokeWidth="3"
              strokeLinecap="round"
            />
          </g>

          {/* Draggable threshold horizontal bar */}
          <g
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setDraggingThreshold(true);
            }}
            style={{ touchAction: 'none' }}
            className="cursor-ns-resize"
          >
            <line
              x1={PAD.left}
              x2={PAD.left + PW}
              y1={sy(threshold)}
              y2={sy(threshold)}
              stroke="transparent"
              strokeWidth="22"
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
            {/* Drag grip badge on right */}
            <rect
              x={PAD.left + PW - 148}
              y={sy(threshold) - 13}
              width={144}
              height={26}
              rx={13}
              fill="var(--color-warning-subtle)"
              stroke="var(--color-domain-5)"
              strokeWidth="1.75"
            />
            <text
              x={PAD.left + PW - 76}
              y={sy(threshold) + 4}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="var(--color-text)"
            >
              ↕ Alarm at {threshPct}%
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
                    r={10}
                    fill="none"
                    stroke="var(--color-domain-5)"
                    strokeWidth="2"
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={5.5}
                  fill={pt.fraud === 1 ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                  stroke="var(--color-bg)"
                  strokeWidth="2"
                />
              </g>
            );
          })}
        </svg>
      </div>

      {/* 4-Card Live Decision Breakdown */}
      <div className="grid grid-cols-2 gap-2.5 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 pt-4 sm:grid-cols-4">
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Frauds Caught
          </div>
          <div className="mt-0.5 font-mono text-lg font-bold text-[var(--color-domain-4)]">
            {counts.tp}
          </div>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Missed Frauds (FN)
          </div>
          <div className="mt-0.5 font-mono text-lg font-bold text-[var(--color-domain-6)]">
            {counts.fn}
          </div>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            False Alarms (FP)
          </div>
          <div className="mt-0.5 font-mono text-lg font-bold text-[var(--color-domain-5)]">
            {counts.fp}
          </div>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Safe Approved
          </div>
          <div className="mt-0.5 font-mono text-lg font-bold text-[var(--color-text)]">
            {counts.tn}
          </div>
        </div>
      </div>

      {/* Visually Separated Controls: Decision Threshold vs Learned Curve Shape */}
      <div className="space-y-3 bg-[var(--color-bg)] px-5 pb-4 pt-4">
        {/* Control Group 1: Decision Threshold (Human / Business Choice) */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-domain-5)]/45 bg-[var(--color-warning-subtle)]/50 p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-domain-5)]">
                1. Your Alarm Cutoff (Decision Threshold)
              </div>
              <div className="text-[11px] text-[var(--color-text-muted)]">
                Chosen by the bank to balance missed frauds vs. false alarms (never changes the curve).
              </div>
            </div>

            <div
              className="flex flex-wrap items-center gap-1.5"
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
                  aria-pressed={Math.abs(threshold - preset.val) < 0.01}
                  onClick={() => setThreshold(preset.val)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                    Math.abs(threshold - preset.val) < 0.01
                      ? 'border-[var(--color-domain-5)] bg-[var(--color-bg-elevated)] text-[var(--color-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-2.5">
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={threshId} className="font-medium text-[var(--color-text)]">
                Send alert when fraud chance reaches:
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-5)]">
                {threshPct}% (around £{Math.round(decisionAmount)})
              </span>
            </div>
            <input
              id={threshId}
              type="range"
              min={10}
              max={90}
              step={5}
              value={threshPct}
              onChange={(e) => setThreshold(Number(e.target.value) / 100)}
              className="w-full cursor-pointer accent-[var(--color-domain-5)]"
            />
          </div>
        </div>

        {/* Control Group 2: Curve Shape (Learned from Data) */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-3.5">
          <div className="mb-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-accent-text)]">
              2. Model&apos;s Curve Shape (Normally Learned Automatically)
            </div>
            <div className="text-[11px] text-[var(--color-text-muted)]">
              Explore how shifting the midpoint or sharpening the slope changes predicted probabilities.
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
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
                onChange={(e) => setMidpoint(Number(e.target.value))}
                className="w-full cursor-pointer accent-[var(--color-accent)]"
              />
              <div className="mt-0.5 flex justify-between text-[10px] text-[var(--color-text-subtle)]">
                <span>Lower spend (£100)</span>
                <span>Higher spend (£650)</span>
              </div>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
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
                onChange={(e) => setSteepness(Number(e.target.value) / 10)}
                className="w-full cursor-pointer accent-[var(--color-accent)]"
              />
              <div className="mt-0.5 flex justify-between text-[10px] text-[var(--color-text-subtle)]">
                <span>Gentle slope</span>
                <span>Sharp cliff</span>
              </div>
            </div>
          </div>
        </div>

        <div
          role="status"
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
