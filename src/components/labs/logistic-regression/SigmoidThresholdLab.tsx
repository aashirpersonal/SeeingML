import { useId, useMemo, useRef, useState } from 'react';
import {
  CARD_TX_1D,
  evaluateConfusion1D,
  fitLogistic1D,
  predictSigmoid1D,
} from '@lib/utils/logisticRegression';

const W = 680;
const H = 300;
const PAD = { top: 28, right: 28, bottom: 48, left: 64 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const X_MIN = 0;
const X_MAX = 920;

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

  const sx = (amt: number) => Number((PAD.left + ((amt - X_MIN) / (X_MAX - X_MIN)) * PW).toFixed(1));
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
  const reaction =
    counts.fn === 0 && counts.fp === 0
      ? `Every single fraud caught and zero innocent customers bothered! Notice how the alarm trips around £${Math.round(decisionAmount)}.`
      : counts.fn > 0 && counts.fp === 0
        ? `Strict threshold (${Math.round(threshold * 100)}%): zero false alarms, but ${counts.fn} real fraud${counts.fn > 1 ? 's' : ''} slipped through unblocked.`
        : counts.fp > 0 && counts.fn === 0
          ? `Cautious threshold (${Math.round(threshold * 100)}%): caught every real fraud, at the cost of ${counts.fp} annoying false alarm${counts.fp > 1 ? 's' : ''} for honest customers.`
          : `At a ${Math.round(threshold * 100)}% alarm threshold, the model flags transactions above £${Math.round(decisionAmount)} (${counts.tp} frauds caught, ${counts.fn} missed, ${counts.fp} false alarm${counts.fp !== 1 ? 's' : ''}).`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Shape the S-Curve &amp; Alarm Threshold
          </span>
        </div>

        <button
          type="button"
          onClick={snapToBest}
          className="min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
        >
          Snap to Best Fit
        </button>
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
            fill="#4aaa80"
            fillOpacity={0.07}
          />
          <rect
            x={sx(cutClamped)}
            y={PAD.top}
            width={Math.max(0, PAD.left + PW - sx(cutClamped))}
            height={PH}
            fill="#c45c5c"
            fillOpacity={0.08}
          />

          {/* Zone labels */}
          {sx(cutClamped) - PAD.left > 90 && (
            <text
              x={PAD.left + 10}
              y={PAD.top + 18}
              fontSize="10"
              fontWeight="600"
              fill="#4aaa80"
            >
              APPROVE AS SAFE
            </text>
          )}
          {PAD.left + PW - sx(cutClamped) > 105 && (
            <text
              x={PAD.left + PW - 10}
              y={PAD.top + 18}
              textAnchor="end"
              fontSize="10"
              fontWeight="600"
              fill="#c45c5c"
            >
              SEND FRAUD ALERT
            </text>
          )}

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
            stroke="#d4904a"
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
              stroke="#d4904a"
              strokeWidth="2"
              strokeDasharray="6 4"
            />
            {/* Drag grip badge on right */}
            <rect
              x={PAD.left + PW - 146}
              y={sy(threshold) - 13}
              width={142}
              height={26}
              rx={13}
              fill="#d4904a"
            />
            <text
              x={PAD.left + PW - 75}
              y={sy(threshold) + 4}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="700"
              fill="#1c1714"
            >
              ↕ Alarm at {Math.round(threshold * 100)}%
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
                    stroke="#d4904a"
                    strokeWidth="2"
                  />
                )}
                <circle
                  cx={cx}
                  cy={cy}
                  r={5.5}
                  fill={pt.fraud === 1 ? '#c45c5c' : '#4aaa80'}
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
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Frauds Caught
          </p>
          <p className="mt-0.5 font-mono text-lg font-bold text-[var(--color-domain-4)]">{counts.tp}</p>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Frauds Missed
          </p>
          <p className="mt-0.5 font-mono text-lg font-bold text-[var(--color-domain-6)]">{counts.fn}</p>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            False Alarms
          </p>
          <p className="mt-0.5 font-mono text-lg font-bold text-[#d4904a]">{counts.fp}</p>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Safe Approved
          </p>
          <p className="mt-0.5 font-mono text-lg font-bold text-[var(--color-text)]">{counts.tn}</p>
        </div>
      </div>

      {/* Sliders */}
      <div className="bg-[var(--color-bg)] px-5 pb-4 pt-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={threshId} className="font-medium text-[var(--color-text)]">
                Alarm Threshold
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">
                {Math.round(threshold * 100)}%
              </span>
            </div>
            <input
              id={threshId}
              type="range"
              min={10}
              max={90}
              step={5}
              value={Math.round(threshold * 100)}
              onChange={(e) => setThreshold(Number(e.target.value) / 100)}
              className="w-full accent-[#d4904a]"
            />
          </div>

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
              className="w-full accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={steepId} className="font-medium text-[var(--color-text)]">
                Curve Steepness
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">
                {steepness.toFixed(2)}
              </span>
            </div>
            <input
              id={steepId}
              type="range"
              min={3}
              max={35}
              step={1}
              value={Math.round(steepness * 10)}
              onChange={(e) => setSteepness(Number(e.target.value) / 10)}
              className="w-full accent-[var(--color-accent)]"
            />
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
