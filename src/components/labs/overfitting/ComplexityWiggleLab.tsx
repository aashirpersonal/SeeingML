import { useId, useMemo, useState } from 'react';
import {
  COFFEE_TEST_11,
  COFFEE_TRAIN_11,
  fitPolyRidge,
  predictPoly,
  trueCoffeeDemand,
} from '@lib/utils/overfitting';

const LW = 415;
const LH = 278;
const LP = { top: 20, right: 18, bottom: 44, left: 58 };
const LPW = LW - LP.left - LP.right;
const LPH = LH - LP.top - LP.bottom;

const RW = 278;
const RH = 278;
const RP = { top: 20, right: 16, bottom: 44, left: 54 };
const RPW = RW - RP.left - RP.right;
const RPH = RH - RP.top - RP.bottom;

const X_MIN = 6;
const X_MAX = 34;
const Y_MIN = 10;
const Y_MAX = 205;

const DEGREE_LABELS: Record<number, string> = {
  1: 'Degree 1 (Straight Line)',
  2: 'Degree 2 (Gentle Curve)',
  3: 'Degree 3 (Smooth Curve)',
  4: 'Degree 4 (Extra Bends)',
  5: 'Degree 5 (Getting Wiggly)',
  6: 'Degree 6 (Wiggly)',
  7: 'Degree 7 (Very Wiggly)',
  8: 'Degree 8 (Wild Rollercoaster)',
  9: 'Degree 9 (Rollercoaster)',
};

export function ComplexityWiggleLab() {
  const [degree, setDegree] = useState(1);
  const [showTest, setShowTest] = useState(true);
  const [showTruth, setShowTruth] = useState(false);
  const degId = useId();
  const clipId = useId();

  // Precompute fits for degrees 1..9 so slider drags are instant
  const fitsByDeg = useMemo(() => {
    const list = [];
    for (let d = 1; d <= 9; d++) {
      list.push({ degree: d, ...fitPolyRidge(COFFEE_TRAIN_11, d, 1e-7, COFFEE_TEST_11) });
    }
    return list;
  }, []);

  const current = fitsByDeg[degree - 1];

  const lsx = (t: number) => LP.left + ((t - X_MIN) / (X_MAX - X_MIN)) * LPW;
  const lsy = (c: number) => LP.top + ((Y_MAX - c) / (Y_MAX - Y_MIN)) * LPH;

  const modelPath = useMemo(() => {
    const cmds: string[] = [];
    for (let i = 0; i <= 90; i++) {
      const t = X_MIN + (i / 90) * (X_MAX - X_MIN);
      const y = Math.max(Y_MIN - 35, Math.min(Y_MAX + 35, predictPoly(current.weights, t)));
      cmds.push(`${i === 0 ? 'M' : 'L'} ${lsx(t).toFixed(1)},${lsy(y).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, [current.weights]);

  const truthPath = useMemo(() => {
    const cmds: string[] = [];
    for (let i = 0; i <= 70; i++) {
      const t = X_MIN + (i / 70) * (X_MAX - X_MIN);
      cmds.push(`${i === 0 ? 'M' : 'L'} ${lsx(t).toFixed(1)},${lsy(trueCoffeeDemand(t)).toFixed(1)}`);
    }
    return cmds.join(' ');
  }, []);

  // Right chart: U-shaped error curve across degrees 1..9
  const maxErr = 42;
  const rsx = (d: number) => RP.left + ((d - 1) / 8) * RPW;
  const rsy = (e: number) => RP.top + (1 - Math.min(maxErr, e) / maxErr) * RPH;

  const trainErrPath = fitsByDeg
    .map((f, i) => `${i === 0 ? 'M' : 'L'} ${rsx(f.degree).toFixed(1)},${rsy(f.trainRmse).toFixed(1)}`)
    .join(' ');
  const testErrPath = fitsByDeg
    .map((f, i) => `${i === 0 ? 'M' : 'L'} ${rsx(f.degree).toFixed(1)},${rsy(f.testRmse).toFixed(1)}`)
    .join(' ');

  const isOverfit = degree >= 6;
  const isSweetSpot = degree === 2 || degree === 3;
  const modelStroke = isOverfit ? 'var(--color-domain-6)' : 'var(--color-accent)';

  const regime =
    degree === 1
      ? 'Underfitting (Too Stiff)'
      : isSweetSpot
        ? 'Sweet Spot (Just Right)'
        : degree <= 5
          ? 'Getting Wiggly'
          : 'Overfitting (Memorizing Noise)';

  const regimeColor = isSweetSpot
    ? 'var(--color-domain-4)'
    : degree === 1
      ? 'var(--color-domain-5)'
      : degree <= 5
        ? 'var(--color-domain-5)'
        : 'var(--color-domain-6)';

  const reaction = (() => {
    const testNote = showTest
      ? `Unseen Test Error is ${current.testRmse.toFixed(1)} cups`
      : `Turn on "Reveal Test Dots" to see Unseen Test Error (${current.testRmse.toFixed(1)} cups)`;

    if (degree === 1) {
      return `Degree 1 (Straight Line) underfits: a stiff ruler misses both chilly mornings and the hot afternoon plateau, leaving high error on Train (${current.trainRmse.toFixed(1)} cups). ${testNote}. Slide right to Degree 3 to let the wire bend smoothly.`;
    }
    if (isSweetSpot) {
      return `${DEGREE_LABELS[degree]} hits the Sweet Spot! The smooth curve follows the real summer bend without chasing random daily blips. Train Error is ${current.trainRmse.toFixed(1)} cups and ${testNote}.`;
    }
    if (degree <= 5) {
      return `${DEGREE_LABELS[degree]} is starting to wiggle: Training Error inches down to ${current.trainRmse.toFixed(1)} cups, while ${testNote} begins creeping upward as extra bends chase tiny daily noise. Keep sliding to Degree 9 to see the rollercoaster effect.`;
    }
    if (degree <= 7) {
      return `${DEGREE_LABELS[degree]} is overfitting: Training Error drops to ${current.trainRmse.toFixed(1)} cups as the curve twists toward individual training dots, while ${testNote} climbs away from the Sweet Spot.`;
    }
    return `${DEGREE_LABELS[degree]} is wildly overfitting! Training Error hits its lowest point (${current.trainRmse.toFixed(1)} cups) by zigzagging through every noisy dot, while ${testNote} shoots sky-high on unseen days.`;
  })();

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Curve Complexity &amp; the U-Shaped Error Curve
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{
            color: regimeColor,
            backgroundColor: `color-mix(in srgb, ${regimeColor} 16%, transparent)`,
          }}
        >
          {regime}
        </span>
      </div>

      {/* Explicit Chart Legend */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-[11px] text-[var(--color-text-muted)]">
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]"
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">Training dots</strong> (11 days)
        </span>
        <span className={`inline-flex items-center gap-1.5 ${showTest ? '' : 'opacity-45'}`}>
          <span
            className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">Unseen Test dots</strong>{' '}
          {showTest ? '(11 days)' : '(hidden)'}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span
            className="inline-block h-0.5 w-4 rounded-full"
            style={{ backgroundColor: modelStroke }}
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">Model Fit</strong>
        </span>
        <span className={`inline-flex items-center gap-1.5 ${showTruth ? '' : 'opacity-45'}`}>
          <span
            className="inline-block w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
            aria-hidden="true"
          />
          <strong className="font-medium text-[var(--color-text)]">True Curve</strong>{' '}
          {showTruth ? '' : '(off)'}
        </span>
      </div>

      {/* Dual SVG */}
      <div className="grid grid-cols-1 gap-3 p-4 md:grid-cols-12">
        {/* Left: Cafe scatter + polynomial curve */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5 md:col-span-7">
          <svg
            viewBox={`0 0 ${LW} ${LH}`}
            className="h-auto w-full select-none"
            aria-label="Iced coffee sales versus outside temperature with adjustable polynomial curve"
          >
            <defs>
              <clipPath id={clipId}>
                <rect x={LP.left} y={LP.top} width={LPW} height={LPH} />
              </clipPath>
            </defs>

            {[40, 80, 120, 160, 200].map((c) => (
              <g key={c}>
                <line
                  x1={LP.left}
                  x2={LP.left + LPW}
                  y1={lsy(c)}
                  y2={lsy(c)}
                  stroke="var(--color-border-subtle)"
                />
                <text
                  x={LP.left - 8}
                  y={lsy(c) + 4}
                  textAnchor="end"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {c}
                </text>
              </g>
            ))}

            {/* Left Y-axis label */}
            <text
              x={15}
              y={LP.top + LPH / 2}
              textAnchor="middle"
              fontSize="10.5"
              fill="var(--color-text-muted)"
              transform={`rotate(-90 15 ${LP.top + LPH / 2})`}
            >
              Iced Coffees Sold (cups)
            </text>

            {[8, 14, 20, 26, 32].map((t) => (
              <text
                key={t}
                x={lsx(t)}
                y={LH - 22}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {t}°C
              </text>
            ))}
            <text
              x={LP.left + LPW / 2}
              y={LH - 5}
              textAnchor="middle"
              fontSize="10.5"
              fill="var(--color-text-muted)"
            >
              Outside Temperature (°C)
            </text>

            <g clipPath={`url(#${clipId})`}>
              {showTruth && (
                <path
                  d={truthPath}
                  fill="none"
                  stroke="var(--color-domain-4)"
                  strokeWidth="2.2"
                  strokeDasharray="5 4"
                  opacity={0.85}
                />
              )}
              <path
                d={modelPath}
                fill="none"
                stroke={modelStroke}
                strokeWidth="2.8"
                strokeLinecap="round"
              />
            </g>

            {/* Training dots (solid purple) */}
            {COFFEE_TRAIN_11.map((p, i) => (
              <circle
                key={`tr-${i}`}
                cx={lsx(p.tempC)}
                cy={lsy(p.cups)}
                r={5}
                fill="var(--color-accent)"
                stroke="var(--color-bg)"
                strokeWidth="1.8"
              />
            ))}

            {/* Unseen Test dots (solid green) */}
            {showTest &&
              COFFEE_TEST_11.map((p, i) => (
                <circle
                  key={`te-${i}`}
                  cx={lsx(p.tempC)}
                  cy={lsy(p.cups)}
                  r={4.5}
                  fill="var(--color-domain-4)"
                  stroke="var(--color-bg)"
                  strokeWidth="1.6"
                />
              ))}
          </svg>
        </div>

        {/* Right: Synced Validation U-Curve */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2.5 md:col-span-5">
          <svg
            viewBox={`0 0 ${RW} ${RH}`}
            className="h-auto w-full select-none"
            aria-label="Training error versus unseen test error forming a U-shaped curve across model complexity"
          >
            {/* Sweet spot highlight band (deg 2..3) */}
            <rect
              x={rsx(1.7)}
              y={RP.top}
              width={rsx(3.3) - rsx(1.7)}
              height={RPH}
              fill="var(--color-domain-4)"
              fillOpacity={0.12}
            />
            <text
              x={rsx(2.5)}
              y={RP.top + 12}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-4)"
            >
              Sweet Spot
            </text>

            {[0, 10, 20, 30, 40].map((e) => (
              <g key={e}>
                <line
                  x1={RP.left}
                  x2={RP.left + RPW}
                  y1={rsy(e)}
                  y2={rsy(e)}
                  stroke="var(--color-border-subtle)"
                />
                <text
                  x={RP.left - 7}
                  y={rsy(e) + 4}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {e}
                </text>
              </g>
            ))}

            {/* Right Y-axis label */}
            <text
              x={15}
              y={RP.top + RPH / 2}
              textAnchor="middle"
              fontSize="10.5"
              fill="var(--color-text-muted)"
              transform={`rotate(-90 15 ${RP.top + RPH / 2})`}
            >
              Error (cups)
            </text>

            {[1, 3, 5, 7, 9].map((d) => (
              <text
                key={d}
                x={rsx(d)}
                y={RH - 22}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {d}
              </text>
            ))}
            <text
              x={RP.left + RPW / 2}
              y={RH - 5}
              textAnchor="middle"
              fontSize="10"
              fill="var(--color-text-muted)"
            >
              Curve Degree (Allowed Bends)
            </text>

            {/* Vertical marker at current degree */}
            <line
              x1={rsx(degree)}
              x2={rsx(degree)}
              y1={RP.top}
              y2={RP.top + RPH}
              stroke="var(--color-text-subtle)"
              strokeDasharray="3 3"
            />

            {/* Curves */}
            <path d={trainErrPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.3" />
            {showTest && (
              <path d={testErrPath} fill="none" stroke="var(--color-domain-6)" strokeWidth="2.5" />
            )}

            {/* Current dots */}
            <circle
              cx={rsx(degree)}
              cy={rsy(current.trainRmse)}
              r={5}
              fill="var(--color-accent)"
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />
            {showTest && (
              <circle
                cx={rsx(degree)}
                cy={rsy(current.testRmse)}
                r={5}
                fill="var(--color-domain-6)"
                stroke="var(--color-bg)"
                strokeWidth="1.8"
              />
            )}

            <text
              x={RP.left + RPW - 4}
              y={RP.top + RPH - 24}
              textAnchor="end"
              fontSize="9.5"
              fontWeight="600"
              fill="var(--color-accent-text)"
            >
              Train Error: {current.trainRmse.toFixed(1)} cups
            </text>
            {showTest && (
              <text
                x={RP.left + RPW - 4}
                y={RP.top + RPH - 10}
                textAnchor="end"
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-domain-6)"
              >
                Test Error: {current.testRmse.toFixed(1)} cups
              </text>
            )}
          </svg>
        </div>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="space-y-3">
          <div className="min-w-0 w-full">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
              <label htmlFor={degId} className="font-medium text-[var(--color-text)]">
                Allowed Curve Bends (Polynomial Degree)
              </label>
              <span className="font-mono font-semibold text-[var(--color-accent-text)]">
                {DEGREE_LABELS[degree]}
              </span>
            </div>
            <input
              id={degId}
              type="range"
              min={1}
              max={9}
              step={1}
              value={degree}
              onChange={(e) => setDegree(Number(e.target.value))}
              className="w-full cursor-pointer accent-[var(--color-accent)]"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {[
              { d: 1, label: 'Degree 1 (Straight Line)' },
              { d: 3, label: 'Degree 3 (Smooth Curve)' },
              { d: 9, label: 'Degree 9 (Rollercoaster)' },
            ].map((p) => (
              <button
                key={p.d}
                type="button"
                aria-pressed={degree === p.d}
                onClick={() => setDegree(p.d)}
                className={`min-h-[32px] cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                  degree === p.d
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {p.label}
              </button>
            ))}

            <button
              type="button"
              aria-pressed={showTest}
              onClick={() => setShowTest((v) => !v)}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-xs text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              {showTest ? 'Hide Test Dots' : 'Reveal Test Dots'}
            </button>

            <button
              type="button"
              aria-pressed={showTruth}
              onClick={() => setShowTruth((v) => !v)}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-xs text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              {showTruth ? 'Hide True Curve' : 'Show True Curve'}
            </button>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
