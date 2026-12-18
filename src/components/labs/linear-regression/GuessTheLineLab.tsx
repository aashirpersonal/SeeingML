import { useId, useMemo, useRef, useState } from 'react';
import {
  LONDON_HOMES,
  evaluateLine,
  fitOLS,
  predictPrice,
  type HomePoint,
} from '@lib/utils/linearRegression';

const VBW = 640;
const VBH = 360;
const PAD = { top: 24, right: 24, bottom: 48, left: 60 } as const;
const PLOT_W = VBW - PAD.left - PAD.right;
const PLOT_H = VBH - PAD.top - PAD.bottom;

const X_MIN = 25;
const X_MAX = 145;
const Y_MIN = 150;
const Y_MAX = 750;

const HANDLE_LEFT_X = 36;
const HANDLE_RIGHT_X = 132;

const sx = (sqm: number) => PAD.left + ((sqm - X_MIN) / (X_MAX - X_MIN)) * PLOT_W;
const sy = (priceK: number) => PAD.top + PLOT_H - ((priceK - Y_MIN) / (Y_MAX - Y_MIN)) * PLOT_H;
const invY = (svgY: number) =>
  Math.max(Y_MIN, Math.min(Y_MAX, Y_MIN + ((PAD.top + PLOT_H - svgY) / PLOT_H) * (Y_MAX - Y_MIN)));

const X_TICKS = [40, 60, 80, 100, 120, 140];
const Y_TICKS = [200, 300, 400, 500, 600, 700];

// Friendly off-target starting guess so the learner immediately wants to fix it.
const INITIAL_SLOPE = 1.6;
const INITIAL_INTERCEPT = 340;

export function GuessTheLineLab() {
  const [slope, setSlope] = useState(INITIAL_SLOPE);
  const [intercept, setIntercept] = useState(INITIAL_INTERCEPT);
  const [showLeastSquares, setShowLeastSquares] = useState(false);
  const [hoveredHome, setHoveredHome] = useState<HomePoint | null>(null);
  const [dragging, setDragging] = useState<'left' | 'right' | null>(null);

  const svgRef = useRef<SVGSVGElement>(null);
  const slopeId = useId();
  const baseId = useId();

  const leastSquares = useMemo(() => fitOLS(LONDON_HOMES), []);
  const current = useMemo(
    () => evaluateLine(LONDON_HOMES, slope, intercept),
    [slope, intercept],
  );

  const leftY = predictPrice(slope, intercept, HANDLE_LEFT_X);
  const rightY = predictPrice(slope, intercept, HANDLE_RIGHT_X);

  function updateFromHandles(newLeftY: number, newRightY: number) {
    const clampedL = Math.max(160, Math.min(720, newLeftY));
    const clampedR = Math.max(160, Math.min(720, newRightY));
    const nextSlope = (clampedR - clampedL) / (HANDLE_RIGHT_X - HANDLE_LEFT_X);
    const nextIntercept = clampedL - nextSlope * HANDLE_LEFT_X;
    setSlope(Number(nextSlope.toFixed(2)));
    setIntercept(Math.round(nextIntercept));
  }

  function pointerToSvgY(clientY: number): number {
    const svg = svgRef.current;
    if (!svg) return 0;
    const rect = svg.getBoundingClientRect();
    return ((clientY - rect.top) / rect.height) * VBH;
  }

  function handlePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    if (!dragging) return;
    const nextPrice = invY(pointerToSvgY(e.clientY));
    if (dragging === 'left') {
      updateFromHandles(nextPrice, rightY);
    } else {
      updateFromHandles(leftY, nextPrice);
    }
  }

  function handlePointerUp() {
    setDragging(null);
  }

  // Both prices show mean absolute error. OLS minimizes squared error instead.
  const maeGap = Number(current.mae.toFixed(1)) - Number(leastSquares.mae.toFixed(1));
  const reaction = showLeastSquares
    ? maeGap < 0
      ? 'Your line has a smaller average absolute miss. The dashed line minimizes squared misses, which give large errors more weight.'
      : 'The dashed line minimizes the sum of squared misses. Can you get a smaller average absolute miss with your own line?'
    : current.mae < 20
      ? 'Try showing the least-squares line. Which line has the smaller average absolute miss?'
      : 'Move either ring and compare the lengths of the vertical gaps. Each gap measures one absolute miss.';

  const lineX1 = X_MIN;
  const lineX2 = X_MAX;
  const lineY1 = predictPrice(slope, intercept, lineX1);
  const lineY2 = predictPrice(slope, intercept, lineX2);

  const optY1 = predictPrice(leastSquares.slope, leastSquares.intercept, lineX1);
  const optY2 = predictPrice(leastSquares.slope, leastSquares.intercept, lineX2);

  // Sample prediction for a concrete 75 m² 2-bed flat
  const sampleGuess = Math.round(predictPrice(slope, intercept, 75));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Top lab bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Drag the Line Yourself
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-4 text-xs">
          <span className="text-[var(--color-text-muted)]">
            Your mean absolute error (MAE):{' '}
            <strong className="font-mono text-sm text-[var(--color-text)]">
              £{current.mae.toFixed(1)}k
            </strong>
          </span>
          {showLeastSquares && (
            <span className="text-[var(--color-domain-4)]">
              Least-squares line MAE:{' '}
              <strong className="font-mono text-sm">£{leastSquares.mae.toFixed(1)}k</strong>
            </span>
          )}
        </div>
      </div>

      {/* Main wide canvas */}
      <div className="p-4 sm:p-5">
        {/* Compact chart legend */}
        <div className="mb-2.5 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            Your line
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0 w-4 border-t-2 border-dashed border-[var(--color-accent)] opacity-70" aria-hidden="true" />
            Prediction misses
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-text)]" aria-hidden="true" />
            Sold homes (tap or hover)
          </span>
          {showLeastSquares && (
            <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-domain-4)]">
              <span className="inline-block h-0 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]" aria-hidden="true" />
              Least-squares line
            </span>
          )}
        </div>

        <div className="relative overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
          <svg
            ref={svgRef}
            viewBox={`0 0 ${VBW} ${VBH}`}
            className="block h-auto w-full select-none"
            role="img"
            aria-label="Interactive scatter plot of ten London homes where you adjust a straight line to predict sold price from floor area"
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          >
            {/* Horizontal grid lines & Y ticks */}
            {Y_TICKS.map((t) => (
              <g key={t}>
                <line
                  x1={PAD.left}
                  y1={sy(t)}
                  x2={VBW - PAD.right}
                  y2={sy(t)}
                  stroke="var(--color-border-subtle)"
                  strokeWidth={1}
                />
                <text
                  x={PAD.left - 10}
                  y={sy(t) + 4}
                  textAnchor="end"
                  fontSize={11}
                  fill="var(--color-text-subtle)"
                >
                  £{t}k
                </text>
              </g>
            ))}

            {/* Vertical grid lines & X ticks */}
            {X_TICKS.map((t) => (
              <g key={t}>
                <line
                  x1={sx(t)}
                  y1={PAD.top}
                  x2={sx(t)}
                  y2={VBH - PAD.bottom}
                  stroke="var(--color-border-subtle)"
                  strokeWidth={1}
                  opacity={0.55}
                />
                <text
                  x={sx(t)}
                  y={VBH - PAD.bottom + 18}
                  textAnchor="middle"
                  fontSize={11}
                  fill="var(--color-text-subtle)"
                >
                  {t} m²
                </text>
              </g>
            ))}

            {/* Axis titles */}
            <text
              x={PAD.left + PLOT_W / 2}
              y={VBH - 8}
              textAnchor="middle"
              fontSize={11}
              fontWeight={500}
              fill="var(--color-text-muted)"
            >
              Floor area (square meters)
            </text>
            <text
              transform={`translate(16, ${PAD.top + PLOT_H / 2}) rotate(-90)`}
              textAnchor="middle"
              fontSize={11}
              fontWeight={500}
              fill="var(--color-text-muted)"
            >
              Sold price (£ thousands)
            </text>

            {/* Clip plot contents inside axes */}
            <defs>
              <clipPath id={`plot-clip-${slopeId}`}>
                <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} />
              </clipPath>
            </defs>

            <g clipPath={`url(#plot-clip-${slopeId})`}>
              {/* Dashed vertical miss lines from each home to user's line */}
              {LONDON_HOMES.map((home) => {
                const pred = predictPrice(slope, intercept, home.sizeSqm);
                const isHov = hoveredHome?.id === home.id;
                return (
                  <line
                    key={`err-${home.id}`}
                    x1={sx(home.sizeSqm)}
                    y1={sy(home.priceK)}
                    x2={sx(home.sizeSqm)}
                    y2={sy(pred)}
                    stroke={isHov ? 'var(--color-domain-5)' : 'var(--color-accent)'}
                    strokeWidth={isHov ? 2.5 : 1.4}
                    strokeDasharray="4 3"
                    opacity={isHov ? 0.95 : 0.55}
                  />
                );
              })}

              {/* Optional least-squares line */}
              {showLeastSquares && (
                <line
                  x1={sx(lineX1)}
                  y1={sy(optY1)}
                  x2={sx(lineX2)}
                  y2={sy(optY2)}
                  stroke="var(--color-domain-4)"
                  strokeWidth={2.5}
                  strokeDasharray="7 5"
                  strokeLinecap="round"
                />
              )}

              {/* User's draggable rule line */}
              <line
                x1={sx(lineX1)}
                y1={sy(lineY1)}
                x2={sx(lineX2)}
                y2={sy(lineY2)}
                stroke="var(--color-accent)"
                strokeWidth={3}
                strokeLinecap="round"
              />

              {/* Home dots (hover OR click/tap to inspect on mobile) */}
              {LONDON_HOMES.map((home) => {
                const isHov = hoveredHome?.id === home.id;
                return (
                  <g
                    key={home.id}
                    style={{ cursor: 'pointer' }}
                    onPointerEnter={() => setHoveredHome(home)}
                    onPointerLeave={() => setHoveredHome(null)}
                    onClick={() => setHoveredHome((prev) => (prev?.id === home.id ? null : home))}
                  >
                    <circle cx={sx(home.sizeSqm)} cy={sy(home.priceK)} r={12} fill="transparent" />
                    <circle
                      cx={sx(home.sizeSqm)}
                      cy={sy(home.priceK)}
                      r={isHov ? 7.5 : 5.5}
                      fill={isHov ? 'var(--color-domain-5)' : 'var(--color-text)'}
                      stroke="var(--color-bg)"
                      strokeWidth={2}
                    />
                  </g>
                );
              })}

              {/* Two big tactile drag handles directly on the line */}
              {(['left', 'right'] as const).map((side) => {
                const hx = side === 'left' ? sx(HANDLE_LEFT_X) : sx(HANDLE_RIGHT_X);
                const hy = sy(Math.max(Y_MIN + 15, Math.min(Y_MAX - 15, side === 'left' ? leftY : rightY)));
                const isActive = dragging === side;
                return (
                  <g
                    key={side}
                    transform={`translate(${hx}, ${hy})`}
                    style={{ cursor: isActive ? 'grabbing' : 'ns-resize', touchAction: 'none' }}
                    onPointerDown={(e) => {
                      e.currentTarget.setPointerCapture(e.pointerId);
                      setDragging(side);
                    }}
                  >
                    {/* Generous 20px invisible touch ring */}
                    <circle r={20} fill="transparent" />
                    <circle
                      r={isActive ? 11 : 9}
                      fill="var(--color-bg)"
                      stroke="var(--color-accent)"
                      strokeWidth={3}
                    />
                    <circle r={3.5} fill="var(--color-accent)" />
                  </g>
                );
              })}
            </g>

            {/* Hover card or drag hint in top-left of chart */}
            <g transform={`translate(${PAD.left + 12}, ${PAD.top + 8})`}>
              <rect
                width={hoveredHome ? 320 : 216}
                height={hoveredHome ? 40 : 26}
                rx={6}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-border)"
                strokeWidth={1}
                opacity={0.95}
              />
              {hoveredHome ? (
                <>
                  <text x={10} y={16} fontSize={11} fontWeight={600} fill="var(--color-text)">
                    {hoveredHome.label} ({hoveredHome.sizeSqm} m²)
                  </text>
                  <text x={10} y={32} fontSize={10.5} fill="var(--color-text-muted)">
                    Sold: £{hoveredHome.priceK}k · Your line: £
                    {Math.round(predictPrice(slope, intercept, hoveredHome.sizeSqm))}k (off by £
                    {Math.round(
                      Math.abs(predictPrice(slope, intercept, hoveredHome.sizeSqm) - hoveredHome.priceK),
                    )}
                    k)
                  </text>
                </>
              ) : (
                <text x={10} y={17} fontSize={11} fill="var(--color-text-muted)">
                  ↕ Drag the two rings on the line
                </text>
              )}
            </g>
          </svg>
        </div>

        {/* Plain-English controls + rule readout */}
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-12 md:items-center">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 md:col-span-8">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={slopeId} className="font-medium text-[var(--color-text-muted)]">
                  Price per extra m² (slope)
                </label>
                <span className="font-mono text-[var(--color-text)]">+£{slope.toFixed(1)}k / m²</span>
              </div>
              <input
                id={slopeId}
                type="range"
                min={0}
                max={7}
                step={0.1}
                value={slope}
                onChange={(e) => setSlope(e.target.valueAsNumber)}
                className="w-full cursor-pointer accent-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={baseId} className="font-medium text-[var(--color-text-muted)]">
                  Starting baseline (intercept)
                </label>
                <span className="font-mono text-[var(--color-text)]">£{intercept}k</span>
              </div>
              <input
                id={baseId}
                type="range"
                min={0}
                max={450}
                step={5}
                value={intercept}
                onChange={(e) => setIntercept(e.target.valueAsNumber)}
                className="w-full cursor-pointer accent-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2 md:col-span-4">
            <button
              type="button"
              onClick={() => setShowLeastSquares((v) => !v)}
              aria-pressed={showLeastSquares}
              style={
                showLeastSquares
                  ? { backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 15%, transparent)' }
                  : undefined
              }
              className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-2 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                showLeastSquares
                  ? 'border-[var(--color-domain-4)] text-[var(--color-domain-4)]'
                  : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-[var(--color-bg)] hover:bg-[var(--color-accent-hover)]'
              }`}
            >
              {showLeastSquares ? 'Hide least-squares line' : 'Show least-squares line'}
            </button>
            <button
              type="button"
              onClick={() => {
                setSlope(INITIAL_SLOPE);
                setIntercept(INITIAL_INTERCEPT);
                setShowLeastSquares(false);
              }}
              className="min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-2 text-xs text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Reset
            </button>
          </div>
        </div>

        {/* Live plain-English rule summary */}
        <div
          aria-live="polite"
          className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5 text-xs"
        >
          <span className="text-[var(--color-text-muted)]">{reaction}</span>
          <span className="font-mono text-[var(--color-text-subtle)]">
            For a 75 m² flat, your rule guesses <strong className="text-[var(--color-text)]">£{sampleGuess}k</strong>
          </span>
        </div>
      </div>
    </div>
  );
}
