import { useId, useMemo, useRef, useState } from 'react';
import {
  LONDON_HOMES,
  PENTHOUSE_OUTLIER,
  fitOLS,
  fitRobust,
  predictPrice,
  type HomePoint,
} from '@lib/utils/linearRegression';

const VBW = 640;
const VBH = 360;
const PAD = { top: 24, right: 30, bottom: 48, left: 78 } as const;
const PLOT_W = VBW - PAD.left - PAD.right;
const PLOT_H = VBH - PAD.top - PAD.bottom;

// Mode 1: London Homes (outliers)
const X_MIN = 25;
const X_MAX = 145;
const Y_MIN = 150;
const Y_MAX = 960;

const sx = (sqm: number) => PAD.left + ((sqm - X_MIN) / (X_MAX - X_MIN)) * PLOT_W;
const sy = (priceK: number) => PAD.top + PLOT_H - ((priceK - Y_MIN) / (Y_MAX - Y_MIN)) * PLOT_H;
const invX = (svgX: number) =>
  Math.max(X_MIN + 4, Math.min(X_MAX - 4, X_MIN + ((svgX - PAD.left) / PLOT_W) * (X_MAX - X_MIN)));
const invY = (svgY: number) =>
  Math.max(
    Y_MIN + 20,
    Math.min(Y_MAX - 20, Y_MIN + ((PAD.top + PLOT_H - svgY) / PLOT_H) * (Y_MAX - Y_MIN)),
  );

// Mode 2: Used Car Depreciation (curved relationship + negative-price extrapolation trap)
const CAR_DATA = [
  { age: 0, val: 34 },
  { age: 1, val: 26 },
  { age: 2, val: 20.5 },
  { age: 3, val: 16.5 },
  { age: 4, val: 13.5 },
  { age: 5, val: 11.2 },
  { age: 6, val: 9.8 },
  { age: 7, val: 8.6 },
  { age: 8, val: 7.7 },
  { age: 9, val: 7.0 },
  { age: 10, val: 6.5 },
];

const CX_MIN = 0;
const CX_MAX = 15;
// Fit both plots on the same age axis. The line reaches −£10k at age 15.
const RESIDUAL_ZERO = VBH - PAD.bottom - 36;
const CAR_PLOT_H = RESIDUAL_ZERO - 72 - PAD.top;
const CY_MIN = -13;
const CY_MAX = 38;
const csx = (age: number) => PAD.left + ((age - CX_MIN) / (CX_MAX - CX_MIN)) * PLOT_W;
const csy = (val: number) => PAD.top + ((CY_MAX - val) / (CY_MAX - CY_MIN)) * CAR_PLOT_H;
const residualY = (value: number) => RESIDUAL_ZERO - value * 4.5;

// OLS fit for car depreciation on observed ages 0 to 10
const CAR_FIT = (() => {
  const n = CAR_DATA.length;
  const mx = CAR_DATA.reduce((s, d) => s + d.age, 0) / n;
  const my = CAR_DATA.reduce((s, d) => s + d.val, 0) / n;
  let num = 0;
  let den = 0;
  for (const d of CAR_DATA) {
    num += (d.age - mx) * (d.val - my);
    den += (d.age - mx) ** 2;
  }
  const slope = num / den;
  const intercept = my - slope * mx;
  return { slope, intercept };
})();

export function OutlierSandboxLab() {
  const [tab, setTab] = useState<'outliers' | 'curves'>('outliers');
  const [homes, setHomes] = useState<HomePoint[]>(() => [...LONDON_HOMES]);
  const [showCalmLine, setShowCalmLine] = useState(false);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [customCount, setCustomCount] = useState(0);
  const [carAgeQuery, setCarAgeQuery] = useState(14);

  const svgRef = useRef<SVGSVGElement>(null);
  const clipId = useId();
  const carSliderId = useId();
  const didDragRef = useRef(false);

  const baselineFit = useMemo(() => fitOLS(LONDON_HOMES), []);
  const olsFit = useMemo(() => fitOLS(homes), [homes]);
  const calmFit = useMemo(() => fitRobust(homes), [homes]);

  const hasMayfairStudio = homes.some((h) => h.id === PENTHOUSE_OUTLIER.id);

  function toSvgCoords(clientX: number, clientY: number) {
    const svg = svgRef.current;
    if (!svg) return { x: 0, y: 0 };
    const rect = svg.getBoundingClientRect();
    return {
      x: ((clientX - rect.left) / rect.width) * VBW,
      y: ((clientY - rect.top) / rect.height) * VBH,
    };
  }

  function handleCanvasClick(e: React.MouseEvent<SVGSVGElement>) {
    if (tab !== 'outliers') return;
    if (didDragRef.current) {
      didDragRef.current = false;
      return;
    }
    const { x, y } = toSvgCoords(e.clientX, e.clientY);
    if (x < PAD.left || x > VBW - PAD.right || y < PAD.top || y > VBH - PAD.bottom) return;
    if (homes.length >= 24) return;

    const sqm = Math.round(invX(x));
    const priceK = Math.round(invY(y));
    const nextNum = customCount + 1;
    setCustomCount(nextNum);
    setHomes((prev) => [
      ...prev,
      {
        id: `custom-${nextNum}`,
        label: `Added home #${nextNum}`,
        sizeSqm: sqm,
        priceK,
        isOutlier: true,
      },
    ]);
  }

  function handlePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    if (!draggingId) return;
    didDragRef.current = true;
    const { x, y } = toSvgCoords(e.clientX, e.clientY);
    const sqm = Math.round(invX(x));
    const priceK = Math.round(invY(y));
    setHomes((prev) => prev.map((h) => (h.id === draggingId ? { ...h, sizeSqm: sqm, priceK } : h)));
  }

  function handlePointerUp() {
    setDraggingId(null);
  }

  function toggleMayfairStudio() {
    if (hasMayfairStudio) {
      setHomes((prev) => prev.filter((h) => h.id !== PENTHOUSE_OUTLIER.id));
    } else {
      setHomes((prev) => [...prev, PENTHOUSE_OUTLIER]);
    }
  }

  const original60 = Math.round(predictPrice(baselineFit.slope, baselineFit.intercept, 60));
  const current60 = Math.round(predictPrice(olsFit.slope, olsFit.intercept, 60));
  const calm60 = Math.round(predictPrice(calmFit.slope, calmFit.intercept, 60));
  const shift60 = current60 - original60;

  const carLinePred = CAR_FIT.intercept + CAR_FIT.slope * carAgeQuery;
  const carTrueCurve = (a: number) => 5 + 29 * Math.exp(-0.28 * a);
  const carCurvePath = Array.from({ length: 61 }, (_, i) => {
    const a = (i / 60) * CX_MAX;
    return `${i === 0 ? 'M' : 'L'} ${csx(a).toFixed(1)},${csy(carTrueCurve(a)).toFixed(1)}`;
  }).join(' ');

  const formatGBP = (v: number) => `${v < 0 ? '-' : ''}£${Math.abs(v).toFixed(1)}k`;

  const shiftLabel = `${shift60 > 0 ? '+' : shift60 < 0 ? '−' : ''}£${Math.abs(shift60)}k`;
  const insightMessage =
    tab === 'curves'
      ? carLinePred < 0
        ? `At age ${carAgeQuery}, the line predicts ${formatGBP(carLinePred)}. The training examples stop at age 10. Even there, the U-shaped residuals signal a poor fit.`
        : 'The line underestimates prices at both ends of the observed range and overestimates them in the middle. This U-shaped pattern suggests a curve.'
      : showCalmLine
        ? `For 60 m², the squared-error line predicts £${current60}k (${shiftLabel} from the original). The outlier-calm line predicts £${calm60}k.`
        : Math.abs(shift60) <= 5
          ? `The line predicts £${current60}k for 60 m². How much could one unusual sale change that estimate?`
          : `For 60 m², the estimate changed from £${original60}k to £${current60}k (${shiftLabel}). Squaring the errors gives large misses extra influence.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header with 2 failure-mode tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-6)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Lab 5 · When the line fails
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setTab('outliers')}
            aria-pressed={tab === 'outliers'}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
              tab === 'outliers'
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Extreme Outliers
          </button>
          <button
            type="button"
            onClick={() => setTab('curves')}
            aria-pressed={tab === 'curves'}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
              tab === 'curves'
                ? 'bg-[var(--color-domain-6)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            2. Curved Data &amp; Extrapolation
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {tab === 'outliers' ? (
          <>
            {/* Helpful inline interaction hint for beginners */}
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--color-text-muted)]">
              <span>
                <strong className="text-[var(--color-text)]">Try it:</strong> Drop the £910k Mayfair
                studio below, drag any dot up or down, or click empty space to watch the line tilt.
              </span>
            </div>

            <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
              <svg
                ref={svgRef}
                viewBox={`0 0 ${VBW} ${VBH}`}
                className="mx-auto block w-full max-w-[46rem] max-sm:[&_text]:text-[18px] select-none"
                style={{ cursor: draggingId ? 'grabbing' : 'crosshair' }}
                role="img"
                aria-label="Interactive scatter plot of London homes where adding or dragging an extreme outlier pulls the standard linear regression line off course"
                onClick={handleCanvasClick}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
              >
                {[200, 400, 600, 800].map((t) => (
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
                      {t}
                    </text>
                  </g>
                ))}
                {[40, 60, 80, 100, 120, 140].map((t) => (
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

                <defs>
                  <clipPath id={`outlier-clip-${clipId}`}>
                    <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} />
                  </clipPath>
                </defs>

                <g clipPath={`url(#outlier-clip-${clipId})`}>
                  {Math.abs(shift60) > 4 && (
                    <line
                      x1={sx(X_MIN)}
                      y1={sy(predictPrice(baselineFit.slope, baselineFit.intercept, X_MIN))}
                      x2={sx(X_MAX)}
                      y2={sy(predictPrice(baselineFit.slope, baselineFit.intercept, X_MAX))}
                      stroke="var(--color-text-subtle)"
                      strokeWidth={1.5}
                      strokeDasharray="4 4"
                      opacity={0.55}
                    />
                  )}

                  {showCalmLine && (
                    <line
                      x1={sx(X_MIN)}
                      y1={sy(predictPrice(calmFit.slope, calmFit.intercept, X_MIN))}
                      x2={sx(X_MAX)}
                      y2={sy(predictPrice(calmFit.slope, calmFit.intercept, X_MAX))}
                      stroke="var(--color-domain-4)"
                      strokeWidth={2.75}
                      strokeLinecap="round"
                    />
                  )}

                  <line
                    x1={sx(X_MIN)}
                    y1={sy(predictPrice(olsFit.slope, olsFit.intercept, X_MIN))}
                    x2={sx(X_MAX)}
                    y2={sy(predictPrice(olsFit.slope, olsFit.intercept, X_MAX))}
                    stroke="var(--color-accent)"
                    strokeWidth={3}
                    strokeLinecap="round"
                  />

                  {homes.map((home) => {
                    const isCustom = Boolean(home.isOutlier);
                    return (
                      <g
                        key={home.id}
                        transform={`translate(${sx(home.sizeSqm)}, ${sy(home.priceK)})`}
                        style={{ cursor: 'grab', touchAction: 'none' }}
                        onPointerDown={(e) => {
                          e.stopPropagation();
                          e.currentTarget.setPointerCapture(e.pointerId);
                          didDragRef.current = false;
                          setDraggingId(home.id);
                        }}
                      >
                        <circle r={14} fill="transparent" />
                        <circle
                          r={isCustom ? 7.5 : 5.5}
                          fill={isCustom ? 'var(--color-domain-6)' : 'var(--color-text)'}
                          stroke="var(--color-bg)"
                          strokeWidth={2}
                        />
                        {home.id === PENTHOUSE_OUTLIER.id && (
                          <text
                            x={home.sizeSqm > 110 ? -11 : 11}
                            textAnchor={home.sizeSqm > 110 ? 'end' : 'start'}
                            y={4}
                            fontSize={10.5}
                            fontWeight={600}
                            fill="var(--color-domain-6)"
                            stroke="var(--color-bg)"
                            strokeWidth={3}
                            paintOrder="stroke"
                          >
                            £{home.priceK}k Mayfair studio
                          </text>
                        )}
                      </g>
                    );
                  })}
                </g>

                <g
                  pointerEvents="none"
                  transform={`translate(${VBW - PAD.right - 190}, ${PAD.top + 8})`}
                >
                  <rect
                    width={182}
                    height={showCalmLine ? 46 : 26}
                    rx={6}
                    fill="var(--color-bg-elevated)"
                    stroke="var(--color-border)"
                    strokeWidth={1}
                    opacity={0.95}
                  />
                  <line
                    x1={10}
                    y1={13}
                    x2={26}
                    y2={13}
                    stroke="var(--color-accent)"
                    strokeWidth={2.75}
                  />
                  <text x={32} y={17} fontSize={10} fill="var(--color-text-muted)">
                    Squared error
                  </text>
                  {showCalmLine && (
                    <>
                      <line
                        x1={10}
                        y1={33}
                        x2={26}
                        y2={33}
                        stroke="var(--color-domain-4)"
                        strokeWidth={2.75}
                      />
                      <text x={32} y={37} fontSize={10} fill="var(--color-domain-4)">
                        Outlier-calm line
                      </text>
                    </>
                  )}
                </g>
              </svg>
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={toggleMayfairStudio}
                  aria-pressed={hasMayfairStudio}
                  style={
                    hasMayfairStudio
                      ? {
                          backgroundColor:
                            'color-mix(in srgb, var(--color-domain-6) 15%, transparent)',
                        }
                      : undefined
                  }
                  className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] px-4 py-2 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    hasMayfairStudio
                      ? 'border border-[var(--color-domain-6)] text-[var(--color-domain-6)]'
                      : 'bg-[var(--color-domain-6)] text-white hover:opacity-90'
                  }`}
                >
                  {hasMayfairStudio ? 'Remove Mayfair Studio' : '+ Drop £910k Mayfair Studio'}
                </button>

                <button
                  type="button"
                  onClick={() => setShowCalmLine((v) => !v)}
                  aria-pressed={showCalmLine}
                  style={
                    showCalmLine
                      ? {
                          backgroundColor:
                            'color-mix(in srgb, var(--color-domain-4) 15%, transparent)',
                        }
                      : undefined
                  }
                  className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-4 py-2 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    showCalmLine
                      ? 'border-[var(--color-domain-4)] text-[var(--color-domain-4)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  {showCalmLine ? '✓ Outlier-Calm Line Shown' : 'Compare Outlier-Calm Line'}
                </button>
              </div>

              <button
                type="button"
                onClick={() => {
                  setHomes([...LONDON_HOMES]);
                  setShowCalmLine(false);
                  setCustomCount(0);
                }}
                className="min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-2 text-xs text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                Reset Homes ({homes.length})
              </button>
            </div>
          </>
        ) : (
          <>
            {/* Explicit legend for Tab 2 curves, fit, and residuals */}
            <div className="mb-2.5 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-muted)]">
              <span className="inline-flex items-center gap-1.5 font-medium text-[var(--color-domain-4)]">
                <span
                  className="inline-block h-0 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]"
                  aria-hidden="true"
                />
                Depreciation curve
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-accent)]"
                  aria-hidden="true"
                />
                Linear fit
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-text)]"
                  aria-hidden="true"
                />
                Observed cars (0 to 10 yr)
              </span>
              <span className="inline-flex items-center gap-1.5 text-[var(--color-domain-5)]">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)]"
                  aria-hidden="true"
                />
                Residuals
              </span>
            </div>

            <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
              <svg
                viewBox={`0 0 ${VBW} ${VBH}`}
                className="mx-auto block w-full max-w-[46rem] max-sm:[&_text]:text-[18px]"
                role="img"
                aria-label="Used car resale prices and residuals by age. The fitted line drops below zero beyond the observed ages. The residuals form a U."
              >
                {/* Extrapolation danger zone (age > 10) */}
                <rect
                  x={csx(10)}
                  y={PAD.top}
                  width={csx(CX_MAX) - csx(10)}
                  height={CAR_PLOT_H}
                  fill="var(--color-domain-6)"
                  fillOpacity={0.08}
                />
                <text
                  x={(csx(10) + csx(CX_MAX)) / 2}
                  y={PAD.top + 16}
                  textAnchor="middle"
                  fontSize={10}
                  fontWeight={600}
                  fill="var(--color-domain-6)"
                >
                  Extrapolation
                </text>

                {/* Negative price region */}
                <rect
                  x={PAD.left}
                  y={csy(0)}
                  width={PLOT_W}
                  height={PAD.top + CAR_PLOT_H - csy(0)}
                  fill="var(--color-domain-6)"
                  fillOpacity={0.07}
                />

                {[-10, 0, 10, 20, 30].map((v) => (
                  <g key={v}>
                    <line
                      x1={PAD.left}
                      y1={csy(v)}
                      x2={VBW - PAD.right}
                      y2={csy(v)}
                      stroke={v === 0 ? 'var(--color-domain-6)' : 'var(--color-border-subtle)'}
                      strokeWidth={v === 0 ? 1.5 : 1}
                      strokeDasharray={v === 0 ? '4 3' : undefined}
                    />
                    <text
                      x={PAD.left - 10}
                      y={csy(v) + 4}
                      textAnchor="end"
                      fontSize={11}
                      fill={v === 0 ? 'var(--color-domain-6)' : 'var(--color-text-subtle)'}
                    >
                      {v < 0 ? '−' : ''}
                      {Math.abs(v)}
                    </text>
                  </g>
                ))}
                {[0, 3, 6, 9, 12, 15].map((a) => (
                  <text
                    key={a}
                    x={csx(a)}
                    y={VBH - PAD.bottom + 18}
                    textAnchor="middle"
                    fontSize={11}
                    fill="var(--color-text-subtle)"
                  >
                    {a} yr
                  </text>
                ))}
                <text
                  x={PAD.left + PLOT_W / 2}
                  y={VBH - 8}
                  textAnchor="middle"
                  fontSize={11}
                  fontWeight={500}
                  fill="var(--color-text-muted)"
                >
                  Used car age (years)
                </text>
                <text
                  transform={`translate(16, ${PAD.top + CAR_PLOT_H / 2}) rotate(-90)`}
                  textAnchor="middle"
                  fontSize={11}
                  fontWeight={500}
                  fill="var(--color-text-muted)"
                >
                  Resale value (£k)
                </text>

                {/* True curved depreciation */}
                <path
                  d={carCurvePath}
                  fill="none"
                  stroke="var(--color-domain-4)"
                  strokeWidth={2.5}
                  strokeDasharray="6 4"
                />

                {/* Straight linear regression line */}
                <line
                  x1={csx(0)}
                  y1={csy(CAR_FIT.intercept)}
                  x2={csx(CX_MAX)}
                  y2={csy(CAR_FIT.intercept + CAR_FIT.slope * CX_MAX)}
                  stroke="var(--color-accent)"
                  strokeWidth={2.75}
                />

                {/* Observed car points */}
                {CAR_DATA.map((d) => (
                  <circle
                    key={d.age}
                    cx={csx(d.age)}
                    cy={csy(d.val)}
                    r={4.5}
                    fill="var(--color-text)"
                    stroke="var(--color-bg)"
                    strokeWidth={1.75}
                  />
                ))}

                {/* Interactive query age marker */}
                <line
                  x1={csx(carAgeQuery)}
                  y1={PAD.top}
                  x2={csx(carAgeQuery)}
                  y2={PAD.top + CAR_PLOT_H}
                  stroke="var(--color-text-subtle)"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
                <circle
                  cx={csx(carAgeQuery)}
                  cy={csy(carLinePred)}
                  r={7}
                  fill={carLinePred < 0 ? 'var(--color-domain-6)' : 'var(--color-accent)'}
                  stroke="var(--color-bg)"
                  strokeWidth={2}
                />
                <text
                  x={PAD.left}
                  y={16}
                  fontSize={12}
                  fontWeight={600}
                  fill={carLinePred < 0 ? 'var(--color-domain-6)' : 'var(--color-accent-text)'}
                >
                  Line at age {carAgeQuery} · {formatGBP(carLinePred)}
                </text>

                {/* Align residuals with the same ages in the price plot above. */}
                <text
                  x={PAD.left}
                  y={RESIDUAL_ZERO - 50}
                  fontSize={12}
                  fontWeight={600}
                  fill="var(--color-text-muted)"
                >
                  Residuals · actual price minus prediction
                </text>
                <line
                  x1={PAD.left}
                  y1={RESIDUAL_ZERO}
                  x2={VBW - PAD.right}
                  y2={RESIDUAL_ZERO}
                  stroke="var(--color-border)"
                  strokeDasharray="4 3"
                  strokeWidth={1.2}
                />
                {[-8, 0, 8].map((value) => (
                  <text
                    key={value}
                    x={PAD.left - 8}
                    y={residualY(value) + 4}
                    textAnchor="end"
                    fontSize={11}
                    fill="var(--color-text-subtle)"
                  >
                    {value < 0 ? '−' : value > 0 ? '+' : ''}£{Math.abs(value)}k
                  </text>
                ))}

                {/* Residual stems & dots */}
                {CAR_DATA.map((d) => {
                  const pred = CAR_FIT.intercept + CAR_FIT.slope * d.age;
                  const resid = d.val - pred; // ranges roughly -4 to +8
                  const ry = residualY(resid);
                  const rx = csx(d.age);
                  return (
                    <g key={`res-${d.age}`}>
                      <line
                        x1={rx}
                        y1={RESIDUAL_ZERO}
                        x2={rx}
                        y2={ry}
                        stroke="var(--color-domain-5)"
                        strokeWidth={1.5}
                        opacity={0.7}
                      />
                      <circle
                        cx={rx}
                        cy={ry}
                        r={4}
                        fill="var(--color-domain-5)"
                        stroke="var(--color-bg)"
                        strokeWidth={1.5}
                      />
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="mt-4">
              <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
                <label htmlFor={carSliderId} className="font-medium text-[var(--color-text-muted)]">
                  Car age
                </label>
                <span className="font-mono text-[var(--color-text)]">
                  {carAgeQuery} {carAgeQuery === 1 ? 'year' : 'years'} · {formatGBP(carLinePred)}
                </span>
              </div>
              <input
                id={carSliderId}
                type="range"
                min={0}
                max={15}
                step={1}
                value={carAgeQuery}
                aria-valuetext={`${carAgeQuery} ${carAgeQuery === 1 ? 'year' : 'years'}, predicted price ${formatGBP(carLinePred)}`}
                onChange={(e) => setCarAgeQuery(e.target.valueAsNumber)}
                className="block h-5 w-full cursor-pointer accent-[var(--color-domain-6)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              />
            </div>
          </>
        )}

        <div
          aria-live="polite"
          className="mt-4 content-center lg:min-h-[54px] rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5 text-xs text-[var(--color-text-muted)]"
        >
          {insightMessage}
        </div>
      </div>
    </div>
  );
}
