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
const PAD = { top: 24, right: 24, bottom: 48, left: 60 } as const;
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
  Math.max(Y_MIN + 20, Math.min(Y_MAX - 20, Y_MIN + ((PAD.top + PLOT_H - svgY) / PLOT_H) * (Y_MAX - Y_MIN)));

// Mode 2: Used Car Depreciation (curved relationship + negative-price extrapolation trap)
const CAR_DATA = [
  { age: 0,  val: 34 },
  { age: 1,  val: 26 },
  { age: 2,  val: 20.5 },
  { age: 3,  val: 16.5 },
  { age: 4,  val: 13.5 },
  { age: 5,  val: 11.2 },
  { age: 6,  val: 9.8 },
  { age: 7,  val: 8.6 },
  { age: 8,  val: 7.7 },
  { age: 9,  val: 7.0 },
  { age: 10, val: 6.5 },
];

const CX_MIN = 0;
const CX_MAX = 15;
const CY_MIN = -8;
const CY_MAX = 38;
const csx = (age: number) => PAD.left + ((age - CX_MIN) / (CX_MAX - CX_MIN)) * PLOT_W;
const csy = (val: number) => PAD.top + PLOT_H - ((val - CY_MIN) / (CY_MAX - CY_MIN)) * PLOT_H;

// OLS fit for car depreciation on observed ages 0..10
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

  const hasPenthouse = homes.some((h) => h.id === PENTHOUSE_OUTLIER.id);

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
    setHomes((prev) =>
      prev.map((h) => (h.id === draggingId ? { ...h, sizeSqm: sqm, priceK } : h)),
    );
  }

  function handlePointerUp() {
    setDraggingId(null);
  }

  function togglePenthouse() {
    if (hasPenthouse) {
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

  const insightMessage =
    tab === 'curves'
      ? carLinePred < 0
        ? `At age ${carAgeQuery} years, the straight line predicts ${formatGBP(carLinePred)}, claiming you have to PAY someone to take a working car! Look at the residual plot below: the clear U-shape proves a straight line is the wrong tool.`
        : `Even inside years 0–10, look at the residual plot below: errors form a clean U-shape (+ at the ends, − in the middle). That pattern is the classic diagnostic proof that your data is curved.`
      : Math.abs(shift60) <= 5
        ? 'Click empty space to add a home, drag any dot, or drop the Mayfair penthouse to watch one extreme sale bend the line.'
        : showCalmLine
          ? `Standard squared-error line shifted a 60 m² flat by ${shift60 > 0 ? '+' : ''}£${shift60}k (to £${current60}k), while the outlier-calm line stayed near £${calm60}k.`
          : `Whoa! That shift pulled the predicted price of an ordinary 60 m² flat by ${shift60 > 0 ? '+' : ''}£${shift60}k (from £${original60}k to £${current60}k), because squaring one huge miss gives it massive pull.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header with 2 failure-mode tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 5: When Linear Regression Breaks
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setTab('outliers')}
            aria-pressed={tab === 'outliers'}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              tab === 'outliers'
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            1. Extreme Outliers
          </button>
          <button
            type="button"
            onClick={() => setTab('curves')}
            aria-pressed={tab === 'curves'}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              tab === 'curves'
                ? 'bg-[#c45c5c] text-white'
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
            <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
              <svg
                ref={svgRef}
                viewBox={`0 0 ${VBW} ${VBH}`}
                className="block h-auto w-full select-none"
                style={{ cursor: draggingId ? 'grabbing' : 'crosshair' }}
                onClick={handleCanvasClick}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
              >
                {[200, 400, 600, 800].map((t) => (
                  <g key={t}>
                    <line x1={PAD.left} y1={sy(t)} x2={VBW - PAD.right} y2={sy(t)} stroke="var(--color-border-subtle)" strokeWidth={1} />
                    <text x={PAD.left - 10} y={sy(t) + 4} textAnchor="end" fontSize={11} fill="var(--color-text-subtle)">£{t}k</text>
                  </g>
                ))}
                {[40, 60, 80, 100, 120, 140].map((t) => (
                  <g key={t}>
                    <line x1={sx(t)} y1={PAD.top} x2={sx(t)} y2={VBH - PAD.bottom} stroke="var(--color-border-subtle)" strokeWidth={1} opacity={0.55} />
                    <text x={sx(t)} y={VBH - PAD.bottom + 18} textAnchor="middle" fontSize={11} fill="var(--color-text-subtle)">{t} m²</text>
                  </g>
                ))}
                <text x={PAD.left + PLOT_W / 2} y={VBH - 8} textAnchor="middle" fontSize={11} fontWeight={500} fill="var(--color-text-muted)">
                  Floor area (square metres)
                </text>
                <text transform={`translate(16, ${PAD.top + PLOT_H / 2}) rotate(-90)`} textAnchor="middle" fontSize={11} fontWeight={500} fill="var(--color-text-muted)">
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
                      stroke="#4aaa80"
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
                          fill={isCustom ? '#c45c5c' : 'var(--color-text)'}
                          stroke="var(--color-bg)"
                          strokeWidth={2}
                        />
                        {home.id === PENTHOUSE_OUTLIER.id && (
                          <text
                            x={11}
                            y={4}
                            fontSize={10.5}
                            fontWeight={600}
                            fill="#c45c5c"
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

                <g transform={`translate(${VBW - PAD.right - 190}, ${PAD.top + 8})`}>
                  <rect width={182} height={showCalmLine ? 46 : 26} rx={6} fill="var(--color-bg-elevated)" stroke="var(--color-border)" strokeWidth={1} opacity={0.95} />
                  <line x1={10} y1={13} x2={26} y2={13} stroke="var(--color-accent)" strokeWidth={2.75} />
                  <text x={32} y={17} fontSize={10} fill="var(--color-text-muted)">Standard (squared error)</text>
                  {showCalmLine && (
                    <>
                      <line x1={10} y1={33} x2={26} y2={33} stroke="#4aaa80" strokeWidth={2.75} />
                      <text x={32} y={37} fontSize={10} fill="#4aaa80">Outlier-calm line</text>
                    </>
                  )}
                </g>
              </svg>
            </div>

            <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={togglePenthouse}
                  className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] px-4 py-2 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    hasPenthouse
                      ? 'border border-[#c45c5c] bg-[#c45c5c]/15 text-[#c45c5c]'
                      : 'bg-[#c45c5c] text-white hover:opacity-90'
                  }`}
                >
                  {hasPenthouse ? 'Remove Mayfair Studio' : '+ Drop £910k Mayfair Studio'}
                </button>

                <button
                  type="button"
                  onClick={() => setShowCalmLine((v) => !v)}
                  aria-pressed={showCalmLine}
                  className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-4 py-2 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    showCalmLine
                      ? 'border-[#4aaa80] bg-[#4aaa80]/15 text-[#4aaa80]'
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
                className="min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3.5 py-2 text-xs text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
              >
                Reset Homes ({homes.length})
              </button>
            </div>
          </>
        ) : (
          <>
            <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
              <svg viewBox={`0 0 ${VBW} ${VBH}`} className="block h-auto w-full" role="img" aria-label="Used car resale value versus car age showing a straight linear regression line dropping below zero pounds for older cars">
                {/* Extrapolation danger zone (age > 10) */}
                <rect
                  x={csx(10)}
                  y={PAD.top}
                  width={csx(CX_MAX) - csx(10)}
                  height={PLOT_H}
                  fill="#c45c5c"
                  fillOpacity={0.08}
                />
                <text
                  x={(csx(10) + csx(CX_MAX)) / 2}
                  y={PAD.top + 16}
                  textAnchor="middle"
                  fontSize={10}
                  fontWeight={600}
                  fill="#c45c5c"
                >
                  Unseen future (extrapolation)
                </text>

                {/* Negative price region */}
                <rect
                  x={PAD.left}
                  y={csy(0)}
                  width={PLOT_W}
                  height={VBH - PAD.bottom - csy(0)}
                  fill="#c45c5c"
                  fillOpacity={0.07}
                />

                {[0, 10, 20, 30].map((v) => (
                  <g key={v}>
                    <line
                      x1={PAD.left}
                      y1={csy(v)}
                      x2={VBW - PAD.right}
                      y2={csy(v)}
                      stroke={v === 0 ? '#c45c5c' : 'var(--color-border-subtle)'}
                      strokeWidth={v === 0 ? 1.5 : 1}
                      strokeDasharray={v === 0 ? '4 3' : undefined}
                    />
                    <text x={PAD.left - 10} y={csy(v) + 4} textAnchor="end" fontSize={11} fill={v === 0 ? '#c45c5c' : 'var(--color-text-subtle)'}>
                      £{v}k
                    </text>
                  </g>
                ))}
                {[0, 3, 6, 9, 12, 15].map((a) => (
                  <text key={a} x={csx(a)} y={VBH - PAD.bottom + 18} textAnchor="middle" fontSize={11} fill="var(--color-text-subtle)">
                    {a} yr
                  </text>
                ))}
                <text x={PAD.left + PLOT_W / 2} y={VBH - 8} textAnchor="middle" fontSize={11} fill="var(--color-text-muted)">
                  Used car age (years)
                </text>
                <text transform={`translate(16, ${PAD.top + PLOT_H / 2}) rotate(-90)`} textAnchor="middle" fontSize={11} fill="var(--color-text-muted)">
                  Resale value (£k)
                </text>

                {/* True curved depreciation */}
                <path d={carCurvePath} fill="none" stroke="#4aaa80" strokeWidth={2.5} strokeDasharray="6 4" />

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
                  <circle key={d.age} cx={csx(d.age)} cy={csy(d.val)} r={4.5} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth={1.75} />
                ))}

                {/* Interactive query age marker */}
                <line
                  x1={csx(carAgeQuery)}
                  y1={PAD.top}
                  x2={csx(carAgeQuery)}
                  y2={VBH - PAD.bottom}
                  stroke="var(--color-text-subtle)"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
                <circle
                  cx={csx(carAgeQuery)}
                  cy={csy(carLinePred)}
                  r={7}
                  fill={carLinePred < 0 ? '#c45c5c' : 'var(--color-accent)'}
                  stroke="var(--color-bg)"
                  strokeWidth={2}
                />
                <text
                  x={Math.min(VBW - PAD.right - 72, Math.max(PAD.left + 72, csx(carAgeQuery)))}
                  y={csy(carLinePred) - 12}
                  textAnchor="middle"
                  fontSize={11}
                  fontWeight={700}
                  fill={carLinePred < 0 ? '#c45c5c' : 'var(--color-accent-text)'}
                  stroke="var(--color-bg)"
                  strokeWidth={3}
                  paintOrder="stroke"
                >
                  Line predicts {formatGBP(carLinePred)}
                </text>
              </svg>
            </div>

            {/* Synced Residual Diagnostic Plot (Actual − Predicted): U-shape exposes non-linearity */}
            <div className="mt-3 overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
              <svg viewBox={`0 0 ${VBW} 118`} className="block h-auto w-full" role="img" aria-label="Residual plot showing a distinct U-shaped error pattern around zero, diagnosing a curved non-linear relationship">
                <text x={PAD.left} y={16} fontSize={10} fontWeight={600} fill="var(--color-text-muted)">
                  Residual Diagnostic (Actual − Predicted): a U-shape means the true trend is curved
                </text>
                {/* Zero baseline */}
                <line x1={PAD.left} y1={66} x2={VBW - PAD.right} y2={66} stroke="var(--color-border)" strokeDasharray="4 3" strokeWidth={1.2} />
                <text x={PAD.left - 8} y={70} textAnchor="end" fontSize={9.5} fill="var(--color-text-subtle)">£0k</text>
                <text x={PAD.left - 8} y={36} textAnchor="end" fontSize={9} fill="var(--color-text-subtle)">+£8k</text>
                <text x={PAD.left - 8} y={102} textAnchor="end" fontSize={9} fill="var(--color-text-subtle)">-£8k</text>

                {/* Residual stems & dots */}
                {CAR_DATA.map((d) => {
                  const pred = CAR_FIT.intercept + CAR_FIT.slope * d.age;
                  const resid = d.val - pred; // ranges roughly -4 to +8
                  const ry = Math.max(28, Math.min(104, 66 - resid * 4.5));
                  const rx = csx(d.age);
                  return (
                    <g key={`res-${d.age}`}>
                      <line x1={rx} y1={66} x2={rx} y2={ry} stroke="#d4904a" strokeWidth={1.5} opacity={0.7} />
                      <circle cx={rx} cy={ry} r={4} fill="#d4904a" stroke="var(--color-bg)" strokeWidth={1.5} />
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="mt-4">
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={carSliderId} className="font-medium text-[var(--color-text-muted)]">
                  Ask the straight line to guess resale value at car age:
                </label>
                <span className="font-mono text-[var(--color-text)]">{carAgeQuery} years old</span>
              </div>
              <input
                id={carSliderId}
                type="range"
                min={0}
                max={15}
                step={1}
                value={carAgeQuery}
                onChange={(e) => setCarAgeQuery(e.target.valueAsNumber)}
                className="w-full cursor-pointer accent-[#c45c5c]"
              />
            </div>
          </>
        )}

        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5 text-xs text-[var(--color-text-muted)]"
        >
          {insightMessage}
        </div>
      </div>
    </div>
  );
}
