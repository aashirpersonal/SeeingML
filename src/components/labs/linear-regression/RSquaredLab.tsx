import { useId, useMemo, useState } from 'react';
import { LONDON_HOMES, fitOLS, predictPrice, type HomePoint } from '@lib/utils/linearRegression';

const VBW = 640;
const VBH = 330;
const PAD = { top: 24, right: 24, bottom: 44, left: 64 } as const;
const PLOT_W = VBW - PAD.left - PAD.right;
const PLOT_H = VBH - PAD.top - PAD.bottom;

const X_MIN = 25;
const X_MAX = 145;
const Y_MIN = 120;
const Y_MAX = 780;

const sx = (x: number) => PAD.left + ((x - X_MIN) / (X_MAX - X_MIN)) * PLOT_W;
const sy = (y: number) => PAD.top + PLOT_H - ((y - Y_MIN) / (Y_MAX - Y_MIN)) * PLOT_H;

// Deterministic per-home noise offsets so dragging "Market messiness" smoothly
// scatters homes around the trend without jittering randomly on re-render.
const NOISE_SIGNS = [-1, 0.8, 1.1, -0.9, 1.25, -1.15, 0.95, -1.2, 0.85, -0.7];

export function RSquaredLab() {
  const [messiness, setMessiness] = useState(0.2); // 0 = super clean, 1 = very noisy
  // Start on the lazy average baseline so switching to Linear Regression triggers an immediate visual shrink.
  const [viewMode, setViewMode] = useState<'line' | 'average'>('average');

  const sliderId = useId();
  const clipId = useId();

  // Generate smoothly scattered London homes from the base trend + deterministic noise
  const homes: HomePoint[] = useMemo(() => {
    const baseFit = fitOLS(LONDON_HOMES);
    return LONDON_HOMES.map((h, i) => {
      const ideal = predictPrice(baseFit.slope, baseFit.intercept, h.sizeSqm);
      const naturalDiff = h.priceK - ideal;
      const extraNoise = NOISE_SIGNS[i] * messiness * 155;
      const priceK = Math.max(150, Math.min(755, Math.round(ideal + naturalDiff * 0.4 + extraNoise)));
      return { ...h, priceK };
    });
  }, [messiness]);

  const stats = useMemo(() => {
    const fit = fitOLS(homes);
    const meanY = homes.reduce((s, h) => s + h.priceK, 0) / homes.length;
    const ssTot = homes.reduce((s, h) => s + (h.priceK - meanY) ** 2, 0);
    const ssRes = homes.reduce(
      (s, h) => s + (h.priceK - predictPrice(fit.slope, fit.intercept, h.sizeSqm)) ** 2,
      0,
    );
    const r2 = ssTot > 1e-6 ? Math.max(0, 1 - ssRes / ssTot) : 1;
    return { fit, meanY, ssTot, ssRes, r2 };
  }, [homes]);

  const pctExplained = Math.round(stats.r2 * 100);
  const verdict =
    viewMode === 'average'
      ? `Viewing the lazy baseline: blindly guessing £${Math.round(stats.meanY)}k for every home creates large amber mistake squares. Click "Use Linear Regression" to see ${pctExplained}% of that mistake area disappear (R² = ${stats.r2.toFixed(2)}).`
      : pctExplained >= 85
        ? `Strong fit (R² = ${stats.r2.toFixed(2)}): floor area alone erases ${pctExplained}% of the squared mistake area compared to guessing the £${Math.round(stats.meanY)}k average.`
        : pctExplained >= 55
          ? `Moderate fit (R² = ${stats.r2.toFixed(2)}): floor area erases ${pctExplained}% of the mistake area, while hidden clues drive the remaining ${100 - pctExplained}%.`
          : `Weak fit (R² = ${stats.r2.toFixed(2)}): prices are so scattered that the line only erases ${pctExplained}% of the mistake area. Floor area alone is not enough here.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: How Good Is the Fit? (R² Visualized)
          </span>
        </div>

        {/* Toggle: Average Guess vs Linear Regression Line */}
        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setViewMode('average')}
            aria-pressed={viewMode === 'average'}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
              viewMode === 'average'
                ? 'bg-[var(--color-domain-5)] text-[var(--color-bg)]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Just Guess Average (£{Math.round(stats.meanY)}k)
          </button>
          <button
            type="button"
            onClick={() => setViewMode('line')}
            aria-pressed={viewMode === 'line'}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
              viewMode === 'line'
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Use Linear Regression
          </button>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {/* R² visual meter */}
        <div className="mb-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
            <span className="font-medium text-[var(--color-text-muted)]">
              Mistake area erased by using floor area instead of the plain average:
            </span>
            <span className="font-mono text-sm font-bold text-[var(--color-domain-4)]">
              R² = {stats.r2.toFixed(2)} ({pctExplained}%)
            </span>
          </div>
          <div className="mt-2 h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
            <div
              className="h-full rounded-full bg-[var(--color-domain-4)] transition-all duration-200"
              style={{ width: `${pctExplained}%` }}
            />
          </div>
        </div>

        {/* Chart legend */}
        <div className="mb-2.5 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
            Flat average guess (£{Math.round(stats.meanY)}k)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            Linear regression line
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-2.5 w-2.5 rounded-[2px] border"
              style={{
                borderColor: viewMode === 'average' ? 'var(--color-domain-5)' : 'var(--color-accent)',
                backgroundColor:
                  viewMode === 'average'
                    ? 'color-mix(in srgb, var(--color-domain-5) 22%, transparent)'
                    : 'color-mix(in srgb, var(--color-accent) 22%, transparent)',
              }}
              aria-hidden="true"
            />
            {viewMode === 'average' ? 'Average-guess mistake squares' : 'Regression mistake squares'}
          </span>
        </div>

        {/* Chart */}
        <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]">
          <svg
            viewBox={`0 0 ${VBW} ${VBH}`}
            className="block h-auto w-full"
            role="img"
            aria-label="Comparison of squared mistakes between guessing the flat average price and using linear regression"
          >
            {[200, 350, 500, 650].map((t) => (
              <g key={t}>
                <line x1={PAD.left} y1={sy(t)} x2={VBW - PAD.right} y2={sy(t)} stroke="var(--color-border-subtle)" strokeWidth={1} />
                <text x={PAD.left - 10} y={sy(t) + 4} textAnchor="end" fontSize={11} fill="var(--color-text-subtle)">£{t}k</text>
              </g>
            ))}
            {[40, 60, 80, 100, 120, 140].map((t) => (
              <text key={t} x={sx(t)} y={VBH - PAD.bottom + 18} textAnchor="middle" fontSize={11} fill="var(--color-text-subtle)">{t} m²</text>
            ))}
            <text x={PAD.left + PLOT_W / 2} y={VBH - 8} textAnchor="middle" fontSize={11} fontWeight={500} fill="var(--color-text-muted)">
              Floor area (m²)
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
              <clipPath id={`r2-clip-${clipId}`}>
                <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} />
              </clipPath>
            </defs>

            <g clipPath={`url(#r2-clip-${clipId})`}>
              {/* Squared error boxes for active comparison mode */}
              {homes.map((home) => {
                const px = sx(home.sizeSqm);
                const py = sy(home.priceK);
                const refPrice =
                  viewMode === 'average'
                    ? stats.meanY
                    : predictPrice(stats.fit.slope, stats.fit.intercept, home.sizeSqm);
                const refY = sy(refPrice);
                const side = Math.abs(refY - py);
                const topY = Math.min(py, refY);
                const boxLeft = home.sizeSqm > 102 ? px - side : px;
                const sqColor = viewMode === 'average' ? 'var(--color-domain-5)' : 'var(--color-accent)';

                return (
                  <g key={home.id}>
                    {side > 1.5 && (
                      <rect
                        x={boxLeft}
                        y={topY}
                        width={side}
                        height={side}
                        fill={sqColor}
                        fillOpacity={viewMode === 'average' ? 0.14 : 0.18}
                        stroke={sqColor}
                        strokeOpacity={0.55}
                        strokeWidth={1}
                      />
                    )}
                    <line x1={px} y1={py} x2={px} y2={refY} stroke={sqColor} strokeWidth={1.5} strokeDasharray="3 2.5" />
                  </g>
                );
              })}

              {/* Average horizontal line */}
              <line
                x1={sx(X_MIN)}
                y1={sy(stats.meanY)}
                x2={sx(X_MAX)}
                y2={sy(stats.meanY)}
                stroke="var(--color-domain-5)"
                strokeWidth={viewMode === 'average' ? 3 : 1.5}
                strokeDasharray={viewMode === 'average' ? undefined : '5 4'}
                opacity={viewMode === 'average' ? 1 : 0.5}
              />

              {/* Fitted regression line */}
              <line
                x1={sx(X_MIN)}
                y1={sy(predictPrice(stats.fit.slope, stats.fit.intercept, X_MIN))}
                x2={sx(X_MAX)}
                y2={sy(predictPrice(stats.fit.slope, stats.fit.intercept, X_MAX))}
                stroke="var(--color-accent)"
                strokeWidth={viewMode === 'line' ? 3 : 1.5}
                opacity={viewMode === 'line' ? 1 : 0.35}
                strokeLinecap="round"
              />

              {/* Home dots */}
              {homes.map((home) => (
                <circle
                  key={`pt-${home.id}`}
                  cx={sx(home.sizeSqm)}
                  cy={sy(home.priceK)}
                  r={5}
                  fill="var(--color-text)"
                  stroke="var(--color-bg)"
                  strokeWidth={2}
                />
              ))}
            </g>
          </svg>
        </div>

        {/* Noise slider */}
        <div className="mt-4">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text-muted)]">
              How messy / unpredictable is the housing market?
            </label>
            <span className="font-mono text-[var(--color-text)]">
              {messiness <= 0.25 ? 'Very tidy' : messiness <= 0.65 ? 'Mixed real market' : 'Very noisy'}
            </span>
          </div>
          <input
            id={sliderId}
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={messiness}
            onChange={(e) => setMessiness(e.target.valueAsNumber)}
            className="w-full cursor-pointer accent-[var(--color-accent)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
          />
        </div>

        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-2.5 text-xs text-[var(--color-text-muted)]"
        >
          {verdict}
        </div>
      </div>
    </div>
  );
}
