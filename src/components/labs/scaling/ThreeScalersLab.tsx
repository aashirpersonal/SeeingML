import { useMemo, useState } from 'react';
import { computeSummary } from '@lib/utils/descriptiveStats';

type ScalerId = 'minmax' | 'zscore' | 'robust';

const BASE_WORKERS = [28, 33, 36, 40, 44, 48, 52, 56, 61, 66];
const CEO_OUTLIER = 520;

const W = 680;
const H = 192;
const PAD = { top: 34, right: 34, bottom: 44, left: 34 };
const PW = W - PAD.left - PAD.right;

// Fixed comparable model windows so dots genuinely move and spread apart!
const WINDOWS: Record<
  ScalerId,
  { min: number; max: number; ticks: readonly number[]; axisTitle: string }
> = {
  minmax: {
    min: 0,
    max: 1,
    ticks: [0, 0.25, 0.5, 0.75, 1],
    axisTitle: 'Fixed Model Window: 0 to 1 (Min-Max Normalized)',
  },
  zscore: {
    min: -2,
    max: 4,
    ticks: [-2, -1, 0, 1, 2, 3, 4],
    axisTitle: 'Fixed Model Window: -2 to +4 (Standard Deviations from Average)',
  },
  robust: {
    min: -2,
    max: 4,
    ticks: [-2, -1, 0, 1, 2, 3, 4],
    axisTitle: 'Fixed Model Window: -2 to +4 (Middle-Half Spreads from Median)',
  },
};

function transformValues(values: readonly number[], scaler: ScalerId) {
  const s = computeSummary(values);
  const vals = values.map((v) => {
    if (scaler === 'minmax') return Number(((v - s.min) / Math.max(1e-6, s.max - s.min)).toFixed(3));
    if (scaler === 'zscore') return Number(((v - s.mean) / Math.max(1e-6, s.sd)).toFixed(3));
    return Number(((v - s.median) / Math.max(1e-6, s.iqr)).toFixed(3));
  });
  return { vals, summary: s };
}

export function ThreeScalersLab() {
  const [scaler, setScaler] = useState<ScalerId>('minmax');
  const [withCeo, setWithCeo] = useState(true);

  const raw = useMemo(
    () => (withCeo ? [...BASE_WORKERS, CEO_OUTLIER] : BASE_WORKERS),
    [withCeo],
  );

  const win = WINDOWS[scaler];

  const data = useMemo(() => {
    const current = transformValues(raw, scaler);
    const clean = transformValues(BASE_WORKERS, scaler);

    const normalVals = current.vals.slice(0, BASE_WORKERS.length);
    const normalMin = Math.min(...normalVals);
    const normalMax = Math.max(...normalVals);
    const normalSpan = normalMax - normalMin;

    const cleanSpan = Math.max(...clean.vals) - Math.min(...clean.vals);
    const windowSpan = win.max - win.min;

    const normalWindowPct = Math.round((normalSpan / windowSpan) * 100);
    const retainedSpacingPct = Math.min(100, Math.round((normalSpan / Math.max(1e-6, cleanSpan)) * 100));
    const ceoVal = withCeo ? current.vals[current.vals.length - 1] : null;
    const ceoOffChart = ceoVal !== null && ceoVal > win.max;

    return {
      vals: current.vals,
      summary: current.summary,
      normalMin,
      normalMax,
      normalWindowPct,
      retainedSpacingPct,
      ceoVal,
      ceoOffChart,
    };
  }, [raw, scaler, withCeo, win.max, win.min]);

  const axisY = 114;
  const sx = (v: number) => {
    const clamped = Math.max(win.min, Math.min(win.max, v));
    return Number((PAD.left + ((clamped - win.min) / (win.max - win.min)) * PW).toFixed(1));
  };

  const spanLeftX = sx(data.normalMin);
  const spanRightX = sx(data.normalMax);
  const spanWidth = Math.max(6, Number((spanRightX - spanLeftX).toFixed(1)));

  const reaction = !withCeo
    ? `Without the £520k CEO outlier, all three scalers preserve clean separation across the 10 normal salaries (${data.normalMin.toFixed(2)} to ${data.normalMax.toFixed(2)}). Click "+ Add £520k CEO Outlier" to test outlier resilience!`
    : scaler === 'minmax'
      ? `Min-Max crush! One £520k CEO stretched the 0 to 1 ruler so hard that all 10 normal workers got squashed into ${data.normalMin.toFixed(2)} to ${data.normalMax.toFixed(2)} (just ${data.normalWindowPct}% of the model window). Try clicking "Robust (Median & Middle Half)" next!`
      : scaler === 'zscore'
        ? `Standard (Z-Score) is still squeezed! The £520k CEO dragged the average up to £${Math.round(data.summary.mean)}k and blew up the spread to £${Math.round(data.summary.sd)}k, packing all 10 normal workers below zero (${data.normalMin.toFixed(2)} to ${data.normalMax.toFixed(2)}, only ${data.normalWindowPct}% of the window) while the CEO sits at +${data.ceoVal?.toFixed(1)}. Click "Robust" to rescue them!`
        : `Robust scaling rescues the team! Ignoring the extreme CEO keeps the center at £${Math.round(data.summary.median)}k and the middle-half width at £${data.summary.iqr}k. All 10 normal workers fan wide apart around 0 (${data.normalMin.toFixed(2)} to +${data.normalMax.toFixed(2)}, spanning ${data.normalWindowPct}% of the model window and keeping ${data.retainedSpacingPct}% of their clean spacing!) while the CEO is parked off-chart at +${data.ceoVal?.toFixed(1)}.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: scaler === 'robust' ? 'var(--color-domain-4)' : 'var(--color-accent)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Min-Max vs. Z-Score vs. Robust Under an Outlier
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose feature scaler"
        >
          {[
            { id: 'minmax' as const, label: 'Min-Max (0 to 1)' },
            { id: 'zscore' as const, label: 'Standard (Z-Score)' },
            { id: 'robust' as const, label: 'Robust (Median & Middle Half)' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={scaler === opt.id}
              onClick={() => setScaler(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                scaler === opt.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)]/60 px-5 py-2 text-xs text-[var(--color-text-muted)]">
        Click across all three scalers on this fixed model window to watch the 10 normal worker dots visibly un-crush.
      </div>

      {/* SVG Strip */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Scaled salary dots plotted on a fixed comparable model window across Min-Max, Standard Z-Score, and Robust scalers"
        >
          {/* Reference zero line for centered scalers */}
          {scaler !== 'minmax' && (
            <g>
              <line
                x1={sx(0)}
                y1={56}
                x2={sx(0)}
                y2={136}
                stroke="var(--color-border)"
                strokeWidth="1.2"
                strokeDasharray="3 3"
              />
              <text
                x={sx(0)}
                y={50}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                Center (0)
              </text>
            </g>
          )}

          {/* Shaded highlight band showing normal worker footprint */}
          <rect
            x={spanLeftX}
            y={axisY - 14}
            width={spanWidth}
            height={28}
            rx={6}
            fill={scaler === 'robust' && withCeo ? 'var(--color-domain-4)' : 'var(--color-accent)'}
            fillOpacity={0.14}
            stroke={scaler === 'robust' && withCeo ? 'var(--color-domain-4)' : 'var(--color-accent)'}
            strokeOpacity={0.45}
            strokeWidth="1"
            className="transition-all duration-300"
          />

          {/* Main number line */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={axisY}
            y2={axisY}
            stroke="var(--color-border)"
            strokeWidth="2"
          />

          {/* Fixed window tick marks */}
          {win.ticks.map((tick) => {
            const tx = sx(tick);
            return (
              <g key={tick}>
                <line
                  x1={tx}
                  y1={axisY - 4}
                  x2={tx}
                  y2={axisY + 6}
                  stroke="var(--color-border)"
                  strokeWidth="1.2"
                />
                <text
                  x={tx}
                  y={H - 22}
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {scaler === 'minmax' ? tick.toFixed(2) : tick > 0 ? `+${tick}` : `${tick}`}
                </text>
              </g>
            );
          })}

          <text
            x={W / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            {win.axisTitle}
          </text>

          {/* 10 Normal worker dots */}
          {data.vals.slice(0, BASE_WORKERS.length).map((val, i) => (
            <circle
              key={i}
              cx={sx(val)}
              cy={axisY}
              r={5.5}
              fill={scaler === 'robust' ? 'var(--color-domain-4)' : 'var(--color-accent)'}
              stroke="var(--color-bg)"
              strokeWidth="1.6"
              className="transition-all duration-300"
            />
          ))}

          {/* CEO dot (on-chart) OR amber off-chart pill (clipped on Robust!) */}
          {withCeo && data.ceoVal !== null && !data.ceoOffChart && (
            <g>
              <circle
                cx={sx(data.ceoVal)}
                cy={axisY}
                r={7.5}
                fill="var(--color-domain-6)"
                stroke="var(--color-bg)"
                strokeWidth="2"
                className="transition-all duration-300"
              />
              <text
                x={Math.min(W - PAD.right, sx(data.ceoVal))}
                y={axisY - 20}
                textAnchor="end"
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-6)"
              >
                {scaler === 'minmax'
                  ? `CEO (£520k → ${data.ceoVal.toFixed(2)})`
                  : `CEO at +${data.ceoVal.toFixed(1)}`}
              </text>
            </g>
          )}

          {withCeo && data.ceoVal !== null && data.ceoOffChart && (
            <g>
              <rect
                x={W - PAD.right - 178}
                y={axisY - 14}
                width={178}
                height={28}
                rx={14}
                fill="var(--color-warning-subtle)"
                stroke="var(--color-domain-5)"
                strokeWidth="1.5"
              />
              <text
                x={W - PAD.right - 89}
                y={axisY + 4}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-5)"
              >
                {`CEO off-chart at +${data.ceoVal.toFixed(1)} →`}
              </text>
            </g>
          )}

          {/* Normal workers bracket readout */}
          <text x={PAD.left} y={24} fontSize="11" fontWeight="700" fill="var(--color-text)">
            10 Normal Workers (£28k to £66k): {data.normalMin.toFixed(2)} to{' '}
            {data.normalMax > 0 && scaler !== 'minmax' ? `+${data.normalMax.toFixed(2)}` : data.normalMax.toFixed(2)}
          </text>
        </svg>
      </div>

      {/* Controls & reactive metrics */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            aria-pressed={withCeo}
            onClick={() => setWithCeo((v) => !v)}
            className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              withCeo
                ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)]/15 text-[var(--color-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            {withCeo ? 'Remove £520k CEO Outlier' : '+ Add £520k CEO Outlier'}
          </button>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-xs text-[var(--color-text-muted)]">
            <span>
              Normal workers span{' '}
              <strong
                className={
                  data.normalWindowPct >= 25
                    ? 'text-[var(--color-domain-4)]'
                    : 'text-[var(--color-domain-6)]'
                }
              >
                {data.normalWindowPct}%
              </strong>{' '}
              of model window
            </span>
            {withCeo && (
              <span>
                Clean spacing kept:{' '}
                <strong
                  className={
                    data.retainedSpacingPct >= 50
                      ? 'text-[var(--color-domain-4)]'
                      : 'text-[var(--color-domain-5)]'
                  }
                >
                  {data.retainedSpacingPct}%
                </strong>
              </span>
            )}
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
