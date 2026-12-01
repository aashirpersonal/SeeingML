import { useMemo, useState } from 'react';
import { computeSummary } from '@lib/utils/descriptiveStats';

const BASE_WORKERS = [28, 33, 36, 40, 44, 48, 52, 56, 61, 66];
const CEO_OUTLIER = 520;

const W = 680;
const H = 165;
const PAD = { top: 32, right: 32, bottom: 42, left: 32 };
const PW = W - PAD.left - PAD.right;

export function ThreeScalersLab() {
  const [scaler, setScaler] = useState<'minmax' | 'zscore' | 'robust'>('minmax');
  const [withCeo, setWithCeo] = useState(true);

  const raw = useMemo(
    () => (withCeo ? [...BASE_WORKERS, CEO_OUTLIER] : BASE_WORKERS),
    [withCeo],
  );

  const transformed = useMemo(() => {
    const s = computeSummary(raw);
    const vals = raw.map((v) => {
      if (scaler === 'minmax') return Number(((v - s.min) / Math.max(1e-6, s.max - s.min)).toFixed(3));
      if (scaler === 'zscore') return Number(((v - s.mean) / Math.max(1e-6, s.sd)).toFixed(3));
      return Number(((v - s.median) / Math.max(1e-6, s.iqr)).toFixed(3));
    });
    const minT = Math.min(...vals);
    const maxT = Math.max(...vals);
    const normalVals = vals.slice(0, BASE_WORKERS.length);
    const normalSpanPct = Math.round(
      ((Math.max(...normalVals) - Math.min(...normalVals)) / Math.max(1e-6, maxT - minT)) * 100,
    );
    return { vals, minT, maxT, normalSpanPct };
  }, [raw, scaler]);

  const axisY = 92;
  const sx = (v: number) => {
    const span = Math.max(1e-6, transformed.maxT - transformed.minT);
    return Number((PAD.left + ((v - transformed.minT) / span) * PW).toFixed(1));
  };

  const reaction =
    !withCeo
      ? `Without extreme outliers, all three scalers preserve the clean spacing of the 10 salaries nicely. Click "+ Add £520k CEO Outlier" to see Min-Max crush normal workers!`
      : scaler === 'minmax'
        ? `Min-Max crush! One £520k CEO stretched the [0, 1] ruler so hard that all 10 normal salaries got squashed into just ${transformed.normalSpanPct}% of the range (0.00 to 0.08)!`
        : scaler === 'zscore'
          ? `StandardScaler (Z-Score) centres at 0, yet the CEO still inflates Mean and SD so normal workers sit squeezed on the left (using ${transformed.normalSpanPct}% of total width).`
          : `RobustScaler (Median & IQR) refuses to let the CEO move the centre or the middle-50% scale! Normal workers stay cleanly spread between -1.0 and +1.2 while the CEO sits far off to the right.`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Min-Max vs. Z-Score vs. RobustScaler Under an Outlier
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose scaler">
          {[
            { id: 'minmax' as const, label: 'Min-Max [0, 1]' },
            { id: 'zscore' as const, label: 'Standard (Z-Score)' },
            { id: 'robust' as const, label: 'RobustScaler (IQR)' },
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

      {/* SVG Strip */}
      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none" aria-label="Scaled salary positions comparing Min-Max, Z-Score, and RobustScaler">
          <line x1={PAD.left} x2={PAD.left + PW} y1={axisY} y2={axisY} stroke="var(--color-border)" strokeWidth="2" />

          {/* Min, Mid, Max ticks */}
          {[transformed.minT, (transformed.minT + transformed.maxT) / 2, transformed.maxT].map((v, idx) => (
            <text key={idx} x={sx(v)} y={H - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {v.toFixed(2)}
            </text>
          ))}
          <text x={W / 2} y={H - 3} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Scaled Feature Axis ({scaler === 'minmax' ? '[0, 1]' : scaler === 'zscore' ? 'Standard Deviations From Mean' : 'IQRs From Median'})
          </text>

          {/* Dots */}
          {transformed.vals.map((val, i) => {
            const isCeo = withCeo && i === transformed.vals.length - 1;
            return (
              <g key={i}>
                <circle
                  cx={sx(val)}
                  cy={axisY}
                  r={isCeo ? 7.5 : 5.5}
                  fill={isCeo ? '#c45c5c' : scaler === 'robust' ? '#4aaa80' : 'var(--color-accent)'}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
                {isCeo && (
                  <text x={sx(val)} y={axisY - 14} textAnchor="end" fontSize="10" fontWeight="700" fill="#c45c5c">
                    CEO (£520k → {val.toFixed(1)})
                  </text>
                )}
              </g>
            );
          })}

          {/* Normal workers bracket label */}
          <text x={PAD.left + 4} y={56} fontSize="10.5" fontWeight="700" fill="var(--color-text)">
            10 Normal Workers: {transformed.vals[0].toFixed(2)} to {transformed.vals[BASE_WORKERS.length - 1].toFixed(2)}
          </text>
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <button
            type="button"
            aria-pressed={withCeo}
            onClick={() => setWithCeo((v) => !v)}
            className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3.5 py-1.5 text-xs font-semibold transition-colors ${
              withCeo
                ? 'border-[#c45c5c] bg-[#c45c5c]/15 text-[var(--color-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
            }`}
          >
            {withCeo ? 'Remove £520k CEO Outlier' : '+ Add £520k CEO Outlier'}
          </button>

          <span className="font-mono text-xs text-[var(--color-text-muted)]">
            Normal workers use <strong className="text-[var(--color-text)]">{transformed.normalSpanPct}%</strong> of scaled axis
          </span>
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
