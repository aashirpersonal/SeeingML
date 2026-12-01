import { useMemo, useState } from 'react';
import { SKEWED_ORDERS_GBP } from '@lib/utils/probDistributions';

const W = 680;
const H = 195;
const PAD = { top: 24, right: 24, bottom: 40, left: 32 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LogTransformLab() {
  const [logMode, setLogMode] = useState(false);

  const hist = useMemo(() => {
    const vals = logMode
      ? SKEWED_ORDERS_GBP.map((v) => Math.log10(v))
      : [...SKEWED_ORDERS_GBP];
    const minV = logMode ? 1.0 : 0;
    const maxV = logMode ? 3.1 : 1150;
    const count = 12;
    const bins = new Array<number>(count).fill(0);
    for (const v of vals) {
      const idx = Math.min(count - 1, Math.max(0, Math.floor(((v - minV) / (maxV - minV)) * count)));
      bins[idx]++;
    }
    return { bins, maxBin: Math.max(1, ...bins), minV, maxV };
  }, [logMode]);

  const slot = PW / hist.bins.length;
  const bw = Number((slot - 4).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Taming Wild Right Skew With One Log Transform
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle raw versus log-transformed scale">
          <button
            type="button"
            aria-pressed={!logMode}
            onClick={() => setLogMode(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !logMode
                ? 'bg-[#c45c5c] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Raw Order Spend (£)
          </button>
          <button
            type="button"
            aria-pressed={logMode}
            onClick={() => setLogMode(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              logMode
                ? 'bg-[#4aaa80] text-[#1c1714]'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Log-Transformed (log₁₀ £)
          </button>
        </div>
      </div>

      {/* Histogram */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Comparison of raw right-skewed order spend versus calm symmetric log-transformed values"
        >
          <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

          {hist.bins.map((cnt, i) => {
            const x = Number((PAD.left + i * slot + 2).toFixed(1));
            const h = Number(((cnt / hist.maxBin) * (PH - 10)).toFixed(1));
            const y = Number((PAD.top + PH - h).toFixed(1));
            return (
              <rect
                key={i}
                x={x}
                y={y}
                width={bw}
                height={h}
                rx={4}
                fill={logMode ? '#4aaa80' : '#c45c5c'}
                fillOpacity={cnt > 0 ? 0.78 : 0.08}
              />
            );
          })}

          {(logMode ? ['£10', '£30', '£100', '£300', '£1,000'] : ['£0', '£280', '£575', '£860', '£1,150']).map(
            (lbl, i) => {
              const x = Number((PAD.left + (i / 4) * PW).toFixed(1));
              return (
                <text key={lbl} x={x} y={H - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                  {lbl}
                </text>
              );
            },
          )}
          <text x={W / 2} y={H - 3} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {logMode
              ? 'Log Scale (Each Step Multiplies by 10x: Now Cleanly Symmetric!)'
              : 'Raw Pound Scale (Most Orders Crushed on Left, Huge Tail on Right)'}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {logMode
            ? 'Taking the logarithm compresses the giant £1,100 orders and gently spreads out the £10 to £50 cluster, turning a heavily skewed column into a calm, model-friendly shape.'
            : 'In raw pounds, nearly all everyday orders get squashed into the first two bars while a few bulk £1,000 orders stretch the axis tenfold. Click "Log-Transformed" to tame it in one step.'}
        </p>
      </div>
    </div>
  );
}
