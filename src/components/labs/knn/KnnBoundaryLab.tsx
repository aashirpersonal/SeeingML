import { useMemo, useState } from 'react';
import { COFFEE_BEANS, queryKnn } from '@lib/utils/knn';

const W = 680;
const H = 250;
const PAD = { top: 20, right: 24, bottom: 38, left: 52 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const COLS = 24;
const ROWS = 12;

export function KnnBoundaryLab() {
  const [k, setK] = useState<1 | 5 | 15>(1);

  const cells = useMemo(() => {
    const cw = PW / COLS;
    const ch = PH / ROWS;
    const out: Array<{ x: number; y: number; w: number; h: number; winner: 'Light' | 'Dark' }> = [];
    for (let r = 0; r < ROWS; r++) {
      const body = 100 - ((r + 0.5) / ROWS) * 100;
      for (let c = 0; c < COLS; c++) {
        const sweet = ((c + 0.5) / COLS) * 100;
        const res = queryKnn(sweet, body, k, false);
        out.push({
          x: Number((PAD.left + c * cw).toFixed(1)),
          y: Number((PAD.top + r * ch).toFixed(1)),
          w: Number((cw + 0.6).toFixed(1)),
          h: Number((ch + 0.6).toFixed(1)),
          winner: res.winner,
        });
      }
    }
    return out;
  }, [k]);

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const reaction =
    k === 1
      ? 'K = 1 (High Variance / Overfitting): notice the jagged little green island carved right inside the orange Dark Roast zone and the orange island inside Light Roast! It memorises every noisy bean with 100% training accuracy and pays for it on new beans.'
      : k === 5
        ? 'K = 5 (Balanced Sweet Spot): those two noisy outlier islands vanish cleanly, leaving a smooth, trustworthy diagonal boundary between Light and Dark roasts.'
        : 'K = 15 (High Bias / Underfitting): averaging almost the entire dataset smears away real local nuance, letting the bigger group slowly swallow borderline regions.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: How K Controls Overfitting vs. Underfitting
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose K value">
          {([
            { v: 1 as const, label: 'K = 1 (Overfit Islands)' },
            { v: 5 as const, label: 'K = 5 (Sweet Spot)' },
            { v: 15 as const, label: 'K = 15 (Over-Smoothed)' },
          ]).map((opt) => (
            <button
              key={opt.v}
              type="button"
              aria-pressed={k === opt.v}
              onClick={() => setK(opt.v)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                k === opt.v
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`KNN decision map at K = ${k}`}>
          {cells.map((c, idx) => (
            <rect
              key={idx}
              x={c.x}
              y={c.y}
              width={c.w}
              height={c.h}
              fill={c.winner === 'Light' ? '#4aaa80' : '#d4904a'}
              fillOpacity={0.22}
            />
          ))}

          {COFFEE_BEANS.map((b) => (
            <circle
              key={b.id}
              cx={sx(b.sweetness)}
              cy={sy(b.body)}
              r={5}
              fill={b.roast === 'Light' ? '#4aaa80' : '#d4904a'}
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Decision Map for K = {k} (Green = Predict Light Roast · Amber = Predict Dark Roast)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {reaction}
        </p>
      </div>
    </div>
  );
}
