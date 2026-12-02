import { useMemo, useState } from 'react';
import { COFFEE_BEANS, queryKnn } from '@lib/utils/knn';

const W = 680;
const H = 282;
const PAD = { top: 20, right: 24, bottom: 52, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const COLS = 36;
const ROWS = 18;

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
          w: Number((cw + 0.5).toFixed(1)),
          h: Number((ch + 0.5).toFixed(1)),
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
      ? 'K = 1 (Memorizing Noise / Overfitting): notice the tiny green island carved inside the amber Dark Roast zone and the amber island inside Light Roast! Trusting just 1 neighbor memorizes every mislabeled bean (100% accuracy on known data, costly mistakes on new beans). Click K = 5 next to smooth those islands away!'
      : k === 5
        ? 'K = 5 (Balanced Sweet Spot): polling 5 neighbors erases both noisy outlier islands cleanly, leaving an organic, trustworthy boundary between Light and Dark roasts. Click K = 15 next to see what happens when you smooth too far.'
        : 'K = 15 (Oversmoothing / Underfitting): polling 15 out of 22 coffees washes out local shape and pulls borderline pockets toward whichever group has more nearby dots.';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: How K Controls Overfitting vs. Underfitting
          </span>
        </div>

        <div
          className="inline-flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose K value"
        >
          {([
            { v: 1 as const, label: 'K = 1 (Overfit Islands)' },
            { v: 5 as const, label: 'K = 5 (Sweet Spot)' },
            { v: 15 as const, label: 'K = 15 (Oversmoothed)' },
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
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`KNN decision map at K = ${k}`}
        >
          {/* Decision surface cells */}
          {cells.map((c, idx) => (
            <rect
              key={idx}
              x={c.x}
              y={c.y}
              width={c.w}
              height={c.h}
              fill={c.winner === 'Light' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
              fillOpacity={0.24}
            />
          ))}

          {/* Plot frame & axis ticks */}
          <rect x={PAD.left} y={PAD.top} width={PW} height={PH} fill="none" stroke="var(--color-border)" strokeWidth="1" />
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <text x={PAD.left - 8} y={sy(v) + 3.5} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
              <text x={sx(v)} y={PAD.top + PH + 14} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          {/* Highlight the two noise islands when K = 1 */}
          {k === 1 && (
            <g aria-hidden="true">
              <circle cx={sx(34)} cy={sy(72)} r={16} fill="none" stroke="var(--color-domain-6)" strokeWidth="1.6" strokeDasharray="3 3" />
              <rect x={sx(34) - 36} y={sy(72) - 32} width={72} height={15} rx={4} fill="var(--color-bg-elevated)" stroke="var(--color-border)" />
              <text x={sx(34)} y={sy(72) - 21.5} textAnchor="middle" fontSize="9" fontWeight="600" fill="var(--color-text)">
                Noise Island
              </text>

              <circle cx={sx(76)} cy={sy(32)} r={15} fill="none" stroke="var(--color-domain-6)" strokeWidth="1.6" strokeDasharray="3 3" />
            </g>
          )}

          {/* Coffee beans */}
          {COFFEE_BEANS.map((b) => (
            <circle
              key={b.id}
              cx={sx(b.sweetness)}
              cy={sy(b.body)}
              r={5}
              fill={b.roast === 'Light' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
              stroke="var(--color-bg)"
              strokeWidth="1.8"
            />
          ))}

          {/* Crisp X and Y Axis Labels */}
          <text x={PAD.left + PW / 2} y={H - 22} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--color-text-muted)">
            Sweetness Score
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Body Richness
          </text>

          {/* Compact color legend */}
          <text x={PAD.left + PW / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
            Map for K = {k} (Green = Predict Light Roast · Amber = Predict Dark Roast)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
