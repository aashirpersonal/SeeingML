import { useMemo, useState } from 'react';
import { SHAPE_EXAMPLES, computeSummary } from '@lib/utils/descriptiveStats';

const W = 680;
const H = 205;
const PAD = { top: 28, right: 24, bottom: 40, left: 32 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function SkewnessAndSummaryTrapLab() {
  const [shapeId, setShapeId] = useState<'symmetric' | 'right-skew' | 'bimodal'>('right-skew');

  const active = SHAPE_EXAMPLES.find((s) => s.id === shapeId) ?? SHAPE_EXAMPLES[0];
  const stats = useMemo(() => computeSummary(active.values), [active.values]);

  // Build 12 clean histogram bins from 0 to 132
  const bins = useMemo(() => {
    const count = 12;
    const minV = 10;
    const maxV = 130;
    const step = (maxV - minV) / count;
    const arr = new Array<number>(count).fill(0);
    for (const v of active.values) {
      const idx = Math.min(count - 1, Math.max(0, Math.floor((v - minV) / step)));
      arr[idx]++;
    }
    return { arr, minV, maxV, step, maxCount: Math.max(1, ...arr) };
  }, [active.values]);

  const sx = (v: number) =>
    Number((PAD.left + ((v - bins.minV) / (bins.maxV - bins.minV)) * PW).toFixed(1));
  const bw = Number((PW / bins.arr.length - 4).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Why You Must Always Plot the Shape
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Mean <strong className="text-[var(--color-text)]">{stats.mean.toFixed(1)}</strong> · Median{' '}
          <strong className="text-[var(--color-domain-4)]">{stats.median.toFixed(1)}</strong> · SD{' '}
          <strong className="text-[#d4904a]">{stats.sd.toFixed(1)}</strong>
        </span>
      </div>

      {/* Shape tabs */}
      <div className="p-4">
        <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose distribution shape">
          {SHAPE_EXAMPLES.map((s) => {
            const selected = s.id === shapeId;
            return (
              <button
                key={s.id}
                type="button"
                aria-pressed={selected}
                onClick={() => setShapeId(s.id)}
                className={`min-h-[38px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                  selected
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {s.label}
              </button>
            );
          })}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Histogram of ${active.label}`}
        >
          {/* Bars */}
          {bins.arr.map((cnt, i) => {
            const x = Number((PAD.left + i * (PW / bins.arr.length) + 2).toFixed(1));
            const h = Number(((cnt / bins.maxCount) * (PH - 14)).toFixed(1));
            const y = Number((PAD.top + PH - h).toFixed(1));
            return (
              <rect
                key={i}
                x={x}
                y={y}
                width={bw}
                height={h}
                rx={4}
                fill="var(--color-accent)"
                fillOpacity={cnt > 0 ? 0.72 : 0.08}
              />
            );
          })}

          {/* Mean line */}
          <line x1={sx(stats.mean)} x2={sx(stats.mean)} y1={PAD.top} y2={PAD.top + PH} stroke="#c45c5c" strokeWidth="2.4" strokeDasharray="5 3" />
          <text x={sx(stats.mean) + 6} y={PAD.top + 13} fontSize="10.5" fontWeight="700" fill="#c45c5c">
            Mean ({stats.mean.toFixed(1)})
          </text>

          {/* Median line */}
          <line x1={sx(stats.median)} x2={sx(stats.median)} y1={PAD.top} y2={PAD.top + PH} stroke="#4aaa80" strokeWidth="2.4" />
          <text
            x={sx(stats.median) - 6}
            y={PAD.top + 28}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="700"
            fill="#4aaa80"
          >
            Median ({stats.median.toFixed(1)})
          </text>

          {/* X ticks */}
          {[20, 40, 60, 80, 100, 120].map((v) => (
            <text key={v} x={sx(v)} y={H - 18} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
              {v}
            </text>
          ))}
          <text x={W / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Value Distribution (Same ~50 Average, Radically Different Stories)
          </text>
        </svg>
      </div>

      {/* Story */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {active.story}
        </p>
      </div>
    </div>
  );
}
