import { useMemo, useState } from 'react';
import { SHAPE_EXAMPLES, computeSummary } from '@lib/utils/descriptiveStats';

type ShapeId = 'symmetric' | 'right-skew' | 'bimodal';

const SHAPE_AXIS_META: Record<
  ShapeId,
  {
    xAxisLabel: string;
    yAxisLabel: string;
    formatTick: (v: number) => string;
    formatValue: (v: number) => string;
    shortTitle: string;
  }
> = {
  symmetric: {
    xAxisLabel: 'Commute Time (Minutes)',
    yAxisLabel: 'Commuters',
    formatTick: (v) => `${v}m`,
    formatValue: (v) => `${v.toFixed(1)} min`,
    shortTitle: 'Symmetric Bell',
  },
  'right-skew': {
    xAxisLabel: 'Customer Spend (£)',
    yAxisLabel: 'Orders',
    formatTick: (v) => `£${v}`,
    formatValue: (v) => `£${v.toFixed(1)}`,
    shortTitle: 'Right-Skewed',
  },
  bimodal: {
    xAxisLabel: 'Lunch & Dinner Wait Time (Minutes)',
    yAxisLabel: 'Tables',
    formatTick: (v) => `${v}m`,
    formatValue: (v) => `${v.toFixed(1)} min`,
    shortTitle: 'Two Peaks (Bimodal)',
  },
};

const W = 680;
const H = 224;
const PAD = { top: 30, right: 24, bottom: 44, left: 46 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function SkewnessAndSummaryTrapLab() {
  const [shapeId, setShapeId] = useState<ShapeId>('right-skew');

  const active = SHAPE_EXAMPLES.find((s) => s.id === shapeId) ?? SHAPE_EXAMPLES[0];
  const meta = SHAPE_AXIS_META[active.id];
  const stats = useMemo(() => computeSummary(active.values), [active.values]);

  // Build 12 clean histogram buckets from 10 to 130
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
  const baselineY = PAD.top + PH;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2.5 w-2.5 shrink-0 rounded-full bg-[var(--color-domain-6)]"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Why You Must Always Plot the Histogram
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Mean <strong className="text-[var(--color-domain-6)]">{meta.formatValue(stats.mean)}</strong> · Median{' '}
          <strong className="text-[var(--color-domain-4)]">{meta.formatValue(stats.median)}</strong> · SD{' '}
          <strong className="text-[var(--color-domain-5)]">{meta.formatValue(stats.sd)}</strong>
        </span>
      </div>

      {/* Shape tabs */}
      <div className="p-4">
        <div
          className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-3"
          role="group"
          aria-label="Choose a real-world dataset to compare its histogram shape"
        >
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
          aria-label={`Histogram of ${active.label} showing ${meta.xAxisLabel}`}
        >
          {/* Baseline & Y-axis guide */}
          <line
            x1={PAD.left}
            x2={PAD.left + PW}
            y1={baselineY}
            y2={baselineY}
            stroke="var(--color-border)"
            strokeWidth="1.5"
          />
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            {meta.yAxisLabel} (Count)
          </text>

          {/* Bars */}
          {bins.arr.map((cnt, i) => {
            const x = Number((PAD.left + i * (PW / bins.arr.length) + 2).toFixed(1));
            const h = Number(((cnt / bins.maxCount) * (PH - 40)).toFixed(1));
            const y = Number((baselineY - h).toFixed(1));
            return (
              <g key={i}>
                <rect
                  x={x}
                  y={y}
                  width={bw}
                  height={h}
                  rx={4}
                  fill="var(--color-accent)"
                  fillOpacity={cnt > 0 ? 0.72 : 0.08}
                />
                {cnt > 0 && (
                  <text
                    x={Number((x + bw / 2).toFixed(1))}
                    y={y - 4}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-subtle)"
                  >
                    {cnt}
                  </text>
                )}
              </g>
            );
          })}

          {/* Mean line */}
          <line
            x1={sx(stats.mean)}
            x2={sx(stats.mean)}
            y1={PAD.top}
            y2={baselineY}
            stroke="var(--color-domain-6)"
            strokeWidth="2.4"
            strokeDasharray="5 3"
          />
          <text
            x={sx(stats.mean) + 6}
            y={PAD.top + 11}
            textAnchor="start"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-6)"
          >
            Mean ({meta.formatValue(stats.mean)})
          </text>

          {/* Median line */}
          <line
            x1={sx(stats.median)}
            x2={sx(stats.median)}
            y1={PAD.top}
            y2={baselineY}
            stroke="var(--color-domain-4)"
            strokeWidth="2.4"
          />
          <text
            x={sx(stats.median) - 6}
            y={PAD.top + 25}
            textAnchor="end"
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            Median ({meta.formatValue(stats.median)})
          </text>

          {/* X ticks with real-world units */}
          {[20, 40, 60, 80, 100, 120].map((v) => (
            <g key={v}>
              <line
                x1={sx(v)}
                x2={sx(v)}
                y1={baselineY}
                y2={baselineY + 4}
                stroke="var(--color-border)"
              />
              <text
                x={sx(v)}
                y={H - 21}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {meta.formatTick(v)}
              </text>
            </g>
          ))}
          <text
            x={PAD.left + PW / 2}
            y={H - 5}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            {meta.xAxisLabel} (All 3 Datasets Average ~50, Radically Different Shapes)
          </text>
        </svg>
      </div>

      {/* Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">
            {meta.shortTitle} (Mean {meta.formatValue(stats.mean)}, Median {meta.formatValue(stats.median)}):
          </strong>{' '}
          {active.story}
        </div>
      </div>
    </div>
  );
}
