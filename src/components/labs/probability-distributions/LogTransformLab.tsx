import { useMemo, useState } from 'react';
import { SKEWED_ORDERS_GBP } from '@lib/utils/probDistributions';

const W = 680;
const H = 220;
const PAD = { top: 24, right: 26, bottom: 48, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const LOG_MIN = 1.0;
const LOG_MAX = 3.08;
const RAW_MAX = 1150;

const LOG_TICKS = [
  { val: 10, label: '£10', sub: 'log=1' },
  { val: 30, label: '£30', sub: '' },
  { val: 100, label: '£100', sub: 'log=2' },
  { val: 300, label: '£300', sub: '' },
  { val: 1000, label: '£1,000', sub: 'log=3' },
];

const RAW_TICKS = [
  { val: 0, label: '£0' },
  { val: 300, label: '£300' },
  { val: 600, label: '£600' },
  { val: 900, label: '£900' },
  { val: 1150, label: '£1,150' },
];

export function LogTransformLab() {
  const [logMode, setLogMode] = useState(false);

  const hist = useMemo(() => {
    const vals = logMode
      ? SKEWED_ORDERS_GBP.map((v) => Math.log10(v))
      : [...SKEWED_ORDERS_GBP];
    const minV = logMode ? LOG_MIN : 0;
    const maxV = logMode ? LOG_MAX : RAW_MAX;
    const count = 12;
    const bins = new Array<number>(count).fill(0);
    for (const v of vals) {
      const idx = Math.min(count - 1, Math.max(0, Math.floor(((v - minV) / (maxV - minV)) * count)));
      bins[idx]++;
    }
    return { bins, maxBin: Math.max(1, ...bins) };
  }, [logMode]);

  const slot = PW / hist.bins.length;
  const bw = Number((slot - 4).toFixed(1));
  const yMid = Math.round(hist.maxBin / 2);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Taming Wild Right Skew With One Log Transform
          </span>
        </div>

        <div
          className="flex flex-wrap items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Toggle raw versus log-transformed scale"
        >
          <button
            type="button"
            aria-pressed={!logMode}
            onClick={() => setLogMode(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
              !logMode
                ? 'font-semibold text-[var(--color-text)]'
                : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              !logMode
                ? {
                    backgroundColor: 'color-mix(in srgb, var(--color-domain-6) 22%, var(--color-bg-elevated))',
                    borderColor: 'var(--color-domain-6)',
                  }
                : undefined
            }
          >
            Raw £ Spend (Right-Skewed)
          </button>
          <button
            type="button"
            aria-pressed={logMode}
            onClick={() => setLogMode(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
              logMode
                ? 'font-semibold text-[var(--color-text)]'
                : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
            style={
              logMode
                ? {
                    backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 22%, var(--color-bg-elevated))',
                    borderColor: 'var(--color-domain-4)',
                  }
                : undefined
            }
          >
            After Log Scale (Symmetric Bell)
          </button>
        </div>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2 text-xs text-[var(--color-text-muted)] sm:px-5">
        Start in <strong className="text-[var(--color-text)]">Raw £ Spend</strong> to see everyday orders crushed on the
        left, then click <strong className="text-[var(--color-text)]">After Log Scale (Symmetric Bell)</strong> to
        spread them out!
      </div>

      {/* Histogram */}
      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="Comparison of raw right-skewed order spend versus calm log-transformed order values"
        >
          {/* Y-axis & gridlines */}
          <line
            x1={PAD.left}
            x2={PAD.left}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />
          {[0, yMid, hist.maxBin].map((cnt) => {
            const y = Number((PAD.top + PH - (cnt / hist.maxBin) * (PH - 10)).toFixed(1));
            return (
              <g key={cnt}>
                <line
                  x1={PAD.left}
                  x2={PAD.left + PW}
                  y1={y}
                  y2={y}
                  stroke={cnt === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
                  strokeDasharray={cnt === 0 ? undefined : '3 3'}
                />
                <text
                  x={PAD.left - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {cnt}
                </text>
              </g>
            );
          })}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Orders
          </text>

          {/* Bars */}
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
                fill={logMode ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
                fillOpacity={cnt > 0 ? 0.8 : 0.08}
              />
            );
          })}

          {/* Exact mathematically positioned X-axis ticks */}
          {logMode
            ? LOG_TICKS.map((t) => {
                const x = Number((PAD.left + ((Math.log10(t.val) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * PW).toFixed(1));
                return (
                  <g key={t.val}>
                    <line
                      x1={x}
                      x2={x}
                      y1={PAD.top + PH}
                      y2={PAD.top + PH + 4}
                      stroke={t.sub ? 'var(--color-domain-4)' : 'var(--color-border)'}
                      strokeWidth={t.sub ? '1.8' : '1'}
                    />
                    <text
                      x={x}
                      y={H - 26}
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                      fill={t.sub ? 'var(--color-text)' : 'var(--color-text-subtle)'}
                    >
                      {t.label}
                    </text>
                    {t.sub && (
                      <text
                        x={x}
                        y={H - 16}
                        textAnchor="middle"
                        fontSize="8.5"
                        fontFamily="var(--font-mono)"
                        fill="var(--color-domain-4)"
                      >
                        {t.sub}
                      </text>
                    )}
                  </g>
                );
              })
            : RAW_TICKS.map((t) => {
                const x = Number((PAD.left + (t.val / RAW_MAX) * PW).toFixed(1));
                return (
                  <g key={t.val}>
                    <line
                      x1={x}
                      x2={x}
                      y1={PAD.top + PH}
                      y2={PAD.top + PH + 4}
                      stroke="var(--color-border)"
                    />
                    <text
                      x={x}
                      y={H - 24}
                      textAnchor="middle"
                      fontSize="10"
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text-subtle)"
                    >
                      {t.label}
                    </text>
                  </g>
                );
              })}

          <text x={PAD.left + PW / 2} y={H - 3} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {logMode
              ? 'Log Scale (Every 10× Jump Uses Equal Spacing)'
              : 'Raw Pound Scale (Most Orders Crushed on Left, Huge Tail on Right)'}
          </text>
        </svg>
      </div>

      {/* Scale legend strip + reactive takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5">
        <div className="mb-2.5 flex flex-wrap items-center gap-2 text-[11px] font-mono">
          <span className="font-sans text-xs font-medium text-[var(--color-text-muted)]">Base-10 log mapping:</span>
          {[
            { raw: '£10', logged: '1.0' },
            { raw: '£100', logged: '2.0' },
            { raw: '£1,000', logged: '3.0' },
          ].map((pair) => (
            <span
              key={pair.raw}
              className="rounded-full border px-2.5 py-0.5 transition-colors"
              style={{
                borderColor: logMode ? 'var(--color-domain-4)' : 'var(--color-border)',
                backgroundColor: logMode
                  ? 'color-mix(in srgb, var(--color-domain-4) 14%, var(--color-bg-subtle))'
                  : 'var(--color-bg-subtle)',
                color: logMode ? 'var(--color-text)' : 'var(--color-text-muted)',
              }}
            >
              {pair.raw} -&gt; {pair.logged}
            </span>
          ))}
        </div>

        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {logMode
            ? 'Taking the logarithm compresses the giant £1,100 orders and gently spreads out the crowded £10 to £50 orders so every 10× jump (£10 to £100, £100 to £1,000) gets equal breathing room.'
            : 'In raw pounds, 31 of 48 everyday orders get squashed into the very first bar while a handful of bulk £1,000 orders stretch the axis tenfold. Click "After Log Scale (Symmetric Bell)" to tame it in one step.'}
        </div>
      </div>
    </div>
  );
}
