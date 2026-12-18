import { useMemo, useState } from 'react';
import { buildCltHistogram } from '@lib/utils/probDistributions';

const W = 680;
const H = 224;
const PAD = { top: 26, right: 24, bottom: 44, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function CentralLimitLab() {
  const [parent, setParent] = useState<'dice' | 'skewed'>('skewed');
  const [sampleSize, setSampleSize] = useState<1 | 3 | 10 | 30>(1);

  const [orders,setOrders] = useState(50);
  const p0 = Math.pow(0.999,orders);
  const p1 = orders * 0.001 * Math.pow(0.999,orders-1);
  const baseHist = useMemo(() => buildCltHistogram(parent, 1, 400), [parent]);
  const hist = useMemo(() => buildCltHistogram(parent, sampleSize, 400), [parent, sampleSize]);

  const maxBin = Math.max(1, ...hist.bins);
  const slot = PW / hist.bins.length;
  const bw = Number((slot - 4).toFixed(1));

  const isSkewed = parent === 'skewed';
  const formatVal = (v: number) => (isSkewed ? `£${(v * 10).toFixed(1)}` : v.toFixed(2));
  const meanLabel = formatVal(hist.mean);
  const sdLabel = formatVal(hist.sd);
  const shrinkFactor = hist.sd > 0 ? Number((baseHist.sd / hist.sd).toFixed(1)) : 1;
  const wobblePct = Math.min(100, Math.max(8, Math.round((hist.sd / Math.max(0.01, baseHist.sd)) * 100)));

  const meanX = Number((PAD.left + ((hist.mean - 1) / 5) * PW).toFixed(1));

  const reaction = sampleSize===1
    ? 'Each of the 400 batches contains one value. What would happen to the centre, spread and skew after averaging several values?'
    : `With ${sampleSize} draws per batch the simulated means average ${meanLabel}, with standard deviation ${sdLabel}. A smaller spread alone cannot tell you how close the shape is to Normal.`;

  const yMid = Math.round(maxBin / 2);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: 'var(--color-domain-5)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Which averages look Normal?
          </span>
        </div>

        <div
          className="flex flex-wrap items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose starting population shape"
        >
          {[
            { id: 'skewed' as const, label: 'Lopsided Skewed World' },
            { id: 'dice' as const, label: 'Flat 6-Sided Die' },
          ].map((opt) => {
            const active = parent === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                onClick={() => setParent(opt.id)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
                  active
                    ? 'font-semibold text-[var(--color-text)]'
                    : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
                style={
                  active
                    ? {
                        backgroundColor: 'color-mix(in srgb, var(--color-domain-5) 22%, var(--color-bg-elevated))',
                        borderColor: 'var(--color-domain-5)',
                      }
                    : undefined
                }
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Guided prompt */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2 text-xs text-[var(--color-text-muted)] sm:px-5">
        Step 1: Look at the {isSkewed ? 'lopsided order spend' : 'flat dice roll'} shape at{' '}
        <strong className="text-[var(--color-text)]">1 draw</strong>. Step 2: Click{' '}
        <strong className="text-[var(--color-text)]">3 draws</strong>,{' '}
        <strong className="text-[var(--color-text)]">10 draws</strong>, and{' '}
        <strong className="text-[var(--color-text)]">30 draws</strong> to compare the spread and shape across batches.
      </div>

      {/* Histogram */}
      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label={`Histogram of 400 averages from ${sampleSize} draws per batch. Mean ${meanLabel}, standard deviation ${sdLabel}.`}
        >
          {/* Y-axis & gridlines */}
          <line
            x1={PAD.left}
            x2={PAD.left}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />
          {[0, yMid, maxBin].map((cnt) => {
            const y = Number((PAD.top + PH - (cnt / maxBin) * (PH - 14)).toFixed(1));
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
            Batches
          </text>

          {/* Bars */}
          {hist.bins.map((cnt, i) => {
            const x = Number((PAD.left + i * slot + 2).toFixed(1));
            const h = Number(((cnt / maxBin) * (PH - 14)).toFixed(1));
            const y = Number((PAD.top + PH - h).toFixed(1));
            return (
              <rect
                key={i}
                x={x}
                y={y}
                width={bw}
                height={h}
                rx={4}
                fill={sampleSize >= 10 ? 'var(--color-accent)' : 'var(--color-domain-5)'}
                fillOpacity={cnt > 0 ? 0.84 : 0.08}
              />
            );
          })}

          {/* Mean reference marker */}
          <line
            x1={meanX}
            x2={meanX}
            y1={PAD.top + 4}
            y2={PAD.top + PH}
            stroke="var(--color-text)"
            strokeOpacity={0.55}
            strokeDasharray="4 4"
            strokeWidth="1.5"
          />
          <rect
            x={Math.min(W - 110, Math.max(PAD.left + 4, meanX - 46))}
            y={PAD.top - 10}
            width={92}
            height={19}
            rx={5}
            fill="var(--color-bg-elevated)"
            stroke="var(--color-border)"
          />
          <text
            x={Math.min(W - 64, Math.max(PAD.left + 50, meanX))}
            y={PAD.top + 3}
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="600"
            fontFamily="var(--font-mono)"
            fill="var(--color-text)"
          >
            Avg {meanLabel}
          </text>

          {/* X-axis ticks (realistic order £10..£60 for skewed world, 1..6 for die) */}
          {[1, 2, 3, 4, 5, 6].map((v) => {
            const x = Number((PAD.left + ((v - 1) / 5) * PW).toFixed(1));
            return (
              <text
                key={v}
                x={x}
                y={H - 22}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {isSkewed ? `£${v * 10}` : v}
              </text>
            );
          })}
          <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {isSkewed
              ? `Average Order Size Across 400 Batches (${sampleSize === 1 ? '1 draw each' : `${sampleSize} draws each`})`
              : `Average Die Roll Across 400 Batches (${sampleSize === 1 ? '1 draw each' : `${sampleSize} draws each`})`}
          </text>
        </svg>
      </div>

      {/* Controls */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Choose how many draws to average">
            <span className="text-xs font-medium text-[var(--color-text)]">Average how many draws?</span>
            {([1, 3, 10, 30] as const).map((n) => (
              <button
                key={n}
                type="button"
                aria-pressed={sampleSize === n}
                onClick={() => setSampleSize(n)}
                className={`min-h-[34px] cursor-pointer rounded-full border px-3.5 py-1 text-xs font-semibold transition-colors ${
                  sampleSize === n
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {n === 1 ? '1 draw' : `${n} draws`}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2.5 text-xs">
            <span className="text-[var(--color-text-muted)]">
              Spread (SD): <strong className="font-mono text-[var(--color-text)]">{sdLabel}</strong>
            </span>
            <div
              className="h-2 w-20 overflow-hidden rounded-full bg-[var(--color-border-subtle)]"
              aria-hidden="true"
            >
              <div
                className="h-full rounded-full transition-all duration-200"
                style={{
                  width: `${wobblePct}%`,
                  backgroundColor: sampleSize >= 10 ? 'var(--color-accent)' : 'var(--color-domain-5)',
                }}
              />
            </div>
            {sampleSize > 1 && (
              <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-accent-text)]">
                {shrinkFactor}x tighter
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
        <details className="mt-3 text-xs leading-relaxed">
          <summary className="cursor-pointer py-2 font-semibold">Try an order distribution with a rare extreme</summary>
          <p>Each order independently costs £10,000 with probability 0.001 and £1 otherwise. Which batch size usually includes a high order?</p>
          <div className="my-3 flex flex-wrap gap-2">
            {[10,50,500,1000,3000].map(n=><button type="button" key={n} aria-pressed={n===orders} onClick={()=>setOrders(n)}
              className="min-h-10 cursor-pointer rounded-lg border border-[var(--color-border)] px-2 aria-pressed:border-[var(--color-accent)] aria-pressed:bg-[var(--color-accent)]/10">{n} orders</button>)}
          </div>
          {[p0,p1,Math.max(0,1-p0-p1)].map((prob,i)=><div key={i} className="mb-2">
            <div className="flex justify-between gap-2"><span>{['No high orders','Exactly one','Two or more'][i]}</span><strong>{(100*prob).toFixed(2)}%</strong></div>
            <div className="h-3 rounded bg-[var(--color-bg-subtle)]"><div className="h-full rounded bg-[var(--color-accent)]" style={{width:100*prob+'%'}}/></div>
          </div>)}
          <p aria-live="polite">In batches of {orders}, {(100*p0).toFixed(2)}% of averages equal exactly £1. One high order moves the average to £{(1+9999/orders).toFixed(2)}. These are calculated binomial probabilities, separate from the 400 simulated batches above.</p>
        </details>
      </div>
    </div>
  );
}
