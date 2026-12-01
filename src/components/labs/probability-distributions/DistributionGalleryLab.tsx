import { useId, useMemo, useState } from 'react';
import { binomialPmf, exponentialPdf, poissonPmf } from '@lib/utils/probDistributions';

const W = 680;
const H = 220;
const PAD = { top: 24, right: 24, bottom: 42, left: 48 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function DistributionGalleryLab() {
  const [kind, setKind] = useState<'binomial' | 'poisson' | 'exponential'>('binomial');
  const [binomN, setBinomN] = useState(20);
  const [binomPPct, setBinomPPct] = useState(30); // 5..95
  const [poissonLam, setPoissonLam] = useState(4); // 1..12
  const [expWait, setExpWait] = useState(8); // 2..20 mins

  const p1Id = useId();
  const p2Id = useId();

  const data = useMemo(() => {
    if (kind === 'binomial') {
      const p = binomPPct / 100;
      const bars = Array.from({ length: binomN + 1 }, (_, k) => ({
        x: k,
        y: binomialPmf(k, binomN, p),
      }));
      const maxY = Math.max(0.05, ...bars.map((b) => b.y)) * 1.12;
      const expected = (binomN * p).toFixed(1);
      return {
        type: 'bars' as const,
        bars,
        maxY,
        xLabel: `Number of Email Clicks Out of ${binomN} Sent`,
        summary: `Sending ${binomN} emails with a ${binomPPct}% click rate averages ${expected} clicks. Watch the bars shift right as click chance rises, and grow bell-shaped as n grows.`,
      };
    }
    if (kind === 'poisson') {
      const maxK = 18;
      const bars = Array.from({ length: maxK + 1 }, (_, k) => ({
        x: k,
        y: poissonPmf(k, poissonLam),
      }));
      const maxY = Math.max(0.05, ...bars.map((b) => b.y)) * 1.12;
      const busyProb = Math.round(
        bars.filter((b) => b.x >= poissonLam + 3).reduce((a, b) => a + b.y, 0) * 100,
      );
      return {
        type: 'bars' as const,
        bars,
        maxY,
        xLabel: 'Support Calls Arriving in One Hour',
        summary: `When a clinic averages ${poissonLam} calls/hour, quiet hours and sudden spikes still happen naturally: there is a ${busyProb}% chance of getting ${poissonLam + 3}+ calls in an hour.`,
      };
    }
    // Exponential waiting time
    const maxX = 40;
    const pts = Array.from({ length: 81 }, (_, i) => {
      const x = (i / 80) * maxX;
      return { x, y: exponentialPdf(x, expWait) };
    });
    const maxY = exponentialPdf(0, expWait) * 1.1;
    const within10 = Math.round((1 - Math.exp(-10 / expWait)) * 100);
    return {
      type: 'curve' as const,
      pts,
      maxX,
      maxY,
      xLabel: 'Minutes Waiting for the Next Bus',
      summary: `When buses arrive every ${expWait} minutes on average (randomly spaced), short waits are most common while occasional long delays stretch to the right. Chance a bus arrives within 10 mins: ${within10}%.`,
    };
  }, [kind, binomN, binomPPct, poissonLam, expWait]);

  const sy = (y: number, maxY: number) => Number((PAD.top + (1 - y / maxY) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Three Everyday Shapes Beyond the Bell Curve
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose distribution family">
          {[
            { id: 'binomial' as const, label: 'Binomial (Clicks)' },
            { id: 'poisson' as const, label: 'Poisson (Calls/hr)' },
            { id: 'exponential' as const, label: 'Exponential (Wait)' },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={kind === opt.id}
              onClick={() => setKind(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                kind === opt.id
                  ? 'bg-[#4aaa80] text-[#1c1714]'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* SVG */}
      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label={`Interactive ${kind} probability distribution`}
        >
          <line x1={PAD.left} x2={PAD.left + PW} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />

          {data.type === 'bars' ? (
            <>
              {data.bars.map((b, i) => {
                const slot = PW / data.bars.length;
                const bw = Math.max(4, Number((slot - 4).toFixed(1)));
                const x = Number((PAD.left + i * slot + 2).toFixed(1));
                const y = sy(b.y, data.maxY);
                const h = Math.max(0, Number((PAD.top + PH - y).toFixed(1)));
                const showTick = data.bars.length <= 16 || i % 2 === 0;
                return (
                  <g key={b.x}>
                    <rect x={x} y={y} width={bw} height={h} rx={3} fill="#4aaa80" fillOpacity={0.82} />
                    {showTick && (
                      <text x={Number((x + bw / 2).toFixed(1))} y={H - 20} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                        {b.x}
                      </text>
                    )}
                  </g>
                );
              })}
            </>
          ) : (
            <>
              {(() => {
                const sx = (x: number) => Number((PAD.left + (x / data.maxX) * PW).toFixed(1));
                const pathD = data.pts
                  .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x)},${sy(p.y, data.maxY)}`)
                  .join(' ');
                const areaD = `${pathD} L ${sx(data.maxX)},${(PAD.top + PH).toFixed(1)} L ${sx(0)},${(PAD.top + PH).toFixed(1)} Z`;
                return (
                  <>
                    <path d={areaD} fill="#4aaa80" fillOpacity={0.22} />
                    <path d={pathD} fill="none" stroke="#4aaa80" strokeWidth="3" />
                    {[0, 10, 20, 30, 40].map((m) => (
                      <text key={m} x={sx(m)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                        {m}m
                      </text>
                    ))}
                  </>
                );
              })()}
            </>
          )}

          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {data.xLabel}
          </text>
        </svg>
      </div>

      {/* Sliders */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        {kind === 'binomial' && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={p1Id} className="font-medium text-[var(--color-text)]">
                  Emails Sent (n)
                </label>
                <span className="font-mono text-[var(--color-domain-4)]">{binomN}</span>
              </div>
              <input id={p1Id} type="range" min={5} max={30} step={1} value={binomN} onChange={(e) => setBinomN(Number(e.target.value))} className="w-full accent-[#4aaa80]" />
            </div>
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={p2Id} className="font-medium text-[var(--color-text)]">
                  Click Probability (p)
                </label>
                <span className="font-mono text-[var(--color-domain-4)]">{binomPPct}%</span>
              </div>
              <input id={p2Id} type="range" min={5} max={95} step={5} value={binomPPct} onChange={(e) => setBinomPPct(Number(e.target.value))} className="w-full accent-[#4aaa80]" />
            </div>
          </div>
        )}

        {kind === 'poisson' && (
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={p1Id} className="font-medium text-[var(--color-text)]">
                Average Arrivals per Hour (λ)
              </label>
              <span className="font-mono text-[var(--color-domain-4)]">{poissonLam} calls/hr</span>
            </div>
            <input id={p1Id} type="range" min={1} max={12} step={1} value={poissonLam} onChange={(e) => setPoissonLam(Number(e.target.value))} className="w-full accent-[#4aaa80]" />
          </div>
        )}

        {kind === 'exponential' && (
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={p1Id} className="font-medium text-[var(--color-text)]">
                Average Bus Wait Time (1/λ)
              </label>
              <span className="font-mono text-[var(--color-domain-4)]">{expWait} mins</span>
            </div>
            <input id={p1Id} type="range" min={2} max={20} step={1} value={expWait} onChange={(e) => setExpWait(Number(e.target.value))} className="w-full accent-[#4aaa80]" />
          </div>
        )}

        <p
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {data.summary}
        </p>
      </div>
    </div>
  );
}
