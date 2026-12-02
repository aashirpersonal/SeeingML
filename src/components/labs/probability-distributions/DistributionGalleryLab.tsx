import { useId, useMemo, useState } from 'react';
import { binomialPmf, exponentialPdf, poissonPmf } from '@lib/utils/probDistributions';

const W = 680;
const H = 236;
const PAD = { top: 26, right: 24, bottom: 44, left: 60 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

function buildNicePctAxis(maxRaw: number): { maxY: number; ticks: number[] } {
  const maxPct = Math.max(4, maxRaw * 100);
  const steps = [1, 2, 5, 10, 15, 20, 25];
  const step = steps.find((s) => Math.ceil(maxPct / s) <= 5) ?? 25;
  const topPct = Math.ceil(maxPct / step) * step;
  const ticks: number[] = [];
  for (let v = 0; v <= topPct; v += step) {
    ticks.push(v);
  }
  return { maxY: topPct / 100, ticks };
}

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
      const rawMax = Math.max(0.05, ...bars.map((b) => b.y)) * 1.12;
      const axis = buildNicePctAxis(rawMax);
      const peak = bars.reduce((best, cur) => (cur.y > best.y ? cur : best), bars[0]);
      const expected = (binomN * p).toFixed(1);
      return {
        type: 'bars' as const,
        bars,
        peakX: peak.x,
        peakPct: (peak.y * 100).toFixed(1),
        maxY: axis.maxY,
        yTicks: axis.ticks,
        yLabel: 'Chance (%)',
        xLabel: `Number of Email Clicks Out of ${binomN} Sent`,
        summary: `Sending ${binomN} emails with a ${binomPPct}% click chance averages ${expected} clicks, with ${peak.x} clicks as the single most likely outcome (${(peak.y * 100).toFixed(1)}%). Watch the bars shift right as click chance rises and grow bell-shaped as you send more emails.`,
      };
    }
    if (kind === 'poisson') {
      const maxK = 18;
      const bars = Array.from({ length: maxK + 1 }, (_, k) => ({
        x: k,
        y: poissonPmf(k, poissonLam),
      }));
      const rawMax = Math.max(0.05, ...bars.map((b) => b.y)) * 1.12;
      const axis = buildNicePctAxis(rawMax);
      const peak = bars.reduce((best, cur) => (cur.y > best.y ? cur : best), bars[0]);
      const busyProb = Math.round(
        bars.filter((b) => b.x >= poissonLam + 3).reduce((a, b) => a + b.y, 0) * 100,
      );
      return {
        type: 'bars' as const,
        bars,
        peakX: peak.x,
        peakPct: (peak.y * 100).toFixed(1),
        maxY: axis.maxY,
        yTicks: axis.ticks,
        yLabel: 'Chance (%)',
        xLabel: 'Support Calls Arriving in One Hour',
        summary: `When a clinic averages ${poissonLam} calls per hour, quiet hours and sudden spikes still happen naturally: ${peak.x} calls is most likely (${(peak.y * 100).toFixed(1)}%), and there is a ${busyProb}% chance of getting ${poissonLam + 3} or more calls in one hour.`,
      };
    }
    // Exponential waiting time
    const maxX = 40;
    const pts = Array.from({ length: 81 }, (_, i) => {
      const x = (i / 80) * maxX;
      return { x, y: exponentialPdf(x, expWait) };
    });
    const rawMax = exponentialPdf(0, expWait) * 1.12;
    const axis = buildNicePctAxis(rawMax);
    const within10 = Math.round((1 - Math.exp(-10 / expWait)) * 100);
    return {
      type: 'curve' as const,
      pts,
      maxX,
      within10,
      maxY: axis.maxY,
      yTicks: axis.ticks,
      yLabel: 'Chance / Min (%)',
      xLabel: 'Minutes Waiting for the Next Bus',
      summary: `When buses arrive every ${expWait} minutes on average (randomly spaced), short waits are most common while occasional long delays stretch to the right. Chance a bus arrives within 10 minutes: ${within10}%.`,
    };
  }, [kind, binomN, binomPPct, poissonLam, expWait]);

  const sy = (y: number, maxY: number) => Number((PAD.top + (1 - y / maxY) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ backgroundColor: 'var(--color-domain-4)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Three Everyday Shapes Beyond the Bell Curve
          </span>
        </div>

        <div
          className="flex flex-wrap items-center gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose distribution family"
        >
          {[
            { id: 'binomial' as const, label: 'Binomial (Clicks)' },
            { id: 'poisson' as const, label: 'Poisson (Calls/hr)' },
            { id: 'exponential' as const, label: 'Exponential (Wait)' },
          ].map((opt) => {
            const active = kind === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={active}
                onClick={() => setKind(opt.id)}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-3 py-1 font-medium transition-colors ${
                  active
                    ? 'font-semibold text-[var(--color-text)]'
                    : 'border-transparent text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
                style={
                  active
                    ? {
                        backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 22%, var(--color-bg-elevated))',
                        borderColor: 'var(--color-domain-4)',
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
        Switch scenarios above, then slide the controls below to watch the{' '}
        <strong className="text-[var(--color-text)]">Chance (%)</strong> of every outcome reshape in real time.
      </div>

      {/* SVG */}
      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label={`Interactive ${kind} probability distribution showing chance percentages`}
        >
          {/* Y-axis line, ticks, and horizontal gridlines */}
          <line
            x1={PAD.left}
            x2={PAD.left}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke="var(--color-border)"
          />
          {data.yTicks.map((pct) => {
            const y = sy(pct / 100, data.maxY);
            return (
              <g key={pct}>
                <line
                  x1={PAD.left}
                  x2={PAD.left + PW}
                  y1={y}
                  y2={y}
                  stroke={pct === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
                  strokeDasharray={pct === 0 ? undefined : '3 3'}
                />
                <text
                  x={PAD.left - 8}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {pct}%
                </text>
              </g>
            );
          })}

          {/* Rotated Y-axis title */}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            {data.yLabel}
          </text>

          {data.type === 'bars' ? (
            <>
              {data.bars.map((b, i) => {
                const slot = PW / data.bars.length;
                const bw = Math.max(4, Number((slot - 4).toFixed(1)));
                const x = Number((PAD.left + i * slot + 2).toFixed(1));
                const y = sy(b.y, data.maxY);
                const h = Math.max(0, Number((PAD.top + PH - y).toFixed(1)));
                const showTick = data.bars.length <= 16 || i % 2 === 0;
                const isPeak = b.x === data.peakX;
                return (
                  <g key={b.x}>
                    <rect
                      x={x}
                      y={y}
                      width={bw}
                      height={h}
                      rx={3}
                      fill="var(--color-domain-4)"
                      fillOpacity={isPeak ? 0.96 : 0.65}
                    />
                    {isPeak && (
                      <text
                        x={Number((x + bw / 2).toFixed(1))}
                        y={Math.max(PAD.top - 6, y - 6)}
                        textAnchor="middle"
                        fontSize="9.5"
                        fontWeight="700"
                        fontFamily="var(--font-mono)"
                        fill="var(--color-text)"
                      >
                        {data.peakPct}%
                      </text>
                    )}
                    {showTick && (
                      <text
                        x={Number((x + bw / 2).toFixed(1))}
                        y={H - 22}
                        textAnchor="middle"
                        fontSize="9.5"
                        fontFamily="var(--font-mono)"
                        fill="var(--color-text-subtle)"
                      >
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
                const baseY = (PAD.top + PH).toFixed(1);
                const pathD = data.pts
                  .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x)},${sy(p.y, data.maxY)}`)
                  .join(' ');
                const areaD = `${pathD} L ${sx(data.maxX)},${baseY} L ${sx(0)},${baseY} Z`;
                const withinPts = data.pts.filter((p) => p.x <= 10);
                const withinAreaD =
                  withinPts.length > 1
                    ? `${withinPts
                        .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x)},${sy(p.y, data.maxY)}`)
                        .join(' ')} L ${sx(10)},${baseY} L ${sx(0)},${baseY} Z`
                    : '';
                const x10 = sx(10);
                return (
                  <>
                    <path d={areaD} fill="var(--color-domain-4)" fillOpacity={0.15} />
                    {withinAreaD && <path d={withinAreaD} fill="var(--color-domain-4)" fillOpacity={0.35} />}
                    <path d={pathD} fill="none" stroke="var(--color-domain-4)" strokeWidth="3" />
                    <line
                      x1={x10}
                      x2={x10}
                      y1={PAD.top + 8}
                      y2={PAD.top + PH}
                      stroke="var(--color-domain-4)"
                      strokeDasharray="4 4"
                      strokeWidth="1.6"
                    />
                    <rect
                      x={x10 + 8}
                      y={PAD.top + 6}
                      width={132}
                      height={22}
                      rx={6}
                      fill="var(--color-bg-elevated)"
                      stroke="var(--color-domain-4)"
                      strokeWidth="1.4"
                    />
                    <text
                      x={x10 + 74}
                      y={PAD.top + 20.5}
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight="600"
                      fill="var(--color-text)"
                    >
                      Within 10m: {data.within10}%
                    </text>
                    {[0, 10, 20, 30, 40].map((m) => (
                      <text
                        key={m}
                        x={sx(m)}
                        y={H - 22}
                        textAnchor="middle"
                        fontSize="10"
                        fontFamily="var(--font-mono)"
                        fill="var(--color-text-subtle)"
                      >
                        {m}m
                      </text>
                    ))}
                  </>
                );
              })()}
            </>
          )}

          <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {data.xLabel}
          </text>
        </svg>
      </div>

      {/* Sliders */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        {kind === 'binomial' && (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={p1Id} className="font-medium text-[var(--color-text)]">
                  Emails Sent
                </label>
                <span className="font-mono text-[var(--color-domain-4)]">{binomN} emails</span>
              </div>
              <input
                id={p1Id}
                type="range"
                min={5}
                max={30}
                step={1}
                value={binomN}
                onChange={(e) => setBinomN(Number(e.target.value))}
                className="w-full cursor-pointer"
                style={{ accentColor: 'var(--color-domain-4)' }}
              />
            </div>
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={p2Id} className="font-medium text-[var(--color-text)]">
                  Click Chance (%)
                </label>
                <span className="font-mono text-[var(--color-domain-4)]">{binomPPct}%</span>
              </div>
              <input
                id={p2Id}
                type="range"
                min={5}
                max={95}
                step={5}
                value={binomPPct}
                onChange={(e) => setBinomPPct(Number(e.target.value))}
                className="w-full cursor-pointer"
                style={{ accentColor: 'var(--color-domain-4)' }}
              />
            </div>
          </div>
        )}

        {kind === 'poisson' && (
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={p1Id} className="font-medium text-[var(--color-text)]">
                Average Calls per Hour
              </label>
              <span className="font-mono text-[var(--color-domain-4)]">{poissonLam} calls/hr</span>
            </div>
            <input
              id={p1Id}
              type="range"
              min={1}
              max={12}
              step={1}
              value={poissonLam}
              onChange={(e) => setPoissonLam(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: 'var(--color-domain-4)' }}
            />
          </div>
        )}

        {kind === 'exponential' && (
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={p1Id} className="font-medium text-[var(--color-text)]">
                Average Bus Wait (Minutes)
              </label>
              <span className="font-mono text-[var(--color-domain-4)]">{expWait} min</span>
            </div>
            <input
              id={p1Id}
              type="range"
              min={2}
              max={20}
              step={1}
              value={expWait}
              onChange={(e) => setExpWait(Number(e.target.value))}
              className="w-full cursor-pointer"
              style={{ accentColor: 'var(--color-domain-4)' }}
            />
          </div>
        )}

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {data.summary}
        </div>
      </div>
    </div>
  );
}
