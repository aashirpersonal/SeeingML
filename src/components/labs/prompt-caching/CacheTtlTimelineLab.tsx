import { useId, useMemo, useState } from 'react';
import {
  TTL_PRESETS,
  simulateTtlTimeline,
  type TtlPresetId,
  type TtlStrategyId,
  type TtlTurnPoint,
} from '@lib/utils/promptCachingEngine';

const STRATEGY_OPTIONS: readonly {
  readonly id: TtlStrategyId;
  readonly label: string;
  readonly meta: string;
}[] = [
  { id: 'anthropic-5m', label: 'Anthropic 5-min TTL', meta: '1.25x write · 0.10x read' },
  { id: 'anthropic-1h', label: 'Anthropic 1-hour TTL', meta: '2.0x write · 0.10x read' },
  { id: 'openai-auto', label: 'OpenAI Auto (~8m TTL)', meta: '1.0x write · 0.25x read' },
  { id: 'no-cache', label: 'No Caching Baseline', meta: '1.0x every turn' },
];

function formatGapSeconds(seconds: number): string {
  if (seconds < 60) return `${seconds} sec`;
  const mins = seconds / 60;
  if (Number.isInteger(mins)) return `${mins} min`;
  return `${mins.toFixed(1)} min`;
}

function formatUsdCompact(v: number): string {
  if (v >= 100) return `$${Math.round(v).toLocaleString()}`;
  if (v >= 1) return `$${v.toFixed(2)}`;
  if (v >= 0.01) return `$${v.toFixed(3)}`;
  return `$${v.toFixed(4)}`;
}

function nodeColors(status: TtlTurnPoint['status']): {
  fill: string;
  stroke: string;
  badge: string;
  short: string;
} {
  switch (status) {
    case 'WRITE':
      return {
        fill: 'var(--color-domain-5)',
        stroke: 'var(--color-domain-5)',
        badge: 'WRITE',
        short: 'W',
      };
    case 'HIT':
      return {
        fill: 'var(--color-domain-4)',
        stroke: 'var(--color-domain-4)',
        badge: 'HIT',
        short: 'H',
      };
    case 'EXPIRED_REWRITE':
      return {
        fill: 'var(--color-domain-6)',
        stroke: 'var(--color-domain-6)',
        badge: 'EXPIRED',
        short: '!',
      };
    case 'UNCACHED':
    default:
      return {
        fill: 'var(--color-text-subtle)',
        stroke: 'var(--color-border)',
        badge: '1.0x',
        short: '1x',
      };
  }
}

export function CacheTtlTimelineLab() {
  const [activePreset, setActivePreset] = useState<TtlPresetId | 'custom'>('active-chat');
  const [strategy, setStrategy] = useState<TtlStrategyId>('anthropic-5m');
  const [gapSeconds, setGapSeconds] = useState<number>(120); // 2 min default
  const [turns, setTurns] = useState<number>(8);

  const gapSliderId = useId();
  const turnsSliderId = useId();

  const gapMinutes = Number((gapSeconds / 60).toFixed(2));

  const sim = useMemo(
    () =>
      simulateTtlTimeline({
        strategy,
        turns,
        gapMinutesBetweenTurns: gapMinutes,
        cachedPrefixTokens: 18000,
        uncachedTailTokens: 600,
        sessionsPerDay: 500,
      }),
    [strategy, turns, gapMinutes],
  );

  const applyPreset = (presetId: TtlPresetId) => {
    const p = TTL_PRESETS.find((item) => item.id === presetId);
    if (!p) return;
    setActivePreset(presetId);
    setStrategy(p.strategy);
    setTurns(p.turns);
    setGapSeconds(Math.max(20, Math.round(p.gapMinutes * 60)));
  };

  // SVG Geometry for Timeline (720 x 162)
  const TL_LEFT = 46;
  const TL_RIGHT = 674;
  const TL_Y = 74;
  const tlSpacing = sim.points.length > 1 ? (TL_RIGHT - TL_LEFT) / (sim.points.length - 1) : 0;

  // SVG Geometry for Cumulative Cost Curve (720 x 210)
  const CH_LEFT = 62;
  const CH_RIGHT = 684;
  const CH_TOP = 26;
  const CH_BOTTOM = 168;
  const CH_W = CH_RIGHT - CH_LEFT;
  const CH_H = CH_BOTTOM - CH_TOP;

  const maxY = Math.max(
    sim.baselineTotalCostUsd,
    sim.totalCostUsd,
    0.05,
  ) * 1.12;

  const xForTurn = (turn: number): number => {
    if (sim.points.length === 1) return Number((CH_LEFT + CH_W * 0.5).toFixed(1));
    return Number((CH_LEFT + ((turn - 1) / (sim.points.length - 1)) * CH_W).toFixed(1));
  };

  const yForCost = (cost: number): number =>
    Number((CH_BOTTOM - (cost / maxY) * CH_H).toFixed(1));

  const baselinePolyline = sim.points
    .map((p) => `${xForTurn(p.turn)},${yForCost(p.cumulativeBaselineUsd)}`)
    .join(' ');
  const cachedPolyline = sim.points
    .map((p) => `${xForTurn(p.turn)},${yForCost(p.cumulativeCostUsd)}`)
    .join(' ');

  const areaPolygon =
    sim.points.length > 1
      ? [
          ...sim.points.map((p) => `${xForTurn(p.turn)},${yForCost(p.cumulativeCostUsd)}`),
          ...[...sim.points]
            .reverse()
            .map((p) => `${xForTurn(p.turn)},${yForCost(p.cumulativeBaselineUsd)}`),
        ].join(' ')
      : '';

  const breakEvenPoint = sim.breakEvenTurn
    ? sim.points.find((p) => p.turn === sim.breakEvenTurn) ?? null
    : null;

  const ttlFillRatio =
    sim.ttlMinutes > 0 ? Math.min(1, Number((gapMinutes / sim.ttlMinutes).toFixed(3))) : 1;
  const isExpiredGap = sim.ttlMinutes > 0 && gapMinutes > sim.ttlMinutes;

  return (
    <section
      aria-label="Prompt Cache TTL Cliff and Write-vs-Read Economics Interactive Lab"
      className="not-prose my-6 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] shadow-sm"
    >
      {/* Header + Presets */}
      <div className="border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--color-domain-5)]/45 bg-[var(--color-domain-5)]/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-[var(--color-text)]">
              LAB 3 · TTL CLIFF &amp; ECONOMICS
            </span>
            <h3 className="m-0 text-sm font-bold text-[var(--color-text)]">
              Watch the 5-Minute TTL Cliff and Break-Even Turn
            </h3>
          </div>

          <span
            style={{
              backgroundColor: sim.isLosingMoney
                ? 'var(--color-domain-6)'
                : sim.strategy === 'no-cache'
                  ? 'var(--color-bg)'
                  : 'var(--color-domain-4)',
              color: sim.strategy === 'no-cache' ? 'var(--color-text-muted)' : '#ffffff',
              borderColor: sim.isLosingMoney
                ? 'var(--color-domain-6)'
                : sim.strategy === 'no-cache'
                  ? 'var(--color-border)'
                  : 'var(--color-domain-4)',
            }}
            className="rounded-full border px-3 py-0.5 font-mono text-[11px] font-bold"
          >
            {sim.isLosingMoney
              ? `LOSES MONEY (+${Math.abs(sim.savingsPct).toFixed(1)}% COST)`
              : sim.strategy === 'no-cache'
                ? 'UNCACHED BASELINE'
                : `SAVES ${sim.savingsPct.toFixed(1)}%`}
          </span>
        </div>

        {/* 4 Real-World Workload Presets */}
        <div
          className="mt-3 flex flex-wrap gap-1.5"
          role="group"
          aria-label="Real-world workload presets"
        >
          {TTL_PRESETS.map((preset) => {
            const active = activePreset === preset.id;
            const isTrap = preset.id === 'slow-review' || preset.id === 'one-shot-batch';
            return (
              <button
                key={preset.id}
                type="button"
                aria-pressed={active}
                onClick={() => applyPreset(preset.id)}
                className={`min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  active
                    ? isTrap
                      ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                      : 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Controls Row: Strategy Switcher + Gap Slider + Turns Slider */}
      <div className="grid grid-cols-1 gap-4 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-3.5 sm:px-5 lg:grid-cols-12">
        {/* Strategy Switcher */}
        <div className="lg:col-span-6">
          <span className="block font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
            Cache Strategy / TTL Policy
          </span>
          <div
            className="mt-1.5 grid grid-cols-2 gap-1.5"
            role="group"
            aria-label="Select cache TTL strategy"
          >
            {STRATEGY_OPTIONS.map((opt) => {
              const active = strategy === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => {
                    setStrategy(opt.id);
                    setActivePreset('custom');
                  }}
                  className={`flex min-h-[42px] cursor-pointer flex-col items-start justify-center rounded-[var(--radius-md)] border px-2.5 py-1.5 text-left transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    active
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                  }`}
                >
                  <span className="text-xs font-bold leading-tight">{opt.label}</span>
                  <span className="font-mono text-[10px] text-[var(--color-text-subtle)]">
                    {opt.meta}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Sliders */}
        <div className="flex flex-col justify-center gap-3 lg:col-span-6">
          <div>
            <div className="flex items-center justify-between text-xs">
              <label htmlFor={gapSliderId} className="font-semibold text-[var(--color-text)]">
                Gap Between Turns
              </label>
              <span
                className="font-mono font-bold"
                style={{
                  color: isExpiredGap ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                }}
              >
                {formatGapSeconds(gapSeconds)}
                {sim.ttlMinutes > 0
                  ? isExpiredGap
                    ? ` (> ${sim.ttlMinutes}m TTL!)`
                    : ` (within ${sim.ttlMinutes}m TTL)`
                  : ''}
              </span>
            </div>
            <input
              id={gapSliderId}
              type="range"
              min={20}
              max={900}
              step={10}
              value={gapSeconds}
              onChange={(e) => {
                setGapSeconds(Number(e.target.value));
                setActivePreset('custom');
              }}
              className="vdb-range mt-1.5 w-full"
            />
            <div className="mt-0.5 flex justify-between font-mono text-[10px] text-[var(--color-text-subtle)]">
              <span>20s</span>
              <span>2m</span>
              <span className="font-bold text-[var(--color-domain-5)]">5m cliff</span>
              <span>10m</span>
              <span>15m</span>
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between text-xs">
              <label htmlFor={turnsSliderId} className="font-semibold text-[var(--color-text)]">
                Turns in Session
              </label>
              <span className="font-mono font-bold text-[var(--color-text)]">
                {turns} turn{turns === 1 ? '' : 's'} (18K cached prefix)
              </span>
            </div>
            <input
              id={turnsSliderId}
              type="range"
              min={1}
              max={12}
              step={1}
              value={turns}
              onChange={(e) => {
                setTurns(Number(e.target.value));
                setActivePreset('custom');
              }}
              className="vdb-range mt-1.5 w-full"
            />
          </div>
        </div>
      </div>

      {/* Visuals Stack: Timeline SVG + Cumulative Cost Curve SVG */}
      <div className="flex flex-col gap-4 p-4 sm:p-5">
        {/* 1. Multi-Turn TTL Timeline SVG */}
        <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-mono font-semibold text-[var(--color-text)]">
              Session Turn Timeline (Sliding TTL Decay Between Turns)
            </span>
            <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
              Writes: {sim.writeCount} · Hits: {sim.hitCount} · Expired: {sim.expiredCount}
            </span>
          </div>

          <svg
            role="img"
            aria-label={`Session timeline across ${sim.turns} turns with ${formatGapSeconds(gapSeconds)} between turns: ${sim.writeCount} initial write, ${sim.hitCount} cache hits, and ${sim.expiredCount} expired re-writes.`}
            viewBox="0 0 720 156"
            className="h-auto w-full"
          >
            {/* Connectors with TTL decay progress bars between turns */}
            {sim.points.map((pt, idx) => {
              if (idx === sim.points.length - 1) return null;
              const x1 = Number((TL_LEFT + idx * tlSpacing).toFixed(1));
              const x2 = Number((TL_LEFT + (idx + 1) * tlSpacing).toFixed(1));
              const segStart = x1 + 20;
              const segEnd = x2 - 20;
              const segW = Math.max(8, segEnd - segStart);
              const nextExpired = sim.points[idx + 1].status === 'EXPIRED_REWRITE';
              const fillW = Number((segW * ttlFillRatio).toFixed(1));

              return (
                <g key={`link-${pt.turn}`}>
                  {/* Track */}
                  <rect
                    x={segStart}
                    y={TL_Y - 4}
                    width={segW}
                    height="8"
                    rx="4"
                    fill="var(--color-bg-elevated)"
                    stroke="var(--color-border)"
                    strokeWidth="0.8"
                  />
                  {/* TTL Elapsed Fill */}
                  {sim.strategy !== 'no-cache' && (
                    <rect
                      x={segStart}
                      y={TL_Y - 4}
                      width={fillW}
                      height="8"
                      rx="4"
                      fill={nextExpired ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                      fillOpacity="0.78"
                    />
                  )}
                  {/* Expiry cliff slash */}
                  {nextExpired && segW >= 24 && (
                    <line
                      x1={Number((segStart + segW * 0.65).toFixed(1))}
                      y1={TL_Y - 12}
                      x2={Number((segStart + segW * 0.65).toFixed(1))}
                      y2={TL_Y + 12}
                      stroke="var(--color-domain-6)"
                      strokeWidth="2"
                      strokeDasharray="3 2"
                    />
                  )}
                  {/* Gap duration label on first link */}
                  {idx === 0 && segW >= 32 && (
                    <text
                      x={Number(((segStart + segEnd) / 2).toFixed(1))}
                      y={TL_Y - 14}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight="600"
                      fontFamily="var(--font-mono)"
                      fill={nextExpired ? 'var(--color-domain-6)' : 'var(--color-text-subtle)'}
                    >
                      +{formatGapSeconds(gapSeconds)}
                    </text>
                  )}
                </g>
              );
            })}

            {/* Turn Nodes */}
            {sim.points.map((pt, idx) => {
              const cx =
                sim.points.length === 1
                  ? 360
                  : Number((TL_LEFT + idx * tlSpacing).toFixed(1));
              const c = nodeColors(pt.status);
              return (
                <g key={`node-${pt.turn}`}>
                  <circle
                    cx={cx}
                    cy={TL_Y}
                    r="18"
                    fill={c.fill}
                    fillOpacity="0.2"
                    stroke={c.stroke}
                    strokeWidth="2.4"
                  />
                  <text
                    x={cx}
                    y={TL_Y + 4}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="800"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text)"
                  >
                    T{pt.turn}
                  </text>
                  {/* Status pill below node */}
                  <text
                    x={cx}
                    y={TL_Y + 34}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill={c.fill}
                  >
                    {c.badge}
                  </text>
                  {/* Timestamp below status */}
                  <text
                    x={cx}
                    y={TL_Y + 48}
                    textAnchor="middle"
                    fontSize="9"
                    fontFamily="var(--font-mono)"
                    fill="var(--color-text-subtle)"
                  >
                    {pt.elapsedMin === 0 ? '0m' : `${pt.elapsedMin}m`}
                  </text>
                </g>
              );
            })}

            {/* Compact legend */}
            <g transform="translate(26, 20)">
              <circle cx="6" cy="-3" r="4.5" fill="var(--color-domain-5)" />
              <text x="16" y="0" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Cold Write
              </text>
              <circle cx="110" cy="-3" r="4.5" fill="var(--color-domain-4)" />
              <text x="120" y="0" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Cache Hit (TTL Refreshed)
              </text>
              <circle cx="305" cy="-3" r="4.5" fill="var(--color-domain-6)" />
              <text x="315" y="0" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
                Expired -&gt; Full Re-Write
              </text>
            </g>
          </svg>
        </div>

        {/* 2. Synced Cumulative Cost Curve SVG + Metrics */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3 lg:col-span-8">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-mono font-semibold text-[var(--color-text)]">
                Cumulative Session Input Cost (Cached vs. Uncached)
              </span>
              <span className="font-mono text-[11px] text-[var(--color-text-subtle)]">
                {sim.breakEvenTurn
                  ? `Break-even at Turn ${sim.breakEvenTurn}`
                  : sim.strategy === 'no-cache'
                    ? 'Baseline curve'
                    : 'Never breaks even!'}
              </span>
            </div>

            <svg
              role="img"
              aria-label={`Cumulative cost chart across ${sim.turns} turns: cached total is ${formatUsdCompact(sim.totalCostUsd)} compared to uncached baseline ${formatUsdCompact(sim.baselineTotalCostUsd)}.`}
              viewBox="0 0 720 206"
              className="h-auto w-full"
            >
              {/* Horizontal Grid Lines */}
              {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                const y = Number((CH_BOTTOM - frac * CH_H).toFixed(1));
                const val = maxY * frac;
                return (
                  <g key={`grid-${frac}`}>
                    <line
                      x1={CH_LEFT}
                      y1={y}
                      x2={CH_RIGHT}
                      y2={y}
                      stroke="var(--color-border-subtle)"
                      strokeWidth="1"
                    />
                    <text
                      x={CH_LEFT - 8}
                      y={y + 3.5}
                      textAnchor="end"
                      fontSize="9.5"
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text-subtle)"
                    >
                      {formatUsdCompact(val)}
                    </text>
                  </g>
                );
              })}

              {/* Shaded Savings or Loss Zone */}
              {areaPolygon && sim.strategy !== 'no-cache' && (
                <polygon
                  points={areaPolygon}
                  fill={sim.isLosingMoney ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                  fillOpacity="0.14"
                />
              )}

              {/* Baseline Uncached Line */}
              {sim.points.length > 1 ? (
                <polyline
                  points={baselinePolyline}
                  fill="none"
                  stroke="var(--color-text-subtle)"
                  strokeWidth="2.2"
                  strokeDasharray="6 4"
                />
              ) : null}

              {/* Cached Cumulative Curve */}
              {sim.points.length > 1 ? (
                <polyline
                  points={cachedPolyline}
                  fill="none"
                  stroke={
                    sim.isLosingMoney
                      ? 'var(--color-domain-6)'
                      : sim.strategy === 'no-cache'
                        ? 'var(--color-text-subtle)'
                        : 'var(--color-domain-4)'
                  }
                  strokeWidth="3"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              ) : null}

              {/* Data dots */}
              {sim.points.map((pt) => {
                const x = xForTurn(pt.turn);
                const yBase = yForCost(pt.cumulativeBaselineUsd);
                const yCache = yForCost(pt.cumulativeCostUsd);
                const c = nodeColors(pt.status);
                return (
                  <g key={`pt-${pt.turn}`}>
                    <circle cx={x} cy={yBase} r="3.5" fill="var(--color-text-subtle)" />
                    <circle
                      cx={x}
                      cy={yCache}
                      r="5"
                      fill={c.fill}
                      stroke="var(--color-bg)"
                      strokeWidth="1.5"
                    />
                    <text
                      x={x}
                      y={CH_BOTTOM + 16}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text-subtle)"
                    >
                      T{pt.turn}
                    </text>
                  </g>
                );
              })}

              {/* Break-Even Annotation */}
              {breakEvenPoint && (
                <g>
                  <line
                    x1={xForTurn(breakEvenPoint.turn)}
                    y1={CH_TOP}
                    x2={xForTurn(breakEvenPoint.turn)}
                    y2={CH_BOTTOM}
                    stroke="var(--color-accent)"
                    strokeWidth="1.4"
                    strokeDasharray="4 3"
                  />
                  <rect
                    x={Math.min(CH_RIGHT - 122, Math.max(CH_LEFT + 4, xForTurn(breakEvenPoint.turn) - 56))}
                    y="4"
                    width="116"
                    height="18"
                    rx="9"
                    fill="var(--color-accent)"
                  />
                  <text
                    x={Math.min(CH_RIGHT - 64, Math.max(CH_LEFT + 62, xForTurn(breakEvenPoint.turn) + 2))}
                    y="16.5"
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fontFamily="var(--font-mono)"
                    fill="#ffffff"
                  >
                    BREAK-EVEN T{breakEvenPoint.turn}
                  </text>
                </g>
              )}

              {/* End labels (collision-free regardless of whether cached is above or below baseline) */}
              {sim.points.length > 0 && (() => {
                const last = sim.points[sim.points.length - 1];
                const rawBaseY = yForCost(last.cumulativeBaselineUsd);
                const rawCacheY = yForCost(last.cumulativeCostUsd);
                const cachedAbove = rawCacheY <= rawBaseY;
                let baseLabelY = cachedAbove ? rawBaseY + 15 : rawBaseY - 9;
                let cacheLabelY = cachedAbove ? rawCacheY - 9 : rawCacheY + 15;

                // Enforce at least 16px separation and keep both labels inside chart plot area
                const minGap = 16;
                if (sim.strategy !== 'no-cache' && Math.abs(baseLabelY - cacheLabelY) < minGap) {
                  const mid = (rawBaseY + rawCacheY) / 2;
                  if (cachedAbove) {
                    cacheLabelY = mid - minGap / 2;
                    baseLabelY = mid + minGap / 2;
                  } else {
                    baseLabelY = mid - minGap / 2;
                    cacheLabelY = mid + minGap / 2;
                  }
                }
                baseLabelY = Number(Math.min(CH_BOTTOM - 5, Math.max(CH_TOP + 12, baseLabelY)).toFixed(1));
                cacheLabelY = Number(Math.min(CH_BOTTOM - 5, Math.max(CH_TOP + 12, cacheLabelY)).toFixed(1));

                const labelX = sim.points.length === 1 ? Number((xForTurn(1) + 12).toFixed(1)) : CH_RIGHT - 4;
                const labelAnchor = sim.points.length === 1 ? 'start' : 'end';

                return (
                  <g>
                    <text
                      x={labelX}
                      y={baseLabelY}
                      textAnchor={labelAnchor}
                      fontSize="10"
                      fontWeight="600"
                      fontFamily="var(--font-mono)"
                      fill="var(--color-text-subtle)"
                    >
                      Uncached {formatUsdCompact(last.cumulativeBaselineUsd)}
                    </text>
                    {sim.strategy !== 'no-cache' && (
                      <text
                        x={labelX}
                        y={cacheLabelY}
                        textAnchor={labelAnchor}
                        fontSize="10.5"
                        fontWeight="700"
                        fontFamily="var(--font-mono)"
                        fill={sim.isLosingMoney ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}
                      >
                        Cached {formatUsdCompact(last.cumulativeCostUsd)}
                      </text>
                    )}
                  </g>
                );
              })()}
            </svg>
          </div>

          {/* Right Summary Cards */}
          <div className="flex flex-col justify-between gap-2.5 lg:col-span-4">
            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                Session Total ({sim.turns} Turn{sim.turns === 1 ? '' : 's'})
              </span>
              <div className="mt-1 flex items-baseline gap-2">
                <span
                  className="font-mono text-xl font-bold"
                  style={{
                    color: sim.isLosingMoney
                      ? 'var(--color-domain-6)'
                      : sim.strategy === 'no-cache'
                        ? 'var(--color-text)'
                        : 'var(--color-domain-4)',
                  }}
                >
                  {formatUsdCompact(sim.totalCostUsd)}
                </span>
                <span className="font-mono text-xs text-[var(--color-text-subtle)]">
                  vs {formatUsdCompact(sim.baselineTotalCostUsd)}
                </span>
              </div>
            </div>

            <div className="rounded-[var(--radius-lg)] border border-[var(--color-border)] bg-[var(--color-bg)] p-3">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--color-text-subtle)]">
                Monthly Impact (500/day)
              </span>
              <div
                className="mt-1 font-mono text-lg font-bold"
                style={{
                  color: sim.isLosingMoney
                    ? 'var(--color-domain-6)'
                    : sim.monthlyDeltaUsd > 0
                      ? 'var(--color-domain-4)'
                      : 'var(--color-text)',
                }}
              >
                {sim.isLosingMoney
                  ? `+${formatUsdCompact(Math.abs(sim.monthlyDeltaUsd))}/mo loss`
                  : sim.monthlyDeltaUsd > 0
                    ? `-${formatUsdCompact(sim.monthlyDeltaUsd)}/mo saved`
                    : `${formatUsdCompact(sim.monthlyBaselineUsd)}/mo`}
              </div>
            </div>

            {sim.isLosingMoney && sim.strategy === 'anthropic-5m' && sim.expiredCount > 0 && (
              <button
                type="button"
                onClick={() => {
                  setStrategy('anthropic-1h');
                  setActivePreset('custom');
                }}
                className="min-h-[40px] w-full cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-4)] bg-[var(--color-domain-4)] px-3 py-2 text-xs font-bold text-white transition-opacity hover:opacity-90 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                Fix Cliff: Switch to 1-Hour TTL -&gt;
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Coach Verdict Bar */}
      <div
        aria-live="polite"
        style={{
          borderTopColor: sim.isLosingMoney
            ? 'var(--color-domain-6)'
            : sim.strategy === 'no-cache'
              ? 'var(--color-border)'
              : 'var(--color-domain-4)',
          backgroundColor: sim.isLosingMoney
            ? 'color-mix(in srgb, var(--color-domain-6) 11%, var(--color-bg-elevated))'
            : sim.strategy === 'no-cache'
              ? 'var(--color-bg-elevated)'
              : 'color-mix(in srgb, var(--color-domain-4) 10%, var(--color-bg-elevated))',
        }}
        className="flex items-start gap-2.5 border-t px-4 py-3 sm:px-5"
      >
        <span
          aria-hidden="true"
          style={{
            backgroundColor: sim.isLosingMoney
              ? 'var(--color-domain-6)'
              : sim.strategy === 'no-cache'
                ? 'var(--color-text-subtle)'
                : 'var(--color-domain-4)',
          }}
          className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full"
        />
        <div className="m-0 text-xs leading-relaxed font-medium text-[var(--color-text)] sm:text-sm">
          {sim.verdict}
        </div>
      </div>
    </section>
  );
}
