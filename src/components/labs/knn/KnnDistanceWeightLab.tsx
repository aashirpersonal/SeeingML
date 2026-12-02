import { useId, useState } from 'react';

interface NeighborPoint {
  readonly name: string;
  readonly shortName: string;
  readonly roast: 'Dark' | 'Light';
  readonly dist: number;
  readonly x: number;
  readonly y: number;
  readonly labelX: number;
  readonly labelY: number;
  readonly badgeX: number;
  readonly badgeY: number;
}

const QUERY = { x: 112, y: 96 };

// Positions match exact pixel scale (1 distance unit = 11 px)
const NEIGHBORS: readonly NeighborPoint[] = [
  {
    name: 'Dark Bean #1',
    shortName: 'Dark #1',
    roast: 'Dark',
    dist: 4,
    x: 152,
    y: 78,
    labelX: 162,
    labelY: 56,
    badgeX: 162,
    badgeY: 34,
  },
  {
    name: 'Light Bean #1',
    shortName: 'Light #1',
    roast: 'Light',
    dist: 32,
    x: 460,
    y: 50,
    labelX: 460,
    labelY: 26,
    badgeX: 460,
    badgeY: 74,
  },
  {
    name: 'Light Bean #2',
    shortName: 'Light #2',
    roast: 'Light',
    dist: 38,
    x: 528,
    y: 136,
    labelX: 528,
    labelY: 162,
    badgeX: 528,
    badgeY: 112,
  },
];

export function KnnDistanceWeightLab() {
  const [weighted, setWeighted] = useState(false);
  const clipId = useId();

  const votes = NEIGHBORS.map((n) => {
    const raw = weighted ? 1 / n.dist : 1;
    const weight = weighted ? Number(raw.toFixed(3)) : 1;
    const displayWeight = weighted ? (n.dist === 4 ? '0.25' : weight.toFixed(3)) : '1';
    const formula = weighted ? `1 ÷ ${n.dist} = ${displayWeight}` : 'Equal vote = 1';
    return {
      ...n,
      weight,
      displayWeight,
      formula,
    };
  });

  const darkTotal = Number(
    votes
      .filter((v) => v.roast === 'Dark')
      .reduce((a, b) => a + b.weight, 0)
      .toFixed(3),
  );
  const lightTotal = Number(
    votes
      .filter((v) => v.roast === 'Light')
      .reduce((a, b) => a + b.weight, 0)
      .toFixed(3),
  );
  const grandTotal = darkTotal + lightTotal;
  const darkPct = Math.round((darkTotal / grandTotal) * 100);
  const lightPct = 100 - darkPct;
  const winner = darkTotal > lightTotal ? 'Dark' : 'Light';

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Uniform Votes vs. Distance-Weighted Votes (1 ÷ d)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose voting rule"
        >
          <button
            type="button"
            aria-pressed={!weighted}
            onClick={() => setWeighted(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              !weighted
                ? 'bg-[var(--color-accent)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Uniform (Equal Votes)
          </button>
          <button
            type="button"
            aria-pressed={weighted}
            onClick={() => setWeighted(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
              weighted
                ? 'bg-[var(--color-domain-5)] text-white'
                : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Distance-Weighted (1 ÷ d)
          </button>
        </div>
      </div>

      <div className="p-5">
        {/* Mini 2D Spatial Map showing true relative distances */}
        <div className="mb-4 overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2">
          <svg
            viewBox="0 0 640 180"
            className="h-auto w-full select-none"
            aria-label="2D distance map showing mystery cup at distance 4 from Dark Bean 1 and far away at distances 32 and 38 from Light Beans 1 and 2"
          >
            <defs>
              <clipPath id={clipId}>
                <rect x={8} y={8} width={624} height={164} rx={8} />
              </clipPath>
            </defs>

            {/* Subtle spatial backdrop grid */}
            <g clipPath={`url(#${clipId})`}>
              {[80, 160, 240, 320, 400, 480, 560].map((gx) => (
                <line key={gx} x1={gx} x2={gx} y1={8} y2={172} stroke="var(--color-border-subtle)" strokeOpacity={0.55} />
              ))}
              {[48, 96, 144].map((gy) => (
                <line key={gy} x1={8} x2={632} y1={gy} y2={gy} stroke="var(--color-border-subtle)" strokeOpacity={0.55} />
              ))}

              {/* K = 3 Search Radius Circle */}
              <circle
                cx={QUERY.x}
                cy={QUERY.y}
                r={418}
                fill="var(--color-accent)"
                fillOpacity={0.05}
                stroke="var(--color-accent)"
                strokeWidth="1.5"
                strokeDasharray="6 4"
                opacity={0.7}
              />
            </g>

            {/* Distance rays (line thickness reflects vote loudness!) */}
            {votes.map((v) => {
              const col = v.roast === 'Dark' ? 'var(--color-domain-5)' : 'var(--color-domain-4)';
              const strokeW = weighted ? (v.dist <= 10 ? 5 : 1.4) : 2.4;
              const lineOpacity = weighted ? (v.dist <= 10 ? 0.95 : 0.4) : 0.78;
              return (
                <line
                  key={`ray-${v.name}`}
                  x1={QUERY.x}
                  y1={QUERY.y}
                  x2={v.x}
                  y2={v.y}
                  stroke={col}
                  strokeWidth={strokeW}
                  strokeDasharray={weighted && v.dist > 10 ? '4 4' : undefined}
                  opacity={lineOpacity}
                />
              );
            })}

            {/* Neighbor dots + labels + live vote badges */}
            {votes.map((v) => {
              const col = v.roast === 'Dark' ? 'var(--color-domain-5)' : 'var(--color-domain-4)';
              const dotR = weighted ? (v.dist <= 10 ? 9.5 : 6) : 7.5;
              return (
                <g key={v.name}>
                  <circle cx={v.x} cy={v.y} r={dotR + 4} fill="none" stroke={col} strokeWidth="1.5" opacity={weighted && v.dist > 10 ? 0.35 : 0.85} />
                  <circle cx={v.x} cy={v.y} r={dotR} fill={col} stroke="var(--color-bg)" strokeWidth="2" />
                  <text
                    x={v.labelX}
                    y={v.labelY}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontWeight="600"
                    fill="var(--color-text)"
                  >
                    {v.shortName} (dist = {v.dist})
                  </text>
                  <rect
                    x={v.badgeX - 36}
                    y={v.badgeY - 11}
                    width={72}
                    height={18}
                    rx={9}
                    fill="var(--color-bg-elevated)"
                    stroke={col}
                    strokeWidth={weighted && v.dist <= 10 ? '1.8' : '1'}
                  />
                  <text
                    x={v.badgeX}
                    y={v.badgeY + 1.5}
                    textAnchor="middle"
                    fontSize="10"
                    fontFamily="var(--font-mono)"
                    fontWeight="700"
                    fill={col}
                  >
                    +{v.displayWeight}
                  </text>
                </g>
              );
            })}

            {/* Mystery Coffee Cup "?" */}
            <circle cx={QUERY.x} cy={QUERY.y} r={12} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2.5" />
            <text x={QUERY.x} y={QUERY.y + 4} textAnchor="middle" fontSize="12" fontWeight="700" fill="#ffffff">
              ?
            </text>
            <text x={QUERY.x} y={QUERY.y + 26} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
              Mystery Cup
            </text>

            {/* Caption */}
            <text x={20} y={164} fontSize="9.5" fill="var(--color-text-subtle)">
              Drawn to scale: Dark #1 is 8x closer than Light #1 and 9.5x closer than Light #2
            </text>
          </svg>
        </div>

        {/* 3 Neighbor Vote Cards with Explicit Arithmetic */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          {votes.map((v) => {
            const sharePct = Math.round((v.weight / grandTotal) * 100);
            const col = v.roast === 'Dark' ? 'var(--color-domain-5)' : 'var(--color-domain-4)';
            return (
              <div
                key={v.name}
                className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3.5 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <strong style={{ color: col }}>{v.name}</strong>
                  <span className="rounded bg-[var(--color-bg-elevated)] px-1.5 py-0.5 font-mono text-[11px] text-[var(--color-text-muted)]">
                    dist = {v.dist}
                  </span>
                </div>

                <div className="mt-2 font-mono text-sm font-bold text-[var(--color-text)]">
                  {v.formula}
                </div>

                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div
                    className="h-full rounded-full transition-all duration-300"
                    style={{ width: `${sharePct}%`, backgroundColor: col }}
                  />
                </div>

                <div className="mt-1.5 flex items-center justify-between text-[11px] text-[var(--color-text-muted)]">
                  <span>{v.dist <= 10 ? 'Right next door!' : 'Far across the map'}</span>
                  <span className="font-mono font-semibold text-[var(--color-text)]">{sharePct}% share</span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Horizontal Total Vote-Share Comparison Bars */}
        <div className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-[var(--color-text)]">
              Combined Vote Share (K = 3)
            </span>
            <span
              className="rounded-full border px-2.5 py-0.5 font-mono text-xs font-semibold"
              style={{
                borderColor: winner === 'Dark' ? 'var(--color-domain-5)' : 'var(--color-domain-4)',
                backgroundColor:
                  winner === 'Dark'
                    ? 'color-mix(in srgb, var(--color-domain-5) 16%, transparent)'
                    : 'color-mix(in srgb, var(--color-domain-4) 16%, transparent)',
                color: winner === 'Dark' ? 'var(--color-domain-5)' : 'var(--color-domain-4)',
              }}
            >
              Winner: {winner} Roast ({winner === 'Dark' ? darkPct : lightPct}%)
            </span>
          </div>

          <div className="flex flex-col gap-2.5">
            <div>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="font-medium" style={{ color: 'var(--color-domain-5)' }}>
                  Dark Roast (1 nearby bean)
                </span>
                <span className="font-mono font-semibold text-[var(--color-text)]">
                  {weighted ? '0.25' : '1'} ({darkPct}%)
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${darkPct}%`, backgroundColor: 'var(--color-domain-5)' }}
                />
              </div>
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="font-medium" style={{ color: 'var(--color-domain-4)' }}>
                  Light Roast (2 distant beans)
                </span>
                <span className="font-mono font-semibold text-[var(--color-text)]">
                  {weighted ? '0.031 + 0.026 = 0.057' : '1 + 1 = 2'} ({lightPct}%)
                </span>
              </div>
              <div className="h-3 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full rounded-full transition-all duration-300"
                  style={{ width: `${lightPct}%`, backgroundColor: 'var(--color-domain-4)' }}
                />
              </div>
            </div>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {weighted
            ? 'Verdict flipped to Dark Roast! Dividing 1 by distance gives the next-door Dark Bean a loud vote (1 ÷ 4 = 0.25, or 81% of total votes), easily beating both distant Light Beans combined (1 ÷ 32 + 1 ÷ 38 = 0.057, just 19%).'
            : 'Under plain Uniform Voting (K = 3), every neighbor gets an equal vote of 1 regardless of distance. Two distant Light Beans outvote your immediate next-door Dark Bean 2 to 1 (67% vs. 33%). Click "Distance-Weighted (1 ÷ d)" above to fix it!'}
        </div>
      </div>
    </div>
  );
}
