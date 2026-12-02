import { useState } from 'react';

type LimitTab = 'slow' | 'scale' | 'dimensions';

const TABS: readonly { id: LimitTab; label: string }[] = [
  { id: 'slow', label: '1. Slow on Huge Datasets' },
  { id: 'scale', label: '2. The Scaling Trap' },
  { id: 'dimensions', label: '3. Too Many Columns' },
];

// Deterministic 30-row grid for Tab 1 (Brute-Force vs. Shortcut Map)
const TABLE_POINTS: readonly { id: number; x: number; y: number; inHop?: boolean; nearQuery?: boolean }[] = [
  { id: 0, x: 56, y: 30 },
  { id: 1, x: 136, y: 24 },
  { id: 2, x: 218, y: 34 },
  { id: 3, x: 304, y: 26 },
  { id: 4, x: 392, y: 32 },
  { id: 5, x: 472, y: 28, nearQuery: true },
  { id: 6, x: 74, y: 60, inHop: true },
  { id: 7, x: 152, y: 54 },
  { id: 8, x: 236, y: 64 },
  { id: 9, x: 322, y: 58, inHop: true },
  { id: 10, x: 416, y: 56 },
  { id: 11, x: 504, y: 54, nearQuery: true },
  { id: 12, x: 48, y: 88 },
  { id: 13, x: 128, y: 92 },
  { id: 14, x: 214, y: 86 },
  { id: 15, x: 298, y: 94 },
  { id: 16, x: 386, y: 88 },
  { id: 17, x: 454, y: 86, nearQuery: true },
  { id: 18, x: 68, y: 118 },
  { id: 19, x: 148, y: 120 },
  { id: 20, x: 232, y: 116 },
  { id: 21, x: 318, y: 122 },
  { id: 22, x: 404, y: 116 },
  { id: 23, x: 494, y: 112, nearQuery: true },
];

const QUERY_TAB1 = { x: 488, y: 74 };

const HIGH_DIM_DOTS = [
  { id: 'n1', match: true, noisy: 86, clean: 14 },
  { id: 'n2', match: true, noisy: 88, clean: 19 },
  { id: 'n3', match: true, noisy: 90, clean: 24 },
  { id: 'f1', match: false, noisy: 91, clean: 72 },
  { id: 'f2', match: false, noisy: 92, clean: 78 },
  { id: 'f3', match: false, noisy: 93, clean: 84 },
  { id: 'f4', match: false, noisy: 95, clean: 89 },
  { id: 'f5', match: false, noisy: 96, clean: 94 },
];

export function KnnLimitsLab() {
  const [selected, setSelected] = useState<LimitTab>('slow');
  const [useShortcutMap, setUseShortcutMap] = useState(false);
  const [scaled, setScaled] = useState(false);
  const [trimmedCols, setTrimmedCols] = useState(false);

  const rxDim = (val: number) => Number((88 + (val / 100) * 452).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Three Places Where KNN Struggles (and Real Fixes)
          </span>
        </div>
      </div>

      <div className="p-5">
        {/* Tab selector */}
        <div className="mb-4 grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Choose KNN limitation">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              aria-pressed={tab.id === selected}
              onClick={() => setSelected(tab.id)}
              className={`min-h-[40px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                tab.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* TAB 1: SLOW ON HUGE DATASETS */}
        {selected === 'slow' && (
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[var(--color-text)]">
                Step 1: Compare checking every row vs. jumping with a shortcut map
              </span>
              <div
                className="inline-flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-[11px]"
                role="group"
                aria-label="Choose search method"
              >
                <button
                  type="button"
                  aria-pressed={!useShortcutMap}
                  onClick={() => setUseShortcutMap(false)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                    !useShortcutMap
                      ? 'bg-[var(--color-domain-6)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  Check Every Row (Slow)
                </button>
                <button
                  type="button"
                  aria-pressed={useShortcutMap}
                  onClick={() => setUseShortcutMap(true)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                    useShortcutMap
                      ? 'bg-[var(--color-domain-4)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  Shortcut Map / HNSW (Fast)
                </button>
              </div>
            </div>

            <svg
              viewBox="0 0 580 142"
              className="mb-3 h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)]"
              aria-label={
                useShortcutMap
                  ? 'Shortcut map hops across 2 hubs directly to the 4 closest neighbors, skipping distant rows'
                  : 'Brute-force scan checks all 24 stored rows one by one for every query'
              }
            >
              {/* Brute-force rays to every point */}
              {!useShortcutMap &&
                TABLE_POINTS.map((pt) => (
                  <line
                    key={`bf-${pt.id}`}
                    x1={QUERY_TAB1.x}
                    y1={QUERY_TAB1.y}
                    x2={pt.x}
                    y2={pt.y}
                    stroke="var(--color-domain-6)"
                    strokeWidth="1.2"
                    strokeDasharray="3 3"
                    opacity={0.55}
                  />
                ))}

              {/* Shortcut hop path (Entry -> Mid hub -> Local cluster) */}
              {useShortcutMap && (
                <g>
                  <polyline
                    points={`74,60 322,58 454,86 ${QUERY_TAB1.x},${QUERY_TAB1.y}`}
                    fill="none"
                    stroke="var(--color-domain-4)"
                    strokeWidth="2.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                  {TABLE_POINTS.filter((p) => p.nearQuery).map((pt) => (
                    <line
                      key={`near-${pt.id}`}
                      x1={QUERY_TAB1.x}
                      y1={QUERY_TAB1.y}
                      x2={pt.x}
                      y2={pt.y}
                      stroke="var(--color-domain-4)"
                      strokeWidth="1.8"
                      opacity={0.8}
                    />
                  ))}
                  <text x={74} y={48} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-domain-4)">
                    Start
                  </text>
                  <text x={322} y={46} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-domain-4)">
                    Express Hop
                  </text>
                </g>
              )}

              {/* Stored dataset dots */}
              {TABLE_POINTS.map((pt) => {
                const checked = !useShortcutMap || Boolean(pt.inHop) || Boolean(pt.nearQuery);
                const col = !useShortcutMap
                  ? 'var(--color-domain-6)'
                  : pt.nearQuery || pt.inHop
                    ? 'var(--color-domain-4)'
                    : 'var(--color-text-subtle)';
                return (
                  <circle
                    key={pt.id}
                    cx={pt.x}
                    cy={pt.y}
                    r={checked ? 5 : 4}
                    fill={col}
                    opacity={checked ? 0.95 : 0.28}
                    stroke="var(--color-bg)"
                    strokeWidth="1.4"
                  />
                );
              })}

              {/* Query dot */}
              <circle cx={QUERY_TAB1.x} cy={QUERY_TAB1.y} r={10} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2.2" />
              <text x={QUERY_TAB1.x} y={QUERY_TAB1.y + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff">
                ?
              </text>

              {/* Status badge inside SVG */}
              <rect x={12} y={114} width={166} height={20} rx={5} fill="var(--color-bg)" stroke="var(--color-border)" />
              <text
                x={95}
                y={127.5}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill={useShortcutMap ? 'var(--color-domain-4)' : 'var(--color-domain-6)'}
              >
                {useShortcutMap ? 'Rows checked: 6 of 24' : 'Rows checked: 24 of 24'}
              </text>
            </svg>

            <div className="mb-3 flex flex-col gap-2">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
                Predictions answered per second on 1 million stored rows
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-[var(--color-text-muted)]">Checking every row one by one</span>
                  <span className="font-mono font-semibold text-[var(--color-domain-6)]">~14 answers / sec</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div className="h-full rounded-full bg-[var(--color-domain-6)]" style={{ width: '10%' }} />
                </div>
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-[var(--color-text-muted)]">Shortcut map (HNSW index)</span>
                  <span className="font-mono font-semibold text-[var(--color-domain-4)]">~18,000 answers / sec</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                  <div className="h-full rounded-full bg-[var(--color-domain-4)]" style={{ width: '94%' }} />
                </div>
              </div>
            </div>

            <div
              aria-live="polite"
              className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs text-[var(--color-text-muted)]"
            >
              {useShortcutMap
                ? 'Much faster! A neighborhood shortcut map (like HNSW) hops across a few signposts straight to the closest cluster, answering ~18,000 queries per second instead of scanning every stored row.'
                : 'KNN does almost no upfront math during training: it simply keeps the entire table in memory and measures distance to every single row when a question arrives. Click "Shortcut Map / HNSW (Fast)" above to see how engineers skip distant rows!'}
            </div>
          </div>
        )}

        {/* TAB 2: THE SCALING TRAP (UNSCALED VS. SCALED INTERACTIVE FLIP!) */}
        {selected === 'scale' && (
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[var(--color-text)]">
                Who is closest to Mystery ? (Age 25, Salary $50,000)?
              </span>
              <div
                className="inline-flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-[11px]"
                role="group"
                aria-label="Toggle feature scaling"
              >
                <button
                  type="button"
                  aria-pressed={!scaled}
                  onClick={() => setScaled(false)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                    !scaled
                      ? 'bg-[var(--color-domain-6)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  Unscaled ($ vs. Age)
                </button>
                <button
                  type="button"
                  aria-pressed={scaled}
                  onClick={() => setScaled(true)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                    scaled
                      ? 'bg-[var(--color-domain-4)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  Scaled (0 to 1)
                </button>
              </div>
            </div>

            {/* Interactive SVG showing nearest neighbor visibly flipping! */}
            <svg
              viewBox="0 0 580 180"
              className="mb-3 h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)]"
              aria-label={
                scaled
                  ? 'Scaled 0 to 1 chart showing Young Alex right next to Mystery Customer at distance 0.07 while Retiree Sam sits far away at distance 0.86'
                  : 'Unscaled chart where huge dollar differences squash Age flat, causing Retiree Sam at distance 502 to beat Young Alex at distance 6000'
              }
            >
              {/* Plot frame */}
              <rect x={64} y={18} width={492} height={122} rx={6} fill="var(--color-bg)" stroke="var(--color-border-subtle)" />

              {!scaled ? (
                /* UNSCALED VIEW: Age is squashed into a tiny horizontal strip next to raw dollars */
                <g>
                  <rect
                    x={68}
                    y={78}
                    width={484}
                    height={24}
                    rx={4}
                    fill="var(--color-domain-6)"
                    fillOpacity={0.09}
                    stroke="var(--color-domain-6)"
                    strokeOpacity={0.35}
                    strokeDasharray="4 3"
                  />
                  <text x={310} y={36} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-domain-6)">
                    Raw dollars stretch X wildly while Age (20 to 70) squashes almost flat!
                  </text>

                  {/* Distance lines */}
                  <line x1={134} y1={96} x2={166} y2={84} stroke="var(--color-domain-6)" strokeWidth="3.2" />
                  <line x1={134} y1={96} x2={474} y2={95} stroke="var(--color-text-subtle)" strokeWidth="1.6" strokeDasharray="5 4" opacity={0.6} />

                  {/* Retiree Sam (Wrong nearest neighbor!) */}
                  <circle cx={166} cy={84} r={12} fill="none" stroke="var(--color-domain-6)" strokeWidth="2" />
                  <circle cx={166} cy={84} r={6.5} fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="1.8" />
                  <rect x={118} y={48} width={174} height={19} rx={5} fill="var(--color-bg-elevated)" stroke="var(--color-domain-6)" />
                  <text x={205} y={60.5} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-6)">
                    Nearest (Wrong!): Sam · dist 502
                  </text>

                  {/* Young Alex (Far away in raw dollars!) */}
                  <circle cx={474} cy={95} r={6.5} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="1.8" />
                  <text x={468} y={71} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text)">
                    Young Alex (27 yrs, $56k)
                  </text>
                  <text x={474} y={118} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                    dist = 6,000
                  </text>

                  {/* Mystery ? */}
                  <circle cx={134} cy={96} r={10} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
                  <text x={134} y={100} textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff">
                    ?
                  </text>
                  <text x={134} y={120} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-accent-text)">
                    Mystery ? (25 yrs, $50k)
                  </text>

                  {/* Axis Labels */}
                  <text x={310} y={164} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
                    Annual Salary in Raw Dollars ($49,000 to $58,000)
                  </text>
                  <text x={22} y={80} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-muted)" transform="rotate(-90 22 80)">
                    Age (squashed)
                  </text>
                </g>
              ) : (
                /* SCALED (0 to 1) VIEW: Both columns share equal room, flipping winner to Young Alex! */
                <g>
                  {/* Light reference grid */}
                  {[0.25, 0.5, 0.75].map((t) => (
                    <g key={t}>
                      <line x1={64} x2={556} y1={140 - t * 122} y2={140 - t * 122} stroke="var(--color-border-subtle)" strokeOpacity={0.6} />
                      <line x1={64 + t * 492} x2={64 + t * 492} y1={18} y2={140} stroke="var(--color-border-subtle)" strokeOpacity={0.6} />
                    </g>
                  ))}

                  {/* Distance lines */}
                  <line x1={212} y1={126} x2={241} y2={121} stroke="var(--color-domain-4)" strokeWidth="3.5" />
                  <line x1={212} y1={126} x2={214} y2={26} stroke="var(--color-text-subtle)" strokeWidth="1.6" strokeDasharray="5 4" opacity={0.65} />

                  {/* Retiree Sam (Now far away at top!) */}
                  <circle cx={214} cy={26} r={6.5} fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="1.8" />
                  <text x={230} y={30} textAnchor="start" fontSize="10" fontWeight="600" fill="var(--color-text)">
                    Retiree Sam (Age 0.96, Salary 0.31)
                  </text>
                  <text x={230} y={44} textAnchor="start" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                    dist = 0.86 (far away!)
                  </text>

                  {/* Young Alex (True nearest neighbor!) */}
                  <circle cx={241} cy={121} r={12} fill="none" stroke="var(--color-domain-4)" strokeWidth="2" />
                  <circle cx={241} cy={121} r={6.5} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="1.8" />
                  <rect x={262} y={96} width={174} height={19} rx={5} fill="var(--color-bg-elevated)" stroke="var(--color-domain-4)" />
                  <text x={349} y={108.5} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
                    Nearest (Right!): Alex · dist 0.07
                  </text>
                  <text x={262} y={128} textAnchor="start" fontSize="9.5" fontWeight="600" fill="var(--color-text)">
                    Young Alex (Age 0.14, Salary 0.36)
                  </text>

                  {/* Mystery ? */}
                  <circle cx={212} cy={126} r={10} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
                  <text x={212} y={130} textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff">
                    ?
                  </text>
                  <text x={196} y={130} textAnchor="end" fontSize="9.5" fontWeight="600" fill="var(--color-accent-text)">
                    Mystery ? (0.10, 0.30)
                  </text>

                  {/* Axis Labels */}
                  <text x={310} y={164} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
                    Normalized Annual Salary (0 to 1)
                  </text>
                  <text x={22} y={80} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-muted)" transform="rotate(-90 22 80)">
                    Normalized Age (0 to 1)
                  </text>
                </g>
              )}
            </svg>

            {/* Side-by-side customer cards */}
            <div className="mb-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <div
                className="rounded-[var(--radius-md)] border p-3"
                style={{
                  borderColor: !scaled ? 'var(--color-domain-6)' : 'var(--color-border-subtle)',
                  backgroundColor: !scaled
                    ? 'color-mix(in srgb, var(--color-domain-6) 8%, var(--color-bg-subtle))'
                    : 'var(--color-bg-subtle)',
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <strong className="text-[var(--color-text)]">Retiree Sam (68 yrs, $50,500)</strong>
                  <span
                    className="rounded px-1.5 py-0.5 font-mono text-[10px] font-bold"
                    style={{
                      backgroundColor: !scaled
                        ? 'color-mix(in srgb, var(--color-domain-6) 20%, transparent)'
                        : 'var(--color-bg-elevated)',
                      color: !scaled ? 'var(--color-domain-6)' : 'var(--color-text-muted)',
                    }}
                  >
                    {!scaled ? 'PICKED (WRONG!)' : 'FAR AWAY'}
                  </span>
                </div>
                <div className="mt-1 font-mono text-[11px] text-[var(--color-text-muted)]">
                  {!scaled ? 'Raw gap: 43 yrs & $500 -> dist = 502' : 'Scaled gap: 0.86 & 0.005 -> dist = 0.86'}
                </div>
              </div>

              <div
                className="rounded-[var(--radius-md)] border p-3"
                style={{
                  borderColor: scaled ? 'var(--color-domain-4)' : 'var(--color-border-subtle)',
                  backgroundColor: scaled
                    ? 'color-mix(in srgb, var(--color-domain-4) 10%, var(--color-bg-subtle))'
                    : 'var(--color-bg-subtle)',
                }}
              >
                <div className="flex items-center justify-between gap-2">
                  <strong className="text-[var(--color-text)]">Young Alex (27 yrs, $56,000)</strong>
                  <span
                    className="rounded px-1.5 py-0.5 font-mono text-[10px] font-bold"
                    style={{
                      backgroundColor: scaled
                        ? 'color-mix(in srgb, var(--color-domain-4) 20%, transparent)'
                        : 'var(--color-bg-elevated)',
                      color: scaled ? 'var(--color-domain-4)' : 'var(--color-text-muted)',
                    }}
                  >
                    {scaled ? 'PICKED (RIGHT!)' : 'IGNORED'}
                  </span>
                </div>
                <div className="mt-1 font-mono text-[11px] text-[var(--color-text-muted)]">
                  {!scaled ? 'Raw gap: 2 yrs & $6,000 -> dist = 6,000' : 'Scaled gap: 0.04 & 0.06 -> dist = 0.07'}
                </div>
              </div>
            </div>

            {/* Share of distance bar */}
            <div className="mb-3">
              <div className="mb-1 flex items-center justify-between text-[11px]">
                <span className="text-[var(--color-text-muted)]">How much Salary vs. Age steers distance</span>
                <span
                  className="font-mono font-semibold"
                  style={{ color: scaled ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}
                >
                  {scaled ? 'Balanced: 50% Salary, 50% Age' : 'Hijacked: 99.9% Salary, 0.1% Age'}
                </span>
              </div>
              <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-[var(--color-bg-elevated)]">
                <div
                  className="h-full transition-all duration-300"
                  style={{
                    width: scaled ? '50%' : '99%',
                    backgroundColor: scaled ? 'var(--color-domain-4)' : 'var(--color-domain-6)',
                  }}
                />
                <div
                  className="h-full transition-all duration-300"
                  style={{
                    width: scaled ? '50%' : '1%',
                    backgroundColor: 'var(--color-accent)',
                  }}
                />
              </div>
            </div>

            <div
              aria-live="polite"
              className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs text-[var(--color-text-muted)]"
            >
              {scaled
                ? 'Problem solved! Scaling both Age and Salary onto the same 0 to 1 range gives each column a fair say, so KNN immediately matches our 25-year-old customer with Young Alex (dist 0.07) instead of Retiree Sam (dist 0.86).'
                : 'Scaling trap triggered! Because raw dollar gaps are thousands of times bigger than age gaps, KNN pairs our 25-year-old customer with 68-year-old Retiree Sam just because their salaries are $500 apart. Click "Scaled (0 to 1)" above to watch the match flip!'}
            </div>
          </div>
        )}

        {/* TAB 3: TOO MANY COLUMNS (CURSE OF DIMENSIONALITY) */}
        {selected === 'dimensions' && (
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 text-xs leading-relaxed">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[var(--color-text)]">
                See how extra noisy columns wash out the gap between close and far points
              </span>
              <div
                className="inline-flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] p-0.5 text-[11px]"
                role="group"
                aria-label="Choose number of columns"
              >
                <button
                  type="button"
                  aria-pressed={!trimmedCols}
                  onClick={() => setTrimmedCols(false)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                    !trimmedCols
                      ? 'bg-[var(--color-domain-6)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  100 Noisy Columns (Blurry)
                </button>
                <button
                  type="button"
                  aria-pressed={trimmedCols}
                  onClick={() => setTrimmedCols(true)}
                  className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                    trimmedCols
                      ? 'bg-[var(--color-domain-4)] text-white'
                      : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                  }`}
                >
                  5 Useful Columns (Clear)
                </button>
              </div>
            </div>

            <svg
              viewBox="0 0 580 124"
              className="mb-3 h-auto w-full select-none rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)]"
              aria-label={
                trimmedCols
                  ? 'Distance ruler showing 3 true neighbors sitting close while unrelated points sit far away'
                  : 'Distance ruler showing all points bunched tightly together far away when 100 noisy columns are included'
              }
            >
              {/* Ruler baseline */}
              <line x1={88} x2={548} y1={66} y2={66} stroke="var(--color-border)" strokeWidth="2" />
              <text x={88} y={96} textAnchor="start" fontSize="9.5" fill="var(--color-text-subtle)">
                Close to ?
              </text>
              <text x={548} y={96} textAnchor="end" fontSize="9.5" fill="var(--color-text-subtle)">
                Far from ?
              </text>

              {/* Highlight zone showing contrast or lack thereof */}
              {!trimmedCols ? (
                <g>
                  <rect x={464} y={44} width={86} height={42} rx={6} fill="var(--color-domain-6)" fillOpacity={0.14} stroke="var(--color-domain-6)" strokeDasharray="3 3" />
                  <text x={507} y={32} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-6)">
                    All bunched far away!
                  </text>
                </g>
              ) : (
                <g>
                  <rect x={136} y={44} width={76} height={42} rx={6} fill="var(--color-domain-4)" fillOpacity={0.14} stroke="var(--color-domain-4)" strokeDasharray="3 3" />
                  <text x={174} y={32} textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--color-domain-4)">
                    Clear close neighbors!
                  </text>
                  <text x={458} y={32} textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                    Unrelated rows stay far
                  </text>
                </g>
              )}

              {/* Dots along distance ruler */}
              {HIGH_DIM_DOTS.map((d, idx) => {
                const distVal = trimmedCols ? d.clean : d.noisy;
                const yOffset = (idx % 2 === 0 ? -7 : 7);
                return (
                  <circle
                    key={d.id}
                    cx={rxDim(distVal)}
                    cy={66 + yOffset}
                    r={6.5}
                    fill={d.match ? 'var(--color-domain-4)' : 'var(--color-text-subtle)'}
                    stroke="var(--color-bg)"
                    strokeWidth="1.8"
                  />
                );
              })}

              {/* Query dot on left */}
              <circle cx={52} cy={66} r={11} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2.2" />
              <text x={52} y={70} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#ffffff">
                ?
              </text>

              {/* Legend */}
              <text x={88} y={114} fontSize="9.5" fill="var(--color-domain-4)" fontWeight="600">
                ● True matching neighbors
              </text>
              <text x={242} y={114} fontSize="9.5" fill="var(--color-text-subtle)">
                ● Unrelated examples
              </text>
            </svg>

            <div
              aria-live="polite"
              className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs text-[var(--color-text-muted)]"
            >
              {trimmedCols
                ? 'Neighborhood restored! Keeping only the 5 meaningful columns pulls true matches tightly next to "?" while pushing unrelated examples far to the right. Engineers trim junk columns, compress overlapping features, or switch to tree models like Random Forests.'
                : 'Curse of Dimensionality in action! With 100 extra noisy columns, every pair of examples disagrees on plenty of columns, so the closest neighbor and farthest point end up almost equally far away. Click "5 Useful Columns (Clear)" above to clear the fog!'}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
