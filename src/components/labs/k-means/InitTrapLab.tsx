import { useId, useMemo, useState } from 'react';
import { CITY_PINS, CLUSTER_COLORS, runConvergedKMeans } from '@lib/utils/kmeans';

const W = 680;
const H = 278;
const PAD = { top: 22, right: 24, bottom: 48, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

// Unlucky random start: 2 hubs drop in the top-left neighborhood, 1 in bottom-left,
// and 1 halfway down the right side -> trapped in a weak layout!
const BAD_INIT = [
  { x: 12, y: 88 },
  { x: 32, y: 70 },
  { x: 12, y: 14 },
  { x: 90, y: 50 },
] as const;

// K-Means++ spreads starting hubs far apart across all 4 corners of the city
const PLUS_INIT = [
  { x: 12, y: 88 },
  { x: 90, y: 86 },
  { x: 12, y: 14 },
  { x: 88, y: 14 },
] as const;

export function InitTrapLab() {
  const uid = useId().replace(/:/g, '');
  const [mode, setMode] = useState<'random' | 'plusplus'>('random');

  const startPins = mode === 'random' ? BAD_INIT : PLUS_INIT;
  const res = useMemo(() => runConvergedKMeans(CITY_PINS, 4, startPins), [startPins]);

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Unlucky Random Start vs. K-Means++ Smart Spread
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose starting hub placement strategy"
        >
          <button
            type="button"
            aria-pressed={mode === 'random'}
            onClick={() => setMode('random')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'random' ? 'bg-[var(--color-domain-6)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            Unlucky Random Start
          </button>
          <button
            type="button"
            aria-pressed={mode === 'plusplus'}
            onClick={() => setMode('plusplus')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'plusplus' ? 'bg-[var(--color-domain-4)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
            }`}
          >
            K-Means++ (Smart Spread)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Converged K-Means clusters under ${mode === 'random' ? 'unlucky random' : 'K-Means++'} initialization`}
        >
          <defs>
            {CLUSTER_COLORS.slice(0, 4).map((col, idx) => (
              <marker
                key={idx}
                id={`${uid}-init-arrow-${idx}`}
                viewBox="0 0 8 8"
                refX="6"
                refY="4"
                markerWidth="5.5"
                markerHeight="5.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 7 4 L 0 7 z" fill={col} />
              </marker>
            ))}
          </defs>

          {/* Subtle city grid */}
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
            </g>
          ))}

          {/* Spokes from homes to final assigned hubs */}
          {CITY_PINS.map((p, i) => {
            const cid = res.assignments[i];
            const hub = res.centroids[cid];
            return (
              <line
                key={`s-${p.id}`}
                x1={sx(p.x)}
                y1={sy(p.y)}
                x2={sx(hub.x)}
                y2={sy(hub.y)}
                stroke={CLUSTER_COLORS[cid]}
                strokeWidth="1.2"
                opacity={0.42}
              />
            );
          })}

          {/* Customer home pins */}
          {CITY_PINS.map((p, i) => (
            <circle
              key={p.id}
              cx={sx(p.x)}
              cy={sy(p.y)}
              r={4.6}
              fill={CLUSTER_COLORS[res.assignments[i]]}
              stroke="var(--color-bg)"
              strokeWidth="1.5"
            />
          ))}

          {/* Faded dashed Start pins + arrows showing how each hub slid */}
          {startPins.map((st, idx) => {
            const fin = res.centroids[idx];
            const x1 = sx(st.x);
            const y1 = sy(st.y);
            const x2 = sx(fin.x);
            const y2 = sy(fin.y);
            const dx = x2 - x1;
            const dy = y2 - y1;
            const dist = Math.hypot(dx, dy);
            const startTrim = Math.min(9, dist * 0.25);
            const endTrim = Math.min(13, dist * 0.35);
            const ax1 = dist > 2 ? x1 + (dx / dist) * startTrim : x1;
            const ay1 = dist > 2 ? y1 + (dy / dist) * startTrim : y1;
            const ax2 = dist > 2 ? x2 - (dx / dist) * endTrim : x2;
            const ay2 = dist > 2 ? y2 - (dy / dist) * endTrim : y2;

            // Place "Start" label neatly outside the cluster edge
            const labelOffsetY = st.y > 50 ? -12 : 17;

            return (
              <g key={`start-${idx}`}>
                <circle
                  cx={x1}
                  cy={y1}
                  r={7.5}
                  fill="var(--color-bg)"
                  fillOpacity="0.85"
                  stroke={CLUSTER_COLORS[idx]}
                  strokeWidth="1.8"
                  strokeDasharray="3 2.5"
                  opacity={0.85}
                />
                <text
                  x={x1}
                  y={y1 + labelOffsetY}
                  textAnchor="middle"
                  fontSize="8.5"
                  fontWeight="700"
                  fill={CLUSTER_COLORS[idx]}
                >
                  Start {idx + 1}
                </text>
                {dist > 4 && (
                  <line
                    x1={ax1}
                    y1={ay1}
                    x2={ax2}
                    y2={ay2}
                    stroke={CLUSTER_COLORS[idx]}
                    strokeWidth="2"
                    strokeDasharray="4 2.5"
                    opacity={0.9}
                    markerEnd={`url(#${uid}-init-arrow-${idx})`}
                  />
                )}
              </g>
            );
          })}

          {/* Final converged hubs */}
          {res.centroids.map((c, idx) => (
            <g key={`fin-${idx}`}>
              <circle
                cx={sx(c.x)}
                cy={sy(c.y)}
                r={10.5}
                fill={CLUSTER_COLORS[idx]}
                stroke="#ffffff"
                strokeWidth="2.4"
              />
              <text
                x={sx(c.x)}
                y={sy(c.y) + 3.5}
                textAnchor="middle"
                fontSize="10"
                fontWeight="800"
                fill="#ffffff"
              >
                {idx + 1}
              </text>
            </g>
          ))}

          {/* Clear visual diagnosis callouts in open middle corridor */}
          {mode === 'random' ? (
            <g>
              <rect
                x={sx(39)}
                y={sy(86)}
                width={126}
                height={22}
                rx={6}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-domain-6)"
                strokeWidth="1.2"
              />
              <text
                x={sx(39) + 63}
                y={sy(86) + 14.5}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                ← 2 hubs crowded here
              </text>

              <rect
                x={sx(37)}
                y={sy(55)}
                width={154}
                height={22}
                rx={6}
                fill="var(--color-bg-elevated)"
                stroke="var(--color-domain-6)"
                strokeWidth="1.2"
              />
              <text
                x={sx(37) + 77}
                y={sy(55) + 14.5}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="700"
                fill="var(--color-domain-6)"
              >
                Hub 4 stuck in the middle →
              </text>
            </g>
          ) : (
            <g>
              <rect
                x={sx(37)}
                y={sy(56)}
                width={158}
                height={24}
                rx={6}
                fill="var(--color-tip-subtle)"
                stroke="var(--color-domain-4)"
                strokeWidth="1.2"
              />
              <text
                x={sx(37) + 79}
                y={sy(56) + 15.5}
                textAnchor="middle"
                fontSize="10"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                1 starting hub per corner!
              </text>
            </g>
          )}

          {/* Legend & readout strip inside SVG */}
          <text
            x={PAD.left + PW / 2}
            y={PAD.top + PH + 19}
            textAnchor="middle"
            fontSize="9.5"
            fill="var(--color-text-subtle)"
          >
            Dashed ring = Starting hub spot · Arrow = Path hub slid · Solid circle = Final hub (centroid)
          </text>
          <text
            x={PAD.left + PW / 2}
            y={H - 8}
            textAnchor="middle"
            fontSize="10.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            Final Distance Score (WCSS): {res.wcss.toLocaleString()} · Silhouette Score: {res.silhouette.toFixed(2)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {mode === 'random' ? (
            <>
              <strong className="text-[var(--color-domain-6)]">Stuck in a weak layout (WCSS = {res.wcss.toLocaleString()}):</strong>{' '}
              Follow the dashed Start rings! Hubs 1 and 2 happened to drop inside the same top-left neighborhood, so they sliced one group in half while Hub 4 slid into no-man&apos;s-land between the two right-side neighborhoods. Click <strong>K-Means++ (Smart Spread)</strong> above to see the fix.
            </>
          ) : (
            <>
              <strong className="text-[var(--color-domain-4)]">Clean layout found (WCSS = {res.wcss.toLocaleString()}, Silhouette = {res.silhouette.toFixed(2)}):</strong>{' '}
              K-Means++ picks the first starting hub at random, then spreads starting hubs far apart by strongly preferring empty areas far away from hubs already placed. Each of the 4 neighborhoods gets its own hub!
            </>
          )}
        </div>
      </div>
    </div>
  );
}
