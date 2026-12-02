import { useId, useMemo, useState } from 'react';
import { CITY_PINS, CLUSTER_COLORS, runConvergedKMeans } from '@lib/utils/kmeans';

const W = 680;
const H = 242;
const PAD = { top: 22, right: 22, bottom: 44, left: 24 };
const LEFT_W = 282;
const RIGHT_X = 384;
const RIGHT_W = W - RIGHT_X - PAD.right;
const PH = H - PAD.top - PAD.bottom;
const Y_MAX = 60000;
const Y_TICKS = [0, 20000, 40000, 60000] as const;

export function ElbowMethodLab() {
  // Start at K = 2 so learners slide K upward and discover the sharp elbow at K = 4 themselves
  const [k, setK] = useState(2);
  const sliderId = useId();

  const metricsByK = useMemo(() => {
    const arr: Array<{ k: number; wcss: number; silhouette: number; res: ReturnType<typeof runConvergedKMeans> }> = [];
    for (let kk = 1; kk <= 8; kk++) {
      const res = runConvergedKMeans(CITY_PINS, kk);
      arr.push({ k: kk, wcss: res.wcss, silhouette: res.silhouette, res });
    }
    return arr;
  }, []);

  const active = metricsByK[k - 1];

  const mapX = (v: number) => Number((PAD.left + (v / 100) * LEFT_W).toFixed(1));
  const mapY = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const elbowX = (kk: number) => Number((RIGHT_X + ((kk - 1) / 7) * RIGHT_W).toFixed(1));
  const elbowY = (wcss: number) => Number((PAD.top + (1 - wcss / Y_MAX) * PH).toFixed(1));

  const elbowPath = metricsByK
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${elbowX(m.k)} ${elbowY(m.wcss)}`)
    .join(' ');

  const feedback =
    k === 1
      ? `K = 1 (Single Hub): one lonely hub sits in the middle of the entire city, forcing huge delivery drives (WCSS = ${active.wcss.toLocaleString()}). Drag the slider right to add more hubs.`
      : k < 4
        ? `K = ${k} (Too Few Hubs): look at the long spokes on the map. At least one hub is stretched across two separate neighborhoods, keeping WCSS high (${active.wcss.toLocaleString()}). Keep sliding K upward to find where the curve bends sharply!`
        : k === 4
          ? `K = 4 (Elbow Found + Peak Silhouette = ${active.silhouette.toFixed(2)}!): adding a 4th hub slashes WCSS all the way down to ${active.wcss.toLocaleString()}, while adding a 5th barely helps. Both the Elbow Curve and Silhouette Score agree cleanly!`
          : `K = ${k} (Over-Splitting): WCSS always keeps shrinking as K grows (reaching 0 at K = 32), yet Silhouette drops to ${active.silhouette.toFixed(2)} because you are slicing natural neighborhoods needlessly in half!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Choosing K With the Elbow Curve &amp; Silhouette Score
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Selected: <strong className="text-[var(--color-accent-text)]">K = {k}</strong>{' '}
          {k === 4 ? (
            <span className="ml-1 rounded-full bg-[var(--color-tip-subtle)] px-2 py-0.5 text-[11px] font-semibold text-[var(--color-domain-4)]">
              Sweet Spot
            </span>
          ) : null}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`City clusters and WCSS elbow curve at K = ${k}`}
        >
          {/* Left panel: city cluster map */}
          <rect
            x={PAD.left}
            y={PAD.top}
            width={LEFT_W}
            height={PH}
            fill="var(--color-bg-subtle)"
            stroke="var(--color-border-subtle)"
            rx={6}
          />
          {CITY_PINS.map((p, i) => {
            const cid = active.res.assignments[i];
            const hub = active.res.centroids[cid];
            return (
              <line
                key={`spoke-${p.id}`}
                x1={mapX(p.x)}
                y1={mapY(p.y)}
                x2={mapX(hub.x)}
                y2={mapY(hub.y)}
                stroke={CLUSTER_COLORS[cid]}
                strokeWidth="1.1"
                opacity={0.4}
              />
            );
          })}
          {CITY_PINS.map((p, i) => (
            <circle
              key={p.id}
              cx={mapX(p.x)}
              cy={mapY(p.y)}
              r={4.1}
              fill={CLUSTER_COLORS[active.res.assignments[i]]}
              stroke="var(--color-bg)"
              strokeWidth="1.3"
            />
          ))}
          {active.res.centroids.map((c, idx) => (
            <circle
              key={idx}
              cx={mapX(c.x)}
              cy={mapY(c.y)}
              r={7.2}
              fill={CLUSTER_COLORS[idx]}
              stroke="#ffffff"
              strokeWidth="2.2"
            />
          ))}
          <text
            x={PAD.left + LEFT_W / 2}
            y={H - 10}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            City Map With K = {k} {k === 1 ? 'Hub' : 'Hubs'}
          </text>

          {/* Right panel: Elbow WCSS curve with horizontal gridlines & Y-axis ticks */}
          {Y_TICKS.map((tick) => {
            const ty = elbowY(tick);
            const label = tick === 0 ? '0' : `${tick / 1000}k`;
            return (
              <g key={tick}>
                <line
                  x1={RIGHT_X}
                  x2={RIGHT_X + RIGHT_W}
                  y1={ty}
                  y2={ty}
                  stroke="var(--color-border-subtle)"
                  strokeWidth="1"
                />
                <text
                  x={RIGHT_X - 7}
                  y={ty + 3.5}
                  textAnchor="end"
                  fontSize="9"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  {label}
                </text>
              </g>
            );
          })}

          {/* Y-axis title */}
          <text
            x={RIGHT_X - 42}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 ${RIGHT_X - 42} ${PAD.top + PH / 2})`}
          >
            WCSS
          </text>

          {/* Axes */}
          <line x1={RIGHT_X} x2={RIGHT_X + RIGHT_W} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />
          <line x1={RIGHT_X} x2={RIGHT_X} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" />

          {/* Elbow guide line at K = 4 (lights up cleanly once learner reaches K >= 4) */}
          <line
            x1={elbowX(4)}
            x2={elbowX(4)}
            y1={PAD.top}
            y2={PAD.top + PH}
            stroke={k >= 4 ? 'var(--color-domain-4)' : 'var(--color-border)'}
            strokeDasharray="4 3"
            strokeWidth={k >= 4 ? '1.6' : '1.1'}
            opacity={k >= 4 ? 0.9 : 0.6}
          />
          {k >= 4 && (
            <text
              x={elbowX(4) + 6}
              y={PAD.top + 13}
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-4)"
            >
              Elbow (K = 4)
            </text>
          )}

          <path d={elbowPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.5" />

          {metricsByK.map((m) => (
            <g
              key={m.k}
              onClick={() => setK(m.k)}
              className="cursor-pointer"
            >
              <circle
                cx={elbowX(m.k)}
                cy={elbowY(m.wcss)}
                r={m.k === k ? 6.8 : 4}
                fill={m.k === k ? 'var(--color-accent)' : 'var(--color-text-muted)'}
                stroke="var(--color-bg)"
                strokeWidth="1.8"
              />
              <text
                x={elbowX(m.k)}
                y={PAD.top + PH + 15}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight={m.k === k ? '700' : '400'}
                fontFamily="var(--font-mono)"
                fill={m.k === k ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}
              >
                {m.k}
              </text>
            </g>
          ))}
          <text
            x={RIGHT_X + RIGHT_W / 2}
            y={H - 10}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            Elbow Curve: Total Distance (WCSS) vs. K
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2">
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-xs font-medium text-[var(--color-text-muted)]">Total Distance (WCSS)</span>
              <span className="font-mono text-sm font-bold text-[var(--color-accent-text)]">
                {active.wcss.toLocaleString()}
              </span>
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Always drops toward 0 as K grows; watch for the bend
            </div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2">
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-xs font-medium text-[var(--color-text-muted)]">Silhouette Score</span>
              <span
                className={`font-mono text-sm font-bold ${
                  k === 4 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-text)]'
                }`}
              >
                {k === 1 ? 'N/A' : active.silhouette.toFixed(2)}
              </span>
            </div>
            <div className="mt-0.5 text-[11px] text-[var(--color-text-subtle)]">
              Cleanliness: -1 to +1, higher = cleaner groups
            </div>
          </div>
        </div>

        <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Number of Hubs (K = 1 to 8): drag right to spot the elbow bend
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">K = {k}</span>
        </div>
        <input
          id={sliderId}
          type="range"
          min={1}
          max={8}
          step={1}
          value={k}
          onChange={(e) => setK(Number(e.target.value))}
          className="vdb-range w-full accent-[var(--color-accent)]"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {feedback}
        </div>
      </div>
    </div>
  );
}
