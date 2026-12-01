import { useId, useMemo, useState } from 'react';
import { CITY_PINS, CLUSTER_COLORS, runConvergedKMeans } from '@lib/utils/kmeans';

const W = 680;
const H = 225;
const PAD = { top: 20, right: 20, bottom: 36, left: 46 };
const LEFT_W = 290;
const RIGHT_X = 376;
const RIGHT_W = W - RIGHT_X - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function ElbowMethodLab() {
  const [k, setK] = useState(4);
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
  const maxWcss = metricsByK[0].wcss;

  const mapX = (v: number) => Number((PAD.left + (v / 100) * LEFT_W).toFixed(1));
  const mapY = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const elbowX = (kk: number) => Number((RIGHT_X + ((kk - 1) / 7) * RIGHT_W).toFixed(1));
  const elbowY = (wcss: number) => Number((PAD.top + (1 - wcss / maxWcss) * PH).toFixed(1));

  const elbowPath = metricsByK
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${elbowX(m.k)} ${elbowY(m.wcss)}`)
    .join(' ');

  const feedback =
    k < 4
      ? `K = ${k} (Too Few Clusters): notice how one hub gets stretched awkwardly across two distinct neighbourhoods, leaving WCSS Inertia high (${active.wcss.toLocaleString()}).`
      : k === 4
        ? `K = 4 (Exact Elbow & Peak Silhouette = ${active.silhouette.toFixed(2)}!): adding a 4th hub slashes Inertia dramatically, while adding a 5th barely helps at all. Both the Elbow Curve and Silhouette Score agree cleanly!`
        : `K = ${k} (Over-Splitting): Inertia ALWAYS shrinks as K grows (reaching 0 at K = 32), yet Silhouette drops to ${active.silhouette.toFixed(2)} because you are slicing natural neighbourhoods arbitrarily in half!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Choosing K With the Elbow Curve &amp; Silhouette Score
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          K = <strong className="text-[var(--color-accent-text)]">{k}</strong> · Silhouette:{' '}
          <strong className={k === 4 ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-text)]'}>
            {k === 1 ? 'N/A' : active.silhouette.toFixed(2)}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Cluster assignments and WCSS elbow curve at K = ${k}`}>
          {/* Left panel: city cluster map */}
          <rect x={PAD.left} y={PAD.top} width={LEFT_W} height={PH} fill="var(--color-bg-subtle)" rx={6} />
          {CITY_PINS.map((p, i) => (
            <circle
              key={p.id}
              cx={mapX(p.x)}
              cy={mapY(p.y)}
              r={4.2}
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
              r={7}
              fill={CLUSTER_COLORS[idx]}
              stroke="#ffffff"
              strokeWidth="2.2"
            />
          ))}
          <text x={PAD.left + LEFT_W / 2} y={H - 10} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
            City Clusters (K = {k})
          </text>

          {/* Right panel: Elbow WCSS curve */}
          <line x1={RIGHT_X} x2={RIGHT_X + RIGHT_W} y1={PAD.top + PH} y2={PAD.top + PH} stroke="var(--color-border)" />
          <line x1={RIGHT_X} x2={RIGHT_X} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" />

          {/* Sharp elbow callout at K=4 */}
          <line x1={elbowX(4)} x2={elbowX(4)} y1={PAD.top} y2={PAD.top + PH} stroke="#4aaa80" strokeDasharray="4 3" strokeWidth="1.4" />
          <text x={elbowX(4) + 5} y={PAD.top + 12} fontSize="9.5" fontWeight="700" fill="#4aaa80">Elbow (K = 4)</text>

          <path d={elbowPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.5" />
          {metricsByK.map((m) => (
            <g key={m.k}>
              <circle
                cx={elbowX(m.k)}
                cy={elbowY(m.wcss)}
                r={m.k === k ? 6.5 : 3.5}
                fill={m.k === k ? 'var(--color-accent)' : 'var(--color-text-muted)'}
                stroke="var(--color-bg)"
                strokeWidth="1.6"
              />
              <text x={elbowX(m.k)} y={PAD.top + PH + 14} textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {m.k}
              </text>
            </g>
          ))}
          <text x={RIGHT_X + RIGHT_W / 2} y={H - 6} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
            Elbow Curve: WCSS Inertia vs. K
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Number of Clusters (K = 1 to 8)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">
            K = {k} · WCSS = {active.wcss.toLocaleString()}
          </span>
        </div>
        <input id={sliderId} type="range" min={1} max={8} step={1} value={k} onChange={(e) => setK(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {feedback}
        </p>
      </div>
    </div>
  );
}
