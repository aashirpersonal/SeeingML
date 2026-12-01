import { useMemo, useState } from 'react';
import { CITY_PINS, CLUSTER_COLORS, runConvergedKMeans } from '@lib/utils/kmeans';

const W = 680;
const H = 248;
const PAD = { top: 20, right: 24, bottom: 38, left: 50 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

// Unlucky random start: 2 hubs land in NW, 1 in SW, 1 halfway between NE & SE -> trapped forever!
const BAD_INIT = [
  { x: 16, y: 84 },
  { x: 26, y: 78 },
  { x: 22, y: 24 },
  { x: 78, y: 50 },
] as const;

// K-Means++ smart D(x)^2 spread places 1 starting hub cleanly near each of the 4 clusters
const PLUS_INIT = [
  { x: 20, y: 82 },
  { x: 80, y: 76 },
  { x: 22, y: 24 },
  { x: 76, y: 22 },
] as const;

export function InitTrapLab() {
  const [mode, setMode] = useState<'random' | 'plusplus'>('random');

  const res = useMemo(
    () => runConvergedKMeans(CITY_PINS, 4, mode === 'random' ? BAD_INIT : PLUS_INIT),
    [mode],
  );

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: The Random Start Trap vs. K-Means++ Smart Spread
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose initialisation strategy">
          <button
            type="button"
            aria-pressed={mode === 'random'}
            onClick={() => setMode('random')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'random' ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Unlucky Random Start
          </button>
          <button
            type="button"
            aria-pressed={mode === 'plusplus'}
            onClick={() => setMode('plusplus')}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              mode === 'plusplus' ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            K-Means++ (Default)
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Converged K-Means clusters under ${mode} initialisation`}>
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
                opacity={0.45}
              />
            );
          })}

          {CITY_PINS.map((p, i) => (
            <circle key={p.id} cx={sx(p.x)} cy={sy(p.y)} r={4.8} fill={CLUSTER_COLORS[res.assignments[i]]} stroke="var(--color-bg)" strokeWidth="1.5" />
          ))}

          {res.centroids.map((c, idx) => (
            <g key={idx}>
              <circle cx={sx(c.x)} cy={sy(c.y)} r={10} fill={CLUSTER_COLORS[idx]} stroke="#ffffff" strokeWidth="2.4" />
              <text x={sx(c.x)} y={sy(c.y) + 3.5} textAnchor="middle" fontSize="10" fontWeight="800" fill="#ffffff">{idx + 1}</text>
            </g>
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Converged Final Inertia (WCSS): {res.wcss.toLocaleString()} · Silhouette: {res.silhouette.toFixed(2)}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {mode === 'random'
            ? `Stuck in a bad local minimum (WCSS = ${res.wcss.toLocaleString()})! Because Hubs 1 and 2 happened to drop inside the top-left neighbourhood, they split ONE group needlessly in half while Hub 4 stays trapped straddling two distant right-side neighbourhoods forever.`
            : `Global optimum unlocked (WCSS = ${res.wcss.toLocaleString()}, Silhouette = ${res.silhouette.toFixed(2)})! K-Means++ picks the first hub randomly, then chooses every subsequent starting hub with probability proportional to squared distance D(x)² from existing hubs, spreading them cleanly apart.`}
        </p>
      </div>
    </div>
  );
}
