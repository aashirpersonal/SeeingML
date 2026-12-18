import { useId, useMemo, useState } from 'react';
import { buildLloydFrames, CITY_PINS, CLUSTER_COLORS } from '@lib/utils/kmeans';

const W = 680;
const H = 286;
const PAD = { top: 20, right: 24, bottom: 52, left: 58 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

// Four hubs dropped near the middle of the city so Round 1 splits imperfectly,
// Round 2 reassigns border homes, and Round 3 converges cleanly.
const START_HUBS = [
  { x: 46, y: 60 },
  { x: 58, y: 54 },
  { x: 40, y: 44 },
  { x: 48, y: 38 },
] as const;

const PHASE_BADGE: Record<'init' | 'assign' | 'update' | 'converged', { label: string; color: string }> = {
  init: { label: 'Start', color: 'var(--color-text-muted)' },
  assign: { label: 'Step 1: Assign', color: 'var(--color-accent-text)' },
  update: { label: 'Step 2: Move', color: 'var(--color-domain-5)' },
  converged: { label: 'Converged', color: 'var(--color-domain-4)' },
};

export function KMeansStepperLab() {
  const uid = useId().replace(/:/g, '');
  const frames = useMemo(() => buildLloydFrames(CITY_PINS, START_HUBS), []);
  const [stepIdx, setStepIdx] = useState(0);
  const frame = frames[Math.min(stepIdx, frames.length - 1)];
  const badge = PHASE_BADGE[frame.phase];

  const switchedSet = useMemo(() => new Set(frame.switchedIndices ?? []), [frame.switchedIndices]);

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Step Through Lloyd&apos;s Loop (Assign → Move → Repeat)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs text-[var(--color-text-muted)]">
          <span>Sum of squared distances (WCSS):</span>
          <strong className="text-[var(--color-accent-text)]">
            {frame.wcss === null ? 'Unassigned' : frame.wcss.toLocaleString()}
          </strong>
          <span className="text-[11px] text-[var(--color-text-subtle)]">(lower = tighter)</span>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`K-Means Lloyd iteration: ${frame.title}`}
        >
          <defs>
            {CLUSTER_COLORS.slice(0, 4).map((col, idx) => (
              <marker
                key={idx}
                id={`${uid}-move-arrow-${idx}`}
                viewBox="0 0 8 8"
                refX="6"
                refY="4"
                markerWidth="5"
                markerHeight="5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 7 4 L 0 7 z" fill={col} opacity="0.8" />
              </marker>
            ))}
          </defs>

          {/* Subtle city block grid & tick labels */}
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke="var(--color-border-subtle)"
                strokeWidth="1"
              />
              <line
                x1={sx(v)}
                x2={sx(v)}
                y1={PAD.top}
                y2={PAD.top + PH}
                stroke="var(--color-border-subtle)"
                strokeWidth="1"
              />
              <text
                x={PAD.left - 8}
                y={sy(v) + 3.5}
                textAnchor="end"
                fontSize="9"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {v}
              </text>
              <text
                x={sx(v)}
                y={PAD.top + PH + 14}
                textAnchor="middle"
                fontSize="9"
                fontFamily="var(--font-mono)"
                fill="var(--color-text-subtle)"
              >
                {v}
              </text>
            </g>
          ))}

          {/* City axis titles */}
          <text
            x={PAD.left + PW / 2}
            y={PAD.top + PH + 29}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-muted)"
          >
            East-West Block
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            North-South Block
          </text>

          {/* Connecting spokes from homes to their assigned hub (centroid) */}
          {frame.assignments &&
            CITY_PINS.map((p, idx) => {
              const cid = frame.assignments![idx];
              const hub = frame.centroids[cid];
              return (
                <line
                  key={`spoke-${p.id}`}
                  x1={sx(p.x)}
                  y1={sy(p.y)}
                  x2={sx(hub.x)}
                  y2={sy(hub.y)}
                  stroke={CLUSTER_COLORS[cid]}
                  strokeWidth="1.25"
                  opacity={0.45}
                />
              );
            })}

          {/* Faint ghost rings & motion paths showing where hubs moved from */}
          {frame.prevCentroids &&
            frame.prevCentroids.map((prev, k) => {
              const curr = frame.centroids[k];
              const px = sx(prev.x);
              const py = sy(prev.y);
              const cx = sx(curr.x);
              const cy = sy(curr.y);
              const dx = cx - px;
              const dy = cy - py;
              const dist = Math.hypot(dx, dy);
              if (dist < 2) return null;
              const trimEnd = Math.min(13, dist * 0.4);
              const ex = cx - (dx / dist) * trimEnd;
              const ey = cy - (dy / dist) * trimEnd;
              return (
                <g key={`ghost-${k}`}>
                  <circle
                    cx={px}
                    cy={py}
                    r={9.5}
                    fill="var(--color-bg)"
                    fillOpacity="0.6"
                    stroke={CLUSTER_COLORS[k]}
                    strokeWidth="1.75"
                    strokeDasharray="3 3"
                    opacity={0.65}
                  />
                  <line
                    x1={px}
                    y1={py}
                    x2={ex}
                    y2={ey}
                    stroke={CLUSTER_COLORS[k]}
                    strokeWidth="1.75"
                    strokeDasharray="4 3"
                    opacity={0.75}
                    markerEnd={`url(#${uid}-move-arrow-${k})`}
                  />
                </g>
              );
            })}

          {/* Unlabeled customer home pins */}
          {CITY_PINS.map((p, idx) => {
            const col = frame.assignments ? CLUSTER_COLORS[frame.assignments[idx]] : 'var(--color-text-subtle)';
            const switched = switchedSet.has(idx);
            return (
              <g key={p.id}>
                {switched && (
                  <circle
                    cx={sx(p.x)}
                    cy={sy(p.y)}
                    r={9}
                    fill="none"
                    stroke={col}
                    strokeWidth="1.8"
                    strokeDasharray="2.5 2"
                  />
                )}
                <circle
                  cx={sx(p.x)}
                  cy={sy(p.y)}
                  r={4.8}
                  fill={col}
                  stroke="var(--color-bg)"
                  strokeWidth="1.5"
                />
              </g>
            );
          })}

          {/* Delivery Hub Centroids (numbered circles) */}
          {frame.centroids.map((c, k) => {
            const cx = sx(c.x);
            const cy = sy(c.y);
            return (
              <g key={`hub-${k}`}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={11}
                  fill={CLUSTER_COLORS[k]}
                  stroke="var(--color-bg)"
                  strokeWidth="2.5"
                />
                <text
                  x={cx}
                  y={cy + 3.5}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight="800"
                  fill="#ffffff"
                >
                  {k + 1}
                </text>
              </g>
            );
          })}

          {/* Compact footer legend inside SVG */}
          <text
            x={PAD.left + PW / 2}
            y={H - 7}
            textAnchor="middle"
            fontSize="10"
            fill="var(--color-text-subtle)"
          >
            {frame.title} · Numbered circles = 4 Delivery Hubs (Centroids){frame.prevCentroids ? ' · Dashed rings = Previous hub spots' : ''}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              disabled={stepIdx === 0}
              onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-xs font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              ← Previous Step
            </button>
            <button
              type="button"
              onClick={() => setStepIdx((i) => (i + 1) % frames.length)}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90"
            >
              {stepIdx === frames.length - 1 ? 'Restart Loop' : 'Next Step →'}
            </button>
            {stepIdx > 0 && stepIdx < frames.length - 1 && (
              <button
                type="button"
                onClick={() => setStepIdx(0)}
                className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-transparent px-2.5 py-1 text-xs font-medium text-[var(--color-text-subtle)] transition-colors hover:border-[var(--color-border)] hover:text-[var(--color-text)]"
              >
                Reset
              </button>
            )}
          </div>

          <div className="flex items-center gap-2 font-mono text-xs">
            <span
              className="rounded-full border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-2.5 py-0.5 text-[11px] font-semibold"
              style={{ color: badge.color }}
            >
              {badge.label}
            </span>
            <span className="text-[var(--color-text-subtle)]">
              Step {stepIdx + 1} of {frames.length}
            </span>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {frame.note}
        </div>
      </div>
    </div>
  );
}
