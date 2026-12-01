import { useMemo, useState } from 'react';
import { buildLloydFrames, CITY_PINS, CLUSTER_COLORS } from '@lib/utils/kmeans';

const W = 680;
const H = 264;
const PAD = { top: 20, right: 24, bottom: 38, left: 50 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const START_HUBS = [
  { x: 42, y: 58 },
  { x: 58, y: 58 },
  { x: 42, y: 42 },
  { x: 58, y: 42 },
] as const;

export function KMeansStepperLab() {
  const frames = useMemo(() => buildLloydFrames(CITY_PINS, START_HUBS), []);
  const [stepIdx, setStepIdx] = useState(0);
  const frame = frames[Math.min(stepIdx, frames.length - 1)];

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Step Through Lloyd's K-Means Loop (Assign → Move → Repeat)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          WCSS Inertia:{' '}
          <strong className="text-[var(--color-accent-text)]">
            {frame.wcss === null ? 'Unassigned' : frame.wcss.toLocaleString()}
          </strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`K-Means Lloyd iteration ${frame.title}`}>
          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
            </g>
          ))}

          {/* Connecting spokes from customers to their assigned hub */}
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
                  strokeWidth="1.2"
                  opacity={0.45}
                />
              );
            })}

          {/* Unlabelled customer pins */}
          {CITY_PINS.map((p, idx) => {
            const col = frame.assignments ? CLUSTER_COLORS[frame.assignments[idx]] : 'var(--color-text-subtle)';
            return (
              <circle
                key={p.id}
                cx={sx(p.x)}
                cy={sy(p.y)}
                r={4.8}
                fill={col}
                stroke="var(--color-bg)"
                strokeWidth="1.5"
              />
            );
          })}

          {/* Delivery Hub Centroids (large diamonds with crisp ring) */}
          {frame.centroids.map((c, k) => {
            const cx = sx(c.x);
            const cy = sy(c.y);
            return (
              <g key={`hub-${k}`}>
                <circle cx={cx} cy={cy} r={11} fill={CLUSTER_COLORS[k]} stroke="var(--color-bg)" strokeWidth="2.5" />
                <text x={cx} y={cy + 3.5} textAnchor="middle" fontSize="10" fontWeight="800" fill="#ffffff">
                  {k + 1}
                </text>
              </g>
            );
          })}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            {frame.title} · Numbered circles = K = 4 Delivery Hub Centroids
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex flex-wrap gap-1.5">
            <button
              type="button"
              disabled={stepIdx === 0}
              onClick={() => setStepIdx((i) => Math.max(0, i - 1))}
              className="min-h-[32px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-3 py-1 text-xs font-medium text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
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
          </div>
          <span className="font-mono text-xs text-[var(--color-text-subtle)]">
            Step {stepIdx + 1} of {frames.length}
          </span>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {frame.note}
        </p>
      </div>
    </div>
  );
}
