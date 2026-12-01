import { useMemo, useState } from 'react';
import { CLUSTER_COLORS } from '@lib/utils/kmeans';

const W = 680;
const H = 232;
const PAD = { top: 20, right: 24, bottom: 38, left: 50 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

type ShapeKey = 'blobs' | 'rings' | 'ellipses';

export function WhenKMeansBreaksLab() {
  const [shape, setShape] = useState<ShapeKey>('blobs');

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const points = useMemo(() => {
    const out: Array<{ x: number; y: number; km: number }> = [];
    if (shape === 'blobs') {
      const centers = [{ x: 30, y: 55, c: 0 }, { x: 70, y: 45, c: 1 }];
      const offsets = [[-8, 6], [-4, -7], [6, 8], [8, -4], [0, 0], [-6, -2], [3, -9], [5, 3], [-2, 10], [9, 6]];
      for (const ct of centers) {
        for (const [dx, dy] of offsets) {
          out.push({ x: ct.x + dx, y: ct.y + dy, km: ct.c });
        }
      }
    } else if (shape === 'rings') {
      // K-Means splits concentric rings right down the vertical middle (left vs right!)
      for (let i = 0; i < 12; i++) {
        const a = (i / 12) * Math.PI * 2 + 0.15;
        const x = Number((50 + Math.cos(a) * 14).toFixed(1));
        const y = Number((50 + Math.sin(a) * 14).toFixed(1));
        out.push({ x, y, km: x < 50 ? 0 : 1 });
      }
      for (let i = 0; i < 18; i++) {
        const a = (i / 18) * Math.PI * 2;
        const x = Number((50 + Math.cos(a) * 35).toFixed(1));
        const y = Number((50 + Math.sin(a) * 35).toFixed(1));
        out.push({ x, y, km: x < 50 ? 0 : 1 });
      }
    } else {
      // Stretched parallel diagonal ribbons: K-Means cuts perpendicular across BOTH ribbons!
      for (let i = 0; i < 12; i++) {
        const t = 14 + i * 6.4;
        const x1 = Number(t.toFixed(1));
        const y1 = Number(Math.min(92, t * 0.65 + 24).toFixed(1));
        out.push({ x: x1, y: y1, km: x1 < 50 ? 0 : 1 });
        const x2 = Number(t.toFixed(1));
        const y2 = Number(Math.max(8, t * 0.65 - 2).toFixed(1));
        out.push({ x: x2, y: y2, km: x2 < 50 ? 0 : 1 });
      }
    }
    return out;
  }, [shape]);

  const info = {
    blobs: {
      verdict: 'K-Means Shines!',
      color: 'text-[var(--color-domain-4)]',
      text: 'Equal-sized, roughly spherical (round) clusters are K-Means heaven. Straight perpendicular Voronoi fences divide the two neighbourhoods cleanly and run fast even on millions of rows.',
    },
    rings: {
      verdict: 'K-Means Fails! Switch to DBSCAN',
      color: 'text-[#c45c5c]',
      text: 'Because K-Means only draws straight perpendicular Voronoi boundaries between centroids, it chops concentric rings straight down the middle like a pizza! Density-based DBSCAN traces arbitrary curves and rings effortlessly.',
    },
    ellipses: {
      verdict: 'K-Means Fails! Switch to GMM',
      color: 'text-[#c45c5c]',
      text: 'K-Means assumes every cluster is an equal-radius circle around its mean. Faced with two long stretched diagonal ribbons, it cuts straight across both instead of along them! Gaussian Mixture Models (GMM) learn stretched elliptical covariances cleanly.',
    },
  }[shape];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#c45c5c]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: When K-Means Breaks (and What to Pick Instead)
          </span>
        </div>

        <div className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose cluster geometry">
          {([
            { id: 'blobs' as const, label: '1. Round Blobs' },
            { id: 'rings' as const, label: '2. Concentric Rings' },
            { id: 'ellipses' as const, label: '3. Stretched Ribbons' },
          ]).map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={shape === opt.id}
              onClick={() => setShape(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                shape === opt.id
                  ? opt.id === 'blobs'
                    ? 'bg-[#4aaa80] text-white'
                    : 'bg-[#c45c5c] text-white'
                  : 'text-[var(--color-text-muted)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`K-Means output on ${shape} dataset`}>
          {/* Straight Voronoi split line */}
          <line x1={sx(50)} y1={PAD.top} x2={sx(50)} y2={PAD.top + PH} stroke="var(--color-text-subtle)" strokeDasharray="5 4" strokeWidth="1.8" />

          {points.map((p, idx) => (
            <circle key={idx} cx={sx(p.x)} cy={sy(p.y)} r={5} fill={CLUSTER_COLORS[p.km]} stroke="var(--color-bg)" strokeWidth="1.6" />
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Dashed line = K-Means straight Euclidean Voronoi cut (Colour = K-Means assigned cluster)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className={info.color}>{info.verdict}:</strong> {info.text}
        </p>
      </div>
    </div>
  );
}
