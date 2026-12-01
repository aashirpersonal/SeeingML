import { useState } from 'react';

interface ClusterPt {
  readonly x: number;
  readonly y: number;
  readonly genre: 'Classical' | 'Jazz' | 'Electronic';
}

// 3 music genres rendered under PCA (overlapping linear projection), t-SNE (tight local islands), UMAP (clean islands + global structure)
const VIEWS: Record<'pca' | 'tsne' | 'umap', { label: string; note: string; bestFor: string; pts: readonly ClusterPt[] }> = {
  pca: {
    label: 'PCA (Linear Global)',
    bestFor: 'ML preprocessing pipelines, speed, transforming unseen test rows',
    note: 'PCA uses a flat straight-line projection. Global distances stay honest and you can project brand-new test songs instantly, yet non-linear curved genres overlap in the middle.',
    pts: [
      { x: 180, y: 120, genre: 'Classical' }, { x: 215, y: 95, genre: 'Classical' }, { x: 245, y: 135, genre: 'Classical' }, { x: 195, y: 155, genre: 'Classical' }, { x: 265, y: 112, genre: 'Classical' },
      { x: 295, y: 105, genre: 'Jazz' }, { x: 335, y: 130, genre: 'Jazz' }, { x: 315, y: 150, genre: 'Jazz' }, { x: 365, y: 110, genre: 'Jazz' }, { x: 350, y: 85, genre: 'Jazz' },
      { x: 390, y: 125, genre: 'Electronic' }, { x: 430, y: 100, genre: 'Electronic' }, { x: 465, y: 138, genre: 'Electronic' }, { x: 420, y: 158, genre: 'Electronic' }, { x: 490, y: 115, genre: 'Electronic' },
    ],
  },
  tsne: {
    label: 't-SNE (Local Clusters)',
    bestFor: 'One-off human 2D cluster exploration in notebooks & papers',
    note: 't-SNE untangles curved local neighbourhoods into crisp islands! Caution: gap widths and island sizes on a t-SNE plot do NOT reflect true global distances, and you cannot easily transform new unseen rows.',
    pts: [
      { x: 150, y: 78, genre: 'Classical' }, { x: 170, y: 66, genre: 'Classical' }, { x: 162, y: 94, genre: 'Classical' }, { x: 184, y: 82, genre: 'Classical' }, { x: 146, y: 102, genre: 'Classical' },
      { x: 345, y: 152, genre: 'Jazz' }, { x: 365, y: 140, genre: 'Jazz' }, { x: 355, y: 168, genre: 'Jazz' }, { x: 378, y: 158, genre: 'Jazz' }, { x: 334, y: 164, genre: 'Jazz' },
      { x: 510, y: 82, genre: 'Electronic' }, { x: 530, y: 70, genre: 'Electronic' }, { x: 522, y: 98, genre: 'Electronic' }, { x: 544, y: 88, genre: 'Electronic' }, { x: 505, y: 104, genre: 'Electronic' },
    ],
  },
  umap: {
    label: 'UMAP (Local + Global)',
    bestFor: 'Modern large-scale 2D/3D visualisation of embeddings & single-cell data',
    note: 'UMAP runs much faster than t-SNE, separates local genres cleanly, keeps Jazz sensibly positioned between Classical and Electronic (better global structure), and supports projecting new test points.',
    pts: [
      { x: 165, y: 128, genre: 'Classical' }, { x: 185, y: 112, genre: 'Classical' }, { x: 196, y: 138, genre: 'Classical' }, { x: 172, y: 146, genre: 'Classical' }, { x: 204, y: 120, genre: 'Classical' },
      { x: 330, y: 108, genre: 'Jazz' }, { x: 350, y: 94, genre: 'Jazz' }, { x: 362, y: 118, genre: 'Jazz' }, { x: 340, y: 126, genre: 'Jazz' }, { x: 368, y: 102, genre: 'Jazz' },
      { x: 495, y: 128, genre: 'Electronic' }, { x: 515, y: 112, genre: 'Electronic' }, { x: 528, y: 138, genre: 'Electronic' }, { x: 502, y: 146, genre: 'Electronic' }, { x: 536, y: 120, genre: 'Electronic' },
    ],
  },
};

const GENRE_COLORS = { Classical: 'var(--color-accent)', Jazz: '#d4904a', Electronic: '#4aaa80' };

export function PcaVsTsneUmapLab() {
  const [method, setMethod] = useState<'pca' | 'tsne' | 'umap'>('pca');
  const active = VIEWS[method];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: PCA vs. t-SNE vs. UMAP (Same 15-Song Catalogue)
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Choose dimensionality reduction method">
          {(['pca', 'tsne', 'umap'] as const).map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={method === m}
              onClick={() => setMethod(m)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-3 py-1 font-medium transition-colors ${
                method === m
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {VIEWS[m].label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox="0 0 680 215" className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`2D embedding of music genres produced by ${active.label}`}>
          {active.pts.map((pt, i) => (
            <circle
              key={i}
              cx={pt.x}
              cy={pt.y}
              r={7}
              fill={GENRE_COLORS[pt.genre]}
              stroke="var(--color-bg)"
              strokeWidth="2"
            />
          ))}

          {/* Legend */}
          <text x={20} y={24} fontSize="10.5" fontWeight="700" fill="var(--color-accent-text)">● Classical</text>
          <text x={110} y={24} fontSize="10.5" fontWeight="700" fill="#d4904a">● Jazz</text>
          <text x={175} y={24} fontSize="10.5" fontWeight="700" fill="#4aaa80">● Electronic</text>
          <text x={660} y={24} textAnchor="end" fontSize="10" fill="var(--color-text-subtle)">
            Best for: {active.bestFor}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
