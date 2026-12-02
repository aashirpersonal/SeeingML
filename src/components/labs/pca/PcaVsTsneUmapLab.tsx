import { useState } from 'react';

type MethodId = 'pca' | 'tsne' | 'umap';

interface ClusterPt {
  readonly x: number;
  readonly y: number;
  readonly genre: 'Classical' | 'Jazz' | 'Electronic';
}

interface MethodView {
  readonly label: string;
  readonly xAxis: string;
  readonly yAxis: string;
  readonly bestFor: string;
  readonly curvedClusters: string;
  readonly islandSpacing: string;
  readonly newSongs: string;
  readonly note: string;
  readonly pts: readonly ClusterPt[];
}

// Same 15 songs (5 Classical, 5 Jazz, 5 Electronic) rendered under PCA, t-SNE, and UMAP
const VIEWS: Record<MethodId, MethodView> = {
  pca: {
    label: 'PCA (Linear Global)',
    xAxis: 'PC1 (widest straight-line spread)',
    yAxis: 'PC2',
    bestFor: 'Fast ML preprocessing and projecting unseen test rows instantaneously',
    curvedClusters: 'Overlaps in middle',
    islandSpacing: 'Honest global distances',
    newSongs: 'Instant (no refit)',
    note: 'PCA uses a flat straight-line projection. Overall distances stay honest and you can project brand-new unseen songs instantaneously without refitting, yet curved genres overlap right in the middle. Click t-SNE or UMAP above to watch them untangle!',
    pts: [
      // Classical (intermingled across x = 240..396)
      { x: 240, y: 112, genre: 'Classical' },
      { x: 282, y: 144, genre: 'Classical' },
      { x: 318, y: 92, genre: 'Classical' },
      { x: 356, y: 132, genre: 'Classical' },
      { x: 396, y: 86, genre: 'Classical' },
      // Jazz (intermingled across x = 266..412)
      { x: 266, y: 130, genre: 'Jazz' },
      { x: 306, y: 116, genre: 'Jazz' },
      { x: 338, y: 152, genre: 'Jazz' },
      { x: 366, y: 94, genre: 'Jazz' },
      { x: 412, y: 136, genre: 'Jazz' },
      // Electronic (intermingled across x = 294..440)
      { x: 294, y: 86, genre: 'Electronic' },
      { x: 330, y: 122, genre: 'Electronic' },
      { x: 376, y: 152, genre: 'Electronic' },
      { x: 414, y: 108, genre: 'Electronic' },
      { x: 440, y: 128, genre: 'Electronic' },
    ],
  },
  tsne: {
    label: 't-SNE (Local Clusters)',
    xAxis: 't-SNE Axis 1',
    yAxis: 't-SNE Axis 2',
    bestFor: 'One-off human 2D cluster exploration in notebooks and reports',
    curvedClusters: 'Crisp separated islands',
    islandSpacing: 'Distorted (ignore gap width)',
    newSongs: 'Requires full refit',
    note: 'Aha! t-SNE untangles curved local neighborhoods into three crisp, separated islands. Caution: how far apart separate islands sit (global structure) is NOT trustworthy on a t-SNE plot, and you must refit the entire map to add new unseen songs.',
    pts: [
      // Classical island (top-left)
      { x: 128, y: 72, genre: 'Classical' },
      { x: 150, y: 62, genre: 'Classical' },
      { x: 142, y: 92, genre: 'Classical' },
      { x: 166, y: 78, genre: 'Classical' },
      { x: 124, y: 96, genre: 'Classical' },
      // Jazz island (pulled down bottom-center)
      { x: 346, y: 154, genre: 'Jazz' },
      { x: 368, y: 142, genre: 'Jazz' },
      { x: 358, y: 172, genre: 'Jazz' },
      { x: 384, y: 160, genre: 'Jazz' },
      { x: 336, y: 168, genre: 'Jazz' },
      // Electronic island (top-right)
      { x: 504, y: 70, genre: 'Electronic' },
      { x: 528, y: 60, genre: 'Electronic' },
      { x: 516, y: 90, genre: 'Electronic' },
      { x: 544, y: 78, genre: 'Electronic' },
      { x: 498, y: 96, genre: 'Electronic' },
    ],
  },
  umap: {
    label: 'UMAP (Local + Global)',
    xAxis: 'UMAP Axis 1',
    yAxis: 'UMAP Axis 2',
    bestFor: 'Fast large-scale 2D/3D maps preserving both clusters and big-picture layout',
    curvedClusters: 'Crisp separated islands',
    islandSpacing: 'Fair big-picture layout',
    newSongs: 'Supports new points',
    note: 'UMAP separates the curved genres just as cleanly as t-SNE while running much faster, keeping a fairer sense of how far apart separate islands sit (global structure: Jazz sits sensibly between Classical and Electronic), and supporting new test points.',
    pts: [
      // Classical island (left)
      { x: 136, y: 112, genre: 'Classical' },
      { x: 158, y: 96, genre: 'Classical' },
      { x: 168, y: 124, genre: 'Classical' },
      { x: 142, y: 136, genre: 'Classical' },
      { x: 176, y: 106, genre: 'Classical' },
      // Jazz island (center bridge)
      { x: 322, y: 106, genre: 'Jazz' },
      { x: 344, y: 92, genre: 'Jazz' },
      { x: 354, y: 120, genre: 'Jazz' },
      { x: 330, y: 130, genre: 'Jazz' },
      { x: 364, y: 102, genre: 'Jazz' },
      // Electronic island (right)
      { x: 506, y: 112, genre: 'Electronic' },
      { x: 528, y: 96, genre: 'Electronic' },
      { x: 538, y: 124, genre: 'Electronic' },
      { x: 512, y: 136, genre: 'Electronic' },
      { x: 546, y: 106, genre: 'Electronic' },
    ],
  },
};

const GENRE_COLORS: Record<ClusterPt['genre'], string> = {
  Classical: 'var(--color-accent)',
  Jazz: 'var(--color-domain-5)',
  Electronic: 'var(--color-domain-4)',
};

export function PcaVsTsneUmapLab() {
  const [method, setMethod] = useState<MethodId>('pca');
  const active = VIEWS[method];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: PCA vs. t-SNE vs. UMAP (Same 15-Song Catalog)
          </span>
        </div>

        <div
          className="flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose dimensionality reduction method"
        >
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

      {/* Clear legend & best-for header */}
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-4">
          <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--color-accent-text)]">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
            Classical
          </span>
          <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--color-domain-5)]">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
            Jazz
          </span>
          <span className="inline-flex items-center gap-1.5 font-semibold text-[var(--color-domain-4)]">
            <span className="h-2.5 w-2.5 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
            Electronic
          </span>
        </div>
        <span className="text-[var(--color-text-subtle)]">
          Best for: <strong className="font-medium text-[var(--color-text-muted)]">{active.bestFor}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox="0 0 680 232"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`2D map of 15 songs across Classical, Jazz, and Electronic genres produced by ${active.label}`}
        >
          {/* Subtle coordinate axes */}
          <line x1={48} y1={198} x2={652} y2={198} stroke="var(--color-border-subtle)" strokeWidth="1.2" />
          <line x1={48} y1={18} x2={48} y2={198} stroke="var(--color-border-subtle)" strokeWidth="1.2" />

          {/* Axis captions */}
          <text x={350} y={218} textAnchor="middle" fontSize="10.5" fill="var(--color-text-subtle)">
            {active.xAxis}
          </text>
          <text
            x={22}
            y={108}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-subtle)"
            transform="rotate(-90 22 108)"
          >
            {active.yAxis}
          </text>

          {/* Method-specific visual context annotations */}
          {method === 'pca' && (
            <g>
              <ellipse
                cx={340}
                cy={119}
                rx={124}
                ry={54}
                fill="var(--color-bg-subtle)"
                fillOpacity={0.55}
                stroke="var(--color-domain-5)"
                strokeWidth="1.4"
                strokeDasharray="5 4"
              />
              <text
                x={340}
                y={187}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="600"
                fill="var(--color-domain-5)"
              >
                Overlap zone: straight-line flattening mixes curved genres in the middle
              </text>
            </g>
          )}

          {method === 'tsne' && (
            <g>
              <circle cx={145} cy={80} r={34} fill="none" stroke="var(--color-accent)" strokeOpacity={0.45} strokeDasharray="3 3" />
              <text x={145} y={36} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-accent-text)">
                Classical
              </text>

              <circle cx={359} cy={159} r={34} fill="none" stroke="var(--color-domain-5)" strokeOpacity={0.45} strokeDasharray="3 3" />
              <text x={359} y={118} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-5)">
                Jazz
              </text>

              <circle cx={521} cy={79} r={34} fill="none" stroke="var(--color-domain-4)" strokeOpacity={0.45} strokeDasharray="3 3" />
              <text x={521} y={36} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-4)">
                Electronic
              </text>

              <line x1={186} y1={79} x2={480} y2={79} stroke="var(--color-border)" strokeDasharray="4 4" strokeWidth="1.2" />
              <text x={333} y={71} textAnchor="middle" fontSize="10" fill="var(--color-text-subtle)">
                Gap sizes between islands are NOT true distances
              </text>
            </g>
          )}

          {method === 'umap' && (
            <g>
              <circle cx={156} cy={115} r={35} fill="none" stroke="var(--color-accent)" strokeOpacity={0.45} strokeDasharray="3 3" />
              <text x={156} y={70} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-accent-text)">
                Classical
              </text>

              <circle cx={343} cy={110} r={35} fill="none" stroke="var(--color-domain-5)" strokeOpacity={0.45} strokeDasharray="3 3" />
              <text x={343} y={66} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-5)">
                Jazz (bridge)
              </text>

              <circle cx={526} cy={115} r={35} fill="none" stroke="var(--color-domain-4)" strokeOpacity={0.45} strokeDasharray="3 3" />
              <text x={526} y={70} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-domain-4)">
                Electronic
              </text>

              <line x1={196} y1={113} x2={302} y2={111} stroke="var(--color-border)" strokeDasharray="4 4" strokeWidth="1.2" />
              <line x1={384} y1={111} x2={486} y2={113} stroke="var(--color-border)" strokeDasharray="4 4" strokeWidth="1.2" />
              <text x={343} y={178} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-domain-4)">
                Fair spacing: Jazz sits honestly between Classical and Electronic
              </text>
            </g>
          )}

          {/* Smoothly transitioning 15 song points */}
          {active.pts.map((pt, i) => (
            <g
              key={i}
              style={{
                transform: `translate(${pt.x}px, ${pt.y}px)`,
                transition: 'transform 450ms cubic-bezier(0.22, 1, 0.36, 1)',
              }}
            >
              <circle
                cx={0}
                cy={0}
                r={7}
                fill={GENRE_COLORS[pt.genre]}
                stroke="var(--color-bg)"
                strokeWidth="2"
              />
            </g>
          ))}
        </svg>
      </div>

      {/* Quick trade-off readout strip */}
      <div className="grid grid-cols-1 gap-2 px-5 pb-3 pt-1 sm:grid-cols-3">
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-xs">
          <div className="text-[11px] text-[var(--color-text-subtle)]">Curved clusters</div>
          <div className="mt-0.5 font-semibold text-[var(--color-text)]">{active.curvedClusters}</div>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-xs">
          <div className="text-[11px] text-[var(--color-text-subtle)]">How far apart islands sit</div>
          <div className="mt-0.5 font-semibold text-[var(--color-text)]">{active.islandSpacing}</div>
        </div>
        <div className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2 text-xs">
          <div className="text-[11px] text-[var(--color-text-subtle)]">New unseen songs</div>
          <div className="mt-0.5 font-semibold text-[var(--color-text)]">{active.newSongs}</div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <div
          aria-live="polite"
          className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {active.note}
        </div>
      </div>
    </div>
  );
}
