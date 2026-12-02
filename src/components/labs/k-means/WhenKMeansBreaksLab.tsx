import { useMemo, useState } from 'react';
import { CLUSTER_COLORS } from '@lib/utils/kmeans';

const W = 680;
const H = 250;
const PAD = { top: 20, right: 24, bottom: 42, left: 24 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;
const MID_X = PAD.left + PW / 2;
const MID_Y = PAD.top + PH / 2;

type ShapeKey = 'blobs' | 'rings' | 'ellipses';

interface PlotPoint {
  readonly px: number;
  readonly py: number;
  readonly km: number;
  readonly trueGroup: number;
}

export function WhenKMeansBreaksLab() {
  const [shape, setShape] = useState<ShapeKey>('blobs');
  const [showFix, setShowFix] = useState(false);

  const handleShapeChange = (next: ShapeKey) => {
    setShape(next);
    setShowFix(false);
  };

  const points = useMemo<PlotPoint[]>(() => {
    const out: PlotPoint[] = [];
    if (shape === 'blobs') {
      const centers = [
        { cx: MID_X - 135, cy: MID_Y, c: 0 },
        { cx: MID_X + 135, cy: MID_Y, c: 1 },
      ];
      const offsets = [
        [-28, -18],
        [-12, -32],
        [14, -26],
        [30, -10],
        [24, 16],
        [6, 30],
        [-20, 26],
        [-32, 6],
        [0, 0],
        [-8, -10],
        [10, 8],
        [-14, 10],
      ];
      for (const ct of centers) {
        for (const [dx, dy] of offsets) {
          out.push({
            px: Number((ct.cx + dx).toFixed(1)),
            py: Number((ct.cy + dy).toFixed(1)),
            km: ct.c,
            trueGroup: ct.c,
          });
        }
      }
    } else if (shape === 'rings') {
      // True circular concentric rings: K-Means splits both rings straight down the middle
      const innerR = 28;
      const outerR = 76;
      for (let i = 0; i < 12; i++) {
        const a = (i / 12) * Math.PI * 2 + Math.PI / 12;
        const px = Number((MID_X + Math.cos(a) * innerR).toFixed(1));
        const py = Number((MID_Y + Math.sin(a) * innerR).toFixed(1));
        out.push({ px, py, km: px < MID_X ? 0 : 1, trueGroup: 0 });
      }
      for (let i = 0; i < 22; i++) {
        const a = (i / 22) * Math.PI * 2 + Math.PI / 22;
        const px = Number((MID_X + Math.cos(a) * outerR).toFixed(1));
        const py = Number((MID_Y + Math.sin(a) * outerR).toFixed(1));
        out.push({ px, py, km: px < MID_X ? 0 : 1, trueGroup: 1 });
      }
    } else {
      // Two wide parallel stretched oval clouds: K-Means cuts straight across both ribbons
      const jitterTop = [-4, 6, -3, 5, -6, 3, 5, -5, 6, -3, 4, -5, 3, -2];
      const jitterBot = [5, -5, 3, -6, 5, -3, -5, 6, -3, 5, -5, 3, -3, 4];
      for (let i = 0; i < 14; i++) {
        const px = Number((MID_X - 210 + (i / 13) * 420).toFixed(1));
        const pyTop = Number((MID_Y - 40 + jitterTop[i]).toFixed(1));
        const pyBot = Number((MID_Y + 40 + jitterBot[i]).toFixed(1));
        out.push({ px, py: pyTop, km: px < MID_X ? 0 : 1, trueGroup: 0 });
        out.push({ px, py: pyBot, km: px < MID_X ? 0 : 1, trueGroup: 1 });
      }
    }
    return out;
  }, [shape]);

  const kmHubs = useMemo(() => {
    if (shape === 'blobs') {
      return [
        { x: MID_X - 135, y: MID_Y },
        { x: MID_X + 135, y: MID_Y },
      ];
    }
    if (shape === 'rings') {
      return [
        { x: MID_X - 52, y: MID_Y },
        { x: MID_X + 52, y: MID_Y },
      ];
    }
    return [
      { x: MID_X - 110, y: MID_Y },
      { x: MID_X + 110, y: MID_Y },
    ];
  }, [shape]);

  const canPreviewFix = shape !== 'blobs';
  const viewingFix = canPreviewFix && showFix;

  const copy = {
    blobs: {
      leftTitle: 'Why K-Means Shines Here',
      leftTone: 'text-[var(--color-domain-4)]',
      leftBorder: 'border-[var(--color-domain-4)]/40',
      leftText:
        'Compact, round blobs of similar size sit neatly on opposite sides of the straight halfway fence between the two hubs.',
      rightTitle: 'Best Pick: K-Means',
      rightText:
        'Fast, simple, and scales effortlessly to millions of rows whenever your natural groups are compact round clouds.',
      fixLabel: '',
      caption: 'Dashed line = K-Means straight halfway fence (Color = Assigned cluster)',
    },
    rings: {
      leftTitle: 'Why K-Means Fails Here',
      leftTone: 'text-[var(--color-domain-6)]',
      leftBorder: 'border-[var(--color-domain-6)]/40',
      leftText:
        'K-Means can only divide space with a straight halfway fence between hubs, so it slices both concentric rings straight down the middle like a pizza.',
      rightTitle: 'Try Instead: DBSCAN',
      rightText:
        'DBSCAN follows dense connected chains of neighboring dots, tracing the inner circle and outer halo cleanly without assuming round blobs.',
      fixLabel: 'DBSCAN',
      caption: viewingFix
        ? 'DBSCAN follows dense connected chains: inner circle (green) and outer halo (amber) stay intact!'
        : 'Dashed line = K-Means straight halfway fence slicing both rings in half (Color = K-Means cluster)',
    },
    ellipses: {
      leftTitle: 'Why K-Means Fails Here',
      leftTone: 'text-[var(--color-domain-6)]',
      leftBorder: 'border-[var(--color-domain-6)]/40',
      leftText:
        'K-Means expects equal-sized round blobs around each hub, so its straight halfway fence cuts right across both stretched ribbons instead of following them.',
      rightTitle: 'Try Instead: Gaussian Mixture Models (GMM)',
      rightText:
        'Gaussian Mixture Models (GMM) fit flexible, stretched oval shapes that wrap smoothly along each long ribbon.',
      fixLabel: 'GMM',
      caption: viewingFix
        ? 'GMM fits two stretched oval shapes: top ribbon (green) and bottom ribbon (amber) separate cleanly!'
        : 'Dashed line = K-Means straight halfway fence cutting across both ribbons (Color = K-Means cluster)',
    },
  }[shape];

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-6)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: When K-Means Breaks (and What to Pick Instead)
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose dataset shape"
        >
          {(
            [
              { id: 'blobs' as const, label: '1. Round Blobs' },
              { id: 'rings' as const, label: '2. Concentric Rings' },
              { id: 'ellipses' as const, label: '3. Stretched Ribbons' },
            ]
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={shape === opt.id}
              onClick={() => handleShapeChange(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                shape === opt.id
                  ? opt.id === 'blobs'
                    ? 'bg-[var(--color-domain-4)] text-white'
                    : 'bg-[var(--color-domain-6)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        {canPreviewFix && (
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 px-1">
            <span className="text-xs text-[var(--color-text-muted)]">
              Compare how K-Means splits this shape vs. {copy.fixLabel}:
            </span>
            <div
              className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
              role="group"
              aria-label="Compare K-Means with recommended alternative"
            >
              <button
                type="button"
                aria-pressed={!viewingFix}
                onClick={() => setShowFix(false)}
                className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-0.5 font-medium transition-colors ${
                  !viewingFix
                    ? 'bg-[var(--color-domain-6)] text-white'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                K-Means (Broken)
              </button>
              <button
                type="button"
                aria-pressed={viewingFix}
                onClick={() => setShowFix(true)}
                className={`min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-0.5 font-medium transition-colors ${
                  viewingFix
                    ? 'bg-[var(--color-domain-4)] text-white'
                    : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                Preview {copy.fixLabel} Fix
              </button>
            </div>
          </div>
        )}

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`${viewingFix ? copy.fixLabel : 'K-Means'} clustering output on ${shape} dataset`}
        >
          {/* K-Means straight halfway fence + 2 hub markers (shown when viewing K-Means) */}
          {!viewingFix && (
            <g>
              <line
                x1={MID_X}
                y1={PAD.top}
                x2={MID_X}
                y2={PAD.top + PH}
                stroke="var(--color-text-subtle)"
                strokeDasharray="5 4"
                strokeWidth="1.8"
              />
              <text
                x={MID_X + 7}
                y={PAD.top + 13}
                fontSize="9.5"
                fontWeight="600"
                fill="var(--color-text-subtle)"
              >
                Straight halfway fence
              </text>
            </g>
          )}

          {/* Soft shape guides when previewing DBSCAN rings or GMM stretched ovals */}
          {viewingFix && shape === 'rings' && (
            <g>
              <circle
                cx={MID_X}
                cy={MID_Y}
                r={28}
                fill="none"
                stroke={CLUSTER_COLORS[0]}
                strokeWidth="1.8"
                strokeDasharray="4 3"
                opacity={0.55}
              />
              <circle
                cx={MID_X}
                cy={MID_Y}
                r={76}
                fill="none"
                stroke={CLUSTER_COLORS[1]}
                strokeWidth="1.8"
                strokeDasharray="4 3"
                opacity={0.55}
              />
            </g>
          )}

          {viewingFix && shape === 'ellipses' && (
            <g>
              <ellipse
                cx={MID_X}
                cy={MID_Y - 40}
                rx={232}
                ry={22}
                fill={CLUSTER_COLORS[0]}
                fillOpacity="0.08"
                stroke={CLUSTER_COLORS[0]}
                strokeWidth="1.8"
                strokeDasharray="5 3"
                opacity={0.7}
              />
              <ellipse
                cx={MID_X}
                cy={MID_Y + 40}
                rx={232}
                ry={22}
                fill={CLUSTER_COLORS[1]}
                fillOpacity="0.08"
                stroke={CLUSTER_COLORS[1]}
                strokeWidth="1.8"
                strokeDasharray="5 3"
                opacity={0.7}
              />
            </g>
          )}

          {/* Data dots */}
          {points.map((p, idx) => {
            const col = CLUSTER_COLORS[viewingFix ? p.trueGroup : p.km];
            return (
              <circle
                key={idx}
                cx={p.px}
                cy={p.py}
                r={5.2}
                fill={col}
                stroke="var(--color-bg)"
                strokeWidth="1.6"
              />
            );
          })}

          {/* K-Means hub centroids */}
          {!viewingFix &&
            kmHubs.map((hub, idx) => (
              <g key={`km-hub-${idx}`}>
                <circle
                  cx={hub.x}
                  cy={hub.y}
                  r={9.5}
                  fill={CLUSTER_COLORS[idx]}
                  stroke="#ffffff"
                  strokeWidth="2.2"
                />
                <text
                  x={hub.x}
                  y={hub.y + 3.5}
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="800"
                  fill="#ffffff"
                >
                  {idx + 1}
                </text>
              </g>
            ))}

          <text
            x={MID_X}
            y={H - 10}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
          >
            {copy.caption}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div aria-live="polite" className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div
            className={`rounded-[var(--radius-md)] border ${copy.leftBorder} bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]`}
          >
            <div className={`mb-1 font-semibold ${copy.leftTone}`}>{copy.leftTitle}</div>
            <div>{copy.leftText}</div>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/40 bg-[var(--color-tip-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
            <div className="mb-1 font-semibold text-[var(--color-domain-4)]">{copy.rightTitle}</div>
            <div>{copy.rightText}</div>
          </div>
        </div>
      </div>
    </div>
  );
}
