import { useId, useMemo, useRef, useState } from 'react';
import { COFFEE_BEANS, queryKnn } from '@lib/utils/knn';

const W = 680;
const H = 304;
const PAD = { top: 24, right: 28, bottom: 48, left: 62 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const LIGHT_OUTLIER = { id: 'l11', x: 34, y: 72 };
const DARK_OUTLIER = { id: 'd11', x: 76, y: 32 };

export function KnnRadiusLab() {
  const [qx, setQx] = useState(50);
  const [qy, setQy] = useState(52);
  const [k, setK] = useState(5);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const kId = useId();
  const clipId = useId();

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const res = useMemo(() => queryKnn(qx, qy, k, false), [qx, qy, k]);
  const neighbourIds = useMemo(() => new Set(res.neighbours.map((n) => n.bean.id)), [res.neighbours]);

  // Visual radius ellipse radii (matching x/y aspect cleanly)
  const rx = Number(((res.radius / 100) * PW).toFixed(1));
  const ry = Number(((res.radius / 100) * PH).toFixed(1));

  const distToLightOutlier = Math.hypot(qx - LIGHT_OUTLIER.x, qy - LIGHT_OUTLIER.y);
  const distToDarkOutlier = Math.hypot(qx - DARK_OUTLIER.x, qy - DARK_OUTLIER.y);
  const nearLightOutlier = distToLightOutlier <= 11;
  const nearDarkOutlier = distToDarkOutlier <= 10;

  function movePointer(clientX: number, clientY: number) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    const py = ((clientY - rect.top) / rect.height) * H;
    setQx(Math.round(Math.max(4, Math.min(96, ((px - PAD.left) / PW) * 100))));
    setQy(Math.round(Math.max(4, Math.min(96, 100 - ((py - PAD.top) / PH) * 100))));
  }

  let takeaway: string;
  if (nearLightOutlier) {
    if (k === 1 && res.winner === 'Light') {
      takeaway =
        'Hijacked by one noisy outlier! At K = 1, that single mislabeled green Light Roast bean inside the amber Dark Roast zone wins 1 to 0. Slide K up to 3 or 5 to watch the surrounding Dark Roast neighbors outvote it.';
    } else {
      takeaway = `Outlier overruled! Even right next to the labeled Noisy Outlier, polling K = ${k} neighbors lets the surrounding Dark Roast majority win (${res.darkScore} Dark vs. ${res.lightScore} Light). Try dropping K down to 1 to watch the outlier hijack the verdict!`;
    }
  } else if (nearDarkOutlier) {
    if (k === 1 && res.winner === 'Dark') {
      takeaway =
        'Hijacked by one noisy outlier! At K = 1, that single stray amber bean inside the Light Roast cluster wins 1 to 0. Bump K up to 3 or 5 so the surrounding Light Roast neighbors correct it.';
    } else {
      takeaway = `Outlier overruled! Polling K = ${k} neighbors lets the surrounding Light Roast beans outvote the stray Dark bean (${res.lightScore} Light vs. ${res.darkScore} Dark).`;
    }
  } else if (k === 1) {
    takeaway = `At K = 1, your mystery cup copies its single closest coffee (${res.winner} Roast, distance ${res.radius}). Drag "?" next to the labeled Noisy Outlier in the top-left Dark zone (or click "Test Noisy Outlier") to see why trusting just 1 neighbor is risky.`;
  } else if (k >= 11) {
    takeaway = `With K = ${k}, the search ring pulls in ${k} of all 22 coffees (${res.lightScore} Light vs. ${res.darkScore} Dark, predicting ${res.winner} Roast). Notice how wide the circle stretches, blurring smaller local pockets.`;
  } else {
    takeaway = `The ${k} closest coffees inside the search ring vote ${res.lightScore} Light vs. ${res.darkScore} Dark, predicting ${res.winner} Roast. Next: drag "?" beside the labeled Noisy Outlier in the top-left corner and compare K = 1 against K = 5!`;
  }

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Drag the Mystery Coffee Bean &amp; Watch K Neighbors Vote
          </span>
        </div>

        <span
          className="rounded-full border px-3 py-0.5 font-mono text-xs font-semibold"
          style={{
            borderColor: res.winner === 'Light' ? 'var(--color-domain-4)' : 'var(--color-domain-5)',
            backgroundColor:
              res.winner === 'Light'
                ? 'color-mix(in srgb, var(--color-domain-4) 16%, transparent)'
                : 'color-mix(in srgb, var(--color-domain-5) 16%, transparent)',
            color: res.winner === 'Light' ? 'var(--color-domain-4)' : 'var(--color-domain-5)',
          }}
        >
          Predicted: {res.winner} Roast ({res.lightScore} Light vs. {res.darkScore} Dark)
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="2D coffee roast scatter plot with draggable mystery bean and K nearest neighbor radius"
          onPointerMove={(e) => {
            if (dragging) movePointer(e.clientX, e.clientY);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
          onPointerLeave={() => setDragging(false)}
          onClick={(e) => movePointer(e.clientX, e.clientY)}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
              <text x={sx(v)} y={H - 22} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          {/* Axis Labels */}
          <text x={PAD.left + PW / 2} y={H - 5} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--color-text-muted)">
            Sweetness Score (Click or Drag Purple &quot;?&quot; Dot)
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Body Richness
          </text>

          {/* Search neighborhood ellipse */}
          <g clipPath={`url(#${clipId})`}>
            <ellipse
              cx={sx(qx)}
              cy={sy(qy)}
              rx={rx}
              ry={ry}
              fill="var(--color-accent)"
              fillOpacity={0.11}
              stroke="var(--color-accent)"
              strokeWidth="1.8"
              strokeDasharray="5 4"
            />
          </g>

          {/* Rays to K nearest neighbors */}
          {res.neighbours.map((nb) => (
            <line
              key={`ray-${nb.bean.id}`}
              x1={sx(qx)}
              y1={sy(qy)}
              x2={sx(nb.bean.sweetness)}
              y2={sy(nb.bean.body)}
              stroke={nb.bean.roast === 'Light' ? 'var(--color-domain-4)' : 'var(--color-domain-5)'}
              strokeWidth="2"
              opacity={0.78}
            />
          ))}

          {/* Subtle Noisy Outlier ring and label on top-left outlier (l11) */}
          <g aria-hidden="true">
            <circle
              cx={sx(LIGHT_OUTLIER.x)}
              cy={sy(LIGHT_OUTLIER.y)}
              r={13}
              fill="none"
              stroke="var(--color-domain-6)"
              strokeWidth="1.5"
              strokeDasharray="3 3"
              opacity={0.85}
            />
            <rect
              x={sx(LIGHT_OUTLIER.x) - 38}
              y={sy(LIGHT_OUTLIER.y) - 31}
              width={76}
              height={16}
              rx={4}
              fill="var(--color-bg-elevated)"
              stroke="var(--color-border)"
              strokeWidth="1"
            />
            <text
              x={sx(LIGHT_OUTLIER.x)}
              y={sy(LIGHT_OUTLIER.y) - 20}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="600"
              fill="var(--color-text)"
            >
              Noisy Outlier
            </text>
          </g>

          {/* Coffee beans */}
          {COFFEE_BEANS.map((b) => {
            const isNb = neighbourIds.has(b.id);
            const col = b.roast === 'Light' ? 'var(--color-domain-4)' : 'var(--color-domain-5)';
            return (
              <g key={b.id}>
                {isNb && <circle cx={sx(b.sweetness)} cy={sy(b.body)} r={10} fill="none" stroke={col} strokeWidth="2" />}
                <circle cx={sx(b.sweetness)} cy={sy(b.body)} r={5.5} fill={col} stroke="var(--color-bg)" strokeWidth="1.8" />
              </g>
            );
          })}

          {/* Draggable Query Point */}
          <g
            onPointerDown={(e) => {
              e.stopPropagation();
              e.currentTarget.setPointerCapture(e.pointerId);
              setDragging(true);
            }}
            style={{ touchAction: 'none' }}
            className="cursor-grab active:cursor-grabbing"
          >
            <circle cx={sx(qx)} cy={sy(qy)} r={22} fill="transparent" />
            <circle cx={sx(qx)} cy={sy(qy)} r={9.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2.5" />
            <text x={sx(qx)} y={sy(qy) + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff">
              ?
            </text>
          </g>

          <text x={PAD.left + 8} y={PAD.top + 16} fontSize="10.5" fontWeight="700" fill="var(--color-domain-5)">
            ● Dark Roast
          </text>
          <text x={PAD.left + PW - 8} y={PAD.top + PH - 8} textAnchor="end" fontSize="10.5" fontWeight="700" fill="var(--color-domain-4)">
            ● Light Roast
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <label htmlFor={kId} className="font-medium text-[var(--color-text)]">
            Number of Neighbors Voting (K, odd values prevent ties)
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setQx(36);
                setQy(70);
              }}
              className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text)] transition-colors hover:border-[var(--color-accent)]"
            >
              Test Noisy Outlier
            </button>
            <button
              type="button"
              onClick={() => {
                setQx(50);
                setQy(52);
              }}
              className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-[11px] font-medium text-[var(--color-text-muted)] transition-colors hover:text-[var(--color-text)]"
            >
              Reset Center
            </button>
            <span className="rounded bg-[var(--color-accent-subtle)] px-2 py-0.5 font-mono font-semibold text-[var(--color-accent-text)]">
              K = {k}
            </span>
          </div>
        </div>

        <input
          id={kId}
          type="range"
          min={1}
          max={15}
          step={2}
          value={k}
          onChange={(e) => setK(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {takeaway}
        </div>
      </div>
    </div>
  );
}
