import { useId, useMemo, useRef, useState } from 'react';
import { COFFEE_BEANS, queryKnn } from '@lib/utils/knn';

const W = 680;
const H = 290;
const PAD = { top: 24, right: 28, bottom: 44, left: 56 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function KnnRadiusLab() {
  const [qx, setQx] = useState(50);
  const [qy, setQy] = useState(52);
  const [k, setK] = useState(5);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const kId = useId();

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  const res = useMemo(() => queryKnn(qx, qy, k, false), [qx, qy, k]);
  const neighbourIds = new Set(res.neighbours.map((n) => n.bean.id));

  // Visual radius ellipse radii (matching x/y aspect cleanly)
  const rx = Number(((res.radius / 100) * PW).toFixed(1));
  const ry = Number(((res.radius / 100) * PH).toFixed(1));

  function movePointer(clientX: number, clientY: number) {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    const py = ((clientY - rect.top) / rect.height) * H;
    setQx(Math.round(Math.max(4, Math.min(96, ((px - PAD.left) / PW) * 100))));
    setQy(Math.round(Math.max(4, Math.min(96, 100 - ((py - PAD.top) / PH) * 100))));
  }

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Drag the Mystery Coffee Bean &amp; Watch K Neighbours Vote
          </span>
        </div>

        <span
          className={`rounded-full px-3 py-0.5 font-mono text-xs font-semibold ${
            res.winner === 'Light'
              ? 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
              : 'bg-[#d4904a]/20 text-[#d4904a]'
          }`}
        >
          Predicted: {res.winner} Roast ({res.lightScore} Light vs. {res.darkScore} Dark)
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none"
          aria-label="2D coffee roast scatter plot with draggable mystery bean and K nearest neighbour radius"
          onPointerMove={(e) => {
            if (dragging) movePointer(e.clientX, e.clientY);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
          onPointerLeave={() => setDragging(false)}
          onClick={(e) => movePointer(e.clientX, e.clientY)}
        >
          <defs>
            <clipPath id="knn-r-clip">
              <rect x={PAD.left} y={PAD.top} width={PW} height={PH} />
            </clipPath>
          </defs>

          {[0, 25, 50, 75, 100].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <line x1={sx(v)} x2={sx(v)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
              <text x={sx(v)} y={H - 20} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Sweetness Score (X) vs. Body Richness (Y) · Click or Drag Purple "?" Dot
          </text>

          {/* Search neighborhood ellipse */}
          <g clipPath="url(#knn-r-clip)">
            <ellipse
              cx={sx(qx)}
              cy={sy(qy)}
              rx={rx}
              ry={ry}
              fill="var(--color-accent)"
              fillOpacity={0.1}
              stroke="var(--color-accent)"
              strokeWidth="1.8"
              strokeDasharray="5 4"
            />
          </g>

          {/* Rays to K nearest neighbours */}
          {res.neighbours.map((nb) => (
            <line
              key={`ray-${nb.bean.id}`}
              x1={sx(qx)}
              y1={sy(qy)}
              x2={sx(nb.bean.sweetness)}
              y2={sy(nb.bean.body)}
              stroke={nb.bean.roast === 'Light' ? '#4aaa80' : '#d4904a'}
              strokeWidth="2"
              opacity={0.75}
            />
          ))}

          {/* Coffee beans */}
          {COFFEE_BEANS.map((b) => {
            const isNb = neighbourIds.has(b.id);
            const col = b.roast === 'Light' ? '#4aaa80' : '#d4904a';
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
            <circle cx={sx(qx)} cy={sy(qy)} r={20} fill="transparent" />
            <circle cx={sx(qx)} cy={sy(qy)} r={9} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2.5" />
            <text x={sx(qx)} y={sy(qy) + 4} textAnchor="middle" fontSize="11" fontWeight="700" fill="#ffffff">?</text>
          </g>

          <text x={PAD.left + 8} y={PAD.top + 16} fontSize="10.5" fontWeight="700" fill="#d4904a">● Dark Roast</text>
          <text x={PAD.left + PW - 8} y={PAD.top + PH - 8} textAnchor="end" fontSize="10.5" fontWeight="700" fill="#4aaa80">● Light Roast</text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={kId} className="font-medium text-[var(--color-text)]">
            Number of Neighbours Voting (K, odd values prevent ties)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">K = {k}</span>
        </div>
        <input id={kId} type="range" min={1} max={15} step={2} value={k} onChange={(e) => setK(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]">
          Try dragging the mystery dot right next to the single green dot sitting inside the orange top-left corner: at <strong>K = 1</strong>, that one noisy outlier hijacks the vote; bump up to <strong>K = 5</strong> and the neighbourhood majority corrects it immediately!
        </p>
      </div>
    </div>
  );
}
