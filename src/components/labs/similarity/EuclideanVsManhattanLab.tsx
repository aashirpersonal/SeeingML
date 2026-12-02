import { useId, useMemo, useState } from 'react';

const W = 680;
const H = 248;
const CX = 175;
const CY = 132;
const UNIT = 22;

export function EuclideanVsManhattanLab() {
  const [dx, setDx] = useState(4);
  const [dy, setDy] = useState(3);
  const [metric, setMetric] = useState<'euclidean' | 'manhattan' | 'chebyshev'>('euclidean');

  const dxId = useId();
  const dyId = useId();

  const adx = Math.abs(dx);
  const ady = Math.abs(dy);
  const euc = Number(Math.hypot(dx, dy).toFixed(2));
  const man = adx + ady;
  const cheb = Math.max(adx, ady);

  const bx = Number((CX + dx * UNIT).toFixed(1));
  const by = Number((CY - dy * UNIT).toFixed(1));

  // Chess-king (Chebyshev) step-by-step path: diagonal moves first, then straight along the longer axis
  const kingPath = useMemo(() => {
    const diag = Math.min(adx, ady);
    const sx = Math.sign(dx);
    const sy = Math.sign(dy);
    const steps: { x: number; y: number }[] = [];
    for (let k = 1; k <= cheb; k++) {
      const gx = k <= diag ? sx * k : adx >= ady ? sx * k : sx * diag;
      const gy = k <= diag ? sy * k : ady > adx ? sy * k : sy * diag;
      steps.push({
        x: Number((CX + gx * UNIT).toFixed(1)),
        y: Number((CY - gy * UNIT).toFixed(1)),
      });
    }
    const diagX = Number((CX + sx * diag * UNIT).toFixed(1));
    const diagY = Number((CY - sy * diag * UNIT).toFixed(1));
    return {
      diag,
      straight: Math.abs(adx - ady),
      diagX,
      diagY,
      d: `M ${CX},${CY} L ${diagX},${diagY} L ${bx},${by}`,
      steps,
    };
  }, [dx, dy, adx, ady, cheb, bx, by]);

  // Right panel equal-distance unit shape (center 528, 124, radius 62)
  const UX = 528;
  const UY = 124;
  const UR = 62;

  const xDir = dx >= 0 ? `${adx} East` : `${adx} West`;
  const yDir = dy >= 0 ? `${ady} North` : `${ady} South`;

  const takeaway = useMemo(() => {
    if (adx === 0 && ady === 0) {
      return 'Point A and Point B sit on the exact same corner (0, 0), so all three rulers report a distance of 0. Slide Blocks East/West or North/South to watch the three routes split apart!';
    }
    if (adx === 0 || ady === 0) {
      return `Because Point B lies straight along a single street (${xDir}, ${yDir}), all three rulers agree on the exact same distance (${cheb})! Move both sliders to a diagonal corner to watch Straight-Line, City-Block, and Chess-King disagree.`;
    }
    if (metric === 'euclidean') {
      return `Straight-Line (Euclidean / L2) cuts diagonally across rooftops in ${euc} units, beating City-Block (${man}) because diagonal travel saves steps. It shines when features share a balanced scale and diagonal combinations matter equally, such as 2D maps or song coordinates.`;
    }
    if (metric === 'manhattan') {
      return `City-Block (Manhattan / L1) adds ${adx} horizontal + ${ady} vertical = ${man} grid steps, always staying on the streets. Because it never squares big gaps, it shines when one noisy feature column has an outlier that would unfairly dominate straight-line distance.`;
    }
    const longerDesc =
      adx > ady
        ? `the horizontal leg (${adx} blocks) is longer than the vertical leg (${ady})`
        : ady > adx
          ? `the vertical leg (${ady} blocks) is longer than the horizontal leg (${adx})`
          : `both legs tie at ${adx} blocks, so the king walks purely diagonally`;
    return `Chess-King (Chebyshev / L∞) takes ${kingPath.diag} diagonal + ${kingPath.straight} straight = ${cheb} moves because ${longerDesc}. It shines whenever only the single biggest bottleneck matters, like chess moves, gantry cranes moving X and Y at once, or worst-case tolerance checks.`;
  }, [metric, adx, ady, euc, man, cheb, xDir, yDir, kingPath.diag, kingPath.straight]);

  const bLabelAnchor = dx >= 4 ? 'end' : 'start';
  const bLabelX = dx >= 4 ? bx - 9 : bx + 9;
  const bLabelY = dy >= 3 ? by + 16 : by - 8;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Three Rulers on a City Street Grid
          </span>
        </div>

        <div
          className="flex flex-wrap gap-1 rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Select distance ruler"
        >
          {[
            { id: 'euclidean' as const, label: `Straight-Line (L2): ${euc}` },
            { id: 'manhattan' as const, label: `City-Block (L1): ${man}` },
            { id: 'chebyshev' as const, label: `Chess-King (L∞): ${cheb}` },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={metric === opt.id}
              onClick={() => setMetric(opt.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                metric === opt.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Street grid comparing Straight-Line Euclidean, City-Block Manhattan, and Chess-King Chebyshev routes alongside their equal-distance shapes"
        >
          {/* Left panel title */}
          <text x={197} y={24} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text)">
            Street Grid: Route from A to B
          </text>

          {/* Left panel: city grid */}
          {[-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6].map((gx) => (
            <line
              key={`vx-${gx}`}
              x1={CX + gx * UNIT}
              x2={CX + gx * UNIT}
              y1={42}
              y2={200}
              stroke={gx === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
            />
          ))}
          {[-3, -2, -1, 0, 1, 2, 3, 4].map((gy) => (
            <line
              key={`hy-${gy}`}
              x1={85}
              x2={310}
              y1={CY - gy * UNIT}
              y2={CY - gy * UNIT}
              stroke={gy === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
            />
          ))}

          {/* Manhattan L-path */}
          <path
            d={`M ${CX},${CY} L ${bx},${CY} L ${bx},${by}`}
            fill="none"
            stroke="var(--color-domain-5)"
            strokeWidth={metric === 'manhattan' ? 3.8 : 1.5}
            strokeDasharray={metric === 'manhattan' ? undefined : '4 4'}
            opacity={metric === 'manhattan' ? 1 : 0.32}
          />

          {/* Euclidean straight diagonal */}
          <line
            x1={CX}
            y1={CY}
            x2={bx}
            y2={by}
            stroke="var(--color-accent)"
            strokeWidth={metric === 'euclidean' ? 3.8 : 1.5}
            opacity={metric === 'euclidean' ? 1 : 0.32}
          />

          {/* Chebyshev (Chess-King): highlight winning longer leg + diagonal king-moves path */}
          {metric === 'chebyshev' && cheb > 0 && (
            <g>
              {/* Highlight winning longer leg */}
              {adx >= ady && adx > 0 && (
                <g>
                  <line
                    x1={CX}
                    y1={CY}
                    x2={bx}
                    y2={CY}
                    stroke="var(--color-domain-4)"
                    strokeWidth={10}
                    strokeLinecap="round"
                    opacity={0.22}
                  />
                  <line
                    x1={CX}
                    y1={CY}
                    x2={bx}
                    y2={CY}
                    stroke="var(--color-domain-4)"
                    strokeWidth={2}
                    strokeDasharray="5 3"
                  />
                  <text
                    x={(CX + bx) / 2}
                    y={dy >= 0 ? CY + 16 : CY - 9}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fill="var(--color-domain-4)"
                  >
                    {adx === ady ? `Tied legs: ${adx}` : `Longer leg: |Δx| = ${adx}`}
                  </text>
                </g>
              )}
              {ady > adx && (
                <g>
                  <line
                    x1={CX}
                    y1={CY}
                    x2={CX}
                    y2={by}
                    stroke="var(--color-domain-4)"
                    strokeWidth={10}
                    strokeLinecap="round"
                    opacity={0.22}
                  />
                  <line
                    x1={CX}
                    y1={CY}
                    x2={CX}
                    y2={by}
                    stroke="var(--color-domain-4)"
                    strokeWidth={2}
                    strokeDasharray="5 3"
                  />
                  <text
                    x={dx >= 0 ? CX - 8 : CX + 8}
                    y={(CY + by) / 2 + 3}
                    textAnchor={dx >= 0 ? 'end' : 'start'}
                    fontSize="9.5"
                    fontWeight="700"
                    fill="var(--color-domain-4)"
                  >
                    Longer leg: |Δy| = {ady}
                  </text>
                </g>
              )}

              {/* Diagonal + straight king-moves path */}
              <path
                d={kingPath.d}
                fill="none"
                stroke="var(--color-domain-4)"
                strokeWidth={3.6}
                strokeLinejoin="round"
              />
              {/* Individual king step markers */}
              {kingPath.steps.slice(0, -1).map((pt, idx) => (
                <circle
                  key={`k-${idx}`}
                  cx={pt.x}
                  cy={pt.y}
                  r={3.8}
                  fill="var(--color-bg)"
                  stroke="var(--color-domain-4)"
                  strokeWidth={2.2}
                />
              ))}
            </g>
          )}

          {/* Manhattan leg annotations when active */}
          {metric === 'manhattan' && adx > 0 && (
            <text
              x={(CX + bx) / 2}
              y={dy >= 0 ? CY + 15 : CY - 8}
              textAnchor="middle"
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-5)"
            >
              {adx} {dx > 0 ? 'East' : 'West'}
            </text>
          )}
          {metric === 'manhattan' && ady > 0 && (
            <text
              x={dx >= 0 ? bx + 8 : bx - 8}
              y={(CY + by) / 2 + 3}
              textAnchor={dx >= 0 ? 'start' : 'end'}
              fontSize="9.5"
              fontWeight="700"
              fill="var(--color-domain-5)"
            >
              {ady} {dy > 0 ? 'North' : 'South'}
            </text>
          )}

          {/* Point A & Point B */}
          <circle cx={CX} cy={CY} r={6} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="2" />
          <text
            x={dx < 0 ? CX + 9 : CX - 9}
            y={dy < 0 ? CY - 8 : CY + 16}
            textAnchor={dx < 0 ? 'start' : 'end'}
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            {adx === 0 && ady === 0 ? 'A = B (0,0)' : 'A (0,0)'}
          </text>

          {(adx !== 0 || ady !== 0) && (
            <g>
              <circle cx={bx} cy={by} r={6.5} fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="2" />
              <text x={bLabelX} y={bLabelY} textAnchor={bLabelAnchor} fontSize="10" fontWeight="700" fill="var(--color-domain-6)">
                B ({dx},{dy})
              </text>
            </g>
          )}

          {/* Left panel active summary */}
          <text x={197} y={226} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
            {metric === 'euclidean'
              ? `Straight-Line (L2): diagonal = ${euc} units`
              : metric === 'manhattan'
                ? `City-Block (L1): ${adx} + ${ady} = ${man} blocks`
                : `Chess-King (L∞): ${kingPath.diag} diag + ${kingPath.straight} straight = ${cheb} moves`}
          </text>

          {/* Divider */}
          <line x1={376} x2={376} y1={18} y2={232} stroke="var(--color-border)" strokeDasharray="4 4" />

          {/* Right panel: Equal-distance shape (Unit Circle / Diamond / Square) */}
          <text x={UX} y={24} textAnchor="middle" fontSize="10.5" fontWeight="700" fill="var(--color-text)">
            All Points at Distance = 1
          </text>
          <line x1={UX - 85} x2={UX + 85} y1={UY} y2={UY} stroke="var(--color-border-subtle)" />
          <line x1={UX} x2={UX} y1={UY - 78} y2={UY + 78} stroke="var(--color-border-subtle)" />

          {/* L1 Diamond */}
          <polygon
            points={`${UX},${UY - UR} ${UX + UR},${UY} ${UX},${UY + UR} ${UX - UR},${UY}`}
            fill={metric === 'manhattan' ? 'var(--color-domain-5)' : 'none'}
            fillOpacity={metric === 'manhattan' ? 0.2 : 0}
            stroke="var(--color-domain-5)"
            strokeWidth={metric === 'manhattan' ? 3 : 1.3}
            opacity={metric === 'manhattan' ? 1 : 0.35}
          />
          {/* L2 Circle */}
          <circle
            cx={UX}
            cy={UY}
            r={UR}
            fill={metric === 'euclidean' ? 'var(--color-accent)' : 'none'}
            fillOpacity={metric === 'euclidean' ? 0.2 : 0}
            stroke="var(--color-accent)"
            strokeWidth={metric === 'euclidean' ? 3 : 1.3}
            opacity={metric === 'euclidean' ? 1 : 0.35}
          />
          {/* L-inf Square */}
          <rect
            x={UX - UR}
            y={UY - UR}
            width={UR * 2}
            height={UR * 2}
            fill={metric === 'chebyshev' ? 'var(--color-domain-4)' : 'none'}
            fillOpacity={metric === 'chebyshev' ? 0.16 : 0}
            stroke="var(--color-domain-4)"
            strokeWidth={metric === 'chebyshev' ? 3 : 1.3}
            opacity={metric === 'chebyshev' ? 1 : 0.35}
          />
          <circle cx={UX} cy={UY} r={4} fill="var(--color-text)" />
          <text x={UX} y={226} textAnchor="middle" fontSize="10" fill="var(--color-text-muted)">
            {metric === 'euclidean'
              ? 'L2 Circle (Straight ruler)'
              : metric === 'manhattan'
                ? 'L1 Diamond (City blocks)'
                : 'L∞ Square (Chess-king moves)'}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={dxId} className="font-medium text-[var(--color-text)]">
                Blocks East / West (Δx, change in x)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{xDir}</span>
            </div>
            <input
              id={dxId}
              type="range"
              min={-3}
              max={6}
              step={1}
              value={dx}
              onChange={(e) => setDx(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label htmlFor={dyId} className="font-medium text-[var(--color-text)]">
                Blocks North / South (Δy, change in y)
              </label>
              <span className="font-mono text-[var(--color-accent-text)]">{yDir}</span>
            </div>
            <input
              id={dyId}
              type="range"
              min={-3}
              max={4}
              step={1}
              value={dy}
              onChange={(e) => setDy(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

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
