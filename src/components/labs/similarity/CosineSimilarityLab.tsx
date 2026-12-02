import { useId, useState } from 'react';

const SCALE = 25; // Isotropic 1:1 pixels per unit so angles and chord lengths are geometrically true!
const PAD = { top: 24, right: 34, bottom: 48, left: 66 };
const MAX_X = 22;
const MAX_Y = 10;
const PW = MAX_X * SCALE;
const PH = MAX_Y * SCALE;
const W = PAD.left + PW + PAD.right;
const H = PAD.top + PH + PAD.bottom;

export function CosineSimilarityLab() {
  const [reportScale, setReportScale] = useState(4); // Starts in broken Euclidean state (4x)
  const scaleId = useId();
  const markerPrefix = useId();

  // Clean non-conflated word axes: X = mentions of "Football", Y = mentions of "Recipe"
  const tweetA = { x: 4, y: 0.5, label: 'Short Tweet [4, 0.5]' };
  const reportB = {
    x: Number((4 * reportScale).toFixed(1)),
    y: Number((0.5 * reportScale).toFixed(1)),
    label: `Long Report [${Number((4 * reportScale).toFixed(1))}, ${Number((0.5 * reportScale).toFixed(1))}]`,
  };
  const recipeC = { x: 0.5, y: 8, label: 'Cooking Blog [0.5, 8]' };

  const sx = (v: number) => Number((PAD.left + v * SCALE).toFixed(1));
  const sy = (v: number) => Number((PAD.top + (MAX_Y - v) * SCALE).toFixed(1));

  const eucAB = Number(Math.hypot(reportB.x - tweetA.x, reportB.y - tweetA.y).toFixed(1));
  const eucAC = Number(Math.hypot(recipeC.x - tweetA.x, recipeC.y - tweetA.y).toFixed(1));

  const cosSim = (a: { x: number; y: number }, b: { x: number; y: number }) =>
    Number(((a.x * b.x + a.y * b.y) / (Math.hypot(a.x, a.y) * Math.hypot(b.x, b.y))).toFixed(2));

  const cosAB = cosSim(tweetA, reportB);
  const cosAC = cosSim(tweetA, recipeC);

  // Exact angle geometry at the origin between Tweet/Report ray and Cooking Blog ray
  const angleA = Math.atan2(tweetA.y, tweetA.x);
  const angleC = Math.atan2(recipeC.y, recipeC.x);
  const angleDeg = Math.round(((angleC - angleA) * 180) / Math.PI);

  const ox = sx(0);
  const oy = sy(0);
  const arcR = 64;
  const ax1 = Number((ox + arcR * Math.cos(angleA)).toFixed(1));
  const ay1 = Number((oy - arcR * Math.sin(angleA)).toFixed(1));
  const ax2 = Number((ox + arcR * Math.cos(angleC)).toFixed(1));
  const ay2 = Number((oy - arcR * Math.sin(angleC)).toFixed(1));

  const midAngle = (angleA + angleC) / 2;
  const thetaLabelX = Number((ox + (arcR + 24) * Math.cos(midAngle)).toFixed(1));
  const thetaLabelY = Number((oy - (arcR + 24) * Math.sin(midAngle)).toFixed(1));

  const euclideanFooled = eucAC < eucAB;

  const reaction = euclideanFooled
    ? `Look at that Euclidean failure! Because the Long Match Report is ${reportScale}x longer, straight-line Euclidean distance claims the Short Tweet is closer to the unrelated Cooking Blog (${eucAC}) than to the Match Report about the exact same game (${eucAB})! Meanwhile Cosine Similarity checks only the angle: 0° for Tweet vs. Report (${cosAB.toFixed(2)}) and a wide ${angleDeg}° for Tweet vs. Cooking (${cosAC.toFixed(2)}).`
    : reportScale === 3
      ? `Getting dangerously close! At 3x length, Euclidean distance to the Match Report (${eucAB}) has almost caught up to the Cooking Blog (${eucAC}). Slide to 4x or 5x to watch straight-line distance flip to the wrong article while Cosine stays locked at 1.00!`
      : `At ${reportScale}x length, both Euclidean and Cosine agree that the football texts match. Now slide Long Match Report Length up to 4x or 5x to watch document length fool straight-line Euclidean distance while Cosine stays locked at 1.00!`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-5)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Document Length vs. Topic Angle (Cosine Similarity)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-domain-4)]">
          Cosine(Tweet, Report) = <strong>{cosAB.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="Word-count vector chart plotting Football mentions on the horizontal axis against Recipe mentions on the vertical axis, showing a 79 degree angle to Cooking Blog and 0 degree overlap between Short Tweet and Long Match Report"
        >
          <defs>
            <marker id={`${markerPrefix}-green`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--color-domain-4)" />
            </marker>
            <marker id={`${markerPrefix}-accent`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--color-accent)" />
            </marker>
            <marker id={`${markerPrefix}-red`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--color-domain-6)" />
            </marker>
          </defs>

          {/* Horizontal grid lines (Y = Recipe mentions) */}
          {[0, 2, 4, 6, 8, 10].map((v) => (
            <g key={`y-${v}`}>
              <line
                x1={PAD.left}
                x2={PAD.left + PW}
                y1={sy(v)}
                y2={sy(v)}
                stroke={v === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
              />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          {/* Vertical grid lines (X = Football mentions) */}
          {[0, 4, 8, 12, 16, 20].map((v) => (
            <g key={`x-${v}`}>
              <line
                x1={sx(v)}
                x2={sx(v)}
                y1={PAD.top}
                y2={PAD.top + PH}
                stroke={v === 0 ? 'var(--color-border)' : 'var(--color-border-subtle)'}
              />
              <text x={sx(v)} y={H - 22} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
                {v}
              </text>
            </g>
          ))}

          {/* Axis labels */}
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-muted)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Mentions of &quot;Recipe&quot; (Y)
          </text>
          <text x={PAD.left + PW / 2} y={H - 6} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Mentions of &quot;Football&quot; (X)
          </text>

          {/* Visible angle wedge and arc theta at the origin */}
          <path
            d={`M ${ox},${oy} L ${ax1},${ay1} A ${arcR},${arcR} 0 0,0 ${ax2},${ay2} Z`}
            fill="var(--color-domain-5)"
            fillOpacity={0.14}
          />
          <path
            d={`M ${ax1},${ay1} A ${arcR},${arcR} 0 0,0 ${ax2},${ay2}`}
            fill="none"
            stroke="var(--color-domain-5)"
            strokeWidth="2.4"
            strokeDasharray="4 3"
          />
          <text
            x={thetaLabelX + 8}
            y={thetaLabelY}
            textAnchor="start"
            fontSize="11"
            fontWeight="700"
            fill="var(--color-domain-5)"
          >
            θ = {angleDeg}°
          </text>
          <text
            x={thetaLabelX + 8}
            y={thetaLabelY + 13}
            textAnchor="start"
            fontSize="9.5"
            fill="var(--color-text-muted)"
          >
            (wide angle = unrelated)
          </text>

          {/* Dashed Euclidean distance chord: Tweet <-> Cooking Blog */}
          <line
            x1={sx(tweetA.x)}
            y1={sy(tweetA.y)}
            x2={sx(recipeC.x)}
            y2={sy(recipeC.y)}
            stroke={euclideanFooled ? 'var(--color-domain-6)' : 'var(--color-domain-5)'}
            strokeWidth={euclideanFooled ? 2.2 : 1.6}
            strokeDasharray="5 4"
          />
          <text
            x={(sx(tweetA.x) + sx(recipeC.x)) / 2 + 12}
            y={(sy(tweetA.y) + sy(recipeC.y)) / 2 - 4}
            fontSize="9.5"
            fontWeight="700"
            fill={euclideanFooled ? 'var(--color-domain-6)' : 'var(--color-domain-5)'}
          >
            Euclidean: {eucAC}
          </text>

          {/* Origin vectors */}
          <line
            x1={ox}
            y1={oy}
            x2={sx(reportB.x)}
            y2={sy(reportB.y)}
            stroke="var(--color-domain-4)"
            strokeWidth="3.2"
            markerEnd={`url(#${markerPrefix}-green)`}
          />
          <line
            x1={ox}
            y1={oy}
            x2={sx(tweetA.x)}
            y2={sy(tweetA.y)}
            stroke="var(--color-accent)"
            strokeWidth="3.8"
            markerEnd={`url(#${markerPrefix}-accent)`}
          />
          <line
            x1={ox}
            y1={oy}
            x2={sx(recipeC.x)}
            y2={sy(recipeC.y)}
            stroke="var(--color-domain-6)"
            strokeWidth="2.8"
            markerEnd={`url(#${markerPrefix}-red)`}
          />

          {/* Distance annotation along the overlapping Football ray when reportScale >= 2 */}
          {reportScale >= 2 && (
            <g>
              <line
                x1={(sx(tweetA.x) + sx(reportB.x)) / 2}
                y1={(sy(tweetA.y) + sy(reportB.y)) / 2 - 4}
                x2={(sx(tweetA.x) + sx(reportB.x)) / 2}
                y2={(sy(tweetA.y) + sy(reportB.y)) / 2 - 48}
                stroke="var(--color-domain-4)"
                strokeWidth="1"
                strokeDasharray="2 2"
                opacity={0.7}
              />
              <text
                x={(sx(tweetA.x) + sx(reportB.x)) / 2}
                y={(sy(tweetA.y) + sy(reportB.y)) / 2 - 53}
                textAnchor="middle"
                fontSize="9.5"
                fontWeight="700"
                fill="var(--color-domain-4)"
              >
                0° angle · Euclidean: {eucAB}
              </text>
            </g>
          )}

          {/* Compact angle summary callout in top-right sky */}
          <g>
            <rect
              x={W - 224}
              y={34}
              width={182}
              height={46}
              rx={8}
              fill="var(--color-bg-subtle)"
              stroke="var(--color-border-subtle)"
            />
            <text x={W - 212} y={52} fontSize="10" fontWeight="700" fill="var(--color-domain-4)">
              Tweet vs. Report: 0° (Cosine 1.00)
            </text>
            <text x={W - 212} y={69} fontSize="10" fontWeight="700" fill="var(--color-domain-6)">
              Tweet vs. Cooking: {angleDeg}° (Cosine {cosAC.toFixed(2)})
            </text>
          </g>

          {/* Data point circles & crisp non-overlapping labels */}
          <circle cx={sx(reportB.x)} cy={sy(reportB.y)} r={6.2} fill="var(--color-domain-4)" stroke="var(--color-bg)" strokeWidth="2" />
          <text
            x={reportScale === 1 ? sx(reportB.x) + 12 : reportScale >= 4 ? sx(reportB.x) : sx(reportB.x) + 10}
            y={reportScale === 1 ? sy(reportB.y) - 18 : sy(reportB.y) - 14}
            textAnchor={reportScale >= 4 ? 'end' : 'start'}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-domain-4)"
          >
            {reportB.label}
          </text>

          <circle cx={sx(tweetA.x)} cy={sy(tweetA.y)} r={6.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <text
            x={reportScale === 1 ? sx(tweetA.x) + 12 : sx(tweetA.x)}
            y={reportScale === 1 ? sy(tweetA.y) + 2 : sy(tweetA.y) - 14}
            textAnchor={reportScale === 1 ? 'start' : 'middle'}
            fontSize="10.5"
            fontWeight="700"
            fill="var(--color-accent-text)"
          >
            {tweetA.label}
          </text>

          <circle cx={sx(recipeC.x)} cy={sy(recipeC.y)} r={6.5} fill="var(--color-domain-6)" stroke="var(--color-bg)" strokeWidth="2" />
          <text x={sx(recipeC.x) + 12} y={sy(recipeC.y) + 4} fontSize="10.5" fontWeight="700" fill="var(--color-domain-6)">
            {recipeC.label}
          </text>
        </svg>
      </div>

      {/* Comparison cards + slider */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
          <div
            className="rounded-[var(--radius-md)] border bg-[var(--color-bg-subtle)] p-2.5 font-mono"
            style={{
              borderColor: euclideanFooled ? 'var(--color-domain-6)' : 'var(--color-border-subtle)',
            }}
          >
            <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] uppercase">
              <span className="text-[var(--color-text-subtle)]">Euclidean (Smaller = closer)</span>
              <span
                className="font-semibold"
                style={{ color: euclideanFooled ? 'var(--color-domain-6)' : 'var(--color-text-subtle)' }}
              >
                {euclideanFooled ? 'Fooled by length!' : 'Agrees at this length'}
              </span>
            </div>
            <div className="mt-1.5 text-[var(--color-text)]">
              Tweet vs. Report: <strong>{eucAB}</strong> | Tweet vs. Cooking:{' '}
              <strong style={{ color: euclideanFooled ? 'var(--color-domain-6)' : undefined }}>{eucAC}</strong>
            </div>
          </div>

          <div
            className="rounded-[var(--radius-md)] border bg-[var(--color-bg-subtle)] p-2.5 font-mono"
            style={{ borderColor: 'var(--color-domain-4)' }}
          >
            <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] uppercase">
              <span className="text-[var(--color-domain-4)]">Cosine (1.00 = exact same topic)</span>
              <span className="font-semibold text-[var(--color-domain-4)]">Locked on topic!</span>
            </div>
            <div className="mt-1.5 text-[var(--color-text)]">
              Tweet vs. Report: <strong className="text-[var(--color-domain-4)]">{cosAB.toFixed(2)}</strong> | Tweet vs. Cooking:{' '}
              <strong>{cosAC.toFixed(2)}</strong>
            </div>
          </div>
        </div>

        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={scaleId} className="font-medium text-[var(--color-text)]">
            Long Match Report Length Multiplier
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">{reportScale}x longer</span>
        </div>
        <input
          id={scaleId}
          type="range"
          min={1}
          max={5}
          step={1}
          value={reportScale}
          onChange={(e) => setReportScale(Number(e.target.value))}
          className="w-full accent-[var(--color-accent)]"
        />

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {reaction}
        </div>
      </div>
    </div>
  );
}
