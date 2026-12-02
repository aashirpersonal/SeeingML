import { useId, useState } from 'react';

const W = 640;
const H = 268;
const CX = 320;
const CY = 138;
const SCALE = 21; // 21px per grid unit

function formatSquareTerm(n: number) {
  return n < 0 ? `(${n})^2` : `${n}^2`;
}

function shortenEnd(x1: number, y1: number, x2: number, y2: number, trim: number) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len <= trim) return { x: x1, y: y1, len };
  const ratio = (len - trim) / len;
  return {
    x: Number((x1 + dx * ratio).toFixed(1)),
    y: Number((y1 + dy * ratio).toFixed(1)),
    len,
  };
}

export function VectorArrowLab() {
  const [vx, setVx] = useState(4);
  const [vy, setVy] = useState(3);
  const uid = useId().replace(/:/g, '');
  const xId = `vx-${uid}`;
  const yId = `vy-${uid}`;
  const arrowId = `vec-arrow-${uid}`;

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const mag = Number(Math.hypot(vx, vy).toFixed(2));
  const sqSum = vx * vx + vy * vy;
  const isZero = vx === 0 && vy === 0;
  const deg = isZero ? 0 : Math.round((Math.atan2(vy, vx) * 180) / Math.PI);

  const tipX = sx(vx);
  const tipY = sy(vy);
  const shaftEnd = shortenEnd(CX, CY, tipX, tipY, 7.5);

  const eastWestWord = vx > 0 ? 'East' : 'West';
  const northSouthWord = vy > 0 ? 'North' : 'South';
  const absX = Math.abs(vx);
  const absY = Math.abs(vy);

  const walkSummary = (() => {
    if (isZero) {
      return 'You stayed right at the starting spot [0, 0] with 0 steps East/West and 0 steps North/South. That is the zero vector: Arrow Length is 0.00 with no direction yet. Slide either step above to draw an arrow.';
    }
    const parts: string[] = [];
    if (vx !== 0) {
      parts.push(`${absX} ${absX === 1 ? 'block' : 'blocks'} ${eastWestWord}`);
    }
    if (vy !== 0) {
      parts.push(`${absY} ${absY === 1 ? 'block' : 'blocks'} ${northSouthWord}`);
    }
    const route =
      parts.length === 2
        ? `Walk ${parts[0]}, then ${parts[1]}.`
        : `Walk ${parts[0]} straight along the street axis.`;
    return `${route} That list [${vx}, ${vy}] is the exact same object as the arrow pointing at ${deg}° with straight-line Arrow Length sqrt(${formatSquareTerm(vx)} + ${formatSquareTerm(vy)}) = sqrt(${sqSum}) = ${mag.toFixed(2)} blocks. In machine learning, a 2-number list like this can store any pair of measurements, such as [House Size, Bedrooms] or [Action Score, Comedy Score].`;
  })();

  // Right-angle corner square at (tipX, CY) when both legs exist
  const cornerSize = 8;
  const cornerX = vx > 0 ? tipX - cornerSize : tipX;
  const cornerY = vy > 0 ? CY - cornerSize : CY;

  // Smart tip label anchor so it stays cleanly inside viewBox
  const labelAnchor = vx >= 0 ? 'start' : 'end';
  const labelX = tipX + (vx >= 0 ? 11 : -11);
  const labelY = vy >= 4 ? tipY + 14 : vy <= -4 ? tipY - 10 : tipY - 8;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: One Vector, Two Views
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-xs text-[var(--color-text-muted)]">
          <span>
            List: <strong className="text-[var(--color-accent-text)]">[{vx}, {vy}]</strong>
          </span>
          <span>
            Arrow Length: <strong className="text-[var(--color-text)]">{mag.toFixed(2)}</strong>
          </span>
        </div>
      </div>

      <div className="px-3 pb-2 pt-3 sm:px-4">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`2D map arrow for vector [${vx}, ${vy}] with straight-line Arrow Length ${mag.toFixed(2)}`}
        >
          <defs>
            <marker
              id={arrowId}
              viewBox="0 0 12 12"
              markerUnits="userSpaceOnUse"
              markerWidth="12"
              markerHeight="12"
              refX="3.5"
              refY="6"
              orient="auto"
            >
              <path d="M 0 1.2 L 11 6 L 0 10.8 z" fill="var(--color-accent)" />
            </marker>
          </defs>

          {/* Coordinate grid */}
          {[-10, -8, -6, -4, -2, 2, 4, 6, 8, 10].map((gx) => (
            <line
              key={`gx-${gx}`}
              x1={sx(gx)}
              x2={sx(gx)}
              y1={24}
              y2={H - 22}
              stroke="var(--color-border-subtle)"
            />
          ))}
          {[-5, -4, -3, -2, -1, 1, 2, 3, 4, 5].map((gy) => (
            <line
              key={`gy-${gy}`}
              x1={44}
              x2={W - 44}
              y1={sy(gy)}
              y2={sy(gy)}
              stroke="var(--color-border-subtle)"
            />
          ))}

          {/* Main map axes */}
          <line x1={44} x2={W - 44} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.5" />
          <line x1={CX} x2={CX} y1={24} y2={H - 22} stroke="var(--color-border)" strokeWidth="1.5" />

          {/* Compass labels */}
          <text x={W - 44} y={CY - 7} textAnchor="end" fontSize="10.5" fontWeight="600" fill="var(--color-text-subtle)">
            East (+x)
          </text>
          <text x={44} y={CY - 7} textAnchor="start" fontSize="10.5" fontWeight="600" fill="var(--color-text-subtle)">
            West (-x)
          </text>
          <text x={CX + 8} y={32} textAnchor="start" fontSize="10.5" fontWeight="600" fill="var(--color-text-subtle)">
            North (+y)
          </text>
          <text x={CX + 8} y={H - 26} textAnchor="start" fontSize="10.5" fontWeight="600" fill="var(--color-text-subtle)">
            South (-y)
          </text>

          {/* Right-angle marker when both legs exist */}
          {vx !== 0 && vy !== 0 && (
            <rect
              x={cornerX}
              y={cornerY}
              width={cornerSize}
              height={cornerSize}
              fill="none"
              stroke="var(--color-border)"
              strokeWidth="1.3"
            />
          )}

          {/* East/West component leg */}
          {vx !== 0 && (
            <>
              <line
                x1={CX}
                y1={CY}
                x2={tipX}
                y2={CY}
                stroke="var(--color-domain-3)"
                strokeWidth="2.4"
                strokeDasharray="5 3"
              />
              <text
                x={(CX + tipX) / 2}
                y={vy >= 0 ? CY + 15 : CY - 8}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-3)"
              >
                {absX} {eastWestWord}
              </text>
            </>
          )}

          {/* North/South component leg */}
          {vy !== 0 && (
            <>
              <line
                x1={tipX}
                y1={CY}
                x2={tipX}
                y2={tipY}
                stroke="var(--color-domain-4)"
                strokeWidth="2.4"
                strokeDasharray="5 3"
              />
              <text
                x={tipX + (vx >= 0 ? 9 : -9)}
                y={(CY + tipY) / 2 + 4}
                textAnchor={vx >= 0 ? 'start' : 'end'}
                fontSize="11"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                {absY} {northSouthWord}
              </text>
            </>
          )}

          {/* Main vector arrow with crisp arrowhead */}
          {!isZero ? (
            <line
              x1={CX}
              y1={CY}
              x2={shaftEnd.len >= 12 ? shaftEnd.x : tipX}
              y2={shaftEnd.len >= 12 ? shaftEnd.y : tipY}
              stroke="var(--color-accent)"
              strokeWidth="3.4"
              strokeLinecap="butt"
              markerEnd={shaftEnd.len >= 12 ? `url(#${arrowId})` : undefined}
            />
          ) : (
            <circle cx={CX} cy={CY} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          )}

          {/* Starting dot at [0, 0] */}
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" />

          {/* Tip label */}
          <text
            x={isZero ? CX + 11 : labelX}
            y={isZero ? CY - 10 : labelY}
            textAnchor={isZero ? 'start' : labelAnchor}
            fontSize="12"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-accent-text)"
          >
            {isZero ? '[0, 0] (Start)' : `[${vx}, ${vy}] (len ${mag.toFixed(2)})`}
          </text>
        </svg>

        <div className="mt-2 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-[11px] font-medium">
          <span className="inline-flex items-center gap-1.5 text-[var(--color-domain-3)]">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-3)]" aria-hidden="true" />
            East/West step (x = {vx})
          </span>
          <span className="inline-flex items-center gap-1.5 text-[var(--color-domain-4)]">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[var(--color-domain-4)]" aria-hidden="true" />
            North/South step (y = {vy})
          </span>
          <span className="inline-flex items-center gap-1.5 text-[var(--color-accent-text)]">
            <span className="inline-block h-0.5 w-4 bg-[var(--color-accent)]" aria-hidden="true" />
            Straight-line arrow (length {mag.toFixed(2)})
          </span>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs text-[var(--color-text-muted)]">
            Slide either step (try negative values to walk West or South):
          </div>
          {(vx !== 4 || vy !== 3) && (
            <button
              type="button"
              onClick={() => {
                setVx(4);
                setVy(3);
              }}
              className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              Reset to [4, 3]
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label htmlFor={xId} className="font-medium text-[var(--color-text)]">
                East/West step (x)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-3)]">
                {vx === 0 ? '0' : `${vx > 0 ? '+' : ''}${vx} (${eastWestWord})`}
              </span>
            </div>
            <input
              id={xId}
              type="range"
              min={-8}
              max={8}
              step={1}
              value={vx}
              onChange={(e) => setVx(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between gap-2">
              <label htmlFor={yId} className="font-medium text-[var(--color-text)]">
                North/South step (y)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-4)]">
                {vy === 0 ? '0' : `${vy > 0 ? '+' : ''}${vy} (${northSouthWord})`}
              </span>
            </div>
            <input
              id={yId}
              type="range"
              min={-5}
              max={5}
              step={1}
              value={vy}
              onChange={(e) => setVy(Number(e.target.value))}
              className="w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {walkSummary}
        </div>
      </div>
    </div>
  );
}
