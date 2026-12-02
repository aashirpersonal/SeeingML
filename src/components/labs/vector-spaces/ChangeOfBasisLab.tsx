import { useId, useState } from 'react';

const W = 680;
const H = 262;
const CX = 340;
const CY = 136;
const SCALE = 24;

// Highlighted physical data point P (never moves in space)
const P = { x: 3.5, y: 2.5 };

// Correlated tilted data cloud around ~35 degrees
const CLOUD = [
  { x: -3.2, y: -2.1 },
  { x: -2.1, y: -1.6 },
  { x: -1.2, y: -0.7 },
  { x: -0.4, y: -0.4 },
  { x: 0.9, y: 0.8 },
  { x: 1.8, y: 1.1 },
  { x: 2.7, y: 1.8 },
  { x: 3.5, y: 2.5 },
];

function buildArrow(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  headLen = 9.5,
  headWidth = 4.3,
) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 1) return null;

  const clampedLen = Math.min(headLen, len * 0.45);
  const clampedWidth = headWidth * (clampedLen / headLen);
  const ux = dx / len;
  const uy = dy / len;
  const px = -uy;
  const py = ux;

  const lineEndX = Number((x2 - ux * clampedLen * 0.72).toFixed(1));
  const lineEndY = Number((y2 - uy * clampedLen * 0.72).toFixed(1));
  const baseX = x2 - ux * clampedLen;
  const baseY = y2 - uy * clampedLen;

  const points = [
    `${x2.toFixed(1)},${y2.toFixed(1)}`,
    `${(baseX + px * clampedWidth).toFixed(1)},${(baseY + py * clampedWidth).toFixed(1)}`,
    `${(baseX - px * clampedWidth).toFixed(1)},${(baseY - py * clampedWidth).toFixed(1)}`,
  ].join(' ');

  return { lineEndX, lineEndY, points };
}

export function ChangeOfBasisLab() {
  const [angleDeg, setAngleDeg] = useState(0);
  const angleId = useId();
  const clipId = useId();

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const rad = (angleDeg * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);

  // Orthonormal rotated rulers u1 and u2 (length 1, locked at 90 degrees)
  const u1 = { x: cos, y: sin };
  const u2 = { x: -sin, y: cos };

  // Coordinates of the exact same physical point P in the rotated rulers
  const c1 = P.x * u1.x + P.y * u1.y;
  const c2 = P.x * u2.x + P.y * u2.y;

  // Orthogonal projection of P onto Ruler 1 (u1)
  const proj1 = { x: c1 * u1.x, y: c1 * u1.y };

  // Share of P's squared length captured by Ruler 1 alone
  const pSq = P.x * P.x + P.y * P.y;
  const axis1Pct = Math.round(((c1 * c1) / pSq) * 100);
  const axis2Pct = 100 - axis1Pct;
  const aligned = Math.abs(angleDeg - 35) <= 5;

  // Unit arrows scaled visibly (1.5 units) with crisp arrowheads
  const u1Tip = { x: u1.x * 1.5, y: u1.y * 1.5 };
  const u2Tip = { x: u2.x * 1.5, y: u2.y * 1.5 };
  const u1Arrow = buildArrow(CX, CY, sx(u1Tip.x), sy(u1Tip.y), 9.5, 4.3);
  const u2Arrow = buildArrow(CX, CY, sx(u2Tip.x), sy(u2Tip.y), 9.5, 4.3);

  // 90-degree corner marker at the origin
  const sq = 0.42;
  const cornerPts = [
    `${sx(sq * u1.x)},${sy(sq * u1.y)}`,
    `${sx(sq * (u1.x + u2.x))},${sy(sq * (u1.y + u2.y))}`,
    `${sx(sq * u2.x)},${sy(sq * u2.y)}`,
  ].join(' ');

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Change of Basis (Same Point, Smarter Rulers)
          </span>
        </div>

        <span
          className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            aligned
              ? 'border-[var(--color-domain-4)]/35 bg-[var(--color-tip-subtle)] text-[var(--color-domain-4)]'
              : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
          }`}
        >
          {axis1Pct}% captured by Ruler 1
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-2" role="group" aria-label="Choose ruler preset angle">
          <button
            type="button"
            aria-pressed={angleDeg === 0}
            onClick={() => setAngleDeg(0)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              angleDeg === 0
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/60 hover:text-[var(--color-text)]'
            }`}
          >
            Standard Rulers (0°)
          </button>
          <button
            type="button"
            aria-pressed={angleDeg === 35}
            onClick={() => setAngleDeg(35)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-medium transition-colors ${
              angleDeg === 35
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)]/60 hover:text-[var(--color-text)]'
            }`}
          >
            Tilted Cloud Rulers (35°)
          </button>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`Fixed point P at [3.50, 2.50] measured with rulers rotated by ${angleDeg} degrees as [${c1.toFixed(2)}, ${c2.toFixed(2)}]`}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={12} y={10} width={W - 24} height={H - 20} rx={6} />
            </clipPath>
          </defs>

          {/* Faint original standard grid */}
          <line x1={24} x2={W - 24} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border-subtle)" strokeWidth="1" />

          {/* Rotated orthonormal ruler lines u1 and u2 */}
          <g clipPath={`url(#${clipId})`}>
            <line
              x1={sx(-8 * u1.x)}
              y1={sy(-8 * u1.y)}
              x2={sx(8 * u1.x)}
              y2={sy(8 * u1.y)}
              stroke="var(--color-domain-3)"
              strokeWidth="1.8"
              strokeOpacity={0.7}
            />
            <line
              x1={sx(-5.5 * u2.x)}
              y1={sy(-5.5 * u2.y)}
              x2={sx(5.5 * u2.x)}
              y2={sy(5.5 * u2.y)}
              stroke="var(--color-domain-4)"
              strokeWidth="1.8"
              strokeOpacity={0.7}
            />
          </g>

          {/* Perpendicular 90-degree square at origin */}
          <polyline
            points={cornerPts}
            fill="none"
            stroke="var(--color-text-subtle)"
            strokeWidth="1.2"
          />

          {/* Unit ruler arrows u1 and u2 with crisp arrowheads */}
          {u1Arrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={u1Arrow.lineEndX}
                y2={u1Arrow.lineEndY}
                stroke="var(--color-domain-3)"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              <polygon
                points={u1Arrow.points}
                fill="var(--color-domain-3)"
                stroke="var(--color-bg)"
                strokeWidth="0.9"
                strokeLinejoin="round"
              />
              <text
                x={Number((sx(u1.x * 1.95)).toFixed(1))}
                y={Number((sy(u1.y * 1.95) + 12).toFixed(1))}
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-3)"
              >
                u₁
              </text>
            </g>
          )}
          {u2Arrow && (
            <g>
              <line
                x1={CX}
                y1={CY}
                x2={u2Arrow.lineEndX}
                y2={u2Arrow.lineEndY}
                stroke="var(--color-domain-4)"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              <polygon
                points={u2Arrow.points}
                fill="var(--color-domain-4)"
                stroke="var(--color-bg)"
                strokeWidth="0.9"
                strokeLinejoin="round"
              />
              <text
                x={Number((sx(u2.x * 1.95) - 10).toFixed(1))}
                y={Number((sy(u2.y * 1.95) - 4).toFixed(1))}
                fontSize="10.5"
                fontWeight="700"
                fontFamily="var(--font-mono)"
                fill="var(--color-domain-4)"
              >
                u₂
              </text>
            </g>
          )}

          {/* Correlated data cloud (stays completely still) */}
          {CLOUD.map((pt, i) => (
            <circle
              key={`pt-${i}`}
              cx={sx(pt.x)}
              cy={sy(pt.y)}
              r={4}
              fill="var(--color-text-muted)"
              fillOpacity={0.45}
            />
          ))}

          {/* Orthogonal projections of fixed P onto rotated u1 and u2 */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(proj1.x)}
            y2={sy(proj1.y)}
            stroke="var(--color-domain-3)"
            strokeWidth="2.4"
            strokeDasharray="4 3"
          />
          <line
            x1={sx(proj1.x)}
            y1={sy(proj1.y)}
            x2={sx(P.x)}
            y2={sy(P.y)}
            stroke="var(--color-domain-4)"
            strokeWidth="2.2"
            strokeDasharray="4 3"
          />
          <circle cx={sx(proj1.x)} cy={sy(proj1.y)} r={3.5} fill="var(--color-domain-3)" />

          {/* Fixed physical point P */}
          <circle cx={sx(P.x)} cy={sy(P.y)} r={7} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <text
            x={Number((sx(P.x) + 12).toFixed(1))}
            y={Number((sy(P.y) - 6).toFixed(1))}
            fontSize="11.5"
            fontWeight="700"
            fontFamily="var(--font-mono)"
            fill="var(--color-accent-text)"
          >
            Fixed Point P
          </text>
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Coordinate readout card */}
          <rect
            x={16}
            y={14}
            width={284}
            height={60}
            rx={6}
            fill="var(--color-bg)"
            fillOpacity={0.92}
            stroke="var(--color-border-subtle)"
            strokeWidth="1"
          />
          <text x={26} y={31} fontSize="10.5" fontWeight="600" fill="var(--color-text-muted)">
            Standard coords: [3.50, 2.50] (never moves)
          </text>
          <text x={26} y={47} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-3)">
            Rotated coords: [{c1.toFixed(2)}, {c2.toFixed(2)}]
          </text>
          <text x={26} y={63} fontSize="10.5" fontWeight="600" fill="var(--color-domain-4)">
            Share captured by Ruler 1: {axis1Pct}% (Ruler 2: {axis2Pct}%)
          </text>
        </svg>

        {/* Live visual share bar showing Ruler 1 vs Ruler 2 */}
        <div className="mt-2.5 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-2">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-medium text-[var(--color-domain-3)]">
              Share captured by Ruler 1 (u₁): <strong className="font-mono">{axis1Pct}%</strong>
            </span>
            <span className="font-medium text-[var(--color-domain-4)]">
              Ruler 2 (u₂) leftover: <strong className="font-mono">{axis2Pct}%</strong>
            </span>
          </div>
          <div className="flex h-2 w-full overflow-hidden rounded-full bg-[var(--color-bg-subtle)]">
            <div
              className="h-full bg-[var(--color-domain-3)] transition-all duration-200"
              style={{ width: `${axis1Pct}%` }}
            />
            <div
              className="h-full bg-[var(--color-domain-4)] transition-all duration-200"
              style={{ width: `${axis2Pct}%` }}
            />
          </div>
        </div>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="text-xs">
          <div className="mb-1 flex items-center justify-between gap-2">
            <label htmlFor={angleId} className="font-medium text-[var(--color-text)]">
              Rotate Perpendicular Rulers (angle)
            </label>
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              {angleDeg}°
            </span>
          </div>
          <input
            id={angleId}
            type="range"
            min={0}
            max={75}
            step={5}
            value={angleDeg}
            onChange={(e) => setAngleDeg(Number(e.target.value))}
            className="w-full cursor-pointer accent-[var(--color-accent)]"
          />
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {angleDeg === 0 ? (
            <span>
              At <strong className="font-mono text-[var(--color-text)]">0°</strong> (standard horizontal and vertical rulers), both rulers share the job of describing Fixed Point P:{' '}
              <strong className="font-mono text-[var(--color-text)]">[3.50, 2.50]</strong> puts{' '}
              <strong className="text-[var(--color-domain-3)]">{axis1Pct}%</strong> on Ruler 1 and{' '}
              <strong className="text-[var(--color-domain-4)]">{axis2Pct}%</strong> on Ruler 2, so neither ruler can be dropped yet. Drag the slider toward{' '}
              <strong className="font-mono text-[var(--color-text)]">35°</strong> (or click{' '}
              <strong className="text-[var(--color-text)]">Tilted Cloud Rulers (35°)</strong>) while watching Point P stay frozen!
            </span>
          ) : aligned ? (
            <span>
              <strong className="text-[var(--color-domain-4)]">Aligned with the cloud!</strong> Notice that{' '}
              <strong className="text-[var(--color-text)]">Point P never moved a single pixel</strong>, yet rotating our perpendicular rulers to{' '}
              <strong className="font-mono text-[var(--color-text)]">{angleDeg}°</strong> packed{' '}
              <strong className="text-[var(--color-domain-3)]">{axis1Pct}%</strong> onto Ruler 1 (
              <strong className="font-mono text-[var(--color-text)]">{c1.toFixed(2)}</strong>) and shrank Ruler 2 all the way down to{' '}
              <strong className="font-mono text-[var(--color-domain-4)]">{c2.toFixed(2)}</strong>. That lets you compress 2 features down to 1 with almost zero information loss (the exact geometry of PCA!).
            </span>
          ) : angleDeg < 30 ? (
            <span>
              At <strong className="font-mono text-[var(--color-text)]">{angleDeg}°</strong>, Point P still has not moved a single pixel, yet turning Ruler 1 closer to the cloud boosted its share to{' '}
              <strong className="text-[var(--color-domain-3)]">{axis1Pct}%</strong> and shrank Ruler 2 from 2.50 down to{' '}
              <strong className="font-mono text-[var(--color-domain-4)]">{c2.toFixed(2)}</strong>. Keep sliding toward{' '}
              <strong className="font-mono text-[var(--color-text)]">35°</strong>!
            </span>
          ) : (
            <span>
              At <strong className="font-mono text-[var(--color-text)]">{angleDeg}°</strong>, you rotated past the{' '}
              <strong className="font-mono text-[var(--color-text)]">35°</strong> cloud angle: Point P stayed frozen, while Ruler 1&apos;s share fell back to{' '}
              <strong className="text-[var(--color-domain-3)]">{axis1Pct}%</strong> and Ruler 2 grew to{' '}
              <strong className="font-mono text-[var(--color-domain-4)]">{c2.toFixed(2)}</strong>. Slide back toward{' '}
              <strong className="font-mono text-[var(--color-text)]">35°</strong> to line Ruler 1 up with the cloud!
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
