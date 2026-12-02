import { useId, useState } from 'react';

const W = 680;
const H = 264;
const CX = 340;
const CY = 134;
const SCALE = 44;

// Asymmetric uppercase "F" inside unit square [0, 1] x [0, 1]
// Makes mirror reflections (det < 0) immediately obvious!
const F_LOCAL: ReadonlyArray<readonly [number, number]> = [
  [0.24, 0.14],
  [0.40, 0.14],
  [0.40, 0.44],
  [0.68, 0.44],
  [0.68, 0.57],
  [0.40, 0.57],
  [0.40, 0.72],
  [0.78, 0.72],
  [0.78, 0.86],
  [0.24, 0.86],
];

function trimSegment(x1: number, y1: number, x2: number, y2: number, trim = 7) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len <= trim + 2) {
    return { x2, y2, showMarker: false };
  }
  const ratio = (len - trim) / len;
  return {
    x2: Number((x1 + dx * ratio).toFixed(1)),
    y2: Number((y1 + dy * ratio).toFixed(1)),
    showMarker: true,
  };
}

function fmtSigned(n: number) {
  const clean = Math.abs(n) < 0.005 ? 0 : n;
  return clean.toFixed(1);
}

export function DeterminantAreaLab() {
  // Integer sliders divided by 2 -> clean 0.5 increments without float jitter
  const [aInt, setAInt] = useState(4); // 2.0
  const [bInt, setBInt] = useState(2); // 1.0 (shear)
  const [dInt, setDInt] = useState(3); // 1.5
  const aId = useId();
  const bId = useId();
  const dId = useId();
  const uid = useId().replace(/:/g, '');

  const a = aInt / 2;
  const b = bInt / 2;
  const d = dInt / 2;
  const det = Number((a * d).toFixed(2));
  const area = Math.abs(det);
  const bothNegative = a < 0 && d < 0;
  const collapsedToPoint = a === 0 && b === 0 && d === 0;

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  // Map any unit-square point (u, v) through [[a, b], [0, d]]
  const mapPoint = (u: number, v: number) => ({
    x: a * u + b * v,
    y: d * v,
  });

  // Unit square corners
  const p0 = mapPoint(0, 0);
  const p1 = mapPoint(1, 0);
  const p2 = mapPoint(1, 1);
  const p3 = mapPoint(0, 1);
  const poly = `${sx(p0.x)},${sy(p0.y)} ${sx(p1.x)},${sy(p1.y)} ${sx(p2.x)},${sy(p2.y)} ${sx(p3.x)},${sy(p3.y)}`;

  // Original reference F & transformed F polygons
  const ghostFPoints = F_LOCAL.map(([u, v]) => `${sx(u)},${sy(v)}`).join(' ');
  const warpedFPoints = F_LOCAL.map(([u, v]) => {
    const pt = mapPoint(u, v);
    return `${sx(pt.x)},${sy(pt.y)}`;
  }).join(' ');

  // Trimmed arrowheads for East (Col 1) and North (Col 2)
  const iArrow = trimSegment(CX, CY, sx(p1.x), sy(p1.y), 7);
  const jArrow = trimSegment(CX, CY, sx(p3.x), sy(p3.y), 7);

  const statusTone =
    det === 0
      ? {
          badge: 'Squashed Flat (Area = 0, No Undo!)',
          colorVar: 'var(--color-domain-6)',
        }
      : det < 0
        ? {
            badge: `Mirror Flipped! (det = ${det.toFixed(2)})`,
            colorVar: 'var(--color-domain-5)',
          }
        : {
            badge: `Normal Orientation (Area × ${area.toFixed(2)})`,
            colorVar: 'var(--color-domain-4)',
          };

  const isNormalPreset = aInt === 4 && bInt === 2 && dInt === 3;
  const isMirrorPreset = aInt === -4 && bInt === 1 && dInt === 2;
  const isSquashPreset = aInt === 4 && bInt === 2 && dInt === 0;

  const arrowTealId = `det-arr-teal-${uid}`;
  const arrowGreenId = `det-arr-green-${uid}`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Determinant = Area Stretch &amp; Mirror Check
          </span>
        </div>

        <span
          className="rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold"
          style={{
            backgroundColor: `color-mix(in srgb, ${statusTone.colorVar} 16%, transparent)`,
            color: statusTone.colorVar,
            border: `1px solid color-mix(in srgb, ${statusTone.colorVar} 35%, transparent)`,
          }}
        >
          {statusTone.badge}
        </span>
      </div>

      <div className="px-4 pb-3 pt-3 sm:px-5">
        {/* Quick test presets */}
        <div className="mb-1.5 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Quick tests (or drag any slider below): watch the stamped letter F inside the 1×1 square!
        </div>
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Determinant quick tests">
          <button
            type="button"
            aria-pressed={isNormalPreset}
            onClick={() => {
              setAInt(4);
              setBInt(2);
              setDInt(3);
            }}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isNormalPreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
            }`}
          >
            Stretch Forward (det = +3.0)
          </button>
          <button
            type="button"
            aria-pressed={isMirrorPreset}
            onClick={() => {
              setAInt(-4);
              setBInt(1);
              setDInt(2);
            }}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isMirrorPreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
            }`}
          >
            Mirror Flip F (det = -2.0)
          </button>
          <button
            type="button"
            aria-pressed={isSquashPreset}
            onClick={() => {
              setAInt(4);
              setBInt(2);
              setDInt(0);
            }}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
              isSquashPreset
                ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
            }`}
          >
            Squash Flat (det = 0)
          </button>
        </div>

        {/* Stacked 2x2 matrix + determinant readout outside SVG so it never collides with shapes */}
        <div className="mb-3 grid grid-cols-1 gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-[auto_1fr] sm:items-center">
          <div className="flex items-center justify-center gap-2 sm:justify-start">
            <span className="font-mono text-xs font-bold text-[var(--color-text-muted)]">A =</span>
            <div className="inline-flex items-stretch gap-1.5">
              <div
                aria-hidden="true"
                className="w-2 rounded-l-[3px] border-b-2 border-l-2 border-t-2 border-[var(--color-text-muted)]"
              />
              <div
                className="flex min-w-[54px] flex-col items-center rounded-[var(--radius-sm)] px-2 py-0.5"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--color-domain-3) 14%, transparent)',
                  border: '1px solid color-mix(in srgb, var(--color-domain-3) 38%, transparent)',
                }}
              >
                <span className="font-mono text-xs font-bold text-[var(--color-domain-3)]">{fmtSigned(a)}</span>
                <span className="font-mono text-xs text-[var(--color-text-subtle)]">0.0</span>
              </div>
              <div
                className="flex min-w-[54px] flex-col items-center rounded-[var(--radius-sm)] px-2 py-0.5"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 14%, transparent)',
                  border: '1px solid color-mix(in srgb, var(--color-domain-4) 38%, transparent)',
                }}
              >
                <span className="font-mono text-xs font-semibold text-[var(--color-text-muted)]">{fmtSigned(b)}</span>
                <span className="font-mono text-xs font-bold text-[var(--color-domain-4)]">{fmtSigned(d)}</span>
              </div>
              <div
                aria-hidden="true"
                className="w-2 rounded-r-[3px] border-b-2 border-r-2 border-t-2 border-[var(--color-text-muted)]"
              />
            </div>
          </div>

          <div className="flex flex-col gap-1 text-xs sm:border-l sm:border-[var(--color-border-subtle)] sm:pl-3">
            <div className="font-mono font-bold" style={{ color: statusTone.colorVar }}>
              det(A) = width ({fmtSigned(a)}) × height ({fmtSigned(d)}) = {det.toFixed(2)}
            </div>
            <div className="text-[11px] text-[var(--color-text-muted)]">
              Dashed 1×1 sticker (Area 1.0) → Shaded shape (Area{' '}
              <strong className="font-mono text-[var(--color-text)]">{area.toFixed(2)}</strong>
              {det < 0 ? ', flipped backwards' : det === 0 ? ', crushed flat' : ', facing forward'})
            </div>
          </div>
        </div>

        {/* SVG Canvas */}
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`Transformed unit square containing the letter F. Determinant is ${det.toFixed(2)}, area is ${area.toFixed(2)}.`}
        >
          <defs>
            <marker
              id={arrowTealId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-3)" />
            </marker>
            <marker
              id={arrowGreenId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-domain-4)" />
            </marker>
          </defs>

          {/* Subtle background unit grid */}
          {[-4, -3, -2, -1, 1, 2, 3, 4].map((gx) => (
            <line
              key={`gx-${gx}`}
              x1={sx(gx)}
              x2={sx(gx)}
              y1={16}
              y2={H - 16}
              stroke="var(--color-border-subtle)"
              strokeWidth="1"
            />
          ))}
          {[-2, -1, 1, 2].map((gy) => (
            <line
              key={`gy-${gy}`}
              x1={24}
              x2={W - 24}
              y1={sy(gy)}
              y2={sy(gy)}
              stroke="var(--color-border-subtle)"
              strokeWidth="1"
            />
          ))}

          {/* Main Axes */}
          <line x1={24} x2={W - 24} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1.4" />
          <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border)" strokeWidth="1.4" />

          {/* Original 1x1 unit square reference with faint original F */}
          <rect
            x={sx(0)}
            y={sy(1)}
            width={SCALE}
            height={SCALE}
            fill="none"
            stroke="var(--color-text-subtle)"
            strokeWidth="1.4"
            strokeDasharray="4 3"
            strokeOpacity={0.75}
          />
          <polygon
            points={ghostFPoints}
            fill="var(--color-text-subtle)"
            fillOpacity={0.22}
            stroke="var(--color-text-subtle)"
            strokeOpacity={0.45}
            strokeWidth="0.9"
          />

          {/* Transformed unit square parallelogram */}
          <polygon
            points={poly}
            fill={statusTone.colorVar}
            fillOpacity={det === 0 ? 0.14 : 0.2}
            stroke={statusTone.colorVar}
            strokeWidth={det === 0 ? '3.4' : '2.2'}
            strokeLinejoin="round"
          />

          {/* Transformed asymmetric F inside the square */}
          {!collapsedToPoint ? (
            <polygon
              points={warpedFPoints}
              fill={statusTone.colorVar}
              fillOpacity={det === 0 ? 0.85 : 0.78}
              stroke={statusTone.colorVar}
              strokeWidth={det === 0 ? '2.2' : '1'}
              strokeLinejoin="round"
            />
          ) : (
            <circle
              cx={CX}
              cy={CY}
              r={10}
              fill="none"
              stroke="var(--color-domain-6)"
              strokeWidth="2.5"
              strokeDasharray="3 2"
            />
          )}

          {/* Basis arrows */}
          <line
            x1={CX}
            y1={CY}
            x2={iArrow.x2}
            y2={iArrow.y2}
            stroke="var(--color-domain-3)"
            strokeWidth="3"
            strokeLinecap="round"
            markerEnd={iArrow.showMarker ? `url(#${arrowTealId})` : undefined}
          />
          <line
            x1={CX}
            y1={CY}
            x2={jArrow.x2}
            y2={jArrow.y2}
            stroke="var(--color-domain-4)"
            strokeWidth="3"
            strokeLinecap="round"
            markerEnd={jArrow.showMarker ? `url(#${arrowGreenId})` : undefined}
          />

          {/* Pinned center */}
          <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.5" />

          {/* Subtle corner legend */}
          <text x={W - 26} y={CY - 7} textAnchor="end" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            East (+x)
          </text>
          <text x={CX + 8} y={26} textAnchor="start" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            North (+y)
          </text>
          <text x={28} y={H - 12} fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            Dashed square = original 1×1 forward F
          </text>
        </svg>
      </div>

      {/* Sliders + Reactive Takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="grid grid-cols-1 gap-3 text-xs sm:grid-cols-3">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={aId} className="font-medium text-[var(--color-text)]">
                Width scale (a)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-3)]">{fmtSigned(a)}</span>
            </div>
            <input
              id={aId}
              type="range"
              min={-4}
              max={4}
              step={1}
              value={aInt}
              onChange={(e) => setAInt(Number(e.target.value))}
              className="vdb-range w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={dId} className="font-medium text-[var(--color-text)]">
                Height scale (d)
              </label>
              <span className="font-mono font-semibold text-[var(--color-domain-4)]">{fmtSigned(d)}</span>
            </div>
            <input
              id={dId}
              type="range"
              min={-4}
              max={4}
              step={1}
              value={dInt}
              onChange={(e) => setDInt(Number(e.target.value))}
              className="vdb-range w-full accent-[var(--color-accent)]"
            />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={bId} className="font-medium text-[var(--color-text)]">
                Slide sideways / shear (b)
              </label>
              <span className="font-mono font-semibold text-[var(--color-text-muted)]">{fmtSigned(b)}</span>
            </div>
            <input
              id={bId}
              type="range"
              min={-4}
              max={4}
              step={1}
              value={bInt}
              onChange={(e) => setBInt(Number(e.target.value))}
              className="vdb-range w-full accent-[var(--color-accent)]"
            />
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {det === 0 ? (
            collapsedToPoint ? (
              <>
                <strong className="text-[var(--color-domain-6)]">Total Collapse (Area = 0):</strong> Every point on the
                2D grid, including the entire letter <strong className="text-[var(--color-text)]">F</strong>, got
                crushed into a single dot at the center! Because all points landed on the exact same spot, there is{' '}
                <strong className="text-[var(--color-text)]">no way to undo this warp</strong> (no inverse matrix).
              </>
            ) : (
              <>
                <strong className="text-[var(--color-domain-6)]">Squashed Flat (Area = 0):</strong> The 2D square and
                the letter <strong className="text-[var(--color-text)]">F</strong> just flattened into a zero-width 1D
                line! Infinitely many points got smashed on top of each other, so{' '}
                <strong className="text-[var(--color-text)]">no undo matrix can ever un-crush them</strong>.
              </>
            )
          ) : det < 0 ? (
            <>
              <strong className="text-[var(--color-domain-5)]">Mirror Flipped (det = {det.toFixed(2)})!</strong> Look
              at the letter <strong className="text-[var(--color-text)]">F</strong> inside the shaded shape: it flipped
              over like a mirror reflection! The area scaled by{' '}
              <strong className="text-[var(--color-text)]">{area.toFixed(2)}×</strong>, and the minus sign warns you
              that space turned inside-out. Try dragging <strong className="text-[var(--color-text)]">shear (b)</strong>
              : the shape tilts, yet area stays locked at {area.toFixed(2)}.
            </>
          ) : bothNegative ? (
            <>
              <strong className="text-[var(--color-domain-4)]">Double Flip = 180° Spin (det = +{det.toFixed(2)})!</strong>{' '}
              Flipping BOTH width and height negative cancels the mirror effect: spinning the page upside-down recovers
              a normal forward <strong className="text-[var(--color-text)]">F</strong>! Area scaled by{' '}
              <strong className="text-[var(--color-text)]">{area.toFixed(2)}×</strong>.
            </>
          ) : (
            <>
              <strong className="text-[var(--color-domain-4)]">Normal Orientation (det = +{det.toFixed(2)}):</strong>{' '}
              The letter <strong className="text-[var(--color-text)]">F</strong> still faces forward, and every 2D
              region scales by <strong className="text-[var(--color-text)]">{area.toFixed(2)}×</strong>. Try dragging{' '}
              <strong className="text-[var(--color-text)]">shear (b)</strong> back and forth: the square leans
              dramatically, yet <strong className="text-[var(--color-text)]">det(A) stays glued at {det.toFixed(2)}</strong>!
              Then try flipping width negative to mirror the F, or setting height to 0 to squash it flat.
            </>
          )}
        </div>
      </div>
    </div>
  );
}
