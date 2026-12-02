import { useId, useState } from 'react';

const W = 680;
const H = 276;
const CX = 340;
const CY = 148;
const SCALE = 28;

interface TransformPreset {
  id: string;
  label: string;
  shortAction: string;
  m: [[number, number], [number, number]];
  desc: string;
}

const PRESETS: TransformPreset[] = [
  {
    id: 'shear',
    label: 'Slide Right (Shear)',
    shortAction: 'slides higher rows sideways like a deck of cards',
    m: [
      [1, 1],
      [0, 1],
    ],
    desc: 'The East arrow (î) stays bolted at [1, 0], while the North arrow (ĵ) leans sideways to [1, 1]. Higher rows slide farther right, just like nudging a neat stack of playing cards.',
  },
  {
    id: 'rotate',
    label: 'Rotate 90°',
    shortAction: 'turns the entire grid a quarter-turn counter-clockwise',
    m: [
      [0, -1],
      [1, 0],
    ],
    desc: 'The East arrow (î) swings up to [0, 1] and the North arrow (ĵ) swings left to [-1, 0]. Every shape turns 90° counter-clockwise without stretching or squishing.',
  },
  {
    id: 'stretch',
    label: 'Stretch 2×',
    shortAction: 'doubles every arrow in both width and height',
    m: [
      [2, 0],
      [0, 2],
    ],
    desc: 'Both columns double their reference arrows: East (î) reaches [2, 0] and North (ĵ) reaches [0, 2]. Notice how the shaded 1×1 square grows to 4× its original area!',
  },
  {
    id: 'flatten',
    label: 'Flatten to a Line',
    shortAction: 'squashes the entire 2D grid flat onto one slanted line',
    m: [
      [1, 2],
      [0.5, 1],
    ],
    desc: 'Both columns point along the exact same diagonal slope! The shaded unit square collapses to zero width, crushing the entire 2D sheet onto a single 1D line.',
  },
  {
    id: 'identity',
    label: 'Do Nothing (Identity)',
    shortAction: 'leaves every arrow exactly where it started',
    m: [
      [1, 0],
      [0, 1],
    ],
    desc: 'This is the Identity matrix (I): East (î) stays at [1, 0] and North (ĵ) stays at [0, 1]. Multiplying any arrow by I returns the exact same arrow unchanged.',
  },
];

const SAMPLE_X = { x: 2, y: 1 };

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

function fmtNum(n: number) {
  const clean = Math.abs(n) < 0.005 ? 0 : n;
  return Number.isInteger(clean) ? `${clean.toFixed(0)}` : clean.toFixed(1);
}

export function MatrixTransformGridLab() {
  const [presetId, setPresetId] = useState<string>('shear');
  const [morphPct, setMorphPct] = useState<number>(100);
  const morphId = useId();
  const uid = useId().replace(/:/g, '');

  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0];
  const t = morphPct / 100;

  // Interpolated matrix M(t) = (1 - t)*I + t*M
  const a = 1 + t * (preset.m[0][0] - 1);
  const b = t * preset.m[0][1];
  const c = t * preset.m[1][0];
  const d = 1 + t * (preset.m[1][1] - 1);

  const sx = (x: number) => Number((CX + x * SCALE).toFixed(1));
  const sy = (y: number) => Number((CY - y * SCALE).toFixed(1));

  const tx = (x: number, y: number) => ({ x: a * x + b * y, y: c * x + d * y });

  const outX = tx(SAMPLE_X.x, SAMPLE_X.y);
  const iLand = { x: a, y: c };
  const jLand = { x: b, y: d };

  const gridLines = [-4, -3, -2, -1, 0, 1, 2, 3, 4];

  // Unit square transformed polygon
  const sq0 = tx(0, 0);
  const sq1 = tx(1, 0);
  const sq2 = tx(1, 1);
  const sq3 = tx(0, 1);
  const sqPoints = `${sx(sq0.x)},${sy(sq0.y)} ${sx(sq1.x)},${sy(sq1.y)} ${sx(sq2.x)},${sy(sq2.y)} ${sx(sq3.x)},${sy(sq3.y)}`;

  // Trimmed arrowheads so shafts stop cleanly at triangle base
  const ghostEnd = trimSegment(CX, CY, sx(SAMPLE_X.x), sy(SAMPLE_X.y), 6);
  const iEnd = trimSegment(CX, CY, sx(iLand.x), sy(iLand.y), 7);
  const jEnd = trimSegment(CX, CY, sx(jLand.x), sy(jLand.y), 7);
  const outEnd = trimSegment(CX, CY, sx(outX.x), sy(outX.y), 7);

  // Smart non-overlapping label positions for every preset & morph step
  const iLabelX = sx(iLand.x) + (iLand.x >= 0 ? 10 : -10);
  const iLabelY = sy(iLand.y) + (iLand.y > 0.6 ? -10 : 18);
  const iAnchor: 'start' | 'end' = iLand.x >= 0 ? 'start' : 'end';

  const jLabelX = sx(jLand.x) + (jLand.x <= 0 ? -10 : -8);
  const jLabelY = sy(jLand.y) + (jLand.y >= 0.4 ? -12 : 18);
  const jAnchor: 'start' | 'end' = jLand.x <= 0.1 ? 'end' : 'end';

  const outLabelX = sx(outX.x) + (outX.x >= 0 ? 11 : -11);
  const outLabelY = sy(outX.y) - 8;
  const outAnchor: 'start' | 'end' = outX.x >= 0 ? 'start' : 'end';

  const ghostMoved = Math.hypot(outX.x - SAMPLE_X.x, outX.y - SAMPLE_X.y) > 0.25;

  const clipId = `grid-clip-${uid}`;
  const arrowTealId = `arr-teal-${uid}`;
  const arrowGreenId = `arr-green-${uid}`;
  const arrowAccentId = `arr-accent-${uid}`;
  const arrowMutedId = `arr-muted-${uid}`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: A Matrix Is a Space Warper
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Start [2, 1] → Lands at{' '}
          <strong className="text-[var(--color-accent-text)]">
            [{fmtNum(outX.x)}, {fmtNum(outX.y)}]
          </strong>
        </span>
      </div>

      <div className="px-4 pb-3 pt-3 sm:px-5">
        {/* Step 1: Plain-English transformation presets */}
        <div className="mb-1.5 text-[11px] font-medium text-[var(--color-text-subtle)]">
          Step 1: Choose a space warp, then watch its two matrix columns move the East and North arrows.
        </div>
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Space warp presets">
          {PRESETS.map((p) => {
            const active = p.id === preset.id;
            return (
              <button
                key={p.id}
                type="button"
                aria-pressed={active}
                onClick={() => {
                  setPresetId(p.id);
                  setMorphPct(100);
                }}
                className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                  active
                    ? 'border-[var(--color-accent)] bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
                    : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>

        {/* Stacked color-coded 2x2 Matrix Card + Live Arrow Recipe */}
        <div className="mb-3 grid grid-cols-1 gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-3 sm:grid-cols-[auto_1fr] sm:items-center">
          {/* Stacked 2x2 Matrix Visual */}
          <div className="flex items-center justify-center gap-2 sm:justify-start">
            <span className="font-mono text-xs font-bold text-[var(--color-text-muted)]">Matrix A =</span>
            <div className="inline-flex items-stretch gap-1.5" aria-label={`2 by 2 matrix with Column 1 [${fmtNum(a)}, ${fmtNum(c)}] and Column 2 [${fmtNum(b)}, ${fmtNum(d)}]`}>
              {/* Left matrix bracket */}
              <div
                aria-hidden="true"
                className="w-2 rounded-l-[3px] border-b-2 border-l-2 border-t-2 border-[var(--color-text-muted)]"
              />
              {/* Column 1 (East arrow î) */}
              <div
                className="flex min-w-[66px] flex-col items-center rounded-[var(--radius-sm)] px-2 py-1"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--color-domain-3) 14%, transparent)',
                  border: '1px solid color-mix(in srgb, var(--color-domain-3) 40%, transparent)',
                }}
              >
                <span className="text-[10px] font-semibold text-[var(--color-domain-3)]">Col 1 (î)</span>
                <span className="font-mono text-sm font-bold text-[var(--color-text)]">{fmtNum(a)}</span>
                <span className="font-mono text-sm font-bold text-[var(--color-text)]">{fmtNum(c)}</span>
              </div>
              {/* Column 2 (North arrow ĵ) */}
              <div
                className="flex min-w-[66px] flex-col items-center rounded-[var(--radius-sm)] px-2 py-1"
                style={{
                  backgroundColor: 'color-mix(in srgb, var(--color-domain-4) 14%, transparent)',
                  border: '1px solid color-mix(in srgb, var(--color-domain-4) 40%, transparent)',
                }}
              >
                <span className="text-[10px] font-semibold text-[var(--color-domain-4)]">Col 2 (ĵ)</span>
                <span className="font-mono text-sm font-bold text-[var(--color-text)]">{fmtNum(b)}</span>
                <span className="font-mono text-sm font-bold text-[var(--color-text)]">{fmtNum(d)}</span>
              </div>
              {/* Right matrix bracket */}
              <div
                aria-hidden="true"
                className="w-2 rounded-r-[3px] border-b-2 border-r-2 border-t-2 border-[var(--color-text-muted)]"
              />
            </div>
          </div>

          {/* Plain-English Column Legend & Live Output Recipe */}
          <div className="flex flex-col gap-1 text-xs text-[var(--color-text-muted)] sm:border-l sm:border-[var(--color-border-subtle)] sm:pl-3">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span>
                <strong className="text-[var(--color-domain-3)]">East arrow (î)</strong> lands at{' '}
                <span className="font-mono font-semibold text-[var(--color-text)]">
                  [{fmtNum(iLand.x)}, {fmtNum(iLand.y)}]
                </span>
              </span>
              <span>
                <strong className="text-[var(--color-domain-4)]">North arrow (ĵ)</strong> lands at{' '}
                <span className="font-mono font-semibold text-[var(--color-text)]">
                  [{fmtNum(jLand.x)}, {fmtNum(jLand.y)}]
                </span>
              </span>
            </div>
            <div className="text-[11px] leading-snug">
              <strong className="text-[var(--color-accent-text)]">Sample arrow [2, 1]:</strong>{' '}
              <span className="font-mono">
                2·<span className="text-[var(--color-domain-3)]">[{fmtNum(iLand.x)}, {fmtNum(iLand.y)}]</span> + 1·
                <span className="text-[var(--color-domain-4)]">[{fmtNum(jLand.x)}, {fmtNum(jLand.y)}]</span> ={' '}
                <strong className="text-[var(--color-accent-text)]">
                  [{fmtNum(outX.x)}, {fmtNum(outX.y)}]
                </strong>
              </span>
            </div>
          </div>
        </div>

        {/* 2D Grid Canvas */}
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`2D grid warped by ${preset.label} at ${morphPct}% progress. East arrow lands at [${fmtNum(iLand.x)}, ${fmtNum(iLand.y)}], North arrow lands at [${fmtNum(jLand.x)}, ${fmtNum(jLand.y)}].`}
        >
          <defs>
            <clipPath id={clipId}>
              <rect x={10} y={10} width={W - 20} height={H - 20} rx={6} />
            </clipPath>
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
            <marker
              id={arrowAccentId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="7.5"
              markerHeight="7.5"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--color-accent)" />
            </marker>
            <marker
              id={arrowMutedId}
              viewBox="0 0 10 10"
              refX="2"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              markerUnits="userSpaceOnUse"
              orient="auto"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="var(--color-text-subtle)" />
            </marker>
          </defs>

          <g clipPath={`url(#${clipId})`}>
            {/* Faint original static coordinate axes */}
            <line x1={18} x2={W - 18} y1={CY} y2={CY} stroke="var(--color-border)" strokeWidth="1" />
            <line x1={CX} x2={CX} y1={16} y2={H - 16} stroke="var(--color-border)" strokeWidth="1" />

            {/* Warped grid lines (stay straight and parallel!) */}
            {gridLines.map((k) => {
              const h1 = tx(-6, k);
              const h2 = tx(6, k);
              const v1 = tx(k, -5);
              const v2 = tx(k, 5);
              return (
                <g key={`gl-${k}`}>
                  <line
                    x1={sx(h1.x)}
                    y1={sy(h1.y)}
                    x2={sx(h2.x)}
                    y2={sy(h2.y)}
                    stroke="var(--color-domain-3)"
                    strokeOpacity={k === 0 ? 0.45 : 0.16}
                    strokeWidth={k === 0 ? 1.4 : 1}
                  />
                  <line
                    x1={sx(v1.x)}
                    y1={sy(v1.y)}
                    x2={sx(v2.x)}
                    y2={sy(v2.y)}
                    stroke="var(--color-domain-4)"
                    strokeOpacity={k === 0 ? 0.45 : 0.16}
                    strokeWidth={k === 0 ? 1.4 : 1}
                  />
                </g>
              );
            })}

            {/* Faint dashed original 1x1 unit square */}
            <rect
              x={sx(0)}
              y={sy(1)}
              width={SCALE}
              height={SCALE}
              fill="none"
              stroke="var(--color-text-subtle)"
              strokeWidth="1.2"
              strokeDasharray="3 3"
              strokeOpacity={0.5}
            />

            {/* Warped unit square */}
            <polygon
              points={sqPoints}
              fill="var(--color-accent)"
              fillOpacity={0.16}
              stroke="var(--color-accent)"
              strokeOpacity={0.65}
              strokeWidth="1.6"
            />

            {/* Ghost original arrow x = [2, 1] when warped */}
            {ghostMoved && (
              <g>
                <line
                  x1={CX}
                  y1={CY}
                  x2={ghostEnd.x2}
                  y2={ghostEnd.y2}
                  stroke="var(--color-text-subtle)"
                  strokeWidth="1.7"
                  strokeDasharray="4 3"
                  strokeOpacity={0.75}
                  markerEnd={ghostEnd.showMarker ? `url(#${arrowMutedId})` : undefined}
                />
                <text
                  x={sx(SAMPLE_X.x) + 8}
                  y={sy(SAMPLE_X.y) + 15}
                  fontSize="10"
                  fontWeight="600"
                  fontFamily="var(--font-mono)"
                  fill="var(--color-text-subtle)"
                >
                  Start [2, 1]
                </text>
              </g>
            )}

            {/* Transformed arrow A * x */}
            <line
              x1={CX}
              y1={CY}
              x2={outEnd.x2}
              y2={outEnd.y2}
              stroke="var(--color-accent)"
              strokeWidth="3"
              strokeLinecap="round"
              markerEnd={outEnd.showMarker ? `url(#${arrowAccentId})` : undefined}
            />

            {/* Landing basis arrows: East (Col 1) and North (Col 2) */}
            <line
              x1={CX}
              y1={CY}
              x2={iEnd.x2}
              y2={iEnd.y2}
              stroke="var(--color-domain-3)"
              strokeWidth="3"
              strokeLinecap="round"
              markerEnd={iEnd.showMarker ? `url(#${arrowTealId})` : undefined}
            />
            <line
              x1={CX}
              y1={CY}
              x2={jEnd.x2}
              y2={jEnd.y2}
              stroke="var(--color-domain-4)"
              strokeWidth="3"
              strokeLinecap="round"
              markerEnd={jEnd.showMarker ? `url(#${arrowGreenId})` : undefined}
            />

            {/* Pinned origin [0, 0] */}
            <circle cx={CX} cy={CY} r={4} fill="var(--color-text)" stroke="var(--color-bg)" strokeWidth="1.5" />

            {/* Crisp vector labels */}
            <text
              x={iLabelX}
              y={iLabelY}
              textAnchor={iAnchor}
              fontSize="11"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-3)"
            >
              î [{fmtNum(iLand.x)}, {fmtNum(iLand.y)}]
            </text>
            <text
              x={jLabelX}
              y={jLabelY}
              textAnchor={jAnchor}
              fontSize="11"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-domain-4)"
            >
              ĵ [{fmtNum(jLand.x)}, {fmtNum(jLand.y)}]
            </text>
            <text
              x={outLabelX}
              y={outLabelY}
              textAnchor={outAnchor}
              fontSize="11"
              fontWeight="700"
              fontFamily="var(--font-mono)"
              fill="var(--color-accent-text)"
            >
              [{fmtNum(outX.x)}, {fmtNum(outX.y)}]
            </text>
          </g>

          {/* Subtle axis titles */}
          <text x={W - 18} y={CY - 7} textAnchor="end" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            East (+x)
          </text>
          <text x={CX + 8} y={24} textAnchor="start" fontSize="10" fontWeight="600" fill="var(--color-text-subtle)">
            North (+y)
          </text>
          <text x={CX - 8} y={CY + 14} textAnchor="end" fontSize="9.5" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">
            (0,0)
          </text>
        </svg>
      </div>

      {/* Step 2: Morph slider + reactive takeaway */}
      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-4 sm:px-5">
        <div className="text-xs">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
            <label htmlFor={morphId} className="font-medium text-[var(--color-text)]">
              Step 2: Scrub Warp Progress (0% Original Grid to 100% Warped)
            </label>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setMorphPct(morphPct === 0 ? 100 : 0)}
                className="min-h-[28px] cursor-pointer rounded-[var(--radius-sm)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] px-2 py-0.5 text-[11px] font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
              >
                {morphPct === 0 ? 'Jump to 100%' : 'Reset to 0%'}
              </button>
              <span className="min-w-[36px] text-right font-mono font-semibold text-[var(--color-accent-text)]">
                {morphPct}%
              </span>
            </div>
          </div>
          <input
            id={morphId}
            type="range"
            min={0}
            max={100}
            step={5}
            value={morphPct}
            onChange={(e) => setMorphPct(Number(e.target.value))}
            className="vdb-range w-full accent-[var(--color-accent)]"
          />
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {morphPct === 0 ? (
            <>
              <strong className="text-[var(--color-text)]">At 0% (Original Grid):</strong> East (î) sits at{' '}
              <span className="font-mono">[1, 0]</span> and North (ĵ) sits at{' '}
              <span className="font-mono">[0, 1]</span>. Drag the slider right to watch{' '}
              <strong className="text-[var(--color-text)]">{preset.label}</strong> ({preset.shortAction}).
            </>
          ) : morphPct < 100 ? (
            <>
              <strong className="text-[var(--color-text)]">Mid-warp ({morphPct}%):</strong> Watch how every grid line
              stays completely straight and parallel while the center <span className="font-mono">(0, 0)</span> stays
              pinned down! Keep sliding to 100% to finish{' '}
              <strong className="text-[var(--color-text)]">{preset.label}</strong>.
            </>
          ) : (
            <>
              <strong className="text-[var(--color-text)]">{preset.label}:</strong> {preset.desc}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
