import { useId, useState } from 'react';

const W = 680;
const H = 250;
const CX = 340;
const CY = 128;
const SCALE = 24;

interface TransformPreset {
  id: string;
  label: string;
  m: [[number, number], [number, number]];
  desc: string;
}

const PRESETS: TransformPreset[] = [
  {
    id: 'shear',
    label: 'Shear [[1, 1], [0, 1]]',
    m: [
      [1, 1],
      [0, 1],
    ],
    desc: 'î stays anchored at [1, 0], while ĵ leans diagonally to [1, 1]. Every horizontal row slides sideways cleanly.',
  },
  {
    id: 'rotate',
    label: 'Rotate 90° [[0, -1], [1, 0]]',
    m: [
      [0, -1],
      [1, 0],
    ],
    desc: 'î rotates up to [0, 1] and ĵ swings left to [-1, 0]. Every shape turns 90° counter-clockwise with zero distortion.',
  },
  {
    id: 'stretch',
    label: 'Stretch [[2, 0], [0, 0.5]]',
    m: [
      [2, 0],
      [0, 0.5],
    ],
    desc: 'Diagonal matrix! î doubles horizontally to [2, 0] while ĵ compresses vertically to [0, 0.5]. Area stays 2 × 0.5 = 1.',
  },
  {
    id: 'singular',
    label: 'Flatten [[1, 2], [0.5, 1]]',
    m: [
      [1, 2],
      [0.5, 1],
    ],
    desc: 'Singular collapse! Both columns point along the exact same slope (0.5), squashing the entire 2D plane flat onto a single 1D line!',
  },
  {
    id: 'identity',
    label: 'Identity [[1, 0], [0, 1]]',
    m: [
      [1, 0],
      [0, 1],
    ],
    desc: 'The "do nothing" matrix I: î stays at [1, 0] and ĵ stays at [0, 1]. Multiplying any vector x by I returns x unchanged.',
  },
];

const SAMPLE_X = { x: 2, y: 1 };

export function MatrixTransformGridLab() {
  const [presetId, setPresetId] = useState<string>('shear');
  const [morphPct, setMorphPct] = useState<number>(100);
  const morphId = useId();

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

  const gridLines = [-3, -2, -1, 0, 1, 2, 3];

  // Unit square transformed polygon
  const sq0 = tx(0, 0);
  const sq1 = tx(1, 0);
  const sq2 = tx(1, 1);
  const sq3 = tx(0, 1);
  const sqPoints = `${sx(sq0.x)},${sy(sq0.y)} ${sx(sq1.x)},${sy(sq1.y)} ${sx(sq2.x)},${sy(sq2.y)} ${sx(sq3.x)},${sy(sq3.y)}`;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: A Matrix Is a Space Warper (Move î &amp; ĵ, Warp the Grid)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          A·[2, 1] = <strong className="text-[var(--color-accent-text)]">[{outX.x.toFixed(1)}, {outX.y.toFixed(1)}]</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-2.5 flex flex-wrap gap-1.5">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => {
                setPresetId(p.id);
                setMorphPct(100);
              }}
              className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-medium transition-colors ${
                p.id === preset.id
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label={`2D grid warped by matrix ${preset.label} at ${morphPct}% progress`}
        >
          {/* Faint original static coordinate axes */}
          <line x1={32} x2={W - 32} y1={CY} y2={CY} stroke="var(--color-border-subtle)" strokeWidth="1" />
          <line x1={CX} x2={CX} y1={14} y2={H - 14} stroke="var(--color-border-subtle)" strokeWidth="1" />

          {/* Warped grid lines (stay straight and parallel!) */}
          {gridLines.map((k) => {
            const h1 = tx(-4, k);
            const h2 = tx(4, k);
            const v1 = tx(k, -3);
            const v2 = tx(k, 3);
            return (
              <g key={`gl-${k}`}>
                <line
                  x1={sx(h1.x)}
                  y1={sy(h1.y)}
                  x2={sx(h2.x)}
                  y2={sy(h2.y)}
                  stroke="#4aadbd"
                  strokeOpacity={k === 0 ? 0.5 : 0.18}
                  strokeWidth={k === 0 ? 1.5 : 1}
                />
                <line
                  x1={sx(v1.x)}
                  y1={sy(v1.y)}
                  x2={sx(v2.x)}
                  y2={sy(v2.y)}
                  stroke="#4aaa80"
                  strokeOpacity={k === 0 ? 0.5 : 0.18}
                  strokeWidth={k === 0 ? 1.5 : 1}
                />
              </g>
            );
          })}

          {/* Warped unit square */}
          <polygon
            points={sqPoints}
            fill="var(--color-accent)"
            fillOpacity={0.14}
            stroke="var(--color-accent)"
            strokeOpacity={0.55}
            strokeWidth="1.5"
          />

          {/* Ghost original arrow x = [2, 1] */}
          <line
            x1={CX}
            y1={CY}
            x2={sx(SAMPLE_X.x)}
            y2={sy(SAMPLE_X.y)}
            stroke="var(--color-text-muted)"
            strokeWidth="1.5"
            strokeDasharray="4 3"
            strokeOpacity={0.55}
          />

          {/* Landing basis arrows i-hat (Col 1) and j-hat (Col 2) */}
          <line x1={CX} y1={CY} x2={sx(iLand.x)} y2={sy(iLand.y)} stroke="#4aadbd" strokeWidth="3.2" strokeLinecap="round" />
          <line x1={CX} y1={CY} x2={sx(jLand.x)} y2={sy(jLand.y)} stroke="#4aaa80" strokeWidth="3.2" strokeLinecap="round" />

          {/* Transformed arrow A * x */}
          <line x1={CX} y1={CY} x2={sx(outX.x)} y2={sy(outX.y)} stroke="var(--color-accent)" strokeWidth="3.2" strokeLinecap="round" />
          <circle cx={sx(outX.x)} cy={sy(outX.y)} r={6} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="2" />
          <circle cx={CX} cy={CY} r={3.5} fill="var(--color-text)" />

          {/* Legend */}
          <text x={22} y={26} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aadbd">
            Col 1 (where î lands): [{iLand.x.toFixed(1)}, {iLand.y.toFixed(1)}]
          </text>
          <text x={22} y={42} fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="#4aaa80">
            Col 2 (where ĵ lands): [{jLand.x.toFixed(1)}, {jLand.y.toFixed(1)}]
          </text>
          <text x={22} y={58} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            Dashed [2, 1] → Solid [{outX.x.toFixed(1)}, {outX.y.toFixed(1)}]
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="text-xs">
          <div className="mb-1 flex justify-between">
            <label htmlFor={morphId} className="font-medium text-[var(--color-text)]">
              Scrub Transformation Animation (0% Original → 100% Warped)
            </label>
            <span className="font-mono text-[var(--color-accent-text)]">{morphPct}%</span>
          </div>
          <input
            id={morphId}
            type="range"
            min={0}
            max={100}
            step={5}
            value={morphPct}
            onChange={(e) => setMorphPct(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong>Key secret:</strong> A matrix&apos;s columns literally tell you where the two unit rulers <strong>î</strong> and <strong>ĵ</strong> land! {preset.desc}
        </p>
      </div>
    </div>
  );
}
