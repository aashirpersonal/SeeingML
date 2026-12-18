import { useMemo, useState } from 'react';
import { Plot3D } from '../shared/Plot3D';
import { axes, camera, cloudScene, grid, labels } from './cloudScene';
import { plane, project, scale, space, type Point, type Projection } from './projection';

const ticks = [-2, -1, 0, 1, 2];

// The fallback projects all three coordinates onto an oblique view. It uses
// the same 3D shadows as the interactive scene even when WebGL is unavailable.
function CloudSVG({
  result,
  spatial,
  showMisses,
}: {
  result: Projection;
  spatial: boolean;
  showMisses: boolean;
}) {
  const { axis, rows } = result;
  function screen([x, y, z]: Point) {
    if (!spatial) return { cx: 51 * x, cy: -51 * y };
    // Orthographic view from the same direction as the initial camera.
    return { cx: 39 * (0.8 * x + 0.6 * y), cy: 39 * (0.36 * x - 0.48 * y - 0.8 * z) };
  }
  const segment = (from: Point, to: Point) => ({
    x1: screen(from).cx,
    y1: screen(from).cy,
    x2: screen(to).cx,
    y2: screen(to).cy,
  });
  const halfLength = spatial ? 3.4 : Math.min(2.85, 2.26 / Math.abs(axis[1]));
  const tip = screen(scale(axis, halfLength));
  const rotation = (Math.atan2(tip.cy, tip.cx) * 180) / Math.PI;

  return (
    <svg
      className="h-full w-full select-none"
      viewBox={spatial ? '-172 -142 344 284' : '-184 -128 344 284'}
      role="img"
      aria-label={
        spatial
          ? 'Oblique view of 18 flats with centred area, price and upkeep, projected onto one line.'
          : 'Floor area versus price for 18 flats. Each green shadow is the closest point on the line.'
      }
    >
      {spatial ? (
        <>
          {grid.map(([a, b], i) => (
            <line key={i} {...segment(a, b)} stroke="var(--color-border)" />
          ))}
          {axes.map(([a, b], i) => (
            <line key={i} {...segment(a, b)} stroke="var(--color-text-muted)" opacity=".6" />
          ))}
          {labels.map(([text, p]) => (
            <text
              key={text}
              x={screen(p).cx}
              y={screen(p).cy}
              fontSize="15"
              textAnchor="middle"
              fill="var(--color-text)"
            >
              {text}
            </text>
          ))}
        </>
      ) : (
        <g fontSize="13" fill="var(--color-text-subtle)" textAnchor="middle">
          {ticks.map((tick) => (
            <g key={tick} stroke={tick === 0 ? 'var(--color-text-subtle)' : 'var(--color-border)'}>
              <line x1={tick * 51} x2={tick * 51} y1="-116" y2="116" />
              <line y1={-tick * 51} y2={-tick * 51} x1="-144" x2="144" />
              <text stroke="none" x={tick * 51} y="130">
                {tick}
              </text>
              <text stroke="none" x="-154" y={4 - tick * 51}>
                {tick}
              </text>
            </g>
          ))}
          <g fill="var(--color-text)" fontSize="14" fontWeight="500">
            <text y="150">Floor area (centred)</text>
            <text transform="rotate(-90)" y="-170">
              Flat price (centred)
            </text>
          </g>
        </g>
      )}
      <g stroke="var(--color-accent)" strokeWidth="2.5" strokeLinecap="round">
        <line {...segment(scale(axis, -halfLength), scale(axis, halfLength))} />
        <path
          d="M-8 -4 L0 0 L-8 4"
          fill="none"
          transform={`translate(${tip.cx} ${tip.cy}) rotate(${rotation})`}
        />
      </g>
      {showMisses &&
        rows.map(({ point, shadow }, i) => (
          <line
            key={i}
            {...segment(point, shadow)}
            stroke="var(--color-domain-5)"
            strokeWidth="1.5"
            strokeDasharray="3 3"
          />
        ))}
      {rows.map(({ shadow }, i) => (
        <circle key={i} {...screen(shadow)} r="3.9" fill="var(--color-domain-4)" />
      ))}
      {rows.map(({ point }, i) => (
        <circle
          key={i}
          {...screen(point)}
          r="4.8"
          fill="var(--color-accent)"
          stroke="var(--color-bg)"
          strokeWidth="1.3"
        />
      ))}
    </svg>
  );
}

function ScoreStrip({ rows }: Pick<Projection, 'rows'>) {
  const position = (score: number) => `${50 + (score / 3.3) * 50}%`;
  const scores = rows.map(({ score }) => score);
  const min = Math.min(...scores).toFixed(2);
  const max = Math.max(...scores).toFixed(2);
  return (
    <div className="mx-4 border-t border-[var(--color-border-subtle)] py-3 text-xs text-[var(--color-text-muted)]">
      <div className="flex flex-wrap items-center justify-between gap-x-2">
        One score per flat
        <span className="font-mono text-[var(--color-domain-4)]">
          {min} to {max}
        </span>
      </div>
      <div className="relative mt-1 h-9" aria-hidden="true">
        <div className="absolute inset-x-0 top-2 border-t border-[var(--color-text-subtle)]" />
        {[-3, 0, 3].map((tick) => (
          <span
            key={tick}
            className="absolute bottom-0 -translate-x-1/2 font-mono"
            style={{ left: position(tick) }}
          >
            {tick > 0 ? '+' : ''}
            {tick}
          </span>
        ))}
        {rows.map(({ score }, i) => (
          <span
            key={i}
            className="absolute top-0 h-4 w-[3px] -translate-x-1/2 rounded-full bg-[var(--color-domain-4)]"
            style={{ left: position(score) }}
          />
        ))}
      </div>
    </div>
  );
}

const button =
  'min-h-10 cursor-pointer rounded-md border border-[var(--color-border)] px-2 text-xs font-semibold hover:border-[var(--color-accent)] @md:px-3';
const toggle = `${button} aria-pressed:bg-[var(--color-accent-subtle)] aria-pressed:border-[var(--color-accent)] aria-pressed:text-[var(--color-accent-text)]`;

export function FindPC1DirectionLab() {
  const [spatial, setSpatial] = useState(false);
  const [turn, setTurn] = useState(0);
  const [tilt, setTilt] = useState(0);
  const [showMisses, setShowMisses] = useState(true);
  const data = spatial ? space : plane;
  const result = useMemo(
    () => project(data, turn, spatial ? tilt : 0),
    [data, turn, spatial, tilt],
  );
  const draw = useMemo(() => cloudScene(result, showMisses), [result, showMisses]);
  const svg = <CloudSVG result={result} spatial={spatial} showMisses={showMisses} />;
  const found = turn === data.turn && (!spatial || tilt === data.tilt);
  const goal = spatial ? 90 : 95;
  function feedback() {
    if (found)
      return 'You found PC1 to the nearest degree. No other slider setting keeps more variance.';
    if (spatial && Math.abs(tilt) === 90)
      return 'The axis points along upkeep. Turning it in the area–price plane has no effect at this tilt.';
    if (!spatial && turn === 180)
      return 'The scores have opposite signs compared with 0°. Their spread stays the same.';
    if (result.pct >= goal)
      return `You reached the ${goal}% goal. Snap to PC1 to see how close your line is.`;
    return spatial
      ? 'Orbiting changes only the view. Can you use the sliders to keep 90% of the variance?'
      : 'Can you keep 95% of the variance? Turn the line and watch the green marks spread out.';
  }

  return (
    <div className="@container my-8 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text)]">
      <div className="flex items-center gap-2.5 rounded-t-[var(--radius-xl)] border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3">
        <span
          className="h-2 w-2 shrink-0 rounded-full bg-[var(--color-accent)]"
          aria-hidden="true"
        />
        <span className="text-xs font-semibold uppercase tracking-wider">
          Interactive Lab 1: Rotate the Line to Discover Principal Component 1 (PC1)
        </span>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-3 py-2.5 @xl:px-4">
        <div role="group" aria-label="Features to include" className="flex gap-2">
          <button
            type="button"
            className={toggle}
            aria-pressed={!spatial}
            onClick={() => setSpatial(false)}
          >
            2D · Area + price
          </button>
          <button
            type="button"
            className={toggle}
            aria-pressed={spatial}
            onClick={() => setSpatial(true)}
          >
            3D · Add upkeep
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 text-xs text-[var(--color-text-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-full bg-[var(--color-accent)]" />
            Flats
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-full bg-[var(--color-domain-4)]" />
            Shadows
          </span>
          <label className="inline-flex min-h-9 cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={showMisses}
              className="size-4 accent-[var(--color-accent)]"
              onChange={(e) => setShowMisses(e.target.checked)}
            />
            <span className="w-4 border-t-2 border-dashed border-[var(--color-domain-5)]" />
            Misses
          </label>
        </div>
      </div>

      <div className="grid grid-cols-1 border-t border-[var(--color-border)] @2xl:grid-cols-[minmax(0,1fr)_17rem]">
        <div className="min-w-0 bg-[var(--color-bg)] @2xl:rounded-bl-[var(--radius-xl)]">
          <div className="h-[clamp(16rem,82cqw,23rem)]">
            {spatial ? (
              <Plot3D
                label="Floor area, price and upkeep for 18 flats projected onto the chosen line"
                camera={camera}
                target={[0, 0, 0]}
                draw={draw}
                fallback={svg}
              />
            ) : (
              svg
            )}
          </div>
          <ScoreStrip rows={result.rows} />
        </div>
        <div className="flex flex-col justify-center gap-3 border-t border-[var(--color-border)] p-4 text-xs @2xl:border-t-0 @2xl:border-l">
          <div>
            <div className="flex items-center justify-between font-semibold">
              <span>Variance kept</span>
              <span className="font-mono text-2xl text-[var(--color-domain-4)]">{result.pct}%</span>
            </div>
            <div
              className="my-2 h-2 overflow-hidden rounded-full bg-[var(--color-border)]"
              aria-hidden="true"
            >
              <div
                className="h-full rounded-full bg-[var(--color-domain-4)]"
                style={{ width: `${result.pct}%` }}
              />
            </div>
            <div className="flex items-center justify-between text-[var(--color-text-muted)]">
              Score variance{' '}
              <span className="font-mono">
                {result.variance.toFixed(2)} of {result.totalVariance.toFixed(2)}
              </span>
            </div>
            <div className="mt-2 flex items-center justify-between">
              Sum of squared misses{' '}
              <span className="font-mono font-bold text-[var(--color-domain-5)]">
                {result.misses.toFixed(1)}
              </span>
            </div>
          </div>
          <div className="border-t border-[var(--color-border)] pt-3">
            <label className="block font-medium">
              <span className="flex justify-between">
                Turn from area toward price
                <span className="font-mono text-[var(--color-accent-text)]">{turn}°</span>
              </span>
              <input
                type="range"
                aria-label="Turn from area toward price"
                aria-valuetext={`${turn} degrees`}
                min={0}
                max={180}
                step={1}
                value={turn}
                onChange={(e) => setTurn(Number(e.target.value))}
                className="h-9 w-full cursor-pointer accent-[var(--color-accent)]"
              />
            </label>
            <label className="block font-medium">
              <span className="flex justify-between">
                Tilt toward upkeep
                <span className="font-mono text-[var(--color-accent-text)]">
                  {spatial ? `${tilt}°` : '3D only'}
                </span>
              </span>
              <input
                type="range"
                aria-label="Tilt toward upkeep"
                aria-valuetext={`${spatial ? tilt : 0} degrees`}
                disabled={!spatial}
                min={-90}
                max={90}
                step={1}
                value={spatial ? tilt : 0}
                onChange={(e) => setTilt(Number(e.target.value))}
                className="h-9 w-full cursor-pointer accent-[var(--color-accent)] disabled:cursor-default"
              />
            </label>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              className={`${button} flex-1 bg-[var(--color-accent)] text-white hover:bg-[var(--color-accent-hover)]`}
              onClick={() => {
                setTurn(data.turn);
                setTilt(data.tilt);
              }}
            >
              Snap to PC1
            </button>
            <button
              type="button"
              className={button}
              onClick={() => {
                setTurn(0);
                setTilt(0);
              }}
            >
              Reset axis
            </button>
          </div>
          <div
            aria-live="polite"
            aria-atomic="true"
            className="min-h-[4.875em] leading-relaxed text-[var(--color-text-muted)]"
          >
            <span className="sr-only">
              {result.pct}% variance kept. Squared misses total {result.misses.toFixed(1)}.
            </span>
            {feedback()}
          </div>
        </div>
      </div>
    </div>
  );
}
