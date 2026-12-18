import { useMemo, useState } from 'react';
import { Plot3D } from '../shared/Plot3D';
import { drawXor } from './xorScene';
import { initialSettings, THRESHOLD, xorSurface, type Surface } from './xorSurface';

const number = (n: number) => (n / 10).toFixed(1);
const light = (on: boolean) => (on ? 'ON' : 'OFF');
const fill = (on: boolean) => (on ? 'var(--color-domain-4)' : 'var(--color-domain-6)');
const controls = [
  { key: 'xWeight', label: 'X weight', max: 1.5 },
  { key: 'yWeight', label: 'Y weight', max: 1.5 },
  { key: 'bias', label: 'Bias', max: 1 },
] as const;

type ChartProps = { surface: Surface; selected: number };
type Point = Parameters<Surface['world']>[0];

function ScoreProjection({ surface, selected }: ChartProps) {
  const { corners, faces, grid, contours, world } = surface;
  function project(p: Point, score?: number) {
    const [x, y, z] = world(p, score);
    return [165 + 54 * (0.88 * x - 0.47 * z), 144 + 54 * (0.24 * x + 0.44 * z - 0.86 * y)];
  }
  const xy = (p: Point) => project(p).join(',');
  return (
    <svg
      role="img"
      aria-label="Side view of the XOR score surface with the decision plane at 0.5"
      viewBox="0 0 330 288"
      className="h-full w-full"
    >
      <polygon
        points={corners.map((p) => project(p, THRESHOLD).join(',')).join(' ')}
        fill="var(--ink-accent)"
        fillOpacity=".12"
        stroke="var(--ink-accent)"
      />
      {corners.map((p, i) => (
        <polyline
          key={i}
          points={xy(p) + ' ' + project(p, THRESHOLD).join(',')}
          stroke="var(--ink-accent)"
        />
      ))}
      {faces.map(({ points, on }, i) => (
        <polygon key={i} points={points.map(xy).join(' ')} fill={fill(on)} fillOpacity=".66" />
      ))}
      {grid.map((line, i) => (
        <polyline
          key={i}
          points={line.map(xy).join(' ')}
          stroke="var(--color-text)"
          strokeOpacity=".28"
        />
      ))}
      {contours.map((line, i) => (
        <polyline
          key={i}
          points={line.map(xy).join(' ')}
          stroke="var(--ink-accent)"
          strokeWidth="3"
        />
      ))}
      {corners.map((p, i) => {
        const [x, y] = project(p);
        return (
          <g
            key={i}
            fill={i === selected ? 'var(--plot-mark)' : 'var(--color-text)'}
            stroke="var(--color-bg)"
            strokeWidth="3"
          >
            <circle cx={x} cy={y} r={i === selected ? 8 : 6} />
            <text
              x={x}
              y={y + (y < 30 || (!p.on && y < 260) ? 24 : -13)}
              textAnchor="middle"
              paintOrder="stroke"
              fontSize={14}
              fontWeight={600}
            >
              {number(p.score)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function CornerMap({
  surface,
  selected,
  select,
}: ChartProps & { select: (index: number) => void }) {
  const xy = (p: Point) => [100 * p.x, 100 * (1 - p.y)].join(',');
  return (
    <div
      role="group"
      aria-label="Choose a switch setting"
      className="relative mx-auto h-full max-w-[calc(clamp(264px,82vw,304px)-2rem)]"
    >
      <div className="absolute inset-x-12 inset-y-16">
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="h-full w-full"
          aria-hidden="true"
        >
          {surface.faces.map(({ points, on }, i) => (
            <polygon key={i} points={points.map(xy).join(' ')} fill={fill(on)} fillOpacity=".25" />
          ))}
          {[25, 50, 75].map((n) => (
            <path
              key={n}
              d={`M${n} 0v100M0 ${n}h100`}
              stroke="var(--reading-line)"
              strokeWidth=".5"
            />
          ))}
          <rect width="100" height="100" fill="none" stroke="var(--color-text-muted)" />
          {surface.contours.map((line, i) => (
            <polyline
              key={i}
              points={line.map(xy).join(' ')}
              stroke="var(--ink-accent)"
              strokeWidth="1.5"
            />
          ))}
        </svg>
      </div>
      <span className="absolute inset-x-0 bottom-6 text-center font-mono text-[var(--color-text-muted)]">
        X →
      </span>
      <span className="absolute top-1/2 left-3 -translate-y-1/2 -rotate-90 font-mono text-[var(--color-text-muted)]">
        Y →
      </span>
      {surface.corners.map((p, i) => (
        <button
          type="button"
          key={i}
          aria-pressed={i === selected}
          onClick={() => select(i)}
          className={`absolute flex h-[68px] w-20 cursor-pointer items-center justify-between rounded-md text-xs hover:bg-[var(--color-bg-elevated)]/70 ${p.x ? 'right-2' : 'left-2'} ${p.y ? 'top-2 flex-col' : 'bottom-2 flex-col-reverse'}`}
        >
          <span className="flex h-11 flex-col justify-center gap-0.5">
            <span className="font-mono font-semibold">
              ({p.x}, {p.y})
            </span>
            <span className="font-medium" style={{ color: fill(p.on) }}>
              {number(p.score)} {light(p.on)}
              {!p.correct && (
                <b aria-hidden="true" className="text-[var(--color-text)]">
                  {' '}
                  ×
                </b>
              )}
            </span>
          </span>
          <span className="sr-only">Expected {light(p.expected)}.</span>
          <span
            className={`grid size-6 place-items-center rounded-full border-2 ${i === selected ? 'border-[var(--plot-mark)]' : 'border-transparent'}`}
          >
            <span
              className="size-4 rounded-full border-2 border-[var(--color-bg)]"
              style={{ backgroundColor: i === selected ? 'var(--plot-mark)' : 'var(--color-text)' }}
            />
          </span>
        </button>
      ))}
    </div>
  );
}

export function XorHiddenLayerLab() {
  const [hidden, setHidden] = useState(false);
  const [selected, setSelected] = useState(2);
  const [settings, setSettings] = useState(initialSettings);
  const surface = useMemo(() => xorSurface(settings, hidden), [settings, hidden]);
  const draw = useMemo(() => drawXor(surface, selected), [surface, selected]);
  const p = surface.corners[selected];
  const correct = surface.corners.filter((c) => c.correct).length;
  const { xWeight, yWeight, bias } = settings;

  return (
    <div
      role="region"
      aria-label="XOR with one neuron or a hidden layer"
      className="my-8 overflow-hidden rounded-xl border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-sm text-[var(--color-text)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 px-4 py-3 text-xs font-semibold">
        <span className="uppercase tracking-wider">
          Lab 2 · XOR<span className="hidden sm:inline"> staircase switches</span>
        </span>
        <span className="font-mono text-[var(--ink-accent)]" aria-live="polite">
          {correct}/4 correct
        </span>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 border-y border-[var(--reading-line)] bg-[var(--color-bg)] px-3 py-2 text-xs">
        <div
          role="group"
          aria-label="Choose network architecture"
          className="flex gap-1 rounded-lg bg-[var(--color-bg-elevated)] p-1"
        >
          {['1 straight line', '2 hidden neurons'].map((name, i) => (
            <button
              key={name}
              type="button"
              aria-pressed={hidden === Boolean(i)}
              onClick={() => setHidden(Boolean(i))}
              className="min-h-9 cursor-pointer rounded-md px-2 font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)] aria-pressed:bg-[var(--color-accent)] aria-pressed:text-[var(--color-bg)]"
            >
              {name}
            </button>
          ))}
        </div>
        <span className="font-medium text-[var(--ink-accent)]">Score ≥ 0.5 predicts ON</span>
      </div>
      <div className="grid min-w-0 bg-[var(--color-bg)] md:grid-cols-[1.3fr_1fr]">
        <div className="min-w-0">
          <div className="px-4 pt-3 font-medium">Score surface</div>
          <div className="h-[clamp(280px,82vw,304px)]">
            <Plot3D
              label="XOR score surface. The violet plane marks 0.5."
              camera={[3.5, 4.5, 6.7]}
              target={[0, 0, 0]}
              draw={draw}
              fallback={<ScoreProjection surface={surface} selected={selected} />}
            />
          </div>
        </div>
        <div className="grid gap-x-5 border-y border-[var(--reading-line)] bg-[var(--color-bg-subtle)] px-4 py-2 sm:grid-cols-3 md:order-last md:col-span-2">
          {controls.map(({ key, label, max }) => (
            <label
              key={key}
              className="flex min-w-0 items-center gap-x-2 text-xs font-medium sm:block"
            >
              <span className="flex w-28 shrink-0 justify-between sm:w-full">
                <span>{label}</span>
                <span className="font-mono text-[var(--ink-accent)]">{number(settings[key])}</span>
              </span>
              <input
                type="range"
                aria-label={label}
                value={settings[key] / 10}
                min={-1}
                max={max}
                step={0.1}
                onChange={(e) =>
                  setSettings({
                    ...settings,
                    [key]: Math.round(e.currentTarget.valueAsNumber * 10),
                  })
                }
                className="block h-9 w-full min-w-0 cursor-pointer accent-[var(--color-accent)]"
              />
            </label>
          ))}
        </div>
        <div className="min-w-0 md:border-l md:border-[var(--reading-line)]">
          <div className="px-4 pt-3 font-medium">Choose a corner</div>
          <div className="h-[clamp(264px,82vw,304px)]">
            <CornerMap surface={surface} selected={selected} select={setSelected} />
          </div>
        </div>
        <div className="flex flex-wrap justify-center gap-x-2 gap-y-1 px-1 py-2 text-xs sm:gap-x-4 text-[var(--color-text-muted)] md:col-span-2">
          <span style={{ color: fill(true) }}>■ ON</span>
          <span style={{ color: fill(false) }}>■ OFF</span>
          <span className="text-[var(--ink-accent)]">━ 0.5</span>
          <span className="text-[var(--plot-mark)]">● Picked</span>
          <span>× Wrong</span>
        </div>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs leading-relaxed">
        <div role="status" className="space-y-1">
          <div className="font-mono text-[var(--color-text-muted)]">
            s = {number(xWeight)}×{p.x} {yWeight < 0 ? '−' : '+'} {number(Math.abs(yWeight))}×{p.y}{' '}
            {bias < 0 ? '−' : '+'} {number(Math.abs(bias))} = {number(p.s)}
          </div>
          <div className="font-mono text-[var(--color-text-muted)]">
            {hidden
              ? `ReLU(s)=${number(p.first)} · ReLU(s−1)=${number(p.second)}`
              : 'No hidden layer'}
          </div>
          <div className="font-mono">
            {hidden
              ? `Score = ${number(p.first)} − 2×${number(p.second)} = ${number(p.score)}`
              : `Score = s = ${number(p.score)}`}
          </div>
          <div>
            <strong className="text-[var(--plot-mark)]">
              ({p.x}, {p.y})
            </strong>{' '}
            predicts <strong>{light(p.on)}</strong> · XOR expects{' '}
            <strong>{light(p.expected)}</strong>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setSettings(initialSettings)}
          className="min-h-9 cursor-pointer rounded-md border border-[var(--color-border)] px-3 font-medium hover:bg-[var(--color-bg-elevated)]"
        >
          Reset weights &amp; bias
        </button>
      </div>
    </div>
  );
}
