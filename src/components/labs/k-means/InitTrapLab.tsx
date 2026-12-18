import { useId, useMemo, useState } from 'react';
import { CITY_PINS, runConvergedKMeans } from '@lib/utils/kmeans';

import { CROWDED, SPREAD, plusStart, trace, type Point } from './warehouse';
import { WarehousePlot, hubColor } from './WarehousePlot';

const BAD_INIT = [
  { x: 12, y: 88 },
  { x: 32, y: 70 },
  { x: 12, y: 14 },
  { x: 90, y: 50 },
] as const;

const PLUS_INIT = plusStart(CITY_PINS.map((p) => ({ ...p, z: 0 })));

const button =
  'min-h-10 cursor-pointer rounded-md border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 text-xs font-medium text-[var(--color-text)] hover:border-[var(--ink-accent)] aria-pressed:border-[var(--ink-accent)] aria-pressed:bg-[var(--ink-accent)] aria-pressed:text-[var(--action-ink)] disabled:cursor-default disabled:opacity-60';
const presets = { random: CROWDED, plusplus: SPREAD };
type Preset = keyof typeof presets;
const score = (v: number) => Number(v.toFixed(1)).toLocaleString('en-US');
const crowdedCost = trace(CROWDED).at(-1)!.cost;
const spreadCost = trace(SPREAD).at(-1)!.cost;

export function InitTrapLab() {
  const [city, setCity] = useState(false);
  const [mode, setMode] = useState<Preset>('random');
  const [start, setStart] = useState(CROWDED);
  const [selected, select] = useState(1);
  const [step, setStep] = useState(0);
  const frames = useMemo(() => trace(start), [start]);
  const frame = frames[step];
  const final = frames[frames.length - 1];
  const edited = start !== presets[mode];
  const counts = frame.hubs.map((_, i) => frame.assigned.filter((id) => id === i).length);

  function preset(which: Preset) {
    setMode(which);
    setStart(presets[which]);
    select(1);
    setStep(0);
  }

  function change(axis: keyof Point, value: number) {
    setStart(start.map((hub, id) => (id === selected ? { ...hub, [axis]: value } : hub)));
    setStep(0);
  }

  return (
    <div className="@container my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-sm text-[var(--color-text)]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] p-3 sm:px-5">
        <span className="font-semibold">Move the starting hubs</span>
        <div role="group" aria-label="Choose data" className="flex gap-1">
          <button
            type="button"
            className={button}
            aria-pressed={!city}
            onClick={() => setCity(false)}
          >
            3D warehouse
          </button>
          <button
            type="button"
            className={button}
            aria-pressed={city}
            onClick={() => setCity(true)}
          >
            2D city
          </button>
        </div>
      </div>
      <div
        role="group"
        aria-label="Choose starting hub placement strategy"
        className="grid grid-cols-2 gap-2 p-3 sm:flex sm:px-5"
      >
        <button
          type="button"
          className={button}
          aria-pressed={mode === 'random' && (city || !edited)}
          onClick={() => preset('random')}
        >
          Unlucky Random Start
        </button>
        <button
          type="button"
          className={button}
          aria-pressed={mode === 'plusplus' && (city || !edited)}
          onClick={() => preset('plusplus')}
        >
          K-Means++ (Smart Spread)
        </button>
      </div>

      {city ? (
        <CityMap mode={mode} />
      ) : (
        <>
          <div className="grid gap-3 px-3 sm:px-5 @min-[580px]:grid-cols-[1fr_226px]">
            <div className="relative h-[288px] min-w-0 overflow-hidden rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg)] sm:h-[352px]">
              <WarehousePlot frame={frame} selected={selected} />
              <span className="pointer-events-none absolute top-3 left-3 text-xs text-[var(--color-text-muted)]">
                32 bins · 4 hubs
              </span>
            </div>
            <div className="flex flex-col justify-center gap-2">
              <span className="text-sm font-medium">Edit a starting hub</span>
              <div
                role="group"
                aria-label="Select starting hub"
                className="grid grid-cols-4 gap-1.5"
              >
                {frame.hubs.map((_, i) => (
                  <button
                    type="button"
                    key={i}
                    className={button}
                    aria-label={'Hub ' + (i + 1)}
                    aria-pressed={selected === i}
                    onClick={() => select(i)}
                  >
                    <span
                      className="mr-1 inline-block size-2 rounded-full border border-[var(--color-bg)]"
                      style={{ background: hubColor(i) }}
                    />
                    {i + 1}
                  </button>
                ))}
              </div>
              {(['x', 'y', 'z'] as const).map((axis) => (
                <label
                  key={axis}
                  className="grid grid-cols-[1ch_1fr_4ch] items-center gap-2 font-mono text-xs"
                >
                  {axis}
                  <input
                    type="range"
                    min="0"
                    max="10"
                    step="1"
                    aria-label={'Hub ' + (selected + 1) + ' starting ' + axis}
                    aria-valuetext={start[selected][axis] + ' metres'}
                    className="vdb-range h-8 w-full min-w-0"
                    value={start[selected][axis]}
                    onChange={(e) => change(axis, e.currentTarget.valueAsNumber)}
                  />
                  <span className="text-right">{start[selected][axis]} m</span>
                </label>
              ))}
              <div className="min-h-[2.5rem] text-xs leading-relaxed text-[var(--color-text-muted)]">
                Hub {selected + 1} now at{' '}
                <span className="font-mono text-[var(--color-text)]">
                  (
                  {(['x', 'y', 'z'] as const)
                    .map((axis) => score(frame.hubs[selected][axis]))
                    .join(', ')}
                  )
                </span>
                <br />
                {counts[selected]} assigned {counts[selected] === 1 ? 'bin' : 'bins'}. Edits restart
                the run.
              </div>
              <div className="flex gap-2">
                <button
                  className={button + ' grow bg-[var(--ink-accent)]! text-[var(--action-ink)]!'}
                  type="button"
                  disabled={frame.phase === 'Converged'}
                  onClick={() => setStep(step + 1)}
                >
                  {frame.phase === 'Converged'
                    ? 'Converged'
                    : frame.phase === 'Assigned'
                      ? 'Move hubs'
                      : 'Assign bins'}
                </button>
                <button className={button} type="button" onClick={() => preset(mode)}>
                  Reset
                </button>
              </div>
            </div>
          </div>
          <div
            role="status"
            className="mt-3 border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3 py-4 sm:px-5"
          >
            <div className="flex flex-wrap justify-between gap-2 font-medium">
              <span>
                Step {step + 1} · {frame.phase}
              </span>
              <span>
                WCSS{' '}
                <span className="font-mono text-[var(--ink-accent)]">{score(frame.cost)} m²</span>
              </span>
            </div>
            <div className="my-3 grid grid-cols-3 gap-1 border-y border-[var(--color-border-subtle)] py-2 text-xs text-[var(--color-text-muted)]">
              {[
                ['Your final', final.cost],
                ['Unlucky', crowdedCost],
                ['K-Means++', spreadCost],
              ].map(([label, cost]) => (
                <div key={label}>
                  {label}
                  <div className="mt-1 font-mono text-sm text-[var(--color-text)]">
                    {score(Number(cost))} m²
                  </div>
                </div>
              ))}
            </div>
            <div className="min-h-10 text-[var(--color-text-muted)]">
              {counts.includes(0)
                ? 'An empty hub stays put. If two hubs tie, the lower number wins.'
                : !edited && mode === 'random'
                  ? 'Hubs 1 and 2 split eight bins. Hub 4 serves sixteen across two heights. Try moving hub 2 to x = 9 m.'
                  : !edited
                    ? 'This K-Means++ draw starts at four actual bins, one in each group. Another draw could miss a group.'
                    : final.cost === spreadCost
                      ? 'Your start reaches the same final WCSS as the K-Means++ draw. Each hub ends up with eight bins.'
                      : 'Your final WCSS is ' +
                        score(final.cost - spreadCost) +
                        ' m² above the K-Means++ draw. Look for long lines between levels.'}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function CityMap({ mode }: { mode: Preset }) {
  const uid = useId().replace(/:/g, '');
  const startPins = mode === 'random' ? BAD_INIT : PLUS_INIT;
  const res = useMemo(() => runConvergedKMeans(CITY_PINS, 4, startPins), [startPins]);
  const sx = (v: number) => 10 + 3.3 * v;
  const sy = (v: number) => sx(100 - v);

  return (
    <div className="grid gap-4 px-3 pb-4 sm:px-5 @min-[580px]:grid-cols-[1fr_226px]">
      <svg
        viewBox="0 0 350 350"
        className="h-[288px] w-full select-none rounded-lg border border-[var(--color-border-subtle)] bg-[var(--color-bg)] sm:h-[352px]"
        role="img"
        aria-label={`Converged K-Means clusters under ${mode === 'random' ? 'unlucky random' : 'K-Means++'} initialization`}
      >
        <defs>
          {startPins.map((_, idx) => (
            <marker
              key={idx}
              id={`${uid}-init-arrow-${idx}`}
              viewBox="0 0 8 8"
              refX="6"
              refY="4"
              markerWidth="5.5"
              markerHeight="5.5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 7 4 L 0 7 z" fill={hubColor(idx)} />
            </marker>
          ))}
        </defs>

        {/* Subtle city grid */}
        {[0, 25, 50, 75, 100].map((v) => (
          <g key={v}>
            <line
              x1={sx(0)}
              x2={sx(100)}
              y1={sy(v)}
              y2={sy(v)}
              stroke="var(--color-border-subtle)"
            />
            <line
              x1={sx(v)}
              x2={sx(v)}
              y1={sy(100)}
              y2={sy(0)}
              stroke="var(--color-border-subtle)"
            />
          </g>
        ))}

        {/* Spokes from homes to final assigned hubs */}
        {CITY_PINS.map((p, i) => {
          const cid = res.assignments[i];
          const hub = res.centroids[cid];
          return (
            <line
              key={`s-${p.id}`}
              x1={sx(p.x)}
              y1={sy(p.y)}
              x2={sx(hub.x)}
              y2={sy(hub.y)}
              stroke={hubColor(cid)}
              strokeWidth="1.2"
              opacity={0.42}
            />
          );
        })}

        {/* Customer home pins */}
        {CITY_PINS.map((p, i) => (
          <circle
            key={p.id}
            cx={sx(p.x)}
            cy={sy(p.y)}
            r={4.6}
            fill={hubColor(res.assignments[i])}
            stroke="var(--color-bg)"
            strokeWidth="1.5"
          />
        ))}

        {/* Faded dashed Start pins + arrows showing how each hub slid */}
        {startPins.map((st, idx) => {
          const fin = res.centroids[idx];
          const x1 = sx(st.x);
          const y1 = sy(st.y);
          const x2 = sx(fin.x);
          const y2 = sy(fin.y);
          const dx = x2 - x1;
          const dy = y2 - y1;
          const dist = Math.hypot(dx, dy);
          const startTrim = Math.min(9, dist * 0.25);
          const endTrim = Math.min(13, dist * 0.35);
          const ax1 = dist > 2 ? x1 + (dx / dist) * startTrim : x1;
          const ay1 = dist > 2 ? y1 + (dy / dist) * startTrim : y1;
          const ax2 = dist > 2 ? x2 - (dx / dist) * endTrim : x2;
          const ay2 = dist > 2 ? y2 - (dy / dist) * endTrim : y2;

          return (
            <g key={`start-${idx}`}>
              <circle
                cx={x1}
                cy={y1}
                r={7.5}
                fill="var(--color-bg)"
                fillOpacity="0.1"
                stroke={hubColor(idx)}
                strokeWidth="1.8"
                strokeDasharray="3 2.5"
                opacity={0.85}
              />
              {dist > 4 && (
                <line
                  x1={ax1}
                  y1={ay1}
                  x2={ax2}
                  y2={ay2}
                  stroke={hubColor(idx)}
                  strokeWidth="2"
                  strokeDasharray="4 2.5"
                  opacity={0.9}
                  markerEnd={`url(#${uid}-init-arrow-${idx})`}
                />
              )}
            </g>
          );
        })}

        {/* Final converged hubs */}
        {res.centroids.map((c, idx) => (
          <g key={`fin-${idx}`}>
            <circle
              cx={sx(c.x)}
              cy={sy(c.y)}
              r={12}
              fill={hubColor(idx)}
              stroke="var(--color-bg)"
              strokeWidth="2.4"
            />
            <text
              x={sx(c.x)}
              y={sy(c.y) + 5}
              textAnchor="middle"
              fontSize="14"
              fontWeight="800"
              fill="var(--color-bg)"
            >
              {idx + 1}
            </text>
          </g>
        ))}
      </svg>
      <div
        role="status"
        className="flex flex-col justify-center gap-4 text-[var(--color-text-muted)]"
      >
        <span className="font-medium text-[var(--color-text)]">32 homes · 4 hubs</span>
        <div>
          Dashed rings show where the hubs started. Numbered circles mark their final positions.
        </div>
        <div className="grid grid-cols-2 gap-1 border-y border-[var(--color-border-subtle)] py-3 text-xs">
          <div>
            Final WCSS
            <div className="mt-1 font-mono text-base text-[var(--color-text)]">
              {score(res.wcss)}
            </div>
          </div>
          <div>
            Silhouette
            <div className="mt-1 font-mono text-base text-[var(--color-text)]">
              {res.silhouette.toFixed(2)}
            </div>
          </div>
        </div>
        <div>
          {mode === 'random'
            ? 'Hubs 1 and 2 split the upper left neighbourhood. Hub 4 stays halfway between both neighbourhoods on the right.'
            : 'This K-Means++ draw picks one home per neighbourhood. Each hub ends up serving eight homes.'}
        </div>
      </div>
    </div>
  );
}
