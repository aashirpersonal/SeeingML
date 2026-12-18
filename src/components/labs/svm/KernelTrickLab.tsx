import { useCallback, useState } from 'react';
import { Plot3D } from '../shared/Plot3D';
import { drawBowl } from './kernelBowl';
import {
  chips,
  cutRadius,
  isCorrect,
  MAX_HEIGHT,
  nextCrossing,
  predictsPass,
  scoreAt,
  type Chip,
} from './kernelSlice';

const PASS = 'var(--color-domain-4)';
const DEFECT = 'var(--color-domain-6)';
const ACCENT = 'var(--ink-accent)';
const PIN = 'var(--plot-mark)';
const BUTTON =
  'min-h-10 cursor-pointer rounded-md border border-[var(--color-border)] bg-[var(--color-bg)] px-3 text-sm font-medium text-[var(--color-text)] hover:border-[var(--ink-accent)] aria-pressed:border-[var(--ink-accent)] aria-pressed:bg-[var(--color-accent-subtle)] aria-pressed:text-[var(--ink-accent)]';

// Equal data units on both axes keep the top view circular. The side view
// collapses temperature, so chips with identical voltage and height overlap.
const scale = 2.2;
const sx = (x: number) => 44 + scale * x;
const sy = (y: number) => 236 - scale * y;

function ChipChart({
  height,
  pinned,
  onPin,
  side = false,
}: {
  height: number;
  pinned: Chip;
  onPin?: (chip: Chip) => void;
  side?: boolean;
}) {
  const r = cutRadius(height) * scale;
  const yLabel = side ? 'Height' : 'Temperature';

  return (
    <svg
      role="img"
      viewBox="0 0 280 280"
      className="h-full w-full select-none"
      aria-label={
        side
          ? `Side view of chip height against voltage. The plane is at ${height}. Some chips overlap.`
          : `Top view of voltage and temperature. The circle is centered at (50, 50) with radius ${cutRadius(height).toFixed(2)}. Select a chip here or use the pin menu.`
      }
      fill="var(--color-text-muted)"
      fontSize="11.5"
      textAnchor="middle"
    >
      {[0, 25, 50, 75, 100].map((v) => (
        <g key={v}>
          <path d={`M ${sx(v)} 16 v220 M44 ${sy(v)} h220`} stroke="var(--reading-line)" />
          <text x={sx(v)} y={252}>
            {v}
          </text>
          <text x={38} y={sy(v) + 4} textAnchor="end">
            {v}
          </text>
        </g>
      ))}
      <text x={154} y={271} fontWeight="500">
        Voltage
      </text>
      <text x={12} y={126} transform="rotate(-90 12 126)" fontWeight="500">
        {yLabel}
      </text>
      {side ? (
        <>
          <rect
            x={44}
            y={sy(height)}
            width={220}
            height={scale * height}
            fill={ACCENT}
            fillOpacity=".09"
          />
          <path d={`M44 ${sy(height)}h220`} stroke={ACCENT} strokeWidth={2} />
          <path
            d={`M${sx(pinned.x)} ${sy(pinned.height)} V236`}
            stroke={PIN}
            strokeDasharray="4 3"
          />
        </>
      ) : (
        <>
          <circle
            cx={sx(50)}
            cy={sy(50)}
            r={r}
            stroke={ACCENT}
            strokeWidth={2.2}
            fill={ACCENT}
            fillOpacity=".09"
          />
          <line
            x1={sx(50)}
            x2={sx(50) - r}
            y1={sy(50)}
            y2={sy(50)}
            stroke={ACCENT}
            strokeWidth="1.5"
            strokeDasharray="4 3"
          />
          <circle cx={sx(50)} cy={sy(50)} r={2.5} fill={ACCENT} />
        </>
      )}
      {chips.map((chip) => {
        const wrong = !isCorrect(chip, height);
        return (
          <g
            key={chip.id}
            transform={`translate(${sx(chip.x)}, ${sy(side ? chip.height : chip.y)})`}
            className={onPin ? 'group cursor-pointer' : undefined}
            onClick={onPin ? () => onPin(chip) : undefined}
          >
            <title>{`${chip.name} at (${chip.x}, ${chip.y}), height ${chip.height.toFixed(2)}${wrong ? ', misclassified' : ''}`}</title>
            {onPin && (
              <circle
                r={11.5}
                fill="transparent"
                className="group-hover:fill-[var(--reading-line)]"
              />
            )}
            {chip === pinned && <circle r={9.4} fill="none" stroke={PIN} strokeWidth={2.2} />}
            {chip.label === 1 ? (
              <circle r={5.9} fill={PASS} stroke="var(--color-bg)" strokeWidth={1.3} />
            ) : (
              <path
                d="M0 -8 L8 0 L0 8 L-8 0Z"
                fill={DEFECT}
                stroke="var(--color-bg)"
                strokeWidth={1.3}
              />
            )}
            {wrong && (
              <path
                d="M-2.4 -2.4 l4.8 4.8 M-2.4 2.4 l4.8 -4.8"
                stroke="var(--color-bg)"
                strokeWidth="1.8"
                strokeLinecap="round"
              />
            )}
          </g>
        );
      })}
    </svg>
  );
}

export function KernelTrickLab() {
  const [height, setHeight] = useState(42);
  const [pinned, setPinned] = useState(() => chips.find((chip) => chip.id === 'out-0')!);
  const [feedback, setFeedback] = useState('');
  const [descending, setDescending] = useState(false);
  const { passed, correct } = scoreAt(height);
  const { next, crossed, score } = nextCrossing(height, descending);
  const below = predictsPass(pinned, height);
  const match = isCorrect(pinned, height);
  const draw = useCallback(
    (three: typeof import('../shared/plotKit'), group: import('three').Group, light: boolean) =>
      drawBowl(three, group, light, height, pinned),
    [height, pinned],
  );

  function moveTo(value: number) {
    setFeedback('');
    setDescending(false);
    setHeight(value);
  }

  function predict(label: Chip['label']) {
    const hit = label === crossed[0].label;
    const movement = next > height ? 'entered' : 'left';
    setFeedback(
      `${hit ? 'Right.' : 'Look again.'} At ${next}, ${crossed.length} ${crossed[0].name} chips ${movement} the circle. Score ${correct} → ${score.correct}.`,
    );
    setDescending(next < height);
    setHeight(next);
  }

  return (
    <div
      role="region"
      aria-label={`The kernel trick with ${chips.length} chips`}
      className="my-8 overflow-hidden rounded-xl border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-sm text-[var(--color-text)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-[var(--reading-line)] px-4 py-3">
        <span className="text-xs font-semibold uppercase tracking-wider">
          Lab 3 · Slice the bowl
        </span>
        <span className="font-mono text-xs font-semibold text-[var(--ink-accent)]">
          {correct}/{chips.length} correct
        </span>
      </div>

      <div className="grid min-w-0 bg-[var(--color-bg)] md:grid-cols-[1.28fr_1fr]">
        <div className="min-w-0">
          <div className="flex items-baseline justify-between px-4 pt-3 font-medium">
            Lifted chips <span className="font-mono text-[var(--ink-accent)]">h = {height}</span>
          </div>
          <div className="h-[clamp(232px,72vw,328px)]">
            <Plot3D
              label="Lifted chips on a bowl with a movable horizontal plane"
              draw={draw}
              camera={[6, 8.3, 17]}
              target={[0, 2.15, 0]}
              fallback={<ChipChart side height={height} pinned={pinned} />}
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 border-y border-[var(--reading-line)] bg-[var(--color-bg-subtle)] px-4 py-2 md:order-last md:col-span-2">
          <label className="flex min-w-0 basis-full items-center gap-3 font-medium md:flex-1">
            <span className="shrink-0">
              Plane height{' '}
              <span className="inline-block w-[2ch] text-right font-mono text-[var(--ink-accent)]">
                {height}
              </span>
            </span>
            <input
              type="range"
              min={0}
              max={MAX_HEIGHT}
              step={1}
              value={height}
              aria-label="Plane height"
              onChange={(event) => moveTo(event.currentTarget.valueAsNumber)}
              className="h-10 min-w-0 flex-1 cursor-pointer accent-[var(--ink-accent)]"
            />
          </label>
          <div
            role="group"
            aria-label="Try these plane heights"
            className="grid flex-1 grid-cols-3 gap-2 md:flex-none"
          >
            {[12, 42, 70].map((h) => (
              <button
                key={h}
                type="button"
                className={BUTTON}
                aria-pressed={height === h}
                aria-label={`Set plane height to ${h}`}
                onClick={() => moveTo(h)}
              >
                {h}
              </button>
            ))}
          </div>
        </div>

        <div className="min-w-0 md:border-l md:border-[var(--reading-line)]">
          <div className="flex items-baseline justify-between px-4 pt-3 font-medium">
            Top view{' '}
            <span className="font-mono text-[var(--ink-accent)]">
              r ≈ {cutRadius(height).toFixed(2)}
            </span>
          </div>
          <div className="h-[clamp(252px,80vw,328px)]">
            <ChipChart height={height} pinned={pinned} onPin={setPinned} />
          </div>
        </div>
        <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1 px-2 py-2 text-xs text-[var(--color-text-muted)] md:col-span-2">
          <span className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-full bg-[var(--color-domain-4)]" />
            Pass
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-2.5 rotate-45 bg-[var(--color-domain-6)]" />
            Defect
          </span>
          <span className="flex items-center gap-1.5">
            <span aria-hidden="true" className="font-mono text-base">
              ×
            </span>
            Error
          </span>
          <span className="flex items-center gap-1.5">
            <span className="size-3 rounded-full border-2 border-[var(--plot-mark)]" />
            Pinned
          </span>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 px-4 py-3">
        <label className="flex w-full items-center gap-2 font-medium md:w-auto">
          Pin a chip
          <select
            value={pinned.id}
            aria-label="Pin a chip"
            className={BUTTON + ' min-w-0 flex-1 px-1 font-mono text-xs'}
            onChange={(event) =>
              setPinned(chips.find((chip) => chip.id === event.currentTarget.value)!)
            }
          >
            {chips.map((chip) => (
              <option key={chip.id} value={chip.id}>
                {chip.name} ({chip.x}, {chip.y})
              </option>
            ))}
          </select>
        </label>
        <div role="status" className="text-[var(--color-text-muted)]">
          <span className="sr-only">
            {correct} of {chips.length} correct. {passed} predicted Pass. Pinned {pinned.name} at (
            {pinned.x}, {pinned.y}).{' '}
          </span>
          Height{' '}
          <span className="font-mono text-[var(--plot-mark)]">{pinned.height.toFixed(2)}</span> is{' '}
          {below ? 'below' : 'above'} the plane.
          <br />
          Predicted <strong>{below ? 'Pass' : 'Defect'}</strong> · {match ? 'correct' : 'incorrect'}
        </div>
      </div>

      <div className="border-t border-[var(--reading-line)] px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="min-h-10 font-medium md:min-h-0" aria-live="polite">
            {next > height ? 'Raise' : 'Lower'} the plane to {next}. Which chips cross next?
          </span>
          <div
            className="grid w-full grid-cols-2 gap-2 md:w-auto"
            role="group"
            aria-label="Predict the next crossing"
          >
            <button type="button" className={BUTTON} onClick={() => predict(1)}>
              Pass
            </button>
            <button type="button" className={BUTTON} onClick={() => predict(-1)}>
              Defect
            </button>
          </div>
        </div>
        <p role="status" className="mt-2 min-h-10 text-[var(--color-text-muted)] md:min-h-5">
          {feedback ||
            `The plane predicts Pass for ${passed} chips and Defect for ${chips.length - passed}.`}
        </p>
      </div>
    </div>
  );
}
