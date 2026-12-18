import { useState } from 'react';
import data from './song-maps.json';

const { songs, features, maps } = data;
const source = songs.map((song) => song.features);
const methods = { pca: 'PCA', tsne: 't-SNE', umap: 'UMAP' } as const;
const notes = {
  pca: 'PC1 runs across and PC2 runs up. Dawn and Ink nearly overlap here. Pick either by name.',
  tsne: 'Compare the neighbours across seeds. A wide gap between groups can exaggerate their original separation.',
  umap: 'Compare the neighbours across seeds. Check gaps between groups against the four original features.',
};
const colors: Record<string, string> = {
  Classical: 'var(--color-accent)',
  Jazz: 'var(--color-domain-5)',
  Electronic: 'var(--color-domain-4)',
};
const button =
  'min-h-10 flex-1 whitespace-nowrap cursor-pointer rounded-md border border-[var(--color-border)] px-2 font-semibold hover:border-[var(--color-accent)] aria-pressed:border-[var(--color-accent)] aria-pressed:bg-[var(--color-accent-subtle)] aria-pressed:text-[var(--color-accent-text)] @md:px-3';

function ranked(rows: number[][], pin: number) {
  return rows
    .map((row, i) => ({
      i,
      distance: Math.hypot(...row.map((value, j) => value - rows[pin][j])),
    }))
    .sort((a, b) => a.distance - b.distance);
}

function nearest(ranking: ReturnType<typeof ranked>) {
  return ranking.slice(1, 4).map(({ i }) => i);
}

// Preserve Euclidean distance rankings in the drawing. Only the labels can move.
function plot(rows: number[][]) {
  const [x, y] = [0, 1].map((axis) => {
    const values = rows.map((row) => row[axis]);
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    return { mid: (hi + lo) / 2, span: hi - lo };
  });
  const scale = Math.min(316 / x.span, 260 / y.span);
  return rows.map(([a, b]) => ({ x: 176 + scale * (a - x.mid), y: 158 - scale * (b - y.mid) }));
}

function labelPositions(
  points: ReturnType<typeof plot>,
  pin: number,
  mapped: number[],
  original: number[],
) {
  const indices = new Set([pin, ...mapped, ...original]);
  // Prefer labels that leave the connecting lines visible.
  const alongLines = mapped.flatMap((i) =>
    [0.25, 0.5, 0.75].map((t) => ({
      x: points[pin].x + t * (points[i].x - points[pin].x),
      y: points[pin].y + t * (points[i].y - points[pin].y),
    })),
  );
  const labels: { x: number; y: number; half: number; i: number }[] = [];
  for (const i of indices) {
    const { x, y } = points[i];
    const half = songs[i].name.length * 4.6 + 3;
    const centre = Math.max(half, Math.min(x, 352 - half));
    const candidates = [
      [centre, y - 23],
      [centre, y + 23],
      [x - half - 13, y],
      [x + half + 13, y],
      [x - half - 11, y - 18],
      [x + half + 11, y - 18],
      [x - half - 11, y + 18],
      [x + half + 11, y + 18],
      [x - 22, y - 24],
      [x + 22, y - 24],
      [x - 22, y + 24],
      [x + 22, y + 24],
      [centre, y - 32],
      [centre, y + 32],
    ];
    const available = candidates.filter(
      ([a, b]) =>
        a >= half &&
        a <= 352 - half &&
        b >= 9 &&
        b <= 307 &&
        points.every((p) => Math.abs(p.x - a) >= half + 10 || Math.abs(p.y - b) >= 19) &&
        labels.every((p) => Math.abs(p.x - a) >= half + p.half || Math.abs(p.y - b) >= 20),
    );
    const position =
      available.find(([a, b]) =>
        alongLines.every((p) => Math.abs(p.x - a) >= half || Math.abs(p.y - b) >= 10),
      ) ?? available[0];
    if (position) labels.push({ x: position[0], y: position[1], half, i });
  }
  return labels;
}

export function PcaVsTsneUmapLab() {
  const [method, setMethod] = useState<keyof typeof methods>('pca');
  const [seed, setSeed] = useState<17 | 42>(17);
  const [pin, setPin] = useState(songs.findIndex((song) => song.name === 'Pulse'));
  const rows = method === 'pca' ? maps.pca : maps[`${method}${seed}`];
  const ranking = ranked(source, pin);
  const original = nearest(ranking);
  const mapped = nearest(ranked(rows, pin));
  const kept = mapped.filter((i) => original.includes(i)).length;
  const points = plot(rows);
  const labels = labelPositions(points, pin, mapped, original);
  const song = songs[pin].name;
  const methodName = methods[method];

  return (
    <div className="@container my-8 rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-xs text-[var(--color-text)]">
      <div className="flex items-center gap-2.5 rounded-t-[var(--radius-xl)] border-b border-[var(--color-border)] bg-[var(--color-bg-elevated)] px-4 py-3 font-semibold uppercase tracking-wider">
        <span className="size-2 shrink-0 rounded-full bg-[var(--color-accent)]" />
        Who stays close?
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 p-3 @2xl:px-4">
        <label className="flex grow items-center justify-between gap-2 font-medium @2xl:grow-0">
          Pin a song
          <select
            value={pin}
            onChange={(e) => setPin(Number(e.target.value))}
            className="min-h-10 min-w-28 cursor-pointer rounded-md border border-[var(--color-border)] bg-[var(--color-bg)] px-2 text-sm"
          >
            {songs.map(({ name }, i) => (
              <option key={name} value={i}>
                {name}
              </option>
            ))}
          </select>
        </label>
        <div role="group" aria-label="Song map" className="flex w-full gap-1.5 @md:w-auto">
          {(['pca', 'tsne', 'umap'] as const).map((m) => (
            <button
              key={m}
              type="button"
              className={button}
              aria-pressed={method === m}
              onClick={() => setMethod(m)}
            >
              {methods[m]}
            </button>
          ))}
        </div>
        <div
          role="group"
          aria-label="Random seed"
          className="flex min-h-10 w-40 items-center gap-1.5"
        >
          {method === 'pca' ? (
            <span className="text-[var(--color-text-muted)]">PCA uses no seed</span>
          ) : (
            <>
              <span className="mr-1">Seed</span>
              {([17, 42] as const).map((s) => (
                <button
                  key={s}
                  type="button"
                  className={button}
                  aria-pressed={seed === s}
                  onClick={() => setSeed(s)}
                >
                  {s}
                </button>
              ))}
            </>
          )}
        </div>
      </div>
      <div className="grid border-y border-[var(--color-border)] @2xl:grid-cols-[minmax(0,1fr)_16rem]">
        <div className="min-w-0 bg-[var(--color-bg)]">
          <svg
            viewBox="0 0 352 316"
            className="h-[clamp(15rem,87cqw,21rem)] w-full select-none"
            role="img"
            aria-label={`${methodName} map of 15 songs. Star at ${song}. Rings show original neighbours and lines connect the closest three on the map.`}
          >
            {mapped.map((i) => (
              <line
                key={i}
                x1={points[pin].x}
                y1={points[pin].y}
                x2={points[i].x}
                y2={points[i].y}
                stroke="var(--color-text-muted)"
                strokeWidth="2"
              />
            ))}
            {points.map(({ x, y }, i) => (
              <g
                key={i}
                transform={`translate(${x} ${y})`}
                className="cursor-pointer"
                onClick={() => setPin(i)}
              >
                <title>{`${songs[i].name} · ${songs[i].genre}`}</title>
                <circle r="12" fill="transparent" />
                <circle
                  r="6.5"
                  fill={colors[songs[i].genre]}
                  stroke="var(--color-bg)"
                  strokeWidth="1.5"
                />
                {original.includes(i) && (
                  <circle r="10.5" fill="none" stroke="var(--color-text)" strokeWidth="1.8" />
                )}
              </g>
            ))}
            <path
              transform={`translate(${points[pin].x} ${points[pin].y})`}
              d="M0 -13 L4 -4.5 L13 -4 L6 2 L8 11 L0 6.5 L-8 11 L-6 2 L-13 -4 L-4 -4.5 Z"
              fill={colors[songs[pin].genre]}
              stroke="var(--color-text)"
              strokeWidth="1.8"
              pointerEvents="none"
            />
            {labels.map(({ x, y, i }) => (
              <text
                key={i}
                x={x}
                y={y}
                dy=".35em"
                fontWeight={i === pin ? 750 : 550}
                textAnchor="middle"
                fontSize="14"
                fill="var(--color-text)"
                stroke="var(--color-bg)"
                strokeWidth="4"
                paintOrder="stroke"
                pointerEvents="none"
              >
                {songs[i].name}
              </text>
            ))}
          </svg>
          <div className="flex flex-wrap justify-center gap-x-3 gap-y-1 px-2 pb-3">
            {Object.entries(colors).map(([genre, color]) => (
              <span key={genre} className="flex items-center gap-1">
                <span className="size-2 rounded-full" style={{ backgroundColor: color }} />
                {genre}
              </span>
            ))}
          </div>
        </div>
        <div className="flex flex-col justify-center gap-3 border-t border-[var(--color-border)] p-3 @2xl:border-t-0 @2xl:border-l @2xl:p-4">
          <div role="status" aria-atomic="true">
            <span className="sr-only">
              {methodName} {method !== 'pca' && `seed ${seed}`} for {song}.
            </span>
            <div className="flex items-center justify-between gap-2 font-semibold">
              Neighbours kept
              <span className="font-mono text-2xl text-[var(--color-domain-4)]">{kept}/3</span>
            </div>
            <div className="mt-2 grid grid-cols-2 gap-2 border-t border-[var(--color-border)] pt-3">
              <div>
                <div className="mb-1 flex items-center gap-1.5 font-semibold">
                  <span className="size-3 rounded-full border-2" />
                  Original
                </div>
                {original.map((i, j) => (
                  <div key={i} className="flex items-center gap-2 py-1">
                    <span className="font-mono text-[var(--color-text-subtle)]">{j + 1}</span>
                    {songs[i].name}
                  </div>
                ))}
              </div>
              <div>
                <div className="mb-1 flex items-center gap-1.5 font-semibold">
                  <span className="w-4 border-t-2" />
                  On map
                </div>
                {mapped.map((i, j) => (
                  <div key={i} className="flex items-center gap-2 py-1">
                    <span className="font-mono text-[var(--color-text-subtle)]">{j + 1}</span>
                    {songs[i].name}
                    {original.includes(i) && (
                      <span
                        role="img"
                        className="font-bold text-[var(--color-domain-4)]"
                        aria-label="kept"
                      >
                        ✓
                      </span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>
          <div className="border-t border-[var(--color-border)] pt-3 leading-relaxed text-[var(--color-text-muted)]">
            Rings mark the original three. Lines connect the star to its three closest songs on this
            map.
          </div>
          <div className="grid leading-relaxed text-[var(--color-text-muted)]">
            {Object.entries(notes).map(([m, note]) => (
              <div
                key={m}
                className="col-start-1 row-start-1"
                style={{ visibility: method === m ? 'visible' : 'hidden' }}
              >
                {note}
              </div>
            ))}
          </div>
        </div>
      </div>
      <details className="px-3 @md:px-4">
        <summary className="cursor-pointer py-3.5 font-semibold text-[var(--color-accent-text)]">
          Song features, distances and settings
        </summary>
        <div className="leading-relaxed text-[var(--color-text-muted)]">
          All scores run from 0 to 10. For each song, square its four differences from {song}, add
          them and take the square root. This gives the Euclidean distance. The map uses the same
          calculation with two coordinates. We rank before rounding.
        </div>
        <div
          tabIndex={0}
          role="region"
          aria-label="Song scores and distances"
          className="my-3 overflow-x-auto"
        >
          <table className="w-full text-right">
            <caption className="sr-only">Songs by original distance from {song}</caption>
            <thead>
              <tr>
                <th className="sticky left-0 bg-[var(--color-bg-subtle)] py-2 text-left">Song</th>
                {[...features, 'Distance'].map((label) => (
                  <th key={label} className="py-2 pl-3 font-medium">
                    {label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ranking.map(({ i, distance }) => (
                <tr key={i} className="border-t border-[var(--color-border)]">
                  <th
                    scope="row"
                    className="sticky left-0 bg-[var(--color-bg-subtle)] py-1.5 text-left font-medium"
                  >
                    {songs[i].name}
                  </th>
                  {songs[i].features.map((f, j) => (
                    <td key={j} className="pl-3 font-mono">
                      {f}
                    </td>
                  ))}
                  <td className="pl-3 font-mono">{distance.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="pb-4 leading-relaxed text-[var(--color-text-muted)]">
          We fitted all five maps in advance, without standardizing. PCA uses the first two
          components from a full SVD. Exact t-SNE uses perplexity 4 and a limit of 1,000 iterations.
          UMAP uses 4 neighbours, a minimum distance setting of 0.1 and 500 epochs. Both nonlinear
          methods start at random positions with seed 17 or 42.
        </div>
      </details>
    </div>
  );
}
