import { useMemo, useState, type KeyboardEvent } from 'react';
import { cosineSim, WORD_MAP } from '@lib/utils/embeddings';

const W = 680;
const H = 282;
const PAD = { top: 28, right: 28, bottom: 42, left: 48 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const GROUP_COLORS: Record<string, string> = {
  Royalty: 'var(--color-domain-1)',
  Animals: 'var(--color-domain-4)',
  Cities: 'var(--color-domain-3)',
  Tech: 'var(--color-domain-5)',
};

const LABEL_BELOW = new Set(['prince', 'cat', 'dog', 'Paris', 'Tokyo', 'neural', 'GPU']);

const GROUP_EXPLANATIONS: Record<string, string> = {
  Royalty: 'royal titles and monarchy words appear in similar stories and sentences',
  Animals: 'pet and animal words show up alongside the same verbs and descriptions',
  Cities: 'major world cities appear in similar travel, news, and geography contexts',
  Tech: 'computing and AI words frequently share technical articles and code discussions',
};

export function EmbeddingMapLab() {
  const [selectedWord, setSelectedWord] = useState<string>('king');
  const [focusedWord, setFocusedWord] = useState<string | null>(null);

  const sx = (x: number) => Number((PAD.left + ((x + 10) / 20) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((10 - y) / 20) * PH).toFixed(1));

  const active = WORD_MAP.find((w) => w.word === selectedWord) ?? WORD_MAP[0];

  const neighbors = useMemo(() => {
    return WORD_MAP.filter((w) => w.word !== active.word)
      .map((w) => ({ ...w, sim: cosineSim(active, w) }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 3);
  }, [active]);

  const topMap = new Map(neighbors.map((n) => [n.word, n]));
  const sameGroupNeighbors = neighbors.filter((n) => n.group === active.group);
  const crossGroupNeighbor = neighbors.find((n) => n.group !== active.group);

  const handleDotKeyDown = (e: KeyboardEvent<SVGGElement>, word: string) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      setSelectedWord(word);
    }
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-domain-4)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Explore the 2D Map of Meaning
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Selected: <strong className="text-[var(--color-accent-text)]">{active.word}</strong> ({active.x.toFixed(1)},{' '}
          {active.y.toFixed(1)})
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <p className="mb-2 text-xs leading-relaxed text-[var(--color-text-muted)]">
          The points are hand-placed examples. The angles and similarities use these two-dimensional coordinates.
        </p>
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 px-1">
          <span className="text-xs text-[var(--color-text-muted)]">
            Click any word dot on the map, like &quot;king&quot; or &quot;cat&quot;, or use the quick-pick buttons below.
          </span>

          <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--color-text-muted)]">
            {Object.entries(GROUP_COLORS).map(([group, col]) => (
              <span key={group} className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: col }} aria-hidden="true" />
                <span>{group}</span>
              </span>
            ))}
          </div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          aria-label="2D word embedding meaning map showing nearest neighbors by cosine similarity"
        >
          {/* Quadrant neighborhood labels */}
          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10" fontWeight="700" fill="var(--color-domain-4)" opacity={0.75}>
            ANIMALS
          </text>
          <text
            x={PAD.left + PW - 10}
            y={PAD.top + 14}
            textAnchor="end"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-1)"
            opacity={0.75}
          >
            ROYALTY
          </text>
          <text x={PAD.left + 10} y={PAD.top + PH - 6} fontSize="10" fontWeight="700" fill="var(--color-domain-3)" opacity={0.75}>
            CITIES
          </text>
          <text
            x={PAD.left + PW - 10}
            y={PAD.top + PH - 6}
            textAnchor="end"
            fontSize="10"
            fontWeight="700"
            fill="var(--color-domain-5)"
            opacity={0.75}
          >
            TECH
          </text>

          {/* Center axes */}
          <line x1={PAD.left} x2={PAD.left + PW} y1={sy(0)} y2={sy(0)} stroke="var(--color-border-subtle)" strokeDasharray="3 3" />
          <line x1={sx(0)} x2={sx(0)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" strokeDasharray="3 3" />
          <circle cx={sx(0)} cy={sy(0)} r={2.5} fill="var(--color-text-subtle)" opacity={0.6} />
          <text x={sx(0) + 6} y={sy(0) + 12} fontSize="9.5" fill="var(--color-text-subtle)">
            center (0, 0)
          </text>

          {/* Subtle direction arrow from center to selected word */}
          <line
            x1={sx(0)}
            y1={sy(0)}
            x2={sx(active.x)}
            y2={sy(active.y)}
            stroke={GROUP_COLORS[active.group]}
            strokeWidth="1.4"
            opacity={0.35}
          />

          {/* Connector rays to top 3 nearest neighbors */}
          {neighbors.map((n) => {
            const sameCluster = n.group === active.group;
            return (
              <line
                key={`ray-${n.word}`}
                x1={sx(active.x)}
                y1={sy(active.y)}
                x2={sx(n.x)}
                y2={sy(n.y)}
                stroke={sameCluster ? GROUP_COLORS[active.group] : 'var(--color-text-subtle)'}
                strokeWidth={sameCluster ? 2.2 : 1.4}
                strokeDasharray={sameCluster ? '4 3' : '2 4'}
                opacity={sameCluster ? 0.85 : 0.45}
              />
            );
          })}

          {WORD_MAP.map((w) => {
            const isSel = w.word === active.word;
            const isFocused = w.word === focusedWord;
            const nb = topMap.get(w.word);
            const isNb = Boolean(nb);
            const col = GROUP_COLORS[w.group];
            const putBelow = LABEL_BELOW.has(w.word);
            const labelY = Number((sy(w.y) + (putBelow ? 17 : -11)).toFixed(1));
            return (
              <g
                key={w.word}
                role="button"
                tabIndex={0}
                aria-pressed={isSel}
                aria-label={`Select word ${w.word} in ${w.group} neighborhood at coordinates ${w.x}, ${w.y}`}
                onClick={() => setSelectedWord(w.word)}
                onFocus={() => setFocusedWord(w.word)}
                onBlur={() => setFocusedWord(null)}
                onKeyDown={(e) => handleDotKeyDown(e, w.word)}
                className="cursor-pointer focus:outline-none"
              >
                {/* Invisible wider hit area for easier clicks & taps */}
                <circle cx={sx(w.x)} cy={sy(w.y)} r={16} fill="transparent" />
                {isFocused && (
                  <circle
                    cx={sx(w.x)}
                    cy={sy(w.y)}
                    r={16}
                    fill="none"
                    stroke="var(--color-accent)"
                    strokeWidth="2"
                    strokeDasharray="3 2"
                  />
                )}
                {isSel && <circle cx={sx(w.x)} cy={sy(w.y)} r={12.5} fill="none" stroke={col} strokeWidth="2.2" />}
                <circle
                  cx={sx(w.x)}
                  cy={sy(w.y)}
                  r={isSel ? 7.5 : isNb ? 6 : 5}
                  fill={col}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
                <text
                  x={sx(w.x)}
                  y={labelY}
                  textAnchor="middle"
                  fontSize={isSel ? '11.5' : '10.5'}
                  fontWeight={isSel || isNb ? '700' : '500'}
                  fill={isSel ? 'var(--color-text)' : 'var(--color-text-muted)'}
                >
                  {w.word}
                </text>
              </g>
            );
          })}

          {/* Plain-English axis labels */}
          <text x={PAD.left + PW / 2} y={H - 10} textAnchor="middle" fontSize="10.5" fill="var(--color-text-subtle)">
            Coordinate 1 (Meaning Axis A)
          </text>
          <text
            x={16}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="10.5"
            fill="var(--color-text-subtle)"
            transform={`rotate(-90 16 ${PAD.top + PH / 2})`}
          >
            Coordinate 2
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 flex flex-wrap items-center gap-1.5" role="group" aria-label="Quick-pick word in meaning map">
          <span className="mr-1 text-[11px] font-medium text-[var(--color-text-subtle)]">Quick pick:</span>
          {['king', 'cat', 'Paris', 'Python', 'queen', 'dog', 'Tokyo', 'GPU'].map((w) => (
            <button
              key={w}
              type="button"
              aria-pressed={selectedWord === w}
              onClick={() => setSelectedWord(w)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] border px-2.5 py-0.5 text-xs font-medium transition-colors ${
                selectedWord === w
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {w}
            </button>
          ))}
        </div>

        <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
          Top 3 Closest Neighbors to &quot;{active.word}&quot; (Click any card to jump there)
        </div>

        <div className="grid grid-cols-1 gap-2 font-mono text-xs sm:grid-cols-3">
          {neighbors.map((n, idx) => {
            const pct = Math.max(0, Math.round(n.sim * 100));
            const sameCluster = n.group === active.group;
            return (
              <button
                key={n.word}
                type="button"
                onClick={() => setSelectedWord(n.word)}
                className="min-h-[58px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center transition-colors hover:border-[var(--color-accent)]"
              >
                <span className="block font-semibold text-[var(--color-text)]">
                  #{idx + 1} {n.word}
                </span>
                <span
                  className={`mt-0.5 block text-[11px] font-semibold ${
                    sameCluster ? 'text-[var(--color-domain-4)]' : 'text-[var(--color-text-muted)]'
                  }`}
                >
                  {pct}% close (cos {n.sim.toFixed(2)})
                </span>
                <span className="mt-0.5 block font-sans text-[10px] text-[var(--color-text-subtle)]">
                  {sameCluster ? `Same ${n.group} neighborhood` : `Outside (${n.group})`}
                </span>
              </button>
            );
          })}
        </div>

        <div
          aria-live="polite"
          className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <strong className="text-[var(--color-text)]">Why these neighbors? </strong>
          {crossGroupNeighbor ? (
            <span>
              &quot;{active.word}&quot; sits right next to{' '}
              <strong className="text-[var(--color-text)]">
                {sameGroupNeighbors.map((n) => `"${n.word}"`).join(' and ')}
              </strong>{' '}
              ({Math.round(sameGroupNeighbors[0].sim * 100)}% close) because {GROUP_EXPLANATIONS[active.group]}. Since this
              mini-map only has 3 {active.group} words, notice how sharply closeness plunges to{' '}
              <strong className="text-[var(--color-text)]">
                {Math.max(0, Math.round(crossGroupNeighbor.sim * 100))}%
              </strong>{' '}
              for the next nearest word (&quot;{crossGroupNeighbor.word}&quot; in {crossGroupNeighbor.group})!
            </span>
          ) : (
            <span>
              All 3 top neighbors ({sameGroupNeighbors.map((n) => `"${n.word}"`).join(', ')}) sit tightly inside the{' '}
              <strong className="text-[var(--color-text)]">{active.group}</strong> neighborhood at{' '}
              {Math.round(sameGroupNeighbors[sameGroupNeighbors.length - 1].sim * 100)}% to{' '}
              {Math.round(sameGroupNeighbors[0].sim * 100)}% closeness because {GROUP_EXPLANATIONS[active.group]}. Their
              arrows from the center point in almost the exact same direction!
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
