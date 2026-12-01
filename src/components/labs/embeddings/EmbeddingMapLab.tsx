import { useMemo, useState } from 'react';
import { cosineSim, WORD_MAP } from '@lib/utils/embeddings';

const W = 680;
const H = 260;
const PAD = { top: 20, right: 24, bottom: 36, left: 46 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const GROUP_COLORS: Record<string, string> = {
  Royalty: '#9b7be6',
  Animals: '#4aaa80',
  Cities: '#4aadbd',
  Tech: '#d4904a',
};

export function EmbeddingMapLab() {
  const [selectedWord, setSelectedWord] = useState<string>('king');

  const sx = (x: number) => Number((PAD.left + ((x + 10) / 20) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((10 - y) / 20) * PH).toFixed(1));

  const active = WORD_MAP.find((w) => w.word === selectedWord) ?? WORD_MAP[0];

  const neighbours = useMemo(() => {
    return WORD_MAP.filter((w) => w.word !== active.word)
      .map((w) => ({ ...w, sim: cosineSim(active, w) }))
      .sort((a, b) => b.sim - a.sim)
      .slice(0, 3);
  }, [active]);

  const topSet = new Set(neighbours.map((n) => n.word));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Explore Semantic Embedding Space (Click Any Word!)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          Selected: <strong className="text-[var(--color-accent-text)]">{active.word}</strong> ({active.group})
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="2D word embedding semantic map showing nearest cosine neighbours">
          <line x1={PAD.left} x2={PAD.left + PW} y1={sy(0)} y2={sy(0)} stroke="var(--color-border-subtle)" strokeDasharray="3 3" />
          <line x1={sx(0)} x2={sx(0)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border-subtle)" strokeDasharray="3 3" />

          {/* Rays to top 3 nearest neighbours */}
          {neighbours.map((n) => (
            <line
              key={`ray-${n.word}`}
              x1={sx(active.x)}
              y1={sy(active.y)}
              x2={sx(n.x)}
              y2={sy(n.y)}
              stroke={GROUP_COLORS[active.group]}
              strokeWidth="2"
              strokeDasharray="4 3"
              opacity={0.75}
            />
          ))}

          {WORD_MAP.map((w) => {
            const isSel = w.word === active.word;
            const isNb = topSet.has(w.word);
            const col = GROUP_COLORS[w.group];
            return (
              <g
                key={w.word}
                onClick={() => setSelectedWord(w.word)}
                className="cursor-pointer"
              >
                {isSel && <circle cx={sx(w.x)} cy={sy(w.y)} r={12} fill="none" stroke={col} strokeWidth="2.2" />}
                <circle
                  cx={sx(w.x)}
                  cy={sy(w.y)}
                  r={isSel ? 7 : isNb ? 6 : 5}
                  fill={col}
                  stroke="var(--color-bg)"
                  strokeWidth="1.8"
                />
                <text
                  x={sx(w.x)}
                  y={Number((sy(w.y) - 10).toFixed(1))}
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

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Click any word dot on the map (or buttons below) to inspect its nearest cosine neighbours
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Select word in embedding space">
          {['king', 'cat', 'Paris', 'Python'].map((w) => (
            <button
              key={w}
              type="button"
              aria-pressed={selectedWord === w}
              onClick={() => setSelectedWord(w)}
              className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 text-xs font-medium ${
                selectedWord === w
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg-subtle)] text-[var(--color-text-muted)]'
              }`}
            >
              {w}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-3 gap-2 font-mono text-xs">
          {neighbours.map((n) => (
            <div key={n.word} className="rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg-subtle)] p-2.5 text-center">
              <span className="block font-semibold text-[var(--color-text)]">{n.word}</span>
              <span className="text-[11px] text-[var(--color-domain-4)]">cos = {n.sim.toFixed(2)}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
