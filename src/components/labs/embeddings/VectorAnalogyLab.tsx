import { useState } from 'react';

const W = 680;
const H = 228;
const PAD = { top: 24, right: 28, bottom: 38, left: 50 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

const ANALOGIES = [
  {
    id: 'royalty',
    title: 'King - Man + Woman = Queen',
    a: { word: 'Man', x: 24, y: 26 },
    b: { word: 'Woman', x: 74, y: 26 },
    c: { word: 'King', x: 24, y: 76 },
    d: { word: 'Queen', x: 74, y: 76 },
    arrowLabel: 'Same "Gender Shift" Arrow (+50, 0)',
    note: 'Because embeddings encode concepts as geometric directions, subtracting Man from King isolates the pure "royalty" offset; adding Woman glides along the exact same arrow straight onto Queen!',
  },
  {
    id: 'capitals',
    title: 'Paris - France + Japan = Tokyo',
    a: { word: 'France', x: 22, y: 30 },
    b: { word: 'Paris', x: 66, y: 72 },
    c: { word: 'Japan', x: 42, y: 22 },
    d: { word: 'Tokyo', x: 86, y: 64 },
    arrowLabel: 'Same "Capital City" Arrow (+44, +42)',
    note: 'Nobody manually programmed a geography table: simply predicting neighbouring words on Wikipedia taught the embedding space a single reusable "Country -> Capital" direction!',
  },
  {
    id: 'tense',
    title: 'Walked - Walk + Swim = Swam',
    a: { word: 'Walk', x: 22, y: 72 },
    b: { word: 'Walked', x: 70, y: 72 },
    c: { word: 'Swim', x: 22, y: 28 },
    d: { word: 'Swam', x: 70, y: 28 },
    arrowLabel: 'Same "Past Tense" Arrow (+48, 0)',
    note: 'Grammar rules emerge as clean parallel vectors too: shifting from present tense to past tense follows the exact same direction for both regular ("walk -> walked") and irregular ("swim -> swam") verbs!',
  },
] as const;

export function VectorAnalogyLab() {
  const [selected, setSelected] = useState<string>('royalty');
  const active = ANALOGIES.find((a) => a.id === selected) ?? ANALOGIES[0];

  const sx = (v: number) => Number((PAD.left + (v / 100) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((100 - v) / 100) * PH).toFixed(1));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#d4904a]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 3: Doing Math With Meaning (Parallel Analogy Arrows)
          </span>
        </div>

        <span className="font-mono text-xs font-semibold text-[var(--color-accent-text)]">
          {active.title}
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Choose vector analogy">
          {ANALOGIES.map((a) => (
            <button
              key={a.id}
              type="button"
              aria-pressed={a.id === selected}
              onClick={() => setSelected(a.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
                a.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
              }`}
            >
              {a.title}
            </button>
          ))}
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`Parallel vector analogy diagram for ${active.title}`}>
          {/* Parallel arrows: a -> b and c -> d */}
          <line x1={sx(active.a.x)} y1={sy(active.a.y)} x2={sx(active.b.x)} y2={sy(active.b.y)} stroke="#4aaa80" strokeWidth="2.6" strokeDasharray="5 3" />
          <line x1={sx(active.c.x)} y1={sy(active.c.y)} x2={sx(active.d.x)} y2={sy(active.d.y)} stroke="var(--color-accent)" strokeWidth="2.8" />

          {/* Connecting subtle parallelogram guides */}
          <line x1={sx(active.a.x)} y1={sy(active.a.y)} x2={sx(active.c.x)} y2={sy(active.c.y)} stroke="var(--color-border)" strokeDasharray="3 3" />
          <line x1={sx(active.b.x)} y1={sy(active.b.y)} x2={sx(active.d.x)} y2={sy(active.d.y)} stroke="var(--color-border)" strokeDasharray="3 3" />

          {[
            { pt: active.a, col: '#4aaa80' },
            { pt: active.b, col: '#4aaa80' },
            { pt: active.c, col: 'var(--color-accent)' },
            { pt: active.d, col: '#d4904a' },
          ].map(({ pt, col }) => (
            <g key={pt.word}>
              <circle cx={sx(pt.x)} cy={sy(pt.y)} r={7.5} fill={col} stroke="var(--color-bg)" strokeWidth="2.2" />
              <text x={sx(pt.x)} y={Number((sy(pt.y) - 12).toFixed(1))} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="var(--color-text)">
                {pt.word}
              </text>
            </g>
          ))}

          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">
            {active.arrowLabel}
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-3.5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {active.note}
        </p>
      </div>
    </div>
  );
}
