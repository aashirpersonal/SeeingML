import { useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

type Mode = 'dense' | 'moe';
type RoomIconId = 'code' | 'math' | 'geo' | 'bio' | 'sql' | 'logic' | 'style' | 'facts';

interface RoomDef {
  readonly id: number;
  readonly label: string;
  readonly icon: RoomIconId;
  readonly col: number;
  readonly row: 0 | 1;
}

interface WordDef {
  readonly id: string;
  readonly token: string;
  readonly rooms: readonly [number, number];
}

const ROOMS: readonly RoomDef[] = [
  { id: 0, label: 'Code', icon: 'code', col: 0, row: 0 },
  { id: 1, label: 'Math', icon: 'math', col: 1, row: 0 },
  { id: 2, label: 'Geo', icon: 'geo', col: 2, row: 0 },
  { id: 3, label: 'Bio', icon: 'bio', col: 3, row: 0 },
  { id: 4, label: 'SQL', icon: 'sql', col: 0, row: 1 },
  { id: 5, label: 'Logic', icon: 'logic', col: 1, row: 1 },
  { id: 6, label: 'Style', icon: 'style', col: 2, row: 1 },
  { id: 7, label: 'Facts', icon: 'facts', col: 3, row: 1 },
];

const WORDS: readonly WordDef[] = [
  { id: 'def', token: 'def', rooms: [0, 5] },
  { id: 'paris', token: 'Paris', rooms: [2, 7] },
  { id: 'dna', token: 'DNA', rooms: [3, 7] },
  { id: 'select', token: 'SELECT', rooms: [4, 0] },
];

const ICON_PATHS: Record<RoomIconId, string> = {
  code: 'M5 4L1.5 8 5 12M11 4l3.5 4-3.5 4M9 3L7 13',
  math: 'M12.5 3.5H3.5l5 4.5-5 4.5h9',
  geo: 'M8 2a6 6 0 1 0 0 12 6 6 0 0 0 0-12M2.2 8h11.6M8 2a8.5 8.5 0 0 1 0 12M8 2a8.5 8.5 0 0 0 0 12',
  bio: 'M4 2.5c0 4 8 7 8 11M12 2.5c0 4-8 7-8 11M5 5.5h6M5 10.5h6',
  sql: 'M2.8 4.2a5.2 2.2 0 1 0 10.4 0 5.2 2.2 0 1 0-10.4 0v7.6c0 1.2 2.3 2.2 5.2 2.2s5.2-1 5.2-2.2V4.2M2.8 8c0 1.2 2.3 2.2 5.2 2.2s5.2-1 5.2-2.2',
  logic: 'M8 2a1.7 1.7 0 1 0 0 3.4A1.7 1.7 0 0 0 8 2M3.5 11.1a1.7 1.7 0 1 0 0 3.4 1.7 1.7 0 0 0 0-3.4M12.5 11.1a1.7 1.7 0 1 0 0 3.4 1.7 1.7 0 0 0 0-3.4M7 5.2L4.3 11.2M9 5.2l2.7 6',
  style: 'M13 3L4.5 11.5 3 13.5l2-1.5L13.5 3.5zM9.5 6.5l1.5 1.5',
  facts: 'M2.5 4.2c2-1 4-1 5.5 0 1.5-1 3.5-1 5.5 0v8.2c-2-1-4-1-5.5 0-1.5-1-3.5-1-5.5 0zM8 4.2v8.2',
};

function getRoomBox(room: RoomDef) {
  const x = 194 + room.col * 98;
  const y = room.row === 0 ? 34 : 140;
  return { x, y, w: 90, h: 50, cx: x + 45, doorY: room.row === 0 ? y + 50 : y };
}

export function DenseVsMoeRouterLab() {
  const [mode, setMode] = useState<Mode>('moe');
  const [wordIdx, setWordIdx] = useState(0);

  const word = WORDS[wordIdx];
  const isMoe = mode === 'moe';
  const rA = ROOMS[word.rooms[0]].label;
  const rB = ROOMS[word.rooms[1]].label;
  const activeColor = isMoe ? 'var(--color-domain-4)' : 'var(--color-domain-1)';
  const sharedColor = isMoe ? 'var(--color-domain-8)' : 'var(--color-domain-1)';

  return (
    <section
      aria-label="Dense versus Mixture of Experts hospital floor plan lab"
      className={s.frame}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 rounded-full transition-colors duration-200 motion-reduce:transition-none"
            style={{ background: activeColor }}
            aria-hidden="true"
          />
          <span className="text-sm font-semibold text-[var(--color-text)]">
            Dense vs MoE routing
          </span>
        </div>
        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          {isMoe ? '2 specialists + Shared awake' : 'All 8 rooms + Shared awake'}
        </span>
      </div>

      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs text-[var(--color-text-muted)]">
          Pick a word, then switch the route. This teaching example gives groups names to help you follow them. Real experts learn from training and can serve many purposes.
        </p>

        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="inline-flex flex-wrap gap-1.5" role="group" aria-label="Architecture mode">
            {([
              { id: 'dense', label: 'Dense' },
              { id: 'moe', label: 'MoE' },
            ] as const).map((opt) => {
              const pressed = mode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={pressed}
                  onClick={() => setMode(opt.id)}
                  className={s.option}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          <div className="inline-flex flex-wrap items-center gap-1.5" role="group" aria-label="Choose input word">
            {WORDS.map((w, idx) => {
              const selected = idx === wordIdx;
              return (
                <button
                  key={w.id}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => setWordIdx(idx)}
                  className={s.option}
                >
                  &ldquo;{w.token}&rdquo;
                </button>
              );
            })}
          </div>
        </div>

        {/* Illustrated Hospital Floor Plan SVG */}
        <div className="space-y-2 sm:hidden">
          <div className={s.note}>“{word.token}” · {isMoe ? 'Choose two groups' : 'Use all eight groups'}</div>
          <div className="grid grid-cols-4 gap-1.5">
            {ROOMS.map(room=>{
              const active=!isMoe || word.rooms.includes(room.id);
              return <div key={room.id}
                className="grid place-items-center gap-1 rounded-md border p-1 py-2 text-xs"
                style={{
                  borderColor: active ? activeColor : 'var(--color-border)',
                  backgroundColor: active ? `color-mix(in srgb, ${activeColor} 18%, var(--color-bg))` : 'var(--color-bg)'
                }}>
                <svg aria-hidden="true" viewBox="0 0 16 16" width="16" height="16">
                  <path d={ICON_PATHS[room.icon]} fill="none" stroke="currentColor" strokeWidth="1.4" />
                </svg>
                {room.label}
                <strong>{active?'On':'Off'}</strong>
              </div>
            })}
          </div>
          <div className="rounded-md border border-[var(--color-domain-8)] p-2 text-center text-xs">
            General clinic · Always active
          </div>
        </div>
        <svg
          viewBox="0 0 720 225"
          className="hidden sm:block h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={
            isMoe
              ? `MoE floor plan routing "${word.token}" from Receptionist Desk to ${rA} and ${rB} plus General Clinic`
              : `Dense floor plan waking all 8 specialist rooms plus General Clinic for "${word.token}"`
          }
        >
          {/* Stored groups */}
          <rect
            x="180" y="12" width="526" height="201" rx="14"
            fill="var(--color-bg)"
            stroke={isMoe ? 'var(--color-border)' : 'var(--color-domain-1)'}
            strokeWidth={isMoe ? '1.5' : '1.8'}
            strokeDasharray={isMoe ? '6 4' : undefined}
          />
          <text x="194" y="26" fontSize="9.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)" letterSpacing="0.06em">
            8 GROUPS + SHARED WORK
          </text>

          {/* Central Hospital Corridor */}
          <rect x="182" y="90" width="412" height="44" fill="var(--color-bg-subtle)" opacity="0.65" />
          <line x1="184" y1="112" x2="592" y2="112" stroke="var(--color-border-subtle)" strokeWidth="1" strokeDasharray="4 4" />

          {/* Always-On Beam to General Clinic */}
          <line
            x1="150" y1="112" x2="594" y2="112"
            stroke={sharedColor} strokeWidth={isMoe ? '2.2' : '2.4'}
            strokeDasharray={isMoe ? '6 4' : undefined} opacity={isMoe ? '0.88' : '0.55'}
          />

          {/* Laser Beams from Receptionist Desk into Awake Specialist Rooms */}
          {ROOMS.map((room) => {
            if (isMoe && !word.rooms.includes(room.id)) return null;
            const { cx, doorY } = getRoomBox(room);
            const bendY = room.row === 0 ? 100 : 124;
            const d = `M 150 112 L ${cx - 12} 112 Q ${cx} 112 ${cx} ${bendY} L ${cx} ${doorY}`;
            return (
              <g key={`beam-${room.id}`}>
                {isMoe && <path d={d} fill="none" stroke="var(--color-domain-4)" strokeWidth="7" opacity="0.2" strokeLinecap="round" />}
                <path d={d} fill="none" stroke={activeColor} strokeWidth={isMoe ? '2.6' : '1.7'} opacity={isMoe ? '0.96' : '0.62'} strokeLinecap="round" />
                <circle cx={cx} cy={doorY} r={isMoe ? '3.5' : '2.4'} fill={activeColor} />
              </g>
            );
          })}

          {/* Left: Receptionist Desk (Router) */}
          <rect x="14" y="46" width="136" height="132" rx="14" fill="var(--color-bg-elevated)" stroke={activeColor} strokeWidth="2" />
          <rect x="142" y="64" width="8" height="96" rx="4" fill={activeColor} opacity="0.85" />
          <text x="79" y="67" textAnchor="middle" fontSize="9" fontWeight="700" letterSpacing="0.07em" fill={activeColor}>
            {isMoe ? 'ROUTER DESK' : 'ALL-PAGE DESK'}
          </text>
          <rect x="28" y="84" width="102" height="42" rx="9" fill="var(--color-bg)" stroke="var(--color-accent)" strokeWidth="1.6" />
          <text x="79" y="110" textAnchor="middle" fontSize="15" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text)">
            &ldquo;{word.token}&rdquo;
          </text>
          <text x="79" y="148" textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-muted)">
            {isMoe ? 'Top-2 Pick' : 'Pages All 8'}
          </text>
          <text x="79" y="164" textAnchor="middle" fontSize="9.5" fontFamily="var(--font-mono)" fill={activeColor}>
            {isMoe ? '2 selected' : '8 selected'}
          </text>

          {/* 8 Icon-Labeled Specialist Rooms */}
          {ROOMS.map((room) => {
            const { x, y, w, h, cx } = getRoomBox(room);
            const awake = !isMoe || word.rooms.includes(room.id);
            const fill = awake ? `color-mix(in srgb, ${activeColor} 20%, var(--color-bg-elevated))` : 'var(--color-bg-subtle)';
            const iconColor = awake ? activeColor : 'var(--color-text-subtle)';
            return (
              <g key={room.id} opacity={awake ? 1 : 0.38}>
                <rect x={x} y={y} width={w} height={h} rx="9" fill={fill} stroke={awake ? activeColor : 'var(--color-border-subtle)'} strokeWidth={awake ? '2' : '1'} />
                {awake && <circle cx={x + w - 10} cy={y + 10} r="3" fill={activeColor} />}
                <g transform={`translate(${cx - 8}, ${y + 11})`}>
                  <path d={ICON_PATHS[room.icon]} fill="none" stroke={iconColor} strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
                </g>
                <text x={cx} y={y + 41} textAnchor="middle" fontSize="11" fontWeight={awake ? '700' : '500'} fill={awake ? 'var(--color-text)' : 'var(--color-text-subtle)'}>
                  {room.label}
                </text>
              </g>
            );
          })}

          {/* Always-On General Clinic (Shared Expert) */}
          <rect
            x="594" y="56" width="100" height="112" rx="12"
            fill={`color-mix(in srgb, ${sharedColor} 20%, var(--color-bg-elevated))`}
            stroke={sharedColor} strokeWidth="2"
          />
          <circle cx="644" cy="88" r="14" fill="var(--color-bg)" stroke={sharedColor} strokeWidth="1.6" />
          <path d="M644 81v14M637 88h14" stroke={sharedColor} strokeWidth="2.4" strokeLinecap="round" />
          <text x="644" y="120" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">General</text>
          <text x="644" y="134" textAnchor="middle" fontSize="11" fontWeight="700" fill="var(--color-text)">Clinic</text>
          <text x="644" y="154" textAnchor="middle" fontSize="9" fontWeight="700" fontFamily="var(--font-mono)" fill={sharedColor}>
            SHARED · ON
          </text>
        </svg>

        <div className="mt-3.5 grid grid-cols-2 gap-3">
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">Stored groups</div>
            <div className="mt-0.5 flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-xl font-bold text-[var(--color-text)]">8</span>
              <span className="font-mono text-xs text-[var(--color-text-muted)]">plus shared work</span>
            </div>
          </div>
          <div className="rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">Active groups</div>
            <div className="mt-0.5 flex flex-wrap items-baseline gap-2">
              <span className="font-mono text-xl font-bold" style={{ color: activeColor }}>{isMoe ? 2 : 8}</span>
              <span className="font-mono text-xs text-[var(--color-text-muted)]">plus shared work</span>
            </div>
          </div>
        </div>
      </div>

      <div className="flex min-h-[50px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isMoe
            ? `For “${word.token}” this router selects ${rA} and ${rB}. The other six groups stay available for the next token.`
            : `For “${word.token}” every part of the dense feed-forward layer runs. The eight rooms here stand for eight slices of that one layer.`}
        </p>
      </div>
    </section>
  );
}
