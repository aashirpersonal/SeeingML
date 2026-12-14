import { useEffect, useId, useState } from 'react';

type Mode = 'static' | 'continuous';

interface Segment {
  readonly id: string;
  readonly label: string;
  readonly start: number;
  readonly len: number;
  readonly kind: 'user' | 'waste';
  readonly color?: string;
}

const STATIC_LANES: readonly { name: string; segments: readonly Segment[] }[] = [
  {
    name: 'Lane 1',
    segments: [
      { id: 'sa', label: 'User A', start: 0, len: 3, kind: 'user', color: 'var(--color-domain-1)' },
      { id: 'sw1', label: 'WASTED', start: 3, len: 7, kind: 'waste' },
      { id: 'sd', label: 'User D', start: 10, len: 7, kind: 'user', color: 'var(--color-domain-4)' },
    ],
  },
  {
    name: 'Lane 2',
    segments: [
      { id: 'sb', label: 'User B (long)', start: 0, len: 10, kind: 'user', color: 'var(--color-domain-5)' },
      { id: 'se', label: 'User E', start: 10, len: 4, kind: 'user', color: 'var(--color-domain-7)' },
      { id: 'sw2', label: 'WASTE', start: 14, len: 3, kind: 'waste' },
    ],
  },
  {
    name: 'Lane 3',
    segments: [
      { id: 'sc', label: 'User C', start: 0, len: 5, kind: 'user', color: 'var(--color-domain-3)' },
      { id: 'sw3', label: 'WASTED', start: 5, len: 5, kind: 'waste' },
      { id: 'sw4', label: 'IDLE LANE', start: 10, len: 7, kind: 'waste' },
    ],
  },
];

const CONTINUOUS_LANES: readonly { name: string; segments: readonly Segment[] }[] = [
  {
    name: 'Lane 1',
    segments: [
      { id: 'ca', label: 'User A', start: 0, len: 3, kind: 'user', color: 'var(--color-domain-1)' },
      { id: 'cd', label: 'User D', start: 3, len: 7, kind: 'user', color: 'var(--color-domain-4)' },
    ],
  },
  {
    name: 'Lane 2',
    segments: [
      { id: 'cb', label: 'User B (long)', start: 0, len: 10, kind: 'user', color: 'var(--color-domain-5)' },
    ],
  },
  {
    name: 'Lane 3',
    segments: [
      { id: 'cc', label: 'User C', start: 0, len: 5, kind: 'user', color: 'var(--color-domain-3)' },
      { id: 'ce', label: 'User E', start: 5, len: 4, kind: 'user', color: 'var(--color-domain-7)' },
    ],
  },
];

const QUEUE_USERS = [
  { id: 'D', label: 'User D', color: 'var(--color-domain-4)', staticStart: 10, contStart: 3 },
  { id: 'E', label: 'User E', color: 'var(--color-domain-7)', staticStart: 10, contStart: 5 },
] as const;

const GRID_X = 192;
const COL_W = 29.5;
const TOTAL_COLS = 17;

export function ContinuousBatchingBeltLab() {
  const [mode, setMode] = useState<Mode>('static');
  const [tick, setTick] = useState<number>(6);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const hatchId = useId();

  const isCont = mode === 'continuous';
  const maxTick = isCont ? 10 : 17;
  const clampedTick = Math.min(tick, maxTick);
  const lanes = isCont ? CONTINUOUS_LANES : STATIC_LANES;
  const waiting = QUEUE_USERS.filter((u) => clampedTick <= (isCont ? u.contStart : u.staticStart));

  useEffect(() => {
    if (!isPlaying) return;
    if (clampedTick >= maxTick) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setInterval(() => {
      setTick((prev) => (prev >= maxTick ? maxTick : prev + 1));
    }, 440);
    return () => window.clearInterval(timer);
  }, [isPlaying, clampedTick, maxTick]);

  const caption = isCont
    ? clampedTick >= 10
      ? 'Done in 10 ticks (1.7x faster): Continuous Batching slotted waiting users immediately with zero red wasted GPU slots.'
      : 'The instant User A finishes at Tick 3, User D drops straight into Lane 1, keeping all 3 GPU lanes busy at 97%.'
    : clampedTick <= 10
      ? 'In Static Batching, Lane 1 turns into red-hatched wasted space after User A finishes while User D sits stuck in the queue.'
      : 'Wave 2 finally starts User D and User E only after User B finishes at Tick 10, stretching the exact same work to 17 ticks.';

  return (
    <section
      aria-label="Static versus Continuous Batching Conveyor Belt Lab"
      className="not-prose my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Batching Conveyor Belt
          </span>
        </div>
        <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
          Tick {clampedTick} / {maxTick}
        </span>
      </div>

      {/* Body */}
      <div className="px-4 pb-3.5 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Flip Static vs. Continuous
          Batching and press Play to see how slotting waiting users immediately erases wasted GPU
          space.
        </p>

        {/* Only 2 Controls: Scheduler Toggle + Play/Step/Reset */}
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap gap-2" role="group" aria-label="Batching scheduler mode">
            <button
              type="button"
              aria-pressed={!isCont}
              onClick={() => { setMode('static'); setIsPlaying(false); setTick(6); }}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                !isCont
                  ? 'border-[var(--color-domain-6)] bg-[var(--color-domain-6)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-6)] hover:text-[var(--color-text)]'
              }`}
            >
              Static Batching
            </button>
            <button
              type="button"
              aria-pressed={isCont}
              onClick={() => { setMode('continuous'); setIsPlaying(false); setTick(6); }}
              className={`min-h-[36px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1.5 text-xs font-semibold transition-colors ${
                isCont
                  ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:border-[var(--color-domain-4)] hover:text-[var(--color-text)]'
              }`}
            >
              Continuous Batching
            </button>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              aria-pressed={isPlaying}
              onClick={() => { if (clampedTick >= maxTick) setTick(1); setIsPlaying((p) => !p); }}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-accent)] bg-[var(--color-accent)] px-3 py-1 font-mono text-xs font-semibold text-white hover:opacity-90"
            >
              {isPlaying ? 'Pause' : clampedTick >= maxTick ? 'Replay' : 'Play'}
            </button>
            <button
              type="button"
              disabled={clampedTick >= maxTick}
              onClick={() => { setIsPlaying(false); setTick((t) => Math.min(maxTick, t + 1)); }}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 font-mono text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)] disabled:cursor-not-allowed disabled:opacity-40"
            >
              Step
            </button>
            <button
              type="button"
              onClick={() => { setIsPlaying(false); setTick(1); }}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 font-mono text-xs font-medium text-[var(--color-text-muted)] hover:border-[var(--color-accent)] hover:text-[var(--color-text)]"
            >
              Reset
            </button>
          </div>
        </div>

        {/* Illustrated Conveyor Belt SVG */}
        <svg
          viewBox="0 0 720 210"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`${isCont ? 'Continuous' : 'Static'} batching conveyor belt at tick ${clampedTick} of ${maxTick} across 3 GPU lanes.`}
        >
          <defs>
            <pattern id={hatchId} width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="8" height="8" fill="color-mix(in srgb, var(--color-domain-6) 15%, var(--color-bg-elevated))" />
              <line x1="0" y1="0" x2="0" y2="8" stroke="var(--color-domain-6)" strokeWidth="2.2" strokeOpacity="0.65" />
            </pattern>
          </defs>

          {/* Left Queue Dock */}
          <rect x="14" y="18" width="112" height="174" rx="12" fill="var(--color-bg-subtle)" stroke={!isCont && waiting.length > 0 ? 'var(--color-domain-6)' : 'var(--color-border)'} strokeWidth={!isCont && waiting.length > 0 ? 1.8 : 1.2} />
          <text x="70" y="38" textAnchor="middle" fontSize="10" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">QUEUE</text>
          {waiting.length === 0 ? (
            <g>
              <rect x="26" y="78" width="88" height="44" rx="10" fill="color-mix(in srgb, var(--color-domain-4) 16%, var(--color-bg))" stroke="var(--color-domain-4)" strokeWidth="1.4" />
              <text x="70" y="98" textAnchor="middle" fontSize="10.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">EMPTY</text>
              <text x="70" y="113" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">All slotted!</text>
            </g>
          ) : (
            waiting.map((u, i) => (
              <g key={u.id}>
                <rect x="24" y={54 + i * 52} width="92" height="40" rx="9" fill={u.color} opacity="0.92" />
                <text x="70" y={73 + i * 52} textAnchor="middle" fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill="#ffffff">{u.label}</text>
                <text x="70" y={87 + i * 52} textAnchor="middle" fontSize="8.5" fontWeight="700" fontFamily="var(--font-mono)" fill="rgba(255,255,255,0.88)">
                  {isCont ? 'ready next!' : 'stuck waiting'}
                </text>
              </g>
            ))
          )}

          {/* Conveyor Belt Frame */}
          <rect x="138" y="18" width="568" height="174" rx="12" fill="var(--color-bg-subtle)" stroke="var(--color-border)" strokeWidth="1.2" />

          {/* Clickable Tick Columns */}
          {Array.from({ length: TOTAL_COLS }, (_, i) => {
            const active = i + 1 === clampedTick;
            return (
              <g key={i} className="cursor-pointer" onClick={() => { setIsPlaying(false); setTick(Math.min(maxTick, i + 1)); }}>
                <line x1={GRID_X + i * COL_W} y1="38" x2={GRID_X + i * COL_W} y2="182" stroke="var(--color-border-subtle)" strokeWidth="1" />
                <text x={GRID_X + i * COL_W + COL_W / 2} y="32" textAnchor="middle" fontSize="8.5" fontWeight={active ? '800' : '500'} fontFamily="var(--font-mono)" fill={active ? 'var(--color-accent-text)' : 'var(--color-text-subtle)'}>
                  T{i + 1}
                </text>
              </g>
            );
          })}

          {/* 3 Conveyor Lanes */}
          {lanes.map((lane, laneIdx) => {
            const y = 46 + laneIdx * 48;
            return (
              <g key={lane.name}>
                <text x="148" y={y + 22} fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">{lane.name}</text>
                <rect x={GRID_X} y={y} width={TOTAL_COLS * COL_W} height="36" rx="8" fill="var(--color-bg)" stroke="var(--color-border-subtle)" strokeWidth="1" />
                {lane.segments.map((seg) => {
                  const fullX = GRID_X + seg.start * COL_W + 2;
                  const fullW = seg.len * COL_W - 4;
                  const visibleTicks = Math.max(0, Math.min(seg.len, clampedTick - seg.start));
                  const liveW = Math.max(0, visibleTicks * COL_W - 4);
                  const isWaste = seg.kind === 'waste';
                  return (
                    <g key={seg.id}>
                      <rect x={fullX} y={y + 4} width={fullW} height="28" rx="7" fill={isWaste ? `url(#${hatchId})` : seg.color} opacity="0.18" />
                      {visibleTicks > 0 && (
                        <>
                          <rect x={fullX} y={y + 4} width={liveW} height="28" rx="7" fill={isWaste ? `url(#${hatchId})` : seg.color} stroke={isWaste ? 'var(--color-domain-6)' : 'none'} strokeWidth={isWaste ? 1.3 : 0} />
                          {liveW >= 22 && (
                            <text x={fullX + liveW / 2} y={y + 22} textAnchor="middle" fontSize="10" fontWeight="800" fontFamily="var(--font-mono)" fill={isWaste ? 'var(--color-domain-6)' : '#ffffff'}>
                              {liveW >= seg.label.length * 7 + 10 ? seg.label : isWaste ? '!' : seg.id.slice(1).toUpperCase()}
                            </text>
                          )}
                        </>
                      )}
                    </g>
                  );
                })}
              </g>
            );
          })}

          {/* Continuous Mode Finish Callout */}
          {isCont && (
            <g>
              <line x1={GRID_X + 10 * COL_W} y1="38" x2={GRID_X + 10 * COL_W} y2="184" stroke="var(--color-domain-4)" strokeWidth="2" strokeDasharray="4 3" />
              <rect x="504" y="84" width="176" height="54" rx="10" fill="color-mix(in srgb, var(--color-domain-4) 14%, var(--color-bg))" stroke="var(--color-domain-4)" strokeWidth="1.4" />
              <text x="592" y="106" textAnchor="middle" fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">ALL DONE AT T10</text>
              <text x="592" y="124" textAnchor="middle" fontSize="9.5" fontWeight="600" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">7 ticks saved (1.7x)</text>
            </g>
          )}

          {/* Playhead */}
          <line x1={GRID_X + clampedTick * COL_W} y1="36" x2={GRID_X + clampedTick * COL_W} y2="186" stroke="var(--color-accent)" strokeWidth="2.2" />
        </svg>

        {/* Just 2 Big Numbers */}
        <div className="mt-3 grid grid-cols-2 gap-3">
          <div className="flex items-baseline justify-between rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <span className="font-mono text-[11px] font-semibold uppercase text-[var(--color-text-muted)]">GPU Busy</span>
            <span className="font-mono text-xl font-extrabold sm:text-2xl" style={{ color: isCont ? 'var(--color-domain-4)' : 'var(--color-domain-6)' }}>
              {isCont ? '97%' : '57%'}
            </span>
          </div>
          <div className="flex items-baseline justify-between rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5">
            <span className="font-mono text-[11px] font-semibold uppercase text-[var(--color-text-muted)]">Total Speed</span>
            <span className="font-mono text-xl font-extrabold sm:text-2xl" style={{ color: isCont ? 'var(--color-domain-4)' : 'var(--color-text)' }}>
              {isCont ? '1.7x' : '1.0x'}
            </span>
          </div>
        </div>
      </div>

      {/* Fixed-Height Caption Bar (CLS = 0) */}
      <div className="flex min-h-[56px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {caption}
        </p>
      </div>
    </section>
  );
}
