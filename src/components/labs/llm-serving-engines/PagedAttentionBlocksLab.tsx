import { useId, useState } from 'react';

type AllocMode = 'rigid' | 'paged';

interface UserSpec {
  readonly id: number;
  readonly tag: string;
  readonly color: string;
  readonly rigidUsed: number;
  readonly pagedSlots: readonly number[];
}

const TOTAL_LOCKERS = 24;
const COLS = 8;
const MAX_RIGID_USERS = 3;

// 9 users fill 23/24 lockers (96%) in vLLM Paged mode vs. max 3 users (29% useful) in Old Rigid mode.
const USERS: readonly UserSpec[] = [
  { id: 1, tag: 'U1', color: 'var(--color-domain-1)', rigidUsed: 2, pagedSlots: [0, 1] },
  { id: 2, tag: 'U2', color: 'var(--color-domain-8)', rigidUsed: 3, pagedSlots: [2, 8, 9] },
  { id: 3, tag: 'U3', color: 'var(--color-domain-4)', rigidUsed: 2, pagedSlots: [3, 16] },
  { id: 4, tag: 'U4', color: 'var(--color-domain-7)', rigidUsed: 3, pagedSlots: [4, 5, 11] },
  { id: 5, tag: 'U5', color: 'var(--color-domain-5)', rigidUsed: 3, pagedSlots: [6, 12, 17] },
  { id: 6, tag: 'U6', color: 'var(--color-domain-3)', rigidUsed: 2, pagedSlots: [7, 13] },
  { id: 7, tag: 'U7', color: 'var(--color-domain-2)', rigidUsed: 3, pagedSlots: [14, 15, 18] },
  { id: 8, tag: 'U8', color: 'var(--color-domain-1)', rigidUsed: 2, pagedSlots: [19, 20] },
  { id: 9, tag: 'U9', color: 'var(--color-domain-4)', rigidUsed: 3, pagedSlots: [21, 22, 23] },
];

type SlotState = { kind: 'empty' } | { kind: 'used'; user: UserSpec } | { kind: 'wasted'; user: UserSpec };

export function PagedAttentionBlocksLab() {
  const [mode, setMode] = useState<AllocMode>('rigid');
  const [requested, setRequested] = useState<number>(3);
  const hatchId = useId();

  const activeUsers = mode === 'rigid' ? USERS.slice(0, Math.min(requested, MAX_RIGID_USERS)) : USERS.slice(0, requested);
  const queuedUsers = mode === 'rigid' && requested > MAX_RIGID_USERS ? USERS.slice(MAX_RIGID_USERS, requested) : [];

  const slots: SlotState[] = Array.from({ length: TOTAL_LOCKERS }, () => ({ kind: 'empty' }));
  if (mode === 'rigid') {
    activeUsers.forEach((user, rowIdx) => {
      for (let col = 0; col < COLS; col++) {
        slots[rowIdx * COLS + col] = col < user.rigidUsed ? { kind: 'used', user } : { kind: 'wasted', user };
      }
    });
  } else {
    activeUsers.forEach((user) => {
      user.pagedSlots.forEach((idx) => {
        slots[idx] = { kind: 'used', user };
      });
    });
  }

  const usedCount = slots.filter((s) => s.kind === 'used').length;
  const wastedCount = slots.filter((s) => s.kind === 'wasted').length;
  const vramUsedPct = Math.round((usedCount / TOTAL_LOCKERS) * 100);
  const wastedPct = Math.round((wastedCount / TOTAL_LOCKERS) * 100);
  const maxReached = requested >= USERS.length;

  const caption =
    mode === 'rigid'
      ? queuedUsers.length > 0
        ? `Queue full! All 3 rigid 8-locker boxes are locked (${wastedPct}% wasted empty gaps), trapping ${queuedUsers.map((u) => u.tag).join(', ')} outside. Flip to vLLM Paged Lockers!`
        : requested === MAX_RIGID_USERS
          ? `3 users already filled all 3 rigid rows with ${wastedCount} red-hatched wasted lockers. Tap "+ Add User" to hit the wall!`
          : `${activeUsers.length} user${activeUsers.length === 1 ? '' : 's'} locked ${activeUsers.length * COLS} lockers just in case. Tap "+ Add User" to watch rigid boxes run out at 3.`
      : requested === USERS.length
        ? `All 9 users fit inside the exact same 24 lockers (${vramUsedPct}% useful VRAM, 0% reserved waste) by snapping small 2-to-3 locker pages anywhere open.`
        : `vLLM PagedAttention packed ${activeUsers.length} users with zero wasted reservations (${TOTAL_LOCKERS - usedCount} open lockers left). Tap "+ Add User" up to 9!`;

  return (
    <section
      aria-label="vLLM PagedAttention Locker Wall Interactive Lab"
      className="not-prose my-7 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]"
    >
      {/* Top Bar + 2 Scannable Numbers */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-4 py-3 sm:px-5">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: GPU Memory Locker Wall
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4 font-mono text-xs tabular-nums">
          <span className="text-[var(--color-text-muted)]">
            Users Fitting:{' '}
            <strong className="text-sm" style={{ color: queuedUsers.length > 0 ? 'var(--color-domain-6)' : 'var(--color-domain-4)' }}>
              {activeUsers.length}
            </strong>
            <span className="text-[var(--color-text-subtle)]">/{mode === 'rigid' ? MAX_RIGID_USERS : USERS.length} max</span>
          </span>
          <span className="text-[var(--color-text-muted)]">
            VRAM Used:{' '}
            <strong className="text-sm" style={{ color: mode === 'rigid' ? 'var(--color-domain-5)' : 'var(--color-domain-4)' }}>
              {vramUsedPct}%
            </strong>
          </span>
        </div>
      </div>

      <div className="px-4 pb-3 pt-3.5 sm:px-5">
        <p className="mb-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Try it:</strong> Tap{' '}
          <span className="font-mono text-[var(--color-text)]">&ldquo;+ Add User&rdquo;</span> (and flip{' '}
          <span className="font-mono text-[var(--color-text)]">Old Rigid Boxes</span> vs.{' '}
          <span className="font-mono text-[var(--color-accent-text)]">vLLM Paged Lockers</span>) to see why rigid memory reservations fill up at 3 users while PagedAttention fits 9.
        </p>

        {/* Only 2 Clean Controls: Mode Toggle + Add/Reset */}
        <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
          <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5" role="group" aria-label="Memory allocation mode">
            {([
              { id: 'rigid', label: 'Old Rigid Boxes' },
              { id: 'paged', label: 'vLLM Paged Lockers' },
            ] as const).map((opt) => (
              <button
                key={opt.id}
                type="button"
                aria-pressed={mode === opt.id}
                onClick={() => setMode(opt.id)}
                className={`min-h-[34px] cursor-pointer rounded-[6px] px-3 py-1 text-xs font-semibold transition-colors focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  mode === opt.id ? 'bg-[var(--color-accent)] text-white' : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={maxReached}
              onClick={() => setRequested((n) => Math.min(USERS.length, n + 1))}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-domain-4)] bg-[var(--color-domain-4)] px-3.5 py-1 text-xs font-semibold text-white transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              {maxReached ? 'Max 9 Users' : '+ Add User'}
            </button>
            <button
              type="button"
              onClick={() => setRequested(1)}
              className="min-h-[34px] cursor-pointer rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-3 py-1 text-xs font-medium text-[var(--color-text-muted)] transition-colors hover:border-[var(--color-accent)] hover:text-[var(--color-text)] focus-visible:outline-[2px] focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
            >
              Reset
            </button>
          </div>
        </div>

        {/* Big Illustrated Storage Locker Wall SVG */}
        <svg
          viewBox="0 0 720 220"
          className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]"
          role="img"
          aria-label={`GPU storage locker wall with 24 numbered KV slots in ${mode === 'rigid' ? 'Old Rigid Boxes' : 'vLLM Paged Lockers'} mode: ${activeUsers.length} users active, ${queuedUsers.length} waiting, ${vramUsedPct}% useful VRAM used.`}
        >
          <defs>
            <pattern id={hatchId} width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="8" stroke="var(--color-domain-6)" strokeWidth="2.4" strokeOpacity="0.58" />
            </pattern>
          </defs>

          {/* Steel Locker Cabinet Frame */}
          <rect x="14" y="12" width="562" height="196" rx="11" fill="var(--color-bg-subtle)" stroke="var(--color-border)" strokeWidth="1.4" />
          <path d="M 14 36 H 576" stroke="var(--color-border-subtle)" strokeWidth="1" />
          <text x="28" y="28" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-text-muted)">
            GPU VRAM LOCKER WALL · 24 SLOTS
          </text>
          <text x="562" y="28" textAnchor="end" fontSize="10" fontWeight="600" fontFamily="var(--font-mono)" fill={mode === 'rigid' ? 'var(--color-domain-6)' : 'var(--color-domain-4)'}>
            {mode === 'rigid' ? `WASTED: ${wastedCount}/24` : '0% RESERVED WASTE'}
          </text>

          {/* Rigid 8-Locker Row Enclosures (Old Rigid Mode Only) */}
          {mode === 'rigid' &&
            activeUsers.map((user, rowIdx) => (
              <rect
                key={`row-box-${user.id}`}
                x="23"
                y={43 + rowIdx * 53}
                width="541"
                height="48"
                rx="8"
                fill="none"
                stroke="var(--color-domain-6)"
                strokeWidth="1.5"
                strokeDasharray="5 3"
                opacity="0.7"
              />
            ))}

          {/* 24 Physical Numbered Lockers (3 rows x 8 columns) */}
          {slots.map((slot, idx) => {
            const x = 29 + (idx % COLS) * 67;
            const y = 47 + Math.floor(idx / COLS) * 53;
            const isUsed = slot.kind === 'used';
            const isWasted = slot.kind === 'wasted';
            const fill = isUsed
              ? `color-mix(in srgb, ${slot.user.color} 86%, #14110f)`
              : isWasted
                ? `url(#${hatchId})`
                : 'var(--color-bg-elevated)';
            const stroke = isUsed ? slot.user.color : isWasted ? 'var(--color-domain-6)' : 'var(--color-border)';

            return (
              <g key={idx} className="motion-safe:transition-opacity motion-safe:duration-200">
                <rect x={x} y={y} width="60" height="40" rx="6" fill={fill} stroke={stroke} strokeWidth={isUsed ? 1.6 : 1.1} />
                <line x1={x + 46} y1={y + 7} x2={x + 54} y2={y + 7} stroke={isUsed ? '#ffffff' : 'var(--color-border)'} strokeOpacity={isUsed ? 0.55 : 0.8} strokeWidth="1.2" strokeLinecap="round" />
                <line x1={x + 46} y1={y + 10.5} x2={x + 54} y2={y + 10.5} stroke={isUsed ? '#ffffff' : 'var(--color-border)'} strokeOpacity={isUsed ? 0.55 : 0.8} strokeWidth="1.2" strokeLinecap="round" />
                <line x1={x + 54} y1={y + 18} x2={x + 54} y2={y + 29} stroke={isUsed ? '#ffffff' : 'var(--color-text-subtle)'} strokeOpacity={isUsed ? 0.7 : 0.55} strokeWidth="1.6" strokeLinecap="round" />
                <text x={x + 6} y={y + 12} fontSize="8" fontFamily="var(--font-mono)" fill={isUsed ? '#ffffff' : 'var(--color-text-subtle)'} opacity={isUsed ? 0.85 : 0.8}>
                  #{idx + 1}
                </text>
                {isUsed && (
                  <text x={x + 26} y={y + 30} textAnchor="middle" fontSize="12.5" fontWeight="800" fontFamily="var(--font-mono)" fill="#ffffff">
                    {slot.user.tag}
                  </text>
                )}
                {isWasted && (
                  <text x={x + 27} y={y + 30} textAnchor="middle" fontSize="8.5" fontWeight="800" fontFamily="var(--font-mono)" fill="var(--color-domain-6)">
                    WASTE
                  </text>
                )}
              </g>
            );
          })}

          {/* Fixed Incoming Queue Dock (Zero Layout Shift) */}
          <rect
            x="588"
            y="12"
            width="118"
            height="196"
            rx="11"
            fill={queuedUsers.length > 0 ? 'color-mix(in srgb, var(--color-domain-6) 11%, var(--color-bg-subtle))' : 'var(--color-bg-subtle)'}
            stroke={queuedUsers.length > 0 ? 'var(--color-domain-6)' : 'var(--color-border)'}
            strokeWidth={queuedUsers.length > 0 ? 1.8 : 1.3}
          />
          <text x="647" y="31" textAnchor="middle" fontSize="10" fontWeight="700" fontFamily="var(--font-mono)" fill={queuedUsers.length > 0 ? 'var(--color-domain-6)' : 'var(--color-text-subtle)'}>
            {queuedUsers.length > 0 ? 'QUEUE FULL!' : 'QUEUE'}
          </text>
          <path d="M 596 40 H 698" stroke="var(--color-border-subtle)" strokeWidth="1" />

          {queuedUsers.length === 0 ? (
            <g>
              <circle cx="647" cy="108" r="22" fill="color-mix(in srgb, var(--color-domain-4) 16%, var(--color-bg))" stroke="var(--color-domain-4)" strokeWidth="1.6" />
              <path d="M 638 108 L 644 114 L 657 101" fill="none" stroke="var(--color-domain-4)" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
              <text x="647" y="148" textAnchor="middle" fontSize="10.5" fontWeight="700" fontFamily="var(--font-mono)" fill="var(--color-domain-4)">
                0 WAITING
              </text>
              <text x="647" y="166" textAnchor="middle" fontSize="9.5" fill="var(--color-text-subtle)">
                {mode === 'rigid' ? '3 rigid boxes' : `${TOTAL_LOCKERS - usedCount} open slots`}
              </text>
            </g>
          ) : (
            <g>
              <text x="647" y="59" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="var(--color-domain-6)">
                {queuedUsers.length} blocked user{queuedUsers.length === 1 ? '' : 's'}
              </text>
              {queuedUsers.map((u, idx) => {
                const qx = 602 + (idx % 2) * 48;
                const qy = 74 + Math.floor(idx / 2) * 36;
                return (
                  <g key={`q-${u.id}`}>
                    <rect x={qx} y={qy} width="42" height="28" rx="6" fill="var(--color-domain-6)" />
                    <text x={qx + 21} y={qy + 18} textAnchor="middle" fontSize="11" fontWeight="800" fontFamily="var(--font-mono)" fill="#ffffff">
                      {u.tag}
                    </text>
                  </g>
                );
              })}
            </g>
          )}
        </svg>
      </div>

      {/* Fixed-Height Dynamic 1-Line Caption (CLS = 0) */}
      <div className="flex min-h-[48px] items-center border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 sm:px-5">
        <p aria-live="polite" className="text-xs leading-relaxed text-[var(--color-text-muted)]">
          {caption}
        </p>
      </div>
    </section>
  );
}
