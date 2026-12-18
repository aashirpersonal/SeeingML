import { useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

const COUNT = 24;
const RESERVED = 8;
const NEEDS = [2, 3, 2, 3, 3, 2, 3, 2, 3] as const;
type Request = { id: number; pages: number[] };

function label(id: number) {
  return String.fromCharCode(65 + id);
}

function tint(id: number) {
  return `var(--color-domain-${1 + (id % 9)})`;
}

// A free list with a stride coprime to COUNT makes scattered blocks visible.
// A freed page can be used by the next user without relocating other requests.
function appendRequest(requests: Request[]) {
  const id = NEEDS.findIndex((_, i) => requests.every((user) => user.id !== i));
  if (id < 0) return requests;
  const busy = new Set(requests.flatMap((request) => request.pages));
  const pages = Array.from({ length: COUNT }, (_, i) => (i * 7) % COUNT)
    .filter((i) => !busy.has(i))
    .slice(0, NEEDS[id]);
  if (pages.length < NEEDS[id]) return requests;
  return [...requests, { id, pages }];
}

function firstThree() {
  return appendRequest(appendRequest(appendRequest([])));
}

export function PagedAttentionBlocksLab() {
  const [requests, setRequests] = useState<Request[]>(firstThree);
  const [paged, setPaged] = useState(false);
  const active = paged ? requests : requests.slice(0, COUNT / RESERVED);
  const queued = requests.slice(active.length);
  const used = active.reduce((total, user) => total + user.pages.length, 0);
  const held = paged ? 0 : active.length * RESERVED - used;
  const free = COUNT - used - held;

  return (
    <section className={s.frame} aria-label="Paged attention block allocation">
      <div className={s.heading}>Who gets the next block?</div>
      <div className={s.stage}>
        <div className={s.row} role="group" aria-label="Cache allocation">
          <button type="button" className={s.option} aria-pressed={!paged} onClick={() => setPaged(false)}>
            Reserve 8 per user
          </button>
          <button type="button" className={s.option} aria-pressed={paged} onClick={() => setPaged(true)}>
            Paged allocation
          </button>
        </div>
        <div className={s.row}>
          <button
            type="button"
            className={s.option}
            onClick={() => setRequests(appendRequest)}
            disabled={requests.length === NEEDS.length}
          >
            Add user
          </button>
          <button
            type="button"
            className={s.option}
            onClick={() => {
              setPaged(false);
              setRequests(firstThree());
            }}
          >
            Reset
          </button>
          <span className={s.note}>
            {active.length} active · {queued.length} queued
          </span>
        </div>
        <div
          className="grid grid-cols-8 gap-1 sm:gap-2"
          role="img"
          aria-label={`${used} used blocks, ${held} reserved but idle, ${free} free in a 24-block pool.`}
        >
          {Array.from({ length: COUNT }, (_, i) => {
            const user = paged
              ? active.find((request) => request.pages.includes(i))
              : active[Math.floor(i / RESERVED)];
            const idle = user && !paged && i % RESERVED >= user.pages.length;
            const color = user ? tint(user.id) : 'var(--color-border)';
            return (
              <span
                key={i}
                style={{
                  borderColor: color,
                  backgroundColor:
                    !user || idle ? 'var(--color-bg)' : `color-mix(in srgb, ${color} 25%, var(--color-bg))`,
                }}
                className={
                  'grid h-10 sm:h-14 place-items-center rounded-md border font-mono text-xs sm:text-sm ' +
                  (idle ? 'border-dashed' : 'font-semibold')
                }
              >
                {user ? label(user.id) + (idle ? '·' : '') : '+'}
              </span>
            );
          })}
        </div>
        <p className={s.note}>
          A letter marks a used block. A dotted letter marks an empty reservation. A plus marks space any user
          can take.
        </p>
        <div className="grid grid-cols-3 gap-2">
          {[
            [used, 'Used'],
            [held, 'Held empty'],
            [free, 'Free'],
          ].map(([value, name]) => (
            <div key={name}>
              <div className={s.metric}>{value}</div>
              <span className={s.note}>{name}</span>
            </div>
          ))}
        </div>
        <div className={s.row} role="group" aria-label="Release a request and return its blocks">
          {requests.map((user) => {
            const waiting = queued.includes(user);
            return (
              <button
                key={user.id}
                type="button"
                className={s.option}
                style={{ borderColor: tint(user.id) }}
                onClick={() => setRequests(requests.filter((entry) => entry !== user))}
              >
                {waiting ? 'Cancel' : 'Release'} {label(user.id)} · {user.pages.length} blocks
              </button>
            );
          })}
        </div>
        <p className={s.note}>
          Nine sample requests need two or three blocks each. Switching compares the same queue under two
          allocation rules. Each block may contain several tokens.
        </p>
      </div>
      <p aria-live="polite" className={s.caption}>
        {queued.length
          ? `${queued.map((u) => label(u.id)).join(', ')} waiting. ${held} empty blocks belong to active users. Try paged allocation to make them available.`
          : paged
            ? `${used} blocks in use. Release a user, add another and follow the scattered blocks. They need no adjacent space.`
            : `${free} unreserved blocks remain. Add a request to see when the queue starts.`}
      </p>
    </section>
  );
}
