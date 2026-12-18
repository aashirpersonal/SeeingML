import { useId, useState } from 'react';
import { deskBudget, GUIDE_REFERENCE_MODELS, guideStyle as s } from '@lib/data/localLlmGuideData';

const model = GUIDE_REFERENCE_MODELS[1];
const budget = 23;
const fixed = deskBudget(model, true, 0).total;
const limit = Math.floor(((budget - fixed) * 2 ** 20) / model.kvKiB);
const format = (n: number) => n.toLocaleString('en-US');
const scale = (n: number) => (n / 30) * 100 + '%';

export function StickyNoteKvGrowthLab() {
  const [length, setLength] = useState(8192);
  const [cache, setCache] = useState(true);
  const id = useId();
  const { kv, total } = deskBudget(model, true, cache ? length : 0);
  const over = total > budget;
  const room = Math.abs(total - budget);
  const diff = room < 0.01 ? (room * 1024).toFixed(2) + ' MiB' : room.toFixed(2) + ' GiB';
  const n = cache ? Math.ceil(length / 1024) : 0;
  return (
    <section className={s.frame + ' @container'} aria-label="KV cache and memory limit">
      <div className="grid @min-[43rem]:grid-cols-2">
        <div className="min-w-0 @min-[43rem]:row-span-3 @min-[43rem]:grid @min-[43rem]:grid-rows-subgrid">
          <div className={s.heading}>Qwen3-32B · One sequence on a 24 GiB GPU</div>
          <div className={s.stage}>
            <div className="flex items-end justify-between gap-3">
              <label htmlFor={id} className={s.note}>
                Tokens held, including reply
              </label>
              <span className={s.metric}>{format(length)}</span>
            </div>
            <input
              type="range"
              className={s.slider}
              id={id}
              min={1}
              max={32768}
              value={length}
              onChange={(e) => setLength(+e.target.value)}
            />
            <div className={s.row}>
              {[8192, 16384, 32768].map((v) => (
                <button
                  key={v}
                  type="button"
                  aria-pressed={v === length}
                  className={s.option}
                  onClick={() => setLength(v)}
                >
                  {v / 1024}K
                </button>
              ))}
              <button
                type="button"
                className={s.option}
                aria-pressed={cache}
                onClick={() => setCache(!cache)}
              >
                KV cache {cache ? 'on' : 'off'}
              </button>
            </div>
            <div className="grid grid-cols-[1fr_1.2fr] items-end gap-4 border-b-4 border-[var(--color-border)] text-center">
              <div className="rounded-t-xl border border-[var(--color-domain-1)] bg-[var(--color-domain-1)]/10 px-2 py-6">
                <span className={s.note}>Weights</span>
                <div className="font-semibold">19.9 GiB</div>
              </div>
              <div className="relative h-36">
                <div className={s.note}>
                  {cache ? kv.toFixed(3) + ' GiB saved states' : 'Recompute the prefix'}
                </div>
                <div
                  aria-hidden="true"
                  className="absolute bottom-0 grid w-full grid-cols-2 gap-x-2"
                >
                  {[0, 1].map((col) => (
                    <div key={col} className="relative h-28">
                      {Array.from({ length: Math.min(16, Math.max(0, n - col * 16)) }, (_, j) => {
                        const i = 16 * col + j;
                        const exceeds = Math.min(length, (i + 1) * 1024) > limit;
                        return (
                          <div
                            className={
                              'absolute h-[6px] rounded-sm ' +
                              (exceeds
                                ? 'bg-[var(--color-domain-6)]'
                                : 'bg-[var(--color-domain-8)]')
                            }
                            style={{
                              bottom: j * 7,
                              width: Math.min(100, ((length - i * 1024) * 100) / 1024) + '%',
                            }}
                            key={i}
                          />
                        );
                      })}
                    </div>
                  ))}
                </div>
              </div>
            </div>
            <p className={s.note}>
              Each full slip holds 1,024 tokens (256 MiB). The line below marks usable memory after
              a 1 GiB system reserve.
            </p>
            <div className={s.track} aria-hidden="true">
              <div
                style={{ width: scale(model.packedGiB) }}
                className="rounded-l bg-[var(--color-domain-1)]"
              />
              <div style={{ width: scale(0.5) }} className="bg-[var(--color-text-muted)]" />
              <div
                style={{ width: scale(Math.min(kv, budget - fixed)) }}
                className="bg-[var(--color-domain-8)]"
              />
              <div
                style={{ width: scale(Math.max(0, total - budget)) }}
                className="bg-[var(--color-domain-6)]"
              />
              <div
                className="absolute -inset-y-2 border-l-2 border-dashed border-[var(--color-text)]"
                style={{ left: scale(budget) }}
              />
            </div>
            <div className="relative flex justify-between text-xs font-mono">
              <span>0</span>
              <span style={{ left: scale(budget) }} className="absolute -translate-x-full">
                23 GiB usable
              </span>
              <span>30 GiB</span>
            </div>
            <div className={s.row}>
              <button
                className={s.option}
                type="button"
                onClick={() => {
                  setLength(limit);
                  setCache(true);
                }}
              >
                Last token within budget
              </button>
              <button
                className={s.option}
                type="button"
                onClick={() => {
                  setLength(limit + 1);
                  setCache(true);
                }}
              >
                Add one more
              </button>
            </div>
          </div>
          <p className={s.caption + ' tabular-nums min-h-[6rem]'} aria-live="polite">
            {cache ? (
              <>
                <strong>{over ? 'Over budget' : 'Within budget'}</strong> ·{' '}
                {total.toFixed(room < 0.01 ? 5 : 2)} GiB including 0.5 GiB runtime. {diff}{' '}
                {over ? 'over the limit.' : 'left.'} This assumes no padding or extra buffers.
              </>
            ) : (
              'No stored history. In this example the model must process the prefix again on each step. Temporary workspace still matters.'
            )}
          </p>
        </div>
        <WindowExperiment />
      </div>
    </section>
  );
}

// The window exercise deliberately uses separate state from the GPU arithmetic.
const width = 12;
const end = 24;
const facts = [
  [1, 'Blue'],
  [4, 'Tuesday'],
  [9, 'Paris'],
] as const;
const range = Array.from({ length: width }, (_, i) => i);

function WindowExperiment() {
  const [position, setPosition] = useState(width);
  const [pin, setPin] = useState(1);
  const [correct, setCorrect] = useState<boolean | null>(null);
  const fact = facts.find(([index]) => index === pin)![1];
  const first = position - width + 1;
  const visible = first <= pin;

  function go(to: number, prediction?: boolean) {
    setPosition(to);
    const canRead = to - width + 1 <= pin;
    setCorrect(prediction === undefined ? null : prediction === canRead);
  }

  function tile(token: number, active: boolean) {
    const marked = token === pin;
    const color = marked
      ? 'border-[var(--color-accent)] bg-[var(--color-accent)]/20 font-bold text-[var(--color-accent-text)]'
      : active
        ? 'border-[var(--color-border)] bg-[var(--color-bg-elevated)]'
        : 'border-transparent text-[var(--color-text-muted)]';
    return (
      <span
        key={token}
        className={
          'flex h-8 items-center justify-center rounded border font-mono text-[11px] sm:text-sm ' +
          color
        }
      >
        {token > position ? '·' : token}
      </span>
    );
  }

  return (
    <div
      role="group"
      aria-label="Sliding attention window"
      className="min-w-0 border-[var(--color-border)] border-t @min-[43rem]:row-span-3 @min-[43rem]:grid @min-[43rem]:grid-rows-subgrid @min-[43rem]:border-l @min-[43rem]:border-t-0"
    >
      <div className={s.heading}>When does a clue leave the window?</div>
      <div className={s.stage}>
        <p>
          This separate example keeps the last 12 tokens in view. Select a clue to start at step 12.
        </p>
        <div className={s.row}>
          {facts.map(([n, word]) => (
            <button
              type="button"
              className={s.option + ' px-2'}
              aria-pressed={n === pin}
              key={n}
              onClick={() => {
                setPin(n);
                go(width);
              }}
            >
              {n} · {word}
            </button>
          ))}
        </div>
        <div className="space-y-2 tabular-nums" aria-hidden="true">
          <div className="flex justify-between text-xs">
            <span>Full history</span>
            <span>1 – {position}</span>
          </div>
          <div className="grid grid-cols-12 gap-px sm:gap-1">
            {Array.from({ length: end }, (_, i) => tile(i + 1, i < position))}
          </div>
          <div className="flex justify-between pt-1 text-xs">
            <span>Sliding window</span>
            <span>
              {first} – {position}
            </span>
          </div>
          <div className="grid grid-cols-12 gap-px rounded bg-[var(--color-accent)]/10 py-1 sm:gap-1">
            {range.map((i) => tile(first + i, true))}
          </div>
        </div>
        <label className="block text-xs font-semibold">
          Tokens processed · {position}
          <input
            type="range"
            className={s.slider + ' block'}
            min={width}
            max={end}
            value={position}
            onChange={(e) => go(+e.target.value)}
          />
        </label>
        <div className={s.row}>
          <button
            type="button"
            className={s.option}
            onClick={() => go(position + 1)}
            disabled={position === end}
          >
            +1 token
          </button>
          <button
            type="button"
            className={s.option}
            onClick={() => go(end)}
            disabled={position === end}
          >
            Fill
          </button>
          <button
            type="button"
            className={s.option}
            onClick={() => {
              setPin(1);
              go(width);
            }}
          >
            Reset
          </button>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm">Will the next token see the clue?</span>
          <div className={s.row}>
            {[true, false].map((choice) => (
              <button
                type="button"
                key={String(choice)}
                className={s.option}
                disabled={position === end}
                onClick={() => go(position + 1, choice)}
              >
                {choice ? 'Yes' : 'No'}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div className={s.caption + ' tabular-nums'} role="status">
        <div className="grid font-semibold">
          <span aria-hidden="true" className="invisible col-start-1 row-start-1">
            Check again · Tuesday evicted
          </span>
          <span className="col-start-1 row-start-1">
            {correct === null ? 'Token ' + pin : correct ? 'Correct' : 'Check again'} · {fact}{' '}
            {visible ? 'in view' : 'evicted'}
          </span>
        </div>
        <div className="grid">
          <span aria-hidden="true" className="invisible col-start-1 row-start-1">
            Full attention sees 1–24. This window sees 13–24. The clue at 9 drops out at step 21.
          </span>
          <span className="col-start-1 row-start-1">
            Full attention sees 1–{position}. This window sees {first}–{position}. The clue at {pin}{' '}
            drops out at step {pin + width}.
          </span>
        </div>
      </div>
    </div>
  );
}
