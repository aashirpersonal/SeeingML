import { useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

const streams = [
  [1, 2, 1, 2, 1, 3, 1, 2, 1, 2, 1, 4, 1, 2, 1, 2],
  [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8],
];
function replay(sequence: number[], capacity: number) {
  let cache: number[] = [];
  return sequence.map((expert) => {
    const hit = cache.includes(expert);
    const removed = !hit && cache.length === capacity ? cache[capacity - 1] : null;
    cache = [expert, ...cache.filter((x) => x !== expert)].slice(0, capacity);
    return { expert, cache, hit, removed };
  });
}

export function ZipfianHotExpertCacheLab() {
  const [pattern, setPattern] = useState(0);
  const [vram, setVram] = useState(8);
  const [ram, setRam] = useState(32);
  const [step, setStep] = useState(8);
  const slots = Math.min(8, Math.floor((vram - 4) / 2));
  const events = replay(streams[pattern], slots);
  const current = events[step - 1];
  const hits = events.slice(0, step).filter((e) => e.hit).length;
  const deficit = Math.max(0, 16 - (ram - 4));
  return (
    <section aria-label="Expert cache replay" className={s.frame}>
      <div className={s.heading}>Will the next expert be in memory?</div>
      <div className={s.stage}>
        <p className={s.note}>
          Two scripted request streams. Eight 2 GiB groups have a full host copy. Other work needs 4 GiB on
          each device. Every miss replaces the least recently used group once the GPU slots fill.
        </p>
        <div className={s.row}>
          {['Repeated pair', 'Cyclic scan'].map((label, i) => (
            <button
              key={label}
              type="button"
              className={s.option}
              aria-pressed={i === pattern}
              onClick={() => setPattern(i)}
            >
              {label}
            </button>
          ))}
        </div>
        <div className={s.row}>
          GPU{' '}
          {[8, 12, 16, 24].map((n) => (
            <button
              type="button"
              key={n}
              className={s.option}
              aria-pressed={n === vram}
              onClick={() => setVram(n)}
            >
              {n} GiB
            </button>
          ))}
        </div>
        <div className={s.row}>
          RAM{' '}
          {[16, 32].map((n) => (
            <button
              type="button"
              key={n}
              className={s.option}
              aria-pressed={n === ram}
              onClick={() => setRam(n)}
            >
              {n} GiB
            </button>
          ))}
        </div>
        <div>
          <p className={s.note}>Choose a request · ✓ hit · ↓ fetch</p>
          <div className="my-2 grid grid-cols-8 gap-1 sm:grid-cols-16">
            {events.map((e, i) => (
              <button
                type="button"
                className={
                  'min-h-14 rounded-md border text-center font-mono text-xs aria-pressed:outline-2 aria-pressed:outline-[var(--color-accent)] ' +
                  (i >= step
                    ? 'border-[var(--color-border)]'
                    : e.hit
                      ? 'border-[var(--color-domain-4)] bg-[var(--color-domain-4)]/15'
                      : 'border-[var(--color-domain-5)] bg-[var(--color-domain-5)]/15')
                }
                aria-label={'Request ' + (i + 1) + ', group ' + e.expert}
                aria-pressed={i + 1 === step}
                key={i}
                onClick={() => setStep(i + 1)}
              >
                {e.expert}
                <br />
                {i >= step ? '·' : e.hit ? '✓' : '↓'}
              </button>
            ))}
          </div>
          <p className={s.note}>GPU slots · most recently used first</p>
          <div className="mt-2 grid grid-cols-4 gap-2 sm:grid-cols-8">
            {Array.from({ length: slots }, (_, i) => (
              <div
                key={i}
                className="rounded-lg border border-[var(--color-domain-1)] bg-[var(--color-domain-1)]/10 p-3 text-center font-mono"
              >
                {current.cache[i] ?? '·'}
              </div>
            ))}
          </div>
        </div>
        <div className={s.row}>
          <button type="button" className={s.option} onClick={() => setStep(1)}>
            Restart
          </button>
          <button type="button" className={s.option} disabled={step === 16} onClick={() => setStep(step + 1)}>
            Next
          </button>
          <button type="button" className={s.option} onClick={() => setStep(16)}>
            Finish
          </button>
        </div>
        <p className={s.note}>
          {deficit
            ? 'Host budget short by ' +
              deficit +
              ' GiB. The abstract request replay still works, but this placement requires more RAM.'
            : 'The host copy fits. Each cold fetch adds traffic beyond the GPU.'}
        </p>
      </div>
      <p className={s.caption} aria-live="polite">
        Request {step} · Group {current.expert} {current.hit ? 'was present' : 'was fetched'}
        {current.removed ? ' and displaced group ' + current.removed : ''}.{' '}
        <strong>
          {hits} hits in {step} requests
        </strong>{' '}
        from a cold start.
      </p>
    </section>
  );
}
