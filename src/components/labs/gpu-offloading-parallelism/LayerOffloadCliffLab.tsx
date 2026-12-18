import { useId, useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

const units = 20;
export function LayerOffloadCliffLab() {
  const id = useId();
  const [experts, setExperts] = useState(false);
  const [count, setCount] = useState(10);
  // Equal-cost groups let readers isolate the capacity constraint.
  const group = experts ? 1 : 2;
  const resident = experts ? 4 : 0;
  const base = resident + 2;
  const gpu = base + group * count;
  const host = group * (units - count);
  const end = Math.floor((23 - base) / group);
  const valid = gpu <= 23;
  const gpuRead = resident + group * count * (experts ? 0.1 : 1);
  const cpuRead = host * (experts ? 0.1 : 1);
  const gms = (gpuRead * 2 ** 30) / 1e6 / (1008 * 0.78);
  const cms = (cpuRead * 2 ** 30) / 1e6 / (75 * 0.78);
  return (
    <section className={s.frame} aria-label="Layer offload and capacity">
      <div className={s.heading}>Where does the next group fit?</div>
      <div className={s.stage}>
        <div className={s.row}>
          {['Dense layers', 'Routed experts'].map((name, i) => (
            <button
              type="button"
              key={name}
              aria-pressed={experts === !!i}
              className={s.option}
              onClick={() => setExperts(!!i)}
            >
              {name}
            </button>
          ))}
        </div>
        <p>
          {experts
            ? '20 groups of experts, 1 GiB each. Keep a 4 GiB backbone on the GPU.'
            : '40 GiB of dense weights in 20 equal groups.'}{' '}
          Reserve 2 GiB for cache and buffers on the GPU.
        </p>
        <div className="flex flex-wrap justify-between">
          <label htmlFor={id}>Groups assigned to GPU</label>
          <strong>
            {count} / 20 · {count * 5}%
          </strong>
        </div>
        <input
          type="range"
          className={s.slider}
          id={id}
          min={0}
          max={20}
          step={1}
          value={count}
          onChange={(e) => setCount(+e.target.value)}
        />
        <div className="grid grid-cols-2 gap-3">
          {['GPU · 23 GiB usable', 'RAM · 54 GiB usable'].map((name, bank) => (
            <div
              key={name}
              className="rounded-xl border border-[var(--color-border)] bg-[var(--color-bg)] p-3"
            >
              <p className={s.note}>{name}</p>
              <span className={s.metric}>{bank ? host : gpu} GiB</span>
              <div className="mt-3 grid grid-cols-5 gap-1" aria-hidden="true">
                {Array.from({ length: units }, (_, i) => {
                  const active = bank ? i >= count : i < count;
                  const overflow = !bank && active && i >= end;
                  return (
                    <div
                      key={i}
                      className={
                        'grid h-8 place-items-center rounded text-xs ' +
                        (!active
                          ? 'bg-[var(--color-border-subtle)]'
                          : overflow
                            ? 'border-2 border-dashed border-[var(--color-domain-6)]'
                            : bank
                              ? 'bg-[var(--color-domain-5)]/40'
                              : 'bg-[var(--color-domain-1)]/40')
                      }
                    >
                      {active ? (overflow ? '×' : i + 1) : ''}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
        <div className={s.row}>
          <button type="button" className={s.option} onClick={() => setCount(15)}>
            Try 75%
          </button>
          <button type="button" className={s.option} onClick={() => setCount(end)}>
            Most groups that fit
          </button>
        </div>
        {valid && (
          <div>
            <div className="flex flex-wrap justify-between text-xs">
              <span>GPU reads · {gms.toFixed(1)} ms</span>
              <span>CPU reads · {cms.toFixed(1)} ms</span>
            </div>
            <div className={s.track}>
              <div
                className="rounded-l bg-[var(--color-domain-1)]"
                style={{ width: (gms / (gms + cms)) * 100 + '%' }}
              />
              <div className="flex-1 rounded-r bg-[var(--color-domain-5)]" />
            </div>
          </div>
        )}
        <p className={s.note}>
          Illustrated serial reads at 78% of 1,008 GB/s GPU and 75 GB/s CPU.{' '}
          {experts
            ? 'Assume 10% of each expert pool is read per token on average.'
            : 'Assume one read of every weight per token.'}{' '}
          Excludes compute, cache reads and transfers. The 24 GiB card leaves 1 GiB for other processes.
        </p>
      </div>
      <p aria-live="polite" className={s.caption}>
        {valid
          ? 'Estimated weight reads take ' +
            (gms + cms).toFixed(1) +
            ' ms per token. The slower memory can dominate even for a small CPU share.'
          : 'Over by ' +
            (gpu - 23) +
            ' GiB. Move at least ' +
            (count - end) +
            ' groups back to RAM before estimating time.'}
      </p>
    </section>
  );
}
