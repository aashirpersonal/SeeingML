import { useId, useState } from 'react';
import {
  guideStyle as s,
  deskBudget,
  GUIDE_REFERENCE_MODELS as models,
  GUIDE_HARDWARE_TIERS as chips,
} from '@lib/data/localLlmGuideData';

export function BandwidthHighwayLab() {
  const [size, setSize] = useState(0);
  const [eff, setEff] = useState(78);
  const [lane, setLane] = useState(1);
  const [time, setTime] = useState(2);
  const effId = useId(),
    timeId = useId();
  const model = models[size];
  const { total, weights } = deskBudget(model, true, 4096);
  const rates = chips.map((device) =>
    total <= device.budget ? (device.bandwidth * 1e9 * eff) / 100 / (weights * 2 ** 30) : 0,
  );
  return (
    <section className={s.frame} aria-label="Memory bandwidth race">
      <div className={s.heading}>How far through an 80-token reply?</div>
      <div className={s.stage}>
        <div className={s.row}>
          {[0, 1].map((i) => (
            <button
              className={s.option}
              type="button"
              key={i}
              aria-pressed={size === i}
              onClick={() => setSize(i)}
            >
              {models[i].name} packed
            </button>
          ))}
        </div>
        <div className="grid gap-3 sm:grid-cols-2">
          <div>
            <label htmlFor={effId}>Bandwidth used · {eff}%</label>
            <input
              className={s.slider}
              type="range"
              min={20}
              max={100}
              value={eff}
              id={effId}
              onChange={(e) => setEff(+e.target.value)}
            />
          </div>
          <div>
            <label htmlFor={timeId}>Elapsed · {(time / 10).toFixed(1)} s</label>
            <input
              className={s.slider}
              type="range"
              min={0}
              max={300}
              value={time}
              aria-valuetext={time / 10 + ' seconds'}
              id={timeId}
              onChange={(e) => setTime(+e.target.value)}
            />
          </div>
        </div>
        <div className="grid gap-1 lg:gap-0.5">
          {chips.map((c, i) => {
            const rate = rates[i],
              done = Math.min(80, Math.floor((rate * time) / 10));
            return (
              <button
                type="button"
                key={c.name}
                aria-pressed={lane === i}
                onClick={() => setLane(i)}
                className={
                  s.option +
                  ' grid grid-cols-[5.5rem_1fr_3.25rem] items-center gap-2 text-left sm:grid-cols-[9rem_1fr_5rem] lg:grid-cols-[15rem_1fr_5rem] lg:py-1 lg:min-h-[34px]'
                }
              >
                <span className="lg:flex lg:justify-between lg:gap-2">
                  {c.name}
                  <span className="block font-normal">{c.bandwidth} GB/s</span>
                </span>
                <span className="relative block h-4 overflow-hidden rounded bg-[var(--color-border-subtle)]">
                  <span
                    className="absolute inset-y-0 left-0 bg-[var(--color-domain-8)] motion-safe:transition-[width]"
                    style={{ width: (100 * done) / 80 + '%' }}
                  />
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 top-1/2 border-t border-dashed border-[var(--color-bg)]"
                  />
                </span>
                <span className="text-right font-mono">{rate ? done + '/80' : 'No fit'}</span>
              </button>
            );
          })}
        </div>
        <p className={s.note}>
          Illustration · {total.toFixed(2)} GiB resident at 4K. Assume each output token reads{' '}
          {weights.toFixed(2)} GiB of weights once. Elapsed time starts after prefill. Cache
          traffic, arithmetic and offload are excluded.
        </p>
      </div>
      <p className={s.caption} aria-live="polite">
        {chips[lane].name} ·{' '}
        {rates[lane]
          ? 'About ' +
            rates[lane].toFixed(1) +
            ' tokens/s or ' +
            (80 / rates[lane]).toFixed(2) +
            ' s for this reply at ' +
            eff +
            '% bandwidth.'
          : 'The model exceeds this example’s ' +
            chips[lane].budget +
            ' GiB budget. A split would need a different timing model.'}
      </p>
    </section>
  );
}
