import { useId, useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

export function PrefillVsDecodeRooflineLab() {
  const [tokens, setTokens] = useState(1024);
  const [queue, setQueue] = useState(0);
  const [phase, setPhase] = useState(1);
  const id = useId();
  const first = queue + tokens / 2048;
  const end = first + 40 / 20;
  const parts = [
    {
      name: 'Queue',
      sec: queue,
      color: 'var(--color-domain-5)',
      detail:
        'The request waits for an available worker. Adding queue time moves the first token later without changing the compute rate.',
    },
    {
      name: 'Prefill',
      sec: tokens / 2048,
      color: 'var(--color-domain-1)',
      detail:
        'Prompt positions share computation. The final position supplies the scores used to choose the first token.',
    },
    {
      name: 'Decode',
      sec: 40 / 20,
      color: 'var(--color-domain-8)',
      detail:
        'Each new output token becomes input for the next step. Forty further tokens at twenty per second take two seconds.',
    },
  ];
  return (
    <section aria-label="Prompt and reply timeline" className={s.frame}>
      <div className={s.heading}>Follow a 41-token reply</div>
      <div className={s.stage}>
        <div className={s.row}>
          {[1024, 16384].map((n) => (
            <button
              type="button"
              key={n}
              aria-pressed={tokens === n}
              className={s.option}
              onClick={() => setTokens(n)}
            >
              {n / 1024}K prompt
            </button>
          ))}
        </div>
        <label htmlFor={id}>Waiting in queue · {queue.toFixed(1)} s</label>
        <input
          id={id}
          type="range"
          className={s.slider}
          min={0}
          max={4}
          step={0.5}
          value={queue}
          onChange={(e) => {
            setQueue(+e.target.value);
            setPhase(0);
          }}
        />
        <div className="relative pt-10">
          <span
            className="absolute top-0 text-xs font-semibold"
            style={first > 7 ? { right: 100 - (first / 14) * 100 + '%' } : { left: (first / 14) * 100 + '%' }}
          >
            First token · {first.toFixed(1)} s
          </span>
          <div className={s.track}>
            {parts.map((p, i) => (
              <div
                key={i}
                className="motion-safe:transition-[width]"
                style={{
                  width: (p.sec / 14) * 100 + '%',
                  opacity: phase === i ? 1 : 0.55,
                  backgroundColor: p.color,
                }}
              />
            ))}
            <div
              style={{ left: (first / 14) * 100 + '%' }}
              className="absolute -bottom-1 -top-5 border-l-2 border-[var(--color-text)]"
            />
          </div>
          <div className="flex justify-between pt-2 text-xs">
            {[0, 2, 4, 6, 8, 10, 12, 14].map((n) => (
              <span key={n}>{n}s</span>
            ))}
          </div>
        </div>
        <div className={s.row}>
          {parts.map((p, i) => (
            <button
              key={i}
              type="button"
              aria-pressed={phase === i}
              className={s.option}
              onClick={() => setPhase(i)}
            >
              <span
                aria-hidden="true"
                className="mr-2 inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: p.color }}
              />
              {p.name} · {p.sec.toFixed(1)} s
            </button>
          ))}
        </div>
        <p className={s.note}>
          Illustrative rates · 2,048 input tokens/s, 20 later tokens/s. The model is loaded. Sampling and
          network delays are omitted.
        </p>
      </div>
      <p className={s.caption} aria-live="polite">
        <strong>
          {first.toFixed(1)} s to start · {end.toFixed(1)} s to finish.
        </strong>{' '}
        {parts[phase].detail}
      </p>
    </section>
  );
}
