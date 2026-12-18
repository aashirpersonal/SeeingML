import { useState, useId } from 'react';
import {
  deskBudget,
  GUIDE_REFERENCE_MODELS as models,
  GUIDE_HARDWARE_TIERS as chips,
  guideStyle as s,
} from '@lib/data/localLlmGuideData';

export function ModelDeskSizerLab() {
  const [index, setIndex] = useState(0);
  const [packed, setPacked] = useState(false);
  const [hardware, setHardware] = useState(1);
  const [detail, setDetail] = useState(false);
  const pattern = useId();
  const model = models[index];
  const chip = chips[hardware];
  const { weights, kv, runtime, total } = deskBudget(model, packed, 4096);
  const excess = total - chip.budget;
  const width = (amount: number) => +((amount / chip.total) * 440).toFixed(3);
  const end = width(chip.budget);
  const cost = width(Math.min(chip.budget, weights));
  const shown = Math.min(end - cost, width(kv));
  return (
    <section className={s.frame} aria-label="GPU memory desk">
      <div className={s.heading}>Make room for a 4,096-token conversation</div>
      <div className={s.stage}>
        <div className={s.row}>
          {models
            .map((m, i) => ({ m, i }))
            .sort((a, b) => a.m.params - b.m.params)
            .map(({ m, i }) => (
              <button
                type="button"
                className={s.option}
                key={m.name}
                aria-pressed={index === i}
                onClick={() => setIndex(i)}
              >
                {m.name}
              </button>
            ))}
        </div>
        <div className={s.row}>
          {['16-bit', '4-bit pack'].map((p, i) => (
            <button
              type="button"
              key={p}
              className={s.option}
              aria-pressed={packed === !!i}
              onClick={() => setPacked(!!i)}
            >
              {p}
            </button>
          ))}
          {[1, 4, 7].map((i) => (
            <button
              type="button"
              className={s.option}
              key={i}
              aria-pressed={hardware === i}
              onClick={() => setHardware(i)}
            >
              {chips[i].total} GiB {i === 7 ? 'Mac' : 'GPU'}
            </button>
          ))}
        </div>
        <svg
          className="mx-auto w-full max-w-xl"
          role="img"
          aria-label={
            chip.name + ' with ' + chip.budget + ' GiB available, ' + total.toFixed(2) + ' GiB needed'
          }
          viewBox="0 0 480 156"
        >
          <defs>
            <pattern id={pattern} width="12" height="12" patternUnits="userSpaceOnUse">
              <path d="M0 0v12" stroke="var(--color-domain-1)" strokeWidth="2" />
            </pattern>
          </defs>
          <g transform="translate(20 0)">
            <text x="0" y="22" fill="var(--color-text)" fontSize="15" fontWeight="600">
              {chip.name}
            </text>
            <text x="440" y="22" textAnchor="end" fill="var(--color-text)" fontSize="14">
              {chip.budget} GiB available
            </text>
            <rect
              x="0"
              y="40"
              width="440"
              height="78"
              rx="5"
              fill="var(--color-bg)"
              stroke="var(--color-border)"
            />
            <rect y="45" width={cost} height="73" fill="var(--color-domain-1)" opacity=".4" />
            <rect y="45" width={cost} height="73" fill={'url(#' + pattern + ')'} />
            <rect x={cost} y="60" width={shown} height="58" fill="var(--color-domain-8)" />
            <rect
              x={cost + shown}
              y="78"
              width={Math.max(0, Math.min(end - cost - shown, width(runtime)))}
              height="40"
              fill="var(--color-domain-5)"
            />
            <rect x={end} y="40" height="78" width={440 - end} fill="var(--color-text-muted)" opacity=".3" />
            <path
              d="M0 118H440 M12 118v29 M428 118v29"
              fill="none"
              stroke="var(--color-text-muted)"
              strokeWidth="6"
            />
          </g>
        </svg>
        <div className="flex flex-wrap justify-between gap-2 text-xs tabular-nums">
          <span>Weights · {weights.toFixed(2)} GiB</span>
          <span>KV · {kv.toFixed(2)} GiB</span>
          <span>Runtime · {runtime} GiB</span>
        </div>
        <button type="button" className={s.option} aria-expanded={detail} onClick={() => setDetail(!detail)}>
          Why is {(chip.total - chip.budget).toFixed(1)} GiB reserved?
        </button>
        {detail && (
          <p className={s.note}>
            We set aside space for the operating system and other applications. Check your actual available
            memory before loading a model.
          </p>
        )}
        <p className={s.note}>
          Illustrated dense model · {model.params} billion weights ·{' '}
          {packed ? 'assumed packed size including scales' : '2 bytes each'} · {model.kvKiB} KiB of cache per
          token.
        </p>
      </div>
      <p className={s.caption} aria-live="polite">
        <strong>{total.toFixed(2)} GiB required.</strong>{' '}
        {excess > 0
          ? excess.toFixed(2) +
            ' GiB over budget. ' +
            (!packed ? 'Try the smaller pack.' : 'Try a smaller model or a larger memory pool.')
          : (-excess).toFixed(2) + ' GiB left under these assumptions.'}
      </p>
    </section>
  );
}
