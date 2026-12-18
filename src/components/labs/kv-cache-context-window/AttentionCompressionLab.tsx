import { useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

const scenarios = [
  {
    key: 'MHA',
    heads: 64,
    dim: 128,
    layers: 64,
    local: 0,
    note: 'Hypothetical full multi-head baseline. Each of 64 query heads has its own key and value.',
  },
  {
    key: 'GQA',
    heads: 8,
    dim: 128,
    layers: 64,
    local: 0,
    note: 'Qwen3-32B shape. Groups of eight query heads share one pair of KV heads.',
  },
  {
    key: 'Window',
    heads: 8,
    dim: 128,
    layers: 64,
    local: 48,
    note: 'Illustration. Keep 16 global layers and cap the other 48 at 1,024 tokens.',
  },
  {
    key: 'MLA',
    heads: 1,
    dim: 288,
    layers: 64,
    local: 0,
    note: 'Illustration. Replace the KV pairs with a 512-value latent plus 64 positional values per layer.',
  },
  {
    key: 'Hybrid',
    heads: 8,
    dim: 128,
    layers: 16,
    local: 0,
    note: 'Illustration. Only 16 layers keep full attention history. Recurrent buffers for the other 48 layers are additional.',
  },
] as const;
export function AttentionCompressionLab() {
  const [idx, setIdx] = useState(1);
  const [low, setLow] = useState(false);
  const [length, setLength] = useState(32768);
  const a = scenarios[idx];
  const bytes = low ? 18 / 32 : 2;
  const perLayer = a.key === 'MLA' ? 576 : 2 * a.heads * a.dim;
  const gib = (t: number) =>
    (perLayer * bytes * ((a.layers - a.local) * t + a.local * Math.min(1024, t))) / 2 ** 30;
  const baseline = (2 * 64 * 128 * 64 * length * bytes) / 2 ** 30;
  return (
    <section aria-label="Attention storage comparison" className={s.frame}>
      <div className={s.heading}>Which states grow with the document?</div>
      <div className={s.stage}>
        <div className={s.row}>
          {scenarios.map((v, i) => (
            <button
              type="button"
              key={v.key}
              className={s.option}
              aria-pressed={i === idx}
              onClick={() => setIdx(i)}
            >
              {v.key}
            </button>
          ))}
        </div>
        <div className={s.row}>
          {[8192, 32768, 131072].map((t) => (
            <button
              key={t}
              type="button"
              className={s.option}
              aria-pressed={length === t}
              onClick={() => setLength(t)}
            >
              {t / 1024}K
            </button>
          ))}
          <button type="button" className={s.option} aria-pressed={low} onClick={() => setLow(!low)}>
            {low ? 'Q4 scenario' : 'FP16'} · switch precision
          </button>
        </div>
        <div className="min-h-14">{a.note}</div>
        <div className="grid grid-cols-8 gap-1" aria-hidden="true">
          {Array.from({ length: 64 }, (_, i) => (
            <div key={i} className="h-3 rounded-sm bg-[var(--color-border)]">
              <div
                className="h-full rounded-sm bg-[var(--color-accent)]"
                style={{ width: (i >= a.layers ? 0 : i % 4 >= 1 && a.local ? 1024 / length : 1) * 100 + '%' }}
              />
            </div>
          ))}
        </div>
        <p className={s.note}>
          One slot per layer. The fill shows the fraction of positions kept, independent of the number of
          heads.
        </p>
        {[
          ['MHA baseline', baseline],
          [a.key + ' selected', gib(length)],
        ].map(([label, value]) => (
          <div key={label}>
            <div className="mb-1 flex justify-between">
              <span>{label}</span>
              <strong>{Number(value).toFixed(2)} GiB</strong>
            </div>
            <div className={s.track}>
              <div
                className="rounded bg-[var(--color-domain-8)]"
                style={{ width: (100 * Number(value)) / baseline + '%' }}
              />
            </div>
          </div>
        ))}
        <p className={s.note}>
          One 64-layer design with alternate storage rules. 128K is a sizing exercise. The optional Q4 case
          assumes 18 bytes per 32 elements throughout. Actual kernels and supported lengths vary.
        </p>
      </div>
      <p className={s.caption} aria-live="polite">
        {a.key} · {gib(length).toFixed(2)} GiB of attention cache alone.{' '}
        {idx === 1
          ? 'Adding 19.9 GiB of weights and 0.5 GiB of runtime gives ' +
            (20.4 + gib(length)).toFixed(2) +
            ' GiB.'
          : 'Add the model’s weights, workspace and any other state before checking fit.'}
      </p>
    </section>
  );
}
