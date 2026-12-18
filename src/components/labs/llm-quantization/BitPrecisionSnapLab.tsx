import { useState } from 'react';
import { guideStyle as s } from '@lib/data/localLlmGuideData';

const weights = [-2.85, -0.78, -0.57, -0.36, -0.15, 0.13, 0.35, 0.58, 0.79, 2.95];
const x = (v: number) => +(210 + 62 * v).toFixed(2);

export function BitPrecisionSnapLab() {
  const [bits, setBits] = useState(4);
  const [split, setSplit] = useState(false);
  const [cursor, setCursor] = useState(3);
  const levels = 2 ** bits;
  function snap(v: number) {
    const m = split && Math.abs(v) < 1 ? 0.8 : 3;
    const bin = Math.round(((v + m) / (2 * m)) * (levels - 1));
    return (2 * m * bin) / (levels - 1) - m;
  }
  const mae = weights.reduce((sum, w) => sum + Math.abs(w - snap(w)), 0) / weights.length;
  const selected = weights[cursor];
  const ticks = Array.from(
    { length: Math.min(levels, 64) },
    (_, i) => (2 * Math.round((i * (levels - 1)) / (Math.min(levels, 64) - 1))) / (levels - 1) - 1,
  );
  return (
    <section aria-label="Quantization ruler" className={s.frame}>
      <div className={s.heading}>Round ten weights · {levels} levels per scale</div>
      <div className={s.stage}>
        <div className={s.row}>
          {[16, 8, 4, 2].map((n) => (
            <button
              type="button"
              key={n}
              className={s.option}
              aria-pressed={bits === n}
              onClick={() => setBits(n)}
            >
              {n}-bit
            </button>
          ))}
          <button type="button" className={s.option} aria-pressed={split} onClick={() => setSplit(!split)}>
            Separate outliers
          </button>
        </div>
        <p className={s.note}>
          Circles show original values. Lines lead to the nearest available step. The selected value has a
          larger marker.
        </p>
        <svg
          role="img"
          className="mx-auto w-full max-w-xl"
          viewBox="0 0 420 165"
          aria-label={'Uniform rounding with ' + levels + ' levels. Mean absolute error ' + mae.toFixed(6)}
        >
          <rect
            x={x(-0.8)}
            y="12"
            width={x(0.8) - x(-0.8)}
            height="124"
            rx="6"
            fill="var(--color-domain-8)"
            opacity={split ? 0.15 : 0.05}
          />
          <path d="M24 36H396 M24 120H396" stroke="var(--color-border)" />
          {ticks.map((v, i) => (
            <path
              key={i}
              d={'M' + x(v * 3) + ' 120v10' + (split ? ' M' + x(v * 0.8) + ' 108v9' : '')}
              stroke="var(--color-text-muted)"
              opacity=".65"
            />
          ))}
          {weights.map((w, i) => {
            const color =
              i === cursor
                ? 'var(--color-text)'
                : Math.abs(w) > 1
                  ? 'var(--color-domain-5)'
                  : 'var(--color-domain-1)';
            const target = x(snap(w));
            return (
              <g key={i} stroke={color} fill={color}>
                <path d={'M' + x(w) + ' 36 L' + target + ' 120'} strokeWidth={i === cursor ? 2.5 : 1.3} />
                <circle cx={x(w)} cy={36} r={i === cursor ? 6 : 3.5} />
                <rect x={target - 3} y="117" width="6" height="6" />
              </g>
            );
          })}
          {[-3, 0, 3].map((n) => (
            <text key={n} x={x(n)} y={151} textAnchor="middle" fontSize="13" fill="var(--color-text)">
              {n}
            </text>
          ))}
        </svg>
        <div className="grid grid-cols-5 gap-1 sm:grid-cols-10">
          {weights.map((v, i) => (
            <button
              key={i}
              type="button"
              aria-pressed={i === cursor}
              className={s.option + ' !px-0 font-mono'}
              onClick={() => setCursor(i)}
            >
              {v}
            </button>
          ))}
        </div>
        <p className={s.note}>
          Uniform integer grid, including the 16-bit case.{' '}
          {split ? 'Eight central weights use ±0.8 and the outliers use ±3.' : 'All ten share a range of ±3.'}{' '}
          Fine grids show a sample of ticks. Real file recipes add overhead and may use other grids.
        </p>
      </div>
      <div className={s.caption} aria-live="polite">
        <strong>
          {selected} → {snap(selected).toFixed(5)}
        </strong>{' '}
        · Mean absolute error over all ten values · {mae.toFixed(6)}
      </div>
    </section>
  );
}
