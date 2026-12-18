import { useState } from 'react';
import { guideStyle as s, GUIDE_QUANT_VARIANTS as formats } from '@lib/data/localLlmGuideData';

export function QuantNameDecoderLab() {
  const [active, setActive] = useState(0);
  const [pinned, setPinned] = useState(12);
  const chosen = formats[active],
    baseline = formats[pinned];
  const size = (bpw: number) => (70.6 * bpw) / 8;
  const max = Math.max(16, chosen.bpw, baseline.bpw);
  const change = size(chosen.bpw) - size(baseline.bpw);
  return (
    <section className={s.frame} aria-label="Quantization tag decoder">
      <div className={s.heading}>Read a label · Compare two packs</div>
      <div className={s.stage}>
        <div className={s.row}>
          {formats.map((v, i) => (
            <button
              type="button"
              key={v.label}
              className={s.option}
              aria-pressed={active === i}
              onClick={() => setActive(i)}
            >
              {v.label}
            </button>
          ))}
        </div>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {chosen.parts.map((piece) => {
            const [part, meaning] = piece.split('|');
            return (
              <div
                key={part}
                className="rounded-lg border border-[var(--color-border)] bg-[var(--color-bg)] p-3"
              >
                <span className="font-mono text-xl text-[var(--color-accent-text)]">{part}</span>
                <p className={s.note}>{meaning}</p>
              </div>
            );
          })}
        </div>
        {[baseline, chosen].map((v, i) => (
          <div key={i}>
            <div className="mb-1 flex flex-wrap justify-between gap-2">
              <span>
                {i ? 'Selected' : 'Pinned'} · <strong>{v.label}</strong>
              </span>
              <span className="font-mono text-xs">
                {v.bpw} bpw · {size(v.bpw).toFixed(1)} GB
              </span>
            </div>
            <div className={s.track}>
              <div
                className={
                  'rounded-md motion-safe:transition-[width] ' +
                  (i ? 'bg-[var(--color-domain-1)]' : 'bg-[var(--color-domain-8)]')
                }
                style={{ width: (v.bpw / max) * 100 + '%' }}
              />
            </div>
          </div>
        ))}
        <button type="button" onClick={() => setPinned(active)} className={s.option}>
          Pin {chosen.label} as baseline
        </button>
        <p className={s.note}>
          Illustrative average bits per weight (bpw) × 70.6 billion weights. File recipes vary. These
          estimates exclude cache and runtime allocations.
        </p>
      </div>
      <p className={s.caption} aria-live="polite">
        {chosen.label} ·{' '}
        {change === 0
          ? 'Same estimated weight size.'
          : Math.abs(change).toFixed(1) +
            ' GB ' +
            (change > 0 ? 'larger' : 'smaller') +
            ' than ' +
            baseline.label +
            '.'}{' '}
        Compare actual outputs before deciding.
      </p>
    </section>
  );
}
