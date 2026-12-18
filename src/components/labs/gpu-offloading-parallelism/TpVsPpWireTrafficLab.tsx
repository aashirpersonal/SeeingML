import { useState, useId } from 'react';
import { GUIDE_INTERCONNECT_TIERS as links, guideStyle as s } from '@lib/data/localLlmGuideData';

export function TpVsPpWireTrafficLab() {
  const [tensor, setTensor] = useState(true);
  const [link, setLink] = useState(2);
  const [detail, setDetail] = useState(false);
  const id = useId();
  const cable = links[link];
  const wire = 16384 / cable.gbps / 1000;
  const count = tensor ? (detail ? 2 : 160) : 1;
  const us = (wire + cable.us) * count;
  return (
    <section className={s.frame} aria-label="Pipeline and tensor link traffic">
      <div className={s.heading}>One token crossing two devices</div>
      <div className={s.stage}>
        <div className={s.row}>
          {['Pipeline split', 'Tensor split'].map((name, i) => (
            <button
              type="button"
              key={name}
              className={s.option}
              aria-pressed={tensor === !!i}
              onClick={() => {
                setTensor(!!i);
                setDetail(false);
              }}
            >
              {name}
            </button>
          ))}
          <label htmlFor={id} className={s.note}>
            Link
          </label>
          <select className={s.option} id={id} value={link} onChange={(e) => setLink(+e.target.value)}>
            {links.map((l, i) => (
              <option key={l.label} value={i}>
                {l.label}
              </option>
            ))}
          </select>
        </div>
        <div className="grid grid-cols-[1fr_4fr_1fr] items-center gap-2 text-center">
          {['A', 'B'].map((node, i) => (
            <div
              key={node}
              className={
                'row-start-1 rounded-lg border border-[var(--color-accent)] bg-[var(--color-accent)]/10 p-1.5 sm:p-3 ' +
                (i ? 'col-start-3' : 'col-start-1')
              }
            >
              GPU {node}
            </div>
          ))}
          <div className="col-start-2 row-start-1 min-w-0 [overflow-wrap:anywhere]">
            <div className={s.note}>{tensor ? 'Synchronizations' : 'Activation handoff'}</div>
            <div
              className="my-3 grid min-h-10 items-center gap-[2px]"
              style={{ gridTemplateColumns: 'repeat(' + Math.min(20, count) + ',1fr)' }}
              aria-hidden="true"
            >
              {Array.from({ length: count }, (_, i) => (
                <div
                  key={i}
                  className={
                    'h-2 rounded-sm ' + (i % 2 ? 'bg-[var(--color-domain-8)]' : 'bg-[var(--color-domain-1)]')
                  }
                />
              ))}
            </div>
            <strong>{count} × 16 KiB</strong>
          </div>
        </div>
        <p>
          {tensor
            ? 'Both cards share the math inside each layer.'
            : 'GPU A holds layers 1 to 40. GPU B finishes layers 41 to 80.'}
        </p>
        {tensor && (
          <button type="button" className={s.option} aria-pressed={detail} onClick={() => setDetail(!detail)}>
            {detail ? 'Zoom out to 80 layers' : 'Inspect one layer'}
          </button>
        )}
        <p className={s.note}>
          Illustrative link · {cable.gbps} GB/s and {cable.us} µs startup per exchange. One 16 KiB message
          adds {wire.toFixed(2)} µs of transfer. Both devices are assumed to fit their share.
        </p>
      </div>
      <div aria-live="polite" className={s.caption}>
        <strong>{(us / 1000).toFixed(4)} ms</strong> of link time for{' '}
        {detail ? 'one layer' : 'the complete forward pass'}. This simplified count leaves out compute,
        overlap and additional rounds of a real collective.
      </div>
    </section>
  );
}
