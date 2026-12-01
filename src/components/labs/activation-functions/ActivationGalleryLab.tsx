import { useId, useMemo, useState } from 'react';
import { ACTIVATIONS, type ActivationKey } from '@lib/utils/activations';

const W = 680;
const H = 232;
const PAD = { top: 22, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function ActivationGalleryLab() {
  const [selected, setSelected] = useState<ActivationKey>('relu');
  const [zInt, setZInt] = useState(15); // -50..50 -> /10 => -5.0..+5.0
  const sliderId = useId();

  const spec = ACTIVATIONS.find((a) => a.id === selected) ?? ACTIVATIONS[0];
  const z = zInt / 10;

  const yMin = selected === 'sigmoid' ? -0.4 : selected === 'tanh' ? -1.4 : -1.5;
  const yMax = selected === 'sigmoid' || selected === 'tanh' ? 1.4 : 4.5;

  const sx = (v: number) => Number((PAD.left + ((v + 5) / 10) * PW).toFixed(1));
  const sy = (v: number) => Number((PAD.top + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * PH).toFixed(1));

  const curves = useMemo(() => {
    const fPts: string[] = [];
    const dPts: string[] = [];
    for (let i = 0; i <= 100; i++) {
      const x = -5 + (i / 100) * 10;
      fPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(spec.fn(x))}`);
      dPts.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(spec.deriv(x))}`);
    }
    return { fPath: fPts.join(' '), dPath: dPts.join(' ') };
  }, [spec, yMin, yMax]);

  const fVal = spec.fn(z);
  const dVal = spec.deriv(z);

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Activation Gallery (Output Value vs. Live Gradient Slope)
          </span>
        </div>

        <span className="font-mono text-xs text-[var(--color-text-muted)]">
          f({z.toFixed(1)}) = <strong className="text-[var(--color-accent-text)]">{fVal.toFixed(2)}</strong> · Slope f' ={' '}
          <strong className={dVal < 0.05 ? 'text-[#c45c5c]' : 'text-[var(--color-domain-4)]'}>{dVal.toFixed(2)}</strong>
        </span>
      </div>

      <div className="px-4 pb-2 pt-3">
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Choose activation function">
          {ACTIVATIONS.map((a) => (
            <button
              key={a.id}
              type="button"
              aria-pressed={a.id === selected}
              onClick={() => setSelected(a.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-md)] border px-3 py-1 text-xs font-semibold transition-colors ${
                a.id === selected
                  ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white'
                  : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {a.name}
            </button>
          ))}
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label={`${spec.name} activation function and derivative curve`}>
          <line x1={PAD.left} x2={PAD.left + PW} y1={sy(0)} y2={sy(0)} stroke="var(--color-border)" />
          <line x1={sx(0)} x2={sx(0)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" />
          {[-4, -2, 0, 2, 4].map((v) => (
            <text key={v} x={sx(v)} y={H - 16} textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
          ))}

          {/* Derivative dashed curve & Activation solid curve */}
          <path d={curves.dPath} fill="none" stroke="#4aaa80" strokeWidth="2.2" strokeDasharray="5 3" />
          <path d={curves.fPath} fill="none" stroke="var(--color-accent)" strokeWidth="2.8" />

          {/* Vertical probe */}
          <line x1={sx(z)} x2={sx(z)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-text-subtle)" strokeDasharray="2 2" />
          <circle cx={sx(z)} cy={sy(fVal)} r={5.5} fill="var(--color-accent)" stroke="var(--color-bg)" strokeWidth="1.8" />
          <circle cx={sx(z)} cy={sy(dVal)} r={5} fill="#4aaa80" stroke="var(--color-bg)" strokeWidth="1.8" />

          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10.5" fontWeight="600" fill="var(--color-accent-text)">Solid Purple: Output f(z) · Range {spec.range}</text>
          <text x={PAD.left + 10} y={PAD.top + 29} fontSize="10.5" fontWeight="600" fill="#4aaa80">Dashed Green: Slope f'(z) (learning speed during Backprop!)</text>
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Input Pre-Activation Score (z)
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
            Probe Input z (-5.0 to +5.0)
          </label>
          <span className="font-mono text-[var(--color-accent-text)]">z = {z.toFixed(1)}</span>
        </div>
        <input id={sliderId} type="range" min={-50} max={50} step={1} value={zInt} onChange={(e) => setZInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          <strong className="text-[var(--color-text)]">Best used for {spec.whereUsed}:</strong> {spec.summary}
        </p>
      </div>
    </div>
  );
}
