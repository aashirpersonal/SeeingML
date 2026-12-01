import { useId, useMemo, useState } from 'react';

const W = 680;
const H = 236;
const PAD = { top: 22, right: 24, bottom: 38, left: 54 };
const PW = W - PAD.left - PAD.right;
const PH = H - PAD.top - PAD.bottom;

export function LinearCollapseLab() {
  const [useRelu, setUseRelu] = useState(false);
  const [w1Int, setW1Int] = useState(12); // / 10 -> 1.2
  const [w2Int, setW2Int] = useState(10); // / 10 -> 1.0
  const w1Id = useId();
  const w2Id = useId();

  const w1 = w1Int / 10;
  const w2 = w2Int / 10;

  const sx = (x: number) => Number((PAD.left + ((x + 4) / 8) * PW).toFixed(1));
  const sy = (y: number) => Number((PAD.top + ((6 - y) / 10) * PH).toFixed(1));

  const paths = useMemo(() => {
    const target: string[] = [];
    const net: string[] = [];
    let errSq = 0;
    const N = 64;
    for (let i = 0; i <= N; i++) {
      const x = -4 + (i / N) * 8;
      // Target V-shape: |x| - 1 (clearly non-linear!)
      const yt = Math.abs(x) - 1;
      // Two hidden neurons (+w1*x and -w1*x) fed into Layer 2 weighted by w2
      const h1Raw = w1 * x;
      const h2Raw = -w1 * x;
      const h1 = useRelu ? Math.max(0, h1Raw) : h1Raw;
      const h2 = useRelu ? Math.max(0, h2Raw) : h2Raw;
      // In pure linear mode, w2*(w1*x) + 0.4*(-w1*x) collapses algebraically to a single straight line!
      const yn = useRelu ? w2 * (h1 + h2) - 1 : w2 * h1 + 0.35 * w2 * h2 + 0.4;
      const ynClamped = Math.max(-3.8, Math.min(5.8, yn));
      target.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(yt)}`);
      net.push(`${i === 0 ? 'M' : 'L'} ${sx(x)} ${sy(ynClamped)}`);
      errSq += (yt - yn) * (yt - yn);
    }
    return {
      target: target.join(' '),
      net: net.join(' '),
      rmse: Number(Math.sqrt(errSq / (N + 1)).toFixed(2)),
    };
  }, [useRelu, w1, w2]);

  const effectiveSlope = Number((0.65 * w1 * w2).toFixed(2));

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 1: Why Stacking Linear Layers Without Activation Collapses!
          </span>
        </div>

        <div className="inline-flex rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs" role="group" aria-label="Toggle activation function">
          <button
            type="button"
            aria-pressed={!useRelu}
            onClick={() => setUseRelu(false)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              !useRelu ? 'bg-[#c45c5c] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            No Activation (Pure Linear)
          </button>
          <button
            type="button"
            aria-pressed={useRelu}
            onClick={() => setUseRelu(true)}
            className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
              useRelu ? 'bg-[#4aaa80] text-white' : 'text-[var(--color-text-muted)]'
            }`}
          >
            Turn On ReLU Hinge
          </button>
        </div>
      </div>

      <div className="px-4 pb-2 pt-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full select-none rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)]" aria-label="2-layer network output with and without ReLU activation on a V-shaped target">
          {[-2, 0, 2, 4].map((v) => (
            <g key={v}>
              <line x1={PAD.left} x2={PAD.left + PW} y1={sy(v)} y2={sy(v)} stroke="var(--color-border-subtle)" />
              <text x={PAD.left - 8} y={sy(v) + 4} textAnchor="end" fontSize="10" fontFamily="var(--font-mono)" fill="var(--color-text-subtle)">{v}</text>
            </g>
          ))}
          <line x1={sx(0)} x2={sx(0)} y1={PAD.top} y2={PAD.top + PH} stroke="var(--color-border)" strokeDasharray="3 3" />

          <path d={paths.target} fill="none" stroke="#4aaa80" strokeWidth="2.4" strokeDasharray="6 4" />
          <path d={paths.net} fill="none" stroke={useRelu ? 'var(--color-accent)' : '#c45c5c'} strokeWidth="2.8" />

          <text x={PAD.left + 10} y={PAD.top + 14} fontSize="10.5" fontWeight="600" fill="#4aaa80">Dashed Green: Target V-Shape (|x| - 1)</text>
          <text x={PAD.left + 10} y={PAD.top + 29} fontSize="10.5" fontWeight="600" fill={useRelu ? 'var(--color-accent-text)' : '#c45c5c'}>
            {useRelu
              ? `2-Layer ReLU Network (RMSE = ${paths.rmse})`
              : `2 Linear Layers Collapsed to 1 Line: y = ${effectiveSlope}x + 0.4 (RMSE = ${paths.rmse})`}
          </text>
          <text x={PAD.left + PW / 2} y={H - 8} textAnchor="middle" fontSize="10.5" fill="var(--color-text-muted)">
            Slide Layer 1 &amp; Layer 2 weights below: linear layers stay forever straight!
          </text>
        </svg>
      </div>

      <div className="border-t border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-5 py-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w1Id} className="font-medium text-[var(--color-text)]">Layer 1 Weight (w₁)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{w1.toFixed(1)}</span>
            </div>
            <input id={w1Id} type="range" min={-20} max={20} step={1} value={w1Int} onChange={(e) => setW1Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={w2Id} className="font-medium text-[var(--color-text)]">Layer 2 Weight (w₂)</label>
              <span className="font-mono text-[var(--color-accent-text)]">{w2.toFixed(1)}</span>
            </div>
            <input id={w2Id} type="range" min={-20} max={20} step={1} value={w2Int} onChange={(e) => setW2Int(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {useRelu
            ? 'Instant bend! Putting a tiny ReLU hinge between Layer 1 and Layer 2 breaks linear collapse, letting the network fold cleanly onto the V-shape (try setting w₁ = 1.0 and w₂ = 1.0 for an exact 0.00 match!).'
            : 'Drag w₁ and w₂ as far as you like: multiplying two straight lines (w₂ · (w₁ · x)) ALWAYS simplifies back into ONE straight line! Even 100 stacked linear layers have the exact same power as 1 single layer.'}
        </p>
      </div>
    </div>
  );
}
