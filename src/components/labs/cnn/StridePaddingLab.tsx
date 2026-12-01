import { useId, useState } from 'react';
import { convOutputSize } from '@lib/utils/cnn';

export function StridePaddingLab() {
  const [n, setN] = useState(6);
  const [k, setK] = useState<3 | 5>(3);
  const [padding, setPadding] = useState<0 | 1>(0);
  const [stride, setStride] = useState<1 | 2>(1);
  const nId = useId();

  const outSize = convOutputSize(n, k, padding, stride);
  const paddedN = n + 2 * padding;

  const isSame = outSize === n;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[#4aaa80]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Stride &amp; Zero-Padding Geometry Calculator
          </span>
        </div>

        <span
          className={`rounded-full px-3 py-0.5 font-mono text-xs font-semibold ${
            isSame
              ? 'bg-[#4aaa80]/20 text-[var(--color-domain-4)]'
              : 'bg-[var(--color-accent-subtle)] text-[var(--color-accent-text)]'
          }`}
        >
          Output Shape: {outSize} × {outSize} {isSame ? '(Same Size!)' : ''}
        </span>
      </div>

      <div className="p-5">
        <div className="grid grid-cols-1 items-center gap-5 md:grid-cols-2">
          {/* Padded Input Visual */}
          <div className="flex flex-col items-center">
            <span className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Input ({n}×{n}) + Padding ({padding}) = {paddedN}×{paddedN}
            </span>
            <div
              className="grid gap-1 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-2"
              style={{ gridTemplateColumns: `repeat(${paddedN}, minmax(0, 1fr))` }}
            >
              {Array.from({ length: paddedN * paddedN }).map((_, idx) => {
                const r = Math.floor(idx / paddedN);
                const c = idx % paddedN;
                const isPad = r < padding || c < padding || r >= paddedN - padding || c >= paddedN - padding;
                const inTopLeftKernel = r < k && c < k;
                return (
                  <div
                    key={idx}
                    className={`flex h-6 w-6 items-center justify-center rounded-sm font-mono text-[9px] ${
                      isPad
                        ? 'border border-dashed border-[#4aadbd] bg-[#4aadbd]/10 text-[#4aadbd]'
                        : 'bg-[var(--color-bg-elevated)] text-[var(--color-text-muted)]'
                    } ${inTopLeftKernel ? 'ring-1 ring-[var(--color-accent)]' : ''}`}
                  >
                    {isPad ? '0' : '·'}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Output Feature Map Visual + Controls */}
          <div className="flex flex-col items-center">
            <span className="mb-2 text-[10px] font-semibold uppercase tracking-wider text-[var(--color-text-subtle)]">
              Output Feature Map ({outSize}×{outSize})
            </span>
            <div
              className="grid gap-1 rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/40 bg-[var(--color-bg)] p-2"
              style={{ gridTemplateColumns: `repeat(${Math.max(1, outSize)}, minmax(0, 1fr))` }}
            >
              {Array.from({ length: Math.max(1, outSize * outSize) }).map((_, idx) => (
                <div
                  key={idx}
                  className="h-6 w-6 rounded-sm bg-[#4aaa80]/30 border border-[#4aaa80]/60"
                />
              ))}
            </div>
            <p className="mt-3 font-mono text-xs text-[var(--color-text-muted)]">
              ⌊({n} + 2·{padding} - {k}) / {stride}⌋ + 1 = <strong className="text-[var(--color-text)]">{outSize}</strong>
            </p>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-3 border-t border-[var(--color-border-subtle)] pt-4 sm:grid-cols-4 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={nId} className="font-medium text-[var(--color-text)]">Input N</label>
              <span className="font-mono text-[var(--color-accent-text)]">{n}×{n}</span>
            </div>
            <input id={nId} type="range" min={5} max={8} step={1} value={n} onChange={(e) => setN(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>

          <div>
            <span className="mb-1 block font-medium text-[var(--color-text)]">Kernel (K)</span>
            <div className="inline-flex gap-1">
              {([3, 5] as const).map((kv) => (
                <button key={kv} type="button" aria-pressed={k === kv} onClick={() => setK(kv)} className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 font-mono ${k === kv ? 'border-[var(--color-accent)] bg-[var(--color-accent)] text-white' : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'}`}>
                  {kv}×{kv}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1 block font-medium text-[var(--color-text)]">Zero Padding (P)</span>
            <div className="inline-flex gap-1">
              {([0, 1] as const).map((pv) => (
                <button key={pv} type="button" aria-pressed={padding === pv} onClick={() => setPadding(pv)} className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 font-mono ${padding === pv ? 'border-[#4aadbd] bg-[#4aadbd] text-white' : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'}`}>
                  P = {pv}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1 block font-medium text-[var(--color-text)]">Stride (S)</span>
            <div className="inline-flex gap-1">
              {([1, 2] as const).map((sv) => (
                <button key={sv} type="button" aria-pressed={stride === sv} onClick={() => setStride(sv)} className={`min-h-[28px] cursor-pointer rounded border px-2.5 py-0.5 font-mono ${stride === sv ? 'border-[#4aaa80] bg-[#4aaa80] text-white' : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'}`}>
                  S = {sv}
                </button>
              ))}
            </div>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {isSame
            ? 'Same Padding achieved (K = 3, P = 1, S = 1)! Adding a 1-pixel ring of zeros lets the 3×3 filter inspect border pixels cleanly AND keeps the output grid identical in size so you can stack dozens of layers deep without shrinking to 0!'
            : stride === 2
              ? 'Stride = 2 hops the filter 2 pixels per step, immediately cutting both width and height roughly in half (4× fewer pixels to process in deeper layers)!'
              : 'Without padding (P = 0), every layer trims border pixels off the edges (e.g., 6×6 shrinks to 4×4), giving edge pixels less attention than central ones.'}
        </p>
      </div>
    </div>
  );
}
