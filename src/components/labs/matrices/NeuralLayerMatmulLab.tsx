import { useState } from 'react';

const BATCH_OPTS = [1, 8, 32, 64] as const;
const DIN_OPTS = [4, 64, 768] as const;
const DOUT_OPTS = [4, 128, 3072] as const;

export function NeuralLayerMatmulLab() {
  const [batch, setBatch] = useState<number>(32);
  const [dIn, setDIn] = useState<number>(768);
  const [dOut, setDOut] = useState<number>(3072);
  const [triggerMismatch, setTriggerMismatch] = useState<boolean>(false);

  const shownWIn = triggerMismatch ? dIn + 128 : dIn;
  const totalParams = dIn * dOut + dOut;
  const macs = batch * dIn * dOut;

  const formatBig = (n: number) => {
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
    return `${n}`;
  };

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: Inside PyTorch nn.Linear (The Golden Shape Rule)
          </span>
        </div>

        <button
          type="button"
          onClick={() => setTriggerMismatch((v) => !v)}
          className={`rounded-[var(--radius-md)] border px-2.5 py-1 text-xs font-semibold transition-colors ${
            triggerMismatch
              ? 'border-[#e06c60] bg-[#e06c60]/15 text-[#e06c60]'
              : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
          }`}
        >
          {triggerMismatch ? 'Fix Shape Mismatch' : 'Test Shape Mismatch Bug'}
        </button>
      </div>

      <div className="px-5 py-4">
        {/* Matrix shape equation diagram */}
        <div className="grid grid-cols-1 items-center gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:grid-cols-5">
          {/* Input Batch X */}
          <div className="rounded-[var(--radius-md)] border border-[#4aadbd]/40 bg-[#4aadbd]/10 p-3 text-center">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[#4aadbd]">
              Input Batch X
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              ({batch}, <span className="underline decoration-2">{dIn}</span>)
            </span>
            <span className="mt-0.5 block text-[11px] text-[var(--color-text-muted)]">
              {batch} examples × {dIn} dims
            </span>
          </div>

          <div className="text-center font-mono text-lg font-bold text-[var(--color-text-muted)]">@</div>

          {/* Weight Matrix W */}
          <div
            className={`rounded-[var(--radius-md)] border p-3 text-center ${
              triggerMismatch
                ? 'border-[#e06c60] bg-[#e06c60]/10'
                : 'border-[var(--color-accent)]/40 bg-[var(--color-accent-soft)]'
            }`}
          >
            <span
              className={`block text-[10px] font-semibold uppercase tracking-wider ${
                triggerMismatch ? 'text-[#e06c60]' : 'text-[var(--color-accent-text)]'
              }`}
            >
              Layer Weights W
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              (<span className="underline decoration-2">{shownWIn}</span>, {dOut})
            </span>
            <span className="mt-0.5 block text-[11px] text-[var(--color-text-muted)]">
              {triggerMismatch ? `${shownWIn} ≠ ${dIn} mismatch!` : `${formatBig(totalParams)} params (+bias)`}
            </span>
          </div>

          <div className="text-center font-mono text-lg font-bold text-[var(--color-text-muted)]">=</div>

          {/* Output Batch Y */}
          <div
            className={`rounded-[var(--radius-md)] border p-3 text-center ${
              triggerMismatch
                ? 'border-[#e06c60] bg-[#e06c60]/15'
                : 'border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10'
            }`}
          >
            <span
              className={`block text-[10px] font-semibold uppercase tracking-wider ${
                triggerMismatch ? 'text-[#e06c60]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              {triggerMismatch ? 'RuntimeError!' : 'Output Batch Y'}
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              {triggerMismatch ? 'Shape Crash' : `(${batch}, ${dOut})`}
            </span>
            <span className="mt-0.5 block text-[11px] text-[var(--color-text-muted)]">
              {triggerMismatch ? `mat1 (${batch}x${dIn}) vs mat2 (${shownWIn}x${dOut})` : `${formatBig(macs)} multiply-adds`}
            </span>
          </div>
        </div>

        {/* Interactive dimension pickers */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
          <div>
            <span className="mb-1.5 block font-medium text-[var(--color-text)]">Batch Size (B)</span>
            <div className="flex flex-wrap gap-1.5">
              {BATCH_OPTS.map((v) => (
                <button
                  key={`b-${v}`}
                  type="button"
                  onClick={() => setBatch(v)}
                  className={`rounded border px-2.5 py-1 font-mono text-xs ${
                    batch === v
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1.5 block font-medium text-[var(--color-text)]">Input Features (d_in)</span>
            <div className="flex flex-wrap gap-1.5">
              {DIN_OPTS.map((v) => (
                <button
                  key={`in-${v}`}
                  type="button"
                  onClick={() => {
                    setDIn(v);
                    setTriggerMismatch(false);
                  }}
                  className={`rounded border px-2.5 py-1 font-mono text-xs ${
                    dIn === v
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>
          </div>

          <div>
            <span className="mb-1.5 block font-medium text-[var(--color-text)]">Output Neurons (d_out)</span>
            <div className="flex flex-wrap gap-1.5">
              {DOUT_OPTS.map((v) => (
                <button
                  key={`out-${v}`}
                  type="button"
                  onClick={() => setDOut(v)}
                  className={`rounded border px-2.5 py-1 font-mono text-xs ${
                    dOut === v
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-accent-text)]'
                      : 'border-[var(--color-border)] bg-[var(--color-bg)] text-[var(--color-text-muted)]'
                  }`}
                >
                  {v}
                </button>
              ))}
            </div>
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {triggerMismatch ? (
            <>
              <strong>Every PyTorch engineer has seen this error!</strong> To multiply <strong>(B, d_in) @ (W_in, d_out)</strong>, the two inner numbers MUST match exactly so row-by-column dot products pair up one-to-one.
            </>
          ) : (
            <>
              <strong>Why GPUs love matrices:</strong> Instead of looping over {batch} examples one by one in Python, a single matrix multiply <strong>({batch}, {dIn}) @ ({dIn}, {dOut})</strong> runs all <strong>{formatBig(macs)}</strong> dot-product operations in parallel on GPU tensor cores!
            </>
          )}
        </p>
      </div>
    </div>
  );
}
