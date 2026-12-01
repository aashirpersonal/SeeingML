import { useId, useState } from 'react';

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export function NestedFunctionLab() {
  const [wInt, setWInt] = useState(5); // w = 0.5
  const [xInt, setXInt] = useState(20); // x = 2.0
  const wId = useId();
  const xId = useId();

  const w = wInt / 10;
  const x = xInt / 10;
  const u = w * x;
  const y = sigmoid(u);

  const duDw = x;
  const dyDu = y * (1 - y);
  const dyDw = dyDu * duDw;
  const saturated = dyDu < 0.03;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 rounded-full bg-[var(--color-accent)]" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 2: Chain Rule Inside One Real Neuron (w → u → σ(u))
          </span>
        </div>

        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
            saturated
              ? 'bg-[#e06c60]/15 text-[#e06c60]'
              : 'bg-[var(--color-domain-4)]/15 text-[var(--color-domain-4)]'
          }`}
        >
          dy/dw = {dyDw.toFixed(3)} {saturated ? '(Vanishing!)' : '(Healthy Flow)'}
        </span>
      </div>

      <div className="px-5 py-4">
        <div className="mb-3 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => {
              setWInt(5);
              setXInt(20);
            }}
            className="rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] px-2.5 py-1 text-xs font-medium text-[var(--color-text-muted)] hover:text-[var(--color-text)]"
          >
            Healthy Active Zone (w = 0.5, x = 2.0)
          </button>
          <button
            type="button"
            onClick={() => {
              setWInt(25);
              setXInt(20);
            }}
            className="rounded-[var(--radius-md)] border border-[#e06c60]/50 bg-[#e06c60]/10 px-2.5 py-1 text-xs font-medium text-[#e06c60]"
          >
            Trigger Sigmoid Saturation (w = 2.5, x = 2.0)
          </button>
        </div>

        {/* 3-box forward + backward chain diagram */}
        <div className="grid grid-cols-1 items-center gap-3 rounded-[var(--radius-lg)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] p-4 sm:grid-cols-5">
          <div className="rounded-[var(--radius-md)] border border-[#d97757]/40 bg-[#d97757]/10 p-3 text-center">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[#d97757]">
              1. Weight Knob
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              w = {w.toFixed(1)}
            </span>
            <span className="mt-0.5 block font-mono text-[11px] text-[var(--color-text-muted)]">
              input x = {x.toFixed(1)}
            </span>
          </div>

          <div className="text-center">
            <span className="block font-mono text-xs font-bold text-[#4aadbd]">→ u = w·x →</span>
            <span className="mt-1 block font-mono text-[11px] font-semibold text-[#4aadbd]">
              ← du/dw = {duDw.toFixed(2)} ←
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[#4aadbd]/40 bg-[#4aadbd]/10 p-3 text-center">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[#4aadbd]">
              2. Pre-Activation
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              u = {u.toFixed(2)}
            </span>
            <span className="mt-0.5 block text-[11px] text-[var(--color-text-muted)]">
              Linear score
            </span>
          </div>

          <div className="text-center">
            <span className="block font-mono text-xs font-bold text-[var(--color-domain-4)]">→ σ(u) →</span>
            <span
              className={`mt-1 block font-mono text-[11px] font-semibold ${
                saturated ? 'text-[#e06c60]' : 'text-[var(--color-domain-4)]'
              }`}
            >
              ← dy/du = {dyDu.toFixed(3)} ←
            </span>
          </div>

          <div className="rounded-[var(--radius-md)] border border-[var(--color-domain-4)]/40 bg-[var(--color-domain-4)]/10 p-3 text-center">
            <span className="block text-[10px] font-semibold uppercase tracking-wider text-[var(--color-domain-4)]">
              3. Output Prob
            </span>
            <span className="mt-1 block font-mono text-sm font-bold text-[var(--color-text)]">
              y = {y.toFixed(3)}
            </span>
            <span className="mt-0.5 block font-mono text-[11px] text-[var(--color-text-muted)]">
              σ(u)(1-σ(u))
            </span>
          </div>
        </div>

        {/* Product bar */}
        <div className="mt-3 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-4 py-2.5 text-center font-mono text-xs">
          <span className="text-[var(--color-text-muted)]">Chain Rule Product: </span>
          <strong className="text-[var(--color-text)]">dy/dw</strong> ={' '}
          <span className={saturated ? 'text-[#e06c60]' : 'text-[var(--color-domain-4)]'}>
            {dyDu.toFixed(3)}
          </span>{' '}
          × <span className="text-[#4aadbd]">{duDw.toFixed(2)}</span> ={' '}
          <strong className={saturated ? 'text-[#e06c60]' : 'text-[var(--color-accent-text)]'}>
            {dyDw.toFixed(3)}
          </strong>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={wId} className="font-medium text-[var(--color-text)]">Neuron Weight (w)</label>
              <span className="font-mono text-[#d97757]">{w.toFixed(1)}</span>
            </div>
            <input id={wId} type="range" min={-30} max={30} step={5} value={wInt} onChange={(e) => setWInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
          <div>
            <div className="mb-1 flex justify-between">
              <label htmlFor={xId} className="font-medium text-[var(--color-text)]">Input Signal (x)</label>
              <span className="font-mono text-[#4aadbd]">{x.toFixed(1)}</span>
            </div>
            <input id={xId} type="range" min={5} max={30} step={5} value={xInt} onChange={(e) => setXInt(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          </div>
        </div>

        <p aria-live="polite" className="mt-3 text-xs leading-relaxed text-[var(--color-text-muted)]">
          {saturated ? (
            <>
              <strong>Chain Rule Bottleneck!</strong> Because u = {u.toFixed(2)} sits on the flat tail of the sigmoid curve, local slope <strong>dy/du = {dyDu.toFixed(3)}</strong> chokes the product down to <strong>{dyDw.toFixed(3)}</strong>! One tiny local gear slows the entire chain.
            </>
          ) : (
            <>
              Each box only needs to know its <strong>own local slope</strong>: Box 2 reports <strong>du/dw = x = {duDw.toFixed(2)}</strong>, Box 3 reports <strong>dy/du = {dyDu.toFixed(3)}</strong>, and multiplying them gives exact sensitivity <strong>dy/dw = {dyDw.toFixed(3)}</strong>!
            </>
          )}
        </p>
      </div>
    </div>
  );
}
