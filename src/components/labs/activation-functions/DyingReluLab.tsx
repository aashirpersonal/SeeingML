import { useId, useState } from 'react';
import { ACTIVATIONS } from '@lib/utils/activations';

const SAMPLE_INPUTS = [-1.2, -0.4, 0.3, 0.9, 1.5, 2.1] as const;

function fmtValue(v: number): string {
  return v !== 0 && Math.abs(v) < 0.01 ? v.toFixed(4) : v.toFixed(2);
}

function fmtSigned1(v: number): string {
  if (Math.abs(v) < 0.05) return '0.0';
  return `${v > 0 ? '+' : ''}${v.toFixed(1)}`;
}

export function DyingReluLab() {
  const [kind, setKind] = useState<'relu' | 'leaky' | 'gelu'>('relu');
  const [biasInt, setBiasInt] = useState(0); // -35..10 -> /10 => -3.5..+1.0 (starts ALIVE at 0.0)
  const sliderId = useId();
  const bias = biasInt / 10;

  const spec = ACTIVATIONS.find((a) => a.id === kind) ?? ACTIVATIONS[0];
  const rows = SAMPLE_INPUTS.map((x, idx) => {
    const z = Number((x + bias).toFixed(2));
    const out = spec.fn(z);
    const slope = spec.deriv(z);
    const belowThreshold = Math.abs(slope) < 0.001;
    return {
      exampleNum: idx + 1,
      x,
      z,
      out,
      slope,
      belowThreshold,
    };
  });

  const activeCount = rows.filter((r) => !r.belowThreshold).length;
  const avgSignal = Number(
    (rows.reduce((acc, r) => acc + Math.abs(r.slope), 0) / rows.length).toFixed(3),
  );
  const isDead = activeCount === 0;
  const summaries = {
    relu: isDead
      ? 'All six ReLU slopes are zero. This path blocks the gradient even when the prediction is wrong. Keep the bias fixed and try Leaky ReLU.'
      : 'ReLU passes a gradient only for positive scores here. Lower the bias to −2.3. What happens to the last positive score?',
    leaky: 'Leaky ReLU has slope 0.10 for every negative score here. It passes one tenth of the incoming gradient and preserves its sign.',
    gelu: 'GELU can reverse the gradient when the slope is negative. At very negative scores the slope approaches zero. Check the signs at a bias of −2.3.',
  };
  const statusLabel = spec.name;

  return (
    <div className="my-8 overflow-hidden rounded-[var(--radius-xl)] border border-[var(--color-border)] bg-[var(--color-bg-subtle)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border-subtle)] bg-[var(--color-bg-elevated)] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{ background: isDead ? 'var(--color-domain-6)' : 'var(--color-domain-4)' }}
            aria-hidden="true"
          />
          <span className="text-xs font-semibold uppercase tracking-wider text-[var(--color-text)]">
            Interactive Lab 4: The Dying ReLU Trap
          </span>
        </div>

        <div
          className="inline-flex flex-wrap rounded-[var(--radius-md)] border border-[var(--color-border)] bg-[var(--color-bg)] p-0.5 text-xs"
          role="group"
          aria-label="Choose activation variant"
        >
          {(
            [
              { id: 'relu' as const, label: 'Standard ReLU' },
              { id: 'leaky' as const, label: 'Leaky ReLU' },
              { id: 'gelu' as const, label: 'GELU' },
            ] as const
          ).map((o) => (
            <button
              key={o.id}
              type="button"
              aria-pressed={kind === o.id}
              onClick={() => setKind(o.id)}
              className={`min-h-[30px] cursor-pointer rounded-[var(--radius-sm)] px-2.5 py-1 font-medium transition-colors ${
                kind === o.id
                  ? 'bg-[var(--color-accent)] text-white'
                  : 'text-[var(--color-text-muted)] hover:text-[var(--color-text)]'
              }`}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="p-3 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="min-w-[86px] rounded-[var(--radius-sm)] border px-2 py-0.5 text-center font-mono text-[11px] font-bold"
              style={{
                color: isDead ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                borderColor: isDead ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                background: 'var(--color-bg)',
              }}
            >
              {statusLabel}
            </span>
            <span className="text-[var(--color-text-muted)]">
              {activeCount} of {rows.length} with |slope| ≥ 0.001
            </span>
          </div>

          <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
            Mean |slope|{' '}
            <strong
              style={{ color: isDead ? 'var(--color-domain-6)' : 'var(--color-domain-4)' }}
            >
              {avgSignal.toFixed(3)}
            </strong>
          </span>
        </div>

        <div
          className="grid grid-cols-2 gap-2.5 sm:grid-cols-3"
          role="list"
          aria-label="Six training examples passing through the neuron"
        >
          {rows.map((r) => {
            // The GELU derivative can exceed one. Use the same scale for all three choices.
            const barWidth = `${(Math.abs(r.slope) / 1.13) * 100}%`;
            const tileStateLabel = r.slope < 0 ? '−' : r.slope > 0 ? '+' : '0';

            return (
              <div
                key={r.exampleNum}
                role="listitem"
                className={`rounded-[var(--radius-md)] border p-2 text-xs transition-colors sm:p-3 ${
                  r.belowThreshold
                    ? 'border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/10'
                    : 'border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/10'
                }`}
              >
                <div className="mb-2 flex items-center justify-between gap-1">
                  <span className="font-semibold text-[var(--color-text)]">
                    Input {r.exampleNum}
                  </span>
                  <span
                    className="rounded-[var(--radius-sm)] bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[10px] font-semibold"
                    style={{
                      color: r.belowThreshold ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                    }}
                  >
                    {tileStateLabel}
                  </span>
                </div>

                <div className="flex flex-col gap-1 font-mono text-[11px]">
                  <div className="flex items-center justify-between gap-1 sm:gap-2">
                    <span className="font-sans text-[var(--color-text-subtle)]">Score</span>
                    <span className="text-[var(--color-text)]">{fmtSigned1(r.z)}</span>
                  </div>
                  <div className="flex items-center justify-between gap-1 sm:gap-2">
                    <span className="font-sans text-[var(--color-text-subtle)]">Output</span>
                    <span className="font-bold text-[var(--color-text)]">{fmtValue(r.out)}</span>
                  </div>
                  <div className="flex items-center justify-between gap-1 sm:gap-2">
                    <span className="font-sans text-[var(--color-text-subtle)]">
                      Slope
                    </span>
                    <span
                      className="font-bold"
                      style={{
                        color: r.belowThreshold ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                      }}
                    >
                      {fmtValue(r.slope)}
                    </span>
                  </div>
                </div>

                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]">
                  <div
                    className="h-full rounded-full transition-all duration-200"
                    style={{
                      width: barWidth,
                      background: r.belowThreshold
                        ? 'var(--color-domain-6)'
                        : 'var(--color-domain-4)',
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-4">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs">
            <label htmlFor={sliderId} className="font-medium text-[var(--color-text)]">
              Neuron Bias Shift
            </label>
            <span className="font-mono font-semibold text-[var(--color-accent-text)]">
              Bias = {fmtSigned1(bias)}
            </span>
          </div>
          <input
            id={sliderId}
            type="range"
            min={-35}
            max={10}
            step={1}
            aria-valuetext={bias.toFixed(1)}
            value={biasInt}
            onChange={(e) => setBiasInt(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
          <div className="mt-1 flex flex-wrap justify-between gap-2 font-mono text-[10px] text-[var(--color-text-subtle)]">
            <span>−3.5</span>
            <span>+1.0</span>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          <div className="grid">
            {Object.entries(summaries).map(([activation, summary]) => (
              <span
                key={activation}
                aria-hidden={activation !== kind}
                className={`col-start-1 row-start-1 ${activation === kind ? '' : 'invisible'}`}
              >
                {summary}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
