import { useId, useState } from 'react';
import { ACTIVATIONS } from '@lib/utils/activations';

const SAMPLE_INPUTS = [-1.2, -0.4, 0.3, 0.9, 1.5, 2.1] as const;

function fmt2(v: number): string {
  return Math.abs(v) < 0.005 ? '0.00' : v.toFixed(2);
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
    const zeroSignal = Math.abs(slope) < 0.001;
    const isTrickle = !zeroSignal && Math.abs(slope) < 0.5;
    return {
      exampleNum: idx + 1,
      x,
      z,
      out,
      slope,
      zeroSignal,
      isTrickle,
    };
  });

  const activeCount = rows.filter((r) => !r.zeroSignal).length;
  const avgSignal = Number(
    (rows.reduce((acc, r) => acc + Math.abs(r.slope), 0) / rows.length).toFixed(3),
  );
  const isDead = activeCount === 0;
  const wouldReluDieHere = SAMPLE_INPUTS.every((x) => Number((x + bias).toFixed(2)) <= 0);
  const isRescued = !isDead && kind !== 'relu' && wouldReluDieHere;

  const statusLabel = isDead
    ? 'DEAD NEURON'
    : isRescued
      ? `RESCUED BY ${spec.name.toUpperCase()}`
      : 'NEURON ALIVE';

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
            Interactive Lab 4: The Dying ReLU Trap (and How Leaky ReLU / GELU Save It)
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

      <div className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className="rounded-[var(--radius-sm)] border px-2 py-0.5 font-mono text-[11px] font-bold"
              style={{
                color: isDead ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                borderColor: isDead ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                background: 'var(--color-bg)',
              }}
            >
              {statusLabel}
            </span>
            <span className="text-[var(--color-text-muted)]">
              {activeCount} of {rows.length} examples sending a learning signal
            </span>
          </div>

          <span className="font-mono text-[11px] font-semibold text-[var(--color-text-muted)]">
            Avg Learning Signal:{' '}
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
            const barWidth = r.zeroSignal
              ? '0%'
              : `${Math.max(14, Math.min(100, Math.abs(r.slope) * 100))}%`;
            const tileStateLabel = r.zeroSignal
              ? 'Silent'
              : r.isTrickle
                ? 'Trickle'
                : 'Active';

            return (
              <div
                key={r.exampleNum}
                role="listitem"
                className={`rounded-[var(--radius-md)] border p-3 text-xs transition-colors ${
                  r.zeroSignal
                    ? 'border-[var(--color-domain-6)]/50 bg-[var(--color-domain-6)]/10'
                    : 'border-[var(--color-domain-4)]/45 bg-[var(--color-domain-4)]/10'
                }`}
              >
                <div className="mb-2 flex items-center justify-between gap-1">
                  <span className="font-semibold text-[var(--color-text)]">
                    Example {r.exampleNum}
                  </span>
                  <span
                    className="rounded-[var(--radius-sm)] bg-[var(--color-bg)] px-1.5 py-0.5 font-mono text-[10px] font-semibold"
                    style={{
                      color: r.zeroSignal ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                    }}
                  >
                    {tileStateLabel}
                  </span>
                </div>

                <div className="flex flex-col gap-1 font-mono text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-sans text-[var(--color-text-subtle)]">Score</span>
                    <span className="text-[var(--color-text)]">{fmtSigned1(r.z)}</span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-sans text-[var(--color-text-subtle)]">Output</span>
                    <span className="font-bold text-[var(--color-text)]">{fmt2(r.out)}</span>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-sans text-[var(--color-text-subtle)]">
                      Learning Signal
                    </span>
                    <span
                      className="font-bold"
                      style={{
                        color: r.zeroSignal ? 'var(--color-domain-6)' : 'var(--color-domain-4)',
                      }}
                    >
                      {fmt2(r.slope)}
                    </span>
                  </div>
                </div>

                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]">
                  <div
                    className="h-full rounded-full transition-all duration-200"
                    style={{
                      width: barWidth,
                      background: r.zeroSignal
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
              Neuron Bias Shift (drag left to simulate a big negative update)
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
            value={biasInt}
            onChange={(e) => setBiasInt(Number(e.target.value))}
            className="w-full accent-[var(--color-accent)]"
          />
          <div className="mt-1 flex flex-wrap justify-between gap-2 font-mono text-[10px] text-[var(--color-text-subtle)]">
            <span>-3.5 (Deeply Negative)</span>
            <span>-2.2 (Danger Zone)</span>
            <span>0.0 (Healthy Start)</span>
            <span>+1.0</span>
          </div>
        </div>

        <div
          aria-live="polite"
          className="mt-4 rounded-[var(--radius-md)] border border-[var(--color-border-subtle)] bg-[var(--color-bg)] px-3.5 py-2.5 text-xs leading-relaxed text-[var(--color-text-muted)]"
        >
          {isDead ? (
            <>
              <strong style={{ color: 'var(--color-domain-6)' }}>
                DEAD NEURON at bias = {bias.toFixed(1)}!
              </strong>{' '}
              With Standard ReLU, every single example lands at or below zero. Both Output and
              Learning Signal freeze at{' '}
              <span className="font-mono text-[var(--color-text)]">0.00</span> across all 6
              examples, so training can never move or revive this neuron again. Click{' '}
              <strong className="text-[var(--color-text)]">Leaky ReLU</strong> or{' '}
              <strong className="text-[var(--color-text)]">GELU</strong> above to wake the
              learning signal right back up!
            </>
          ) : kind === 'relu' ? (
            <>
              <strong style={{ color: 'var(--color-domain-4)' }}>
                Neuron alive at bias = {bias.toFixed(1)} ({activeCount} of 6 examples learning):
              </strong>{' '}
              As long as at least some examples have positive scores, Standard ReLU passes a crisp{' '}
              <span className="font-mono text-[var(--color-text)]">1.00</span> learning signal.
              Drag the bias slider left below{' '}
              <span className="font-mono text-[var(--color-text)]">-2.2</span> to push every
              example negative and trigger a Dying ReLU yourself!
            </>
          ) : isRescued ? (
            <>
              <strong style={{ color: 'var(--color-domain-4)' }}>
                Rescued by {spec.name} at bias = {bias.toFixed(1)}!
              </strong>{' '}
              Standard ReLU would be completely dead here, yet {spec.name} keeps {activeCount} of 6
              examples sending a non-zero learning signal (average strength{' '}
              <span className="font-mono text-[var(--color-text)]">{avgSignal.toFixed(3)}</span>)
              so weights keep getting nudged and can climb back out of negative territory.
            </>
          ) : (
            <>
              <strong className="text-[var(--color-text)]">
                {spec.name} active at bias = {bias.toFixed(1)} ({activeCount} of 6 examples
                learning, avg signal {avgSignal.toFixed(3)}):
              </strong>{' '}
              Drag the bias slider below{' '}
              <span className="font-mono text-[var(--color-text)]">-2.2</span> to compare with
              Standard ReLU. Even when every example turns negative, {spec.name} keeps a gentle
              learning signal alive!
            </>
          )}
        </div>
      </div>
    </div>
  );
}
